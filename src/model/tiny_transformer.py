import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
import glob
import random
import numpy as np
import json
from contextlib import contextmanager

from src.dataset.synthetic_dataset import SyntheticICLDataset
from src.runs import write_json_atomic

# RoPE Implementation
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.curr_seq_len = 0
        self.cached_cos = None
        self.cached_sin = None

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.shape[1]
            
        if self.cached_cos is None or seq_len > self.curr_seq_len:
            self.curr_seq_len = seq_len
            t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.cached_cos = emb.cos()[None, None, :, :] # [1, 1, T, D] for broadcasting with [B, H, T, D]
            self.cached_sin = emb.sin()[None, None, :, :]
            
        return self.cached_cos[:, :, :seq_len, :], self.cached_sin[:, :, :seq_len, :]

def rotate_half(x):
    # Split at the last dimension (head_dim)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # q, k: [B, H, T, D]
    # cos, sin: [1, 1, T, D]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

def _icl_result(res):
    """icl_eval_fn may return a float accuracy or a dict with accuracy + answer_logprob."""
    if isinstance(res, dict):
        return res["accuracy"], res.get("answer_logprob")
    return res, None

# Transformer with RoPE

class TinySelfAttention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim % 2 == 0, "RoPE requires an even head dimension."

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        # store attention weights for interpretability
        self.attn_weights = None

        # Per-head intervention hooks (all off by default; see edit_heads).
        # Plain attributes rather than buffers so state_dicts / checkpoints are unchanged.
        self.head_ablation = {}     # head -> "zero" | "mean"
        self.head_mean = None       # [n_heads, head_dim] mean head output (set by TinyTransformer.compute_head_means)
        self.head_patch = {}        # head -> (values [B, T, head_dim], positions [B, T] bool or None = all)
        self.head_hook = None       # optional callable(z [B, T, n_heads, head_dim]) -> z
        self.cache_heads = False    # if True, store the per-head outputs of the last forward in self.head_out
        self.head_out = None        # [B, T, n_heads, head_dim], after any edits (what actually reaches self.proj)

    def hooks_active(self):
        return bool(self.head_ablation or self.head_patch or self.head_hook is not None or self.cache_heads)

    def edit_heads(self, z):
        """
        Applies ablations / patches to the per-head outputs z [B, T, n_heads, head_dim]
        (the head's attention-weighted values, i.e. before the output projection self.proj).
        """
        if self.head_ablation or self.head_patch:
            z = z.clone()
        for h, mode in self.head_ablation.items():
            if mode == "zero":
                z[:, :, h] = 0.0
            elif mode == "mean":
                if self.head_mean is None:
                    raise RuntimeError("Mean ablation needs head means: call model.compute_head_means(reference_batch) first.")
                z[:, :, h] = self.head_mean[h].to(z.dtype)
            else:
                raise ValueError(f"Unknown ablation mode {mode!r} (expected 'zero' or 'mean').")
        for h, (values, positions) in self.head_patch.items():
            values = values.to(z.dtype)
            if positions is None:
                z[:, :, h] = values
            else:
                z[:, :, h] = torch.where(positions[..., None], values, z[:, :, h])
        if self.head_hook is not None:
            z = self.head_hook(z)
        if self.cache_heads:
            self.head_out = z.detach()
        return z

    def forward(self, x, rope_cos=None, rope_sin=None):
        B, T, D = x.shape

        qkv = self.qkv(x)                        # (B, T, 3D)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head attention: [B, T, n_heads, head_dim] -> [B, n_heads, T, head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        if rope_cos is not None and rope_sin is not None:
            q, k = apply_rotary_pos_emb(q, k, rope_cos, rope_sin)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        att = att.masked_fill(mask == 0, float('-inf'))
        att = F.softmax(att, dim=-1)

        self.attn_weights = att.detach()    # save for external inspection

        out = att @ v                       # [B, n_heads, T, head_dim]
        if self.hooks_active():
            # Per-head outputs [B, T, n_heads, head_dim] are edited before the output projection
            out = self.edit_heads(out.transpose(1, 2)).contiguous().view(B, T, D)
        else:
            out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)

class TinyTransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.attn = TinySelfAttention(dim, n_heads)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, rope_cos=None, rope_sin=None):
        x = x + self.dropout(self.attn(self.ln1(x), rope_cos, rope_sin))
        x = x + self.dropout(self.mlp(self.ln2(x)))
        return x

class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, dim, depth, n_heads, stoi=None, itos=None, configkey=None, mlp_dim=512, max_len=128, dropout=0.1, use_rope=False):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.stoi = stoi
        self.itos = itos
        self.configkey = configkey
        self.rope = None
        if(use_rope):
            self.rope = RotaryEmbedding(dim // n_heads, base=10000)
        else:
            self.pos_emb = nn.Parameter(torch.randn(1, max_len, dim) * 0.01)
        
        self.vocab_size = vocab_size
        self.blocks = nn.ModuleList([
            TinyTransformerBlock(dim, n_heads, mlp_dim, dropout)
            for _ in range(depth)
        ])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

        self.max_len = max_len

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_emb(idx) # [B, T, D]
        if self.rope is None:
            # Use T from idx for slicing, ensuring it matches the sequence dimension of x
            x = x + self.pos_emb[:, :T, :]
                
        # Calculate RoPE embeddings for this sequence length
        if self.rope:
            cos, sin = self.rope(x, seq_len=T)
        else:
            cos, sin = None, None

        for blk in self.blocks:
            x = blk(x, rope_cos=cos, rope_sin=sin)

        x = self.ln_f(x)
        return self.head(x)

    def get_attention_maps(self):
        """Returns attention weights for all layers."""
        maps = []
        for blk in self.blocks:
            maps.append(blk.attn.attn_weights)
        return maps

    # --- Interpretability hooks: ablation, caching and activation patching ---
    # Heads are addressed as (layer, head). Residual-stream sites are indexed 0..depth:
    # site l < depth is the input of block l ("resid_pre"), site depth is the input of ln_f.

    def _resid_site(self, layer):
        return self.blocks[layer] if layer < len(self.blocks) else self.ln_f

    @staticmethod
    def _head_spec(heads, mode):
        """{(layer, head): mode} from a dict or an iterable of (layer, head) pairs."""
        if isinstance(heads, dict):
            return dict(heads)
        return {tuple(lh): mode for lh in heads}

    @contextmanager
    def ablate_heads(self, heads, mode="zero"):
        """
        Context manager that ablates attention heads during forward passes:
            with model.ablate_heads({(0, 1): 'zero', (1, 3): 'mean'}): logits = model(idx)
            with model.ablate_heads([(0, 1)], mode='mean'): ...
        'zero' replaces the head's output (before the output projection) with 0, 'mean' with
        its mean activation from compute_head_means(). Previous ablations are restored on exit.
        """
        spec = self._head_spec(heads, mode)
        saved = [dict(blk.attn.head_ablation) for blk in self.blocks]
        try:
            for (l, h), m in spec.items():
                if m not in ("zero", "mean"):
                    raise ValueError(f"Unknown ablation mode {m!r} (expected 'zero' or 'mean').")
                if m == "mean" and self.blocks[l].attn.head_mean is None:
                    raise RuntimeError("Mean ablation needs head means: call model.compute_head_means(reference_batch) first.")
                self.blocks[l].attn.head_ablation[h] = m
            yield self
        finally:
            for blk, prev in zip(self.blocks, saved):
                blk.attn.head_ablation = prev

    @contextmanager
    def patch_heads(self, patches, positions=None):
        """
        Context manager that overwrites per-head outputs (activation patching):
            patches = {(layer, head): values [B, T, head_dim]}, e.g. cache['head_out'][layer][:, :, head].
        positions: optional bool mask [B, T]; only masked positions are overwritten (default: all).
        """
        saved = [dict(blk.attn.head_patch) for blk in self.blocks]
        try:
            for (l, h), values in patches.items():
                self.blocks[l].attn.head_patch[h] = (values, positions)
            yield self
        finally:
            for blk, prev in zip(self.blocks, saved):
                blk.attn.head_patch = prev

    @contextmanager
    def patch_resid(self, patches, positions=None):
        """
        Context manager that overwrites the residual stream at the given sites:
            patches = {site: values [B, T, dim]} with site in 0..depth (see cache_activations).
        positions: optional bool mask [B, T] (or {site: mask}); only masked positions are overwritten.
        """
        handles = []

        def make_hook(values, mask):
            def hook(module, args):
                x = args[0]
                new_x = values.to(x.dtype) if mask is None else torch.where(mask[..., None], values.to(x.dtype), x)
                return (new_x,) + tuple(args[1:])
            return hook
        try:
            for site, values in patches.items():
                mask = positions.get(site) if isinstance(positions, dict) else positions
                handles.append(self._resid_site(site).register_forward_pre_hook(make_hook(values, mask)))
            yield self
        finally:
            for hd in handles:
                hd.remove()

    @contextmanager
    def cache_activations(self):
        """
        Context manager that records activations of every forward pass inside it into a dict:
            cache['head_out'][l]  [B, T, n_heads, head_dim]  per-head outputs of layer l (after any edits)
            cache['resid'][site]  [B, T, dim]                residual stream at site 0..depth
            cache['attn'][l]      [B, n_heads, T, T]         attention weights
        The cache holds the most recent forward pass.
        """
        cache = {"head_out": [None] * len(self.blocks), "resid": [None] * (len(self.blocks) + 1), "attn": [None] * len(self.blocks)}
        handles = []

        def resid_hook(site):
            def hook(module, args):
                cache["resid"][site] = args[0].detach()
            return hook

        def attn_hook(layer):
            def hook(module, args, output):
                cache["head_out"][layer] = module.head_out
                cache["attn"][layer] = module.attn_weights
            return hook
        saved = [blk.attn.cache_heads for blk in self.blocks]
        try:
            for l, blk in enumerate(self.blocks):
                blk.attn.cache_heads = True
                handles.append(blk.attn.register_forward_hook(attn_hook(l)))
            for site in range(len(self.blocks) + 1):
                handles.append(self._resid_site(site).register_forward_pre_hook(resid_hook(site)))
            yield cache
        finally:
            for hd in handles:
                hd.remove()
            for blk, prev in zip(self.blocks, saved):
                blk.attn.cache_heads = prev
                blk.attn.head_out = None

    @torch.no_grad()
    def run_with_cache(self, idx):
        """Forward pass returning (logits, cache) - see cache_activations."""
        with self.cache_activations() as cache:
            logits = self(idx)
        return logits, cache

    @torch.no_grad()
    def compute_head_means(self, idx, pad_id=0):
        """
        Computes and stores (in each attention module's head_mean) the mean output of every head,
        averaged over the batch and all non-padding positions of the reference batch idx [B, T].
        Needed for mean ablation. Returns a list (one per layer) of [n_heads, head_dim] tensors.
        """
        was_training = self.training
        self.eval()
        _, cache = self.run_with_cache(idx)
        mask = (idx != pad_id).to(cache["head_out"][0].dtype) if pad_id is not None else torch.ones(idx.shape, device=idx.device)
        denom = mask.sum().clamp(min=1)
        means = []
        for blk, z in zip(self.blocks, cache["head_out"]):
            m = (z * mask[:, :, None, None]).sum(dim=(0, 1)) / denom
            blk.attn.head_mean = m
            means.append(m)
        self.train(was_training)
        return means

    def clear_hooks(self):
        """Removes all ablations / patches / cached head outputs (head means are kept)."""
        for blk in self.blocks:
            a = blk.attn
            a.head_ablation, a.head_patch, a.head_hook, a.cache_heads, a.head_out = {}, {}, None, False, None

    @torch.no_grad()
    def answer_logprob(self, prompt_tokens, answer_tokens, device='cpu'):
        """
        Teacher-forced log-probability of answer_tokens given prompt_tokens (natural log).
        Returns (sum over answer tokens, number of scored tokens). Truncated to self.max_len.
        """
        full = (prompt_tokens + answer_tokens)[:self.max_len]
        start, end = max(0, len(prompt_tokens) - 1), len(full) - 1
        if end <= start:
            return 0.0, 0
        inp = torch.tensor([full[:-1]], dtype=torch.long).to(device)
        tgt = torch.tensor(full[1:], dtype=torch.long).to(device)
        logp = F.log_softmax(self(inp)[0].float(), dim=-1)
        return logp[start:end].gather(-1, tgt[start:end, None]).sum().item(), end - start

    @torch.no_grad()
    def greedy_generate(self, prompts, device='cpu', max_new=20, stop_id=-1, max_total=None):
        """
        Greedy continuation of every token list in prompts, all sequences decoded together.
        Sequences are right-padded, so under the causal mask the logits at each sequence's last real
        position are those of a single-sequence forward pass. Per sequence: at most max_new tokens and
        max_total (default self.max_len) in total; stops after generating the pad token (0) or stop_id.
        Returns the generated tokens per prompt (prompt excluded).
        """
        max_total = self.max_len if max_total is None else max_total
        gens = [list(p) for p in prompts]
        budget = [min(max_new, max_total - len(p)) for p in prompts]
        out = [[] for _ in prompts]
        active = [i for i, b in enumerate(budget) if b > 0]
        while active:
            lens = [len(gens[i]) for i in active]
            T = max(lens)
            x = torch.tensor([gens[i] + [0] * (T - len(gens[i])) for i in active], dtype=torch.long, device=device)
            logits = self(x)
            nxt = logits[torch.arange(len(active)), torch.tensor(lens) - 1].argmax(dim=-1).tolist()
            still = []
            for i, t in zip(active, nxt):
                gens[i].append(t)
                out[i].append(t)
                if not (t == 0 or t == stop_id or len(out[i]) >= budget[i]):
                    still.append(i)
            active = still
        return out

    def quick_icl_eval(self, task, stoi, itos, n_samples=100, n_shots=3, max_len=256, device='cpu', dataset=None, digit_level=False, rule_diversity=False, hard_icl=False, return_logprob=False, return_predictions=False):
        """
        Lightweight ICL evaluation: generates n_samples few-shot prompts,
        does greedy decoding, and returns exact-match accuracy (0.0 - 1.0).
        With return_logprob=True returns a dict {"accuracy", "answer_logprob", "token_logprob"}:
        the mean teacher-forced log-probability of the correct answer (summed / averaged over its tokens).
        return_predictions=True adds "predictions" (the greedy answer per item) to that dict.
        """
        self.eval()
        if dataset is None:
            from src.dataset.synthetic_dataset import SyntheticICLDataset
            ds = SyntheticICLDataset(task=task, n_samples=n_samples, n_context=n_shots, digit_level=digit_level, rule_diversity=rule_diversity, hard_icl=hard_icl)
            data = ds.build_dataset(return_answer=True)
        else:
            data = dataset

        correct = 0
        predictions = []
        sum_logprob, sum_token_logprob = 0.0, 0.0
        with torch.no_grad():
            prompts = []
            for item in data:
                p_tokens = [stoi.get(ch, 0) for ch in item['prompt']]
                if return_logprob:
                    # One extra forward pass per item
                    lp, n_tok = self.answer_logprob(p_tokens, [stoi.get(ch, 0) for ch in item['answer']], device=device)
                    sum_logprob += lp
                    sum_token_logprob += lp / max(n_tok, 1)
                prompts.append(p_tokens)
            stop_id = stoi.get('\n', -1)
            for i in range(0, len(prompts), 32):
                generated = self.greedy_generate(prompts[i:i + 32], device=device, stop_id=stop_id, max_total=max_len)
                for item, gen_toks in zip(data[i:i + 32], generated):
                    gen = ''.join([itos.get(t, '') for t in gen_toks if t != 0])
                    # Universal extraction: everything up to the first newline
                    pred = gen.split('\n')[0].strip()
                    predictions.append(pred)
                    if pred == item['answer'].strip():
                        correct += 1
        self.train()
        n = max(len(data), 1)
        if return_logprob or return_predictions:
            out = {"accuracy": correct / n}
            if return_logprob:
                out.update(answer_logprob=sum_logprob / n, token_logprob=sum_token_logprob / n)
            if return_predictions:
                out["predictions"] = predictions
            return out
        return correct / n

    def fit(self, data_fn, steps, batch_size, lr=3e-4, weight_decay=0.1, device='cpu', 
            checkpoint_path=None, checkpoint_interval=1000, start_step=0, log_file=None, 
            test_data_fn=None, loss_early_stopping=False, icl_early_stopping=False, 
            icl_eval_fn=None, eval_interval=500, log_interval=250, 
            patience_limit=3000, icl_patience_limit=None, fixed_icl_val_ds=None, label_smoothing=0.1,
            log_meta=None, dynamics_fn=None, dynamics_steps=None, dynamics_interval=None,
            dynamics_file=None, dynamics_checkpoints=True, icl_halt=False, pause_at=None):
        """
        Core training loop with logging, early stopping, and checkpointing.
        The log file is written as {"meta": log_meta, "metrics": [...]} (see src/runs.py).

        With icl_halt, training stops as soon as icl_eval_fn reaches 100% accuracy (checked every
        eval_interval steps from step 2000 on). Large models get there early, before the cosine LR
        schedule has decayed, so by default training runs for the full number of steps.

        Training dynamics (optional): dynamics_fn(model, step) -> dict is called on the model after
        `step` optimizer updates, for every step in dynamics_steps (e.g. log-spaced) and every multiple
        of dynamics_interval, plus once at the end. Records are written to dynamics_file as
        {"meta": log_meta, "records": [...]}; with dynamics_checkpoints the model at each of those
        steps is also saved to {checkpoint_path}dynamics/model-step-{step}.pt for later analysis.
        dynamics_fn must not consume the global RNGs, so that logging leaves training unchanged.
        The closing record also sets "complete": true, so an interrupted log can be told apart.

        Exact resume: with every model-step-{step}.pt the optimizer, scheduler, early-stopping counters
        and python / numpy / torch RNG states are saved to {checkpoint_path}train_state-step-{step}.pt
        (only the latest is kept). Resuming from such a step restores them and continues at step + 1,
        so an interrupted run ends identical to an uninterrupted one. Without that file (older runs)
        training resumes approximately: fresh optimizer and RNG streams, iteration start_step repeated.
        log_meta records which of the two happened ("resume_exact", "resumed_from_step").

        Pause (LR probes): with pause_at, training stops at step pause_at, under the LR schedule of the
        full `steps`, with an exact-resume checkpoint there and no final evaluation entry. Resuming from
        it with start_step=pause_at continues the same run, as if it had never stopped.
        """
        if pause_at is not None and (checkpoint_path is None or pause_at <= start_step or (steps is not None and pause_at >= steps)):
            raise ValueError(f"pause_at={pause_at} needs a checkpoint_path and start_step < pause_at < steps "
                             f"(start_step={start_step}, steps={steps}).")
        self.to(device)
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
        if checkpoint_path:
            os.makedirs(checkpoint_path, exist_ok=True)
            
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        
        warmup_steps = 1000
        decay_horizon = steps if steps is not None else 50000
        def get_lr(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = min(1.0, (step - warmup_steps) / max(1, decay_horizon - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
            
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, get_lr)
        metrics = []

        # Early stopping init
        best_loss = float('inf')
        loss_patience = 0
        min_delta = 1e-4

        # ICL-based early stopping init
        best_icl_acc = -1.0
        icl_patience = 0
        
        # Override to user preference (5,000 steps patience for ICL, 10,000 for Loss)
        patience_limit_steps = 10000
        icl_patience_limit_steps = 5000
        
        if icl_patience_limit is None:
            icl_patience_limit = max(1, icl_patience_limit_steps // eval_interval)
        icl_check_interval = eval_interval
        icl_min_step = 2000 
        
        def write_log():
            write_json_atomic(log_file, {"meta": log_meta or {}, "metrics": metrics})

        if start_step > 0 and log_file and os.path.exists(log_file):
            try:
                with open(log_file, "r") as f:
                    loaded = json.load(f)
                # Legacy logs are a bare list of metric entries
                metrics = loaded if isinstance(loaded, list) else loaded.get("metrics", [])
                print(f"Resumed logging from step {start_step}, loaded {len(metrics)} points.")
            except Exception as e:
                print(f"Warning: Could not load existing log file: {e}")

        # Exact resume from the training state saved next to model-step-{start_step}.pt
        first_step, resume_state = start_step, None
        state_file = os.path.join(checkpoint_path, f"train_state-step-{start_step}.pt") if checkpoint_path else None
        if start_step > 0 and state_file and os.path.exists(state_file):
            try:
                resume_state = torch.load(state_file, map_location="cpu", weights_only=False)
                opt.load_state_dict(resume_state["optimizer"])
                scheduler.load_state_dict(resume_state["scheduler"])
                best_loss, loss_patience = resume_state["best_loss"], resume_state["loss_patience"]
                best_icl_acc, icl_patience = resume_state["best_icl_acc"], resume_state["icl_patience"]
                first_step = resume_state["next_step"]
                print(f"Exact resume: restored optimizer, scheduler and RNG state from {state_file}.")
            except Exception as e:
                print(f"Warning: Could not restore training state ({e}); resuming without it.")
                resume_state, first_step = None, start_step
                opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
                scheduler = torch.optim.lr_scheduler.LambdaLR(opt, get_lr)
        elif start_step > 0:
            print(f"No saved training state for step {start_step}: approximate resume (fresh optimizer and RNG streams).")
        if start_step > 0:
            log_meta = {**(log_meta or {}), "resumed_from_step": start_step, "resume_exact": resume_state is not None}
            if resume_state is not None and resume_state.get("lr") is not None:
                log_meta["lr"] = resume_state["lr"]   # the LR the run was started with (e.g. from the LR finder)
        # Entries from iterations that are about to be re-run are dropped (no duplicates after a resume)
        metrics = [m for m in metrics if m.get("step", 0) < first_step]

        def save_train_state(at_step):
            path = os.path.join(checkpoint_path, f"train_state-step-{at_step}.pt")
            cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.save({
                "next_step": at_step + 1, "lr": lr,
                "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                "best_loss": best_loss, "loss_patience": loss_patience,
                "best_icl_acc": best_icl_acc, "icl_patience": icl_patience,
                "current_icl_acc": current_icl_acc, "current_icl_logprob": current_icl_logprob,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": cuda},
            }, path)
            # Only the latest training state is kept (optimizer state is twice the model size)
            for old in glob.glob(os.path.join(checkpoint_path, "train_state-step-*.pt")):
                if os.path.abspath(old) != os.path.abspath(path):
                    os.remove(old)

        # Training-dynamics bookkeeping
        dyn_records = []
        dyn_steps = set(int(s) for s in (dynamics_steps or []))
        if dynamics_fn is not None and dynamics_file and start_step > 0 and os.path.exists(dynamics_file):
            try:
                with open(dynamics_file, "r") as f:
                    dyn_records = [r for r in json.load(f).get("records", []) if r.get("step", 0) < first_step]
                print(f"Resumed dynamics log, kept {len(dyn_records)} records before step {first_step}.")
            except Exception as e:
                print(f"Warning: Could not load existing dynamics file: {e}")

        def write_dynamics(complete=False):
            if dynamics_file:
                os.makedirs(os.path.dirname(dynamics_file) or ".", exist_ok=True)
                write_json_atomic(dynamics_file, {"meta": log_meta or {}, "records": dyn_records, "complete": complete})

        def log_dynamics(at_step):
            if dyn_records and dyn_records[-1].get("step") == at_step:
                return
            was_training = self.training
            self.eval()
            rec = dict(dynamics_fn(self, at_step))
            rec["step"] = at_step
            self.train(was_training)
            dyn_records.append(rec)
            write_dynamics()
            if checkpoint_path and dynamics_checkpoints:
                os.makedirs(os.path.join(checkpoint_path, "dynamics"), exist_ok=True)
                torch.save(self.state_dict(), os.path.join(checkpoint_path, "dynamics", f"model-step-{at_step}.pt"))

        def is_dynamics_step(s):
            return dynamics_fn is not None and (s in dyn_steps or (dynamics_interval and s % dynamics_interval == 0))

        import itertools
        
        current_icl_acc = 0.0
        current_icl_logprob = None   # set when icl_eval_fn returns a dict (quick_icl_eval(return_logprob=True))
        if resume_state is not None:
            current_icl_acc, current_icl_logprob = resume_state["current_icl_acc"], resume_state["current_icl_logprob"]
            rng = resume_state["rng"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if rng.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])
        if steps is not None:
            progress = tqdm(range(first_step, steps), desc="Training", total=steps, initial=first_step, leave=True)
        else:
            progress = tqdm(itertools.count(first_step), desc="Training (Infinite)", initial=first_step, leave=True)
            
        early_stop = False
        early_stop_step = steps if steps is not None else 0

        for step in progress:
            # Model state after `step` updates (before this iteration's update)
            if is_dynamics_step(step):
                log_dynamics(step)
            batch_data = data_fn(batch_size)
            eval_ran = False
            if len(batch_data) == 3:
                inp, tgt, mask = batch_data
                mask = mask.to(device)
            else:
                inp, tgt = batch_data
                mask = None
                
            inp, tgt = inp.to(device), tgt.to(device)
            logits = self(inp)
            
            if mask is not None:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=0, label_smoothing=label_smoothing)
                with torch.no_grad():
                    pred = logits.argmax(dim=-1)
                    correct = (pred == tgt) & mask
                    total_masked = mask.sum()
                    accuracy = correct.sum().float() / total_masked if total_masked > 0 else torch.tensor(0.0, device=device)
            else:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=0, label_smoothing=label_smoothing)
                with torch.no_grad():
                    pred = logits.argmax(dim=-1)
                    correct = (pred == tgt)
                    accuracy = correct.float().mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
            scheduler.step()

            monitor_loss = loss.item()
            monitor_acc = accuracy.item()
            
            if test_data_fn and step % eval_interval == 0:
                eval_ran = True
                self.eval()
                with torch.no_grad():
                    t_data = test_data_fn(batch_size)
                    if len(t_data) == 3:
                        t_inp, t_tgt, t_mask = t_data
                        t_mask = t_mask.to(device)
                    else:
                        t_inp, t_tgt = t_data
                        t_mask = None
                    
                    t_inp, t_tgt, t_mask = t_inp.to(device), t_tgt.to(device), (t_mask.to(device) if t_mask is not None else None)
                    t_logits = self(t_inp)
                    # Use label_smoothing=0.0 for validation/test loss to get "pure" cross-entropy
                    test_loss = F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), t_tgt.reshape(-1), ignore_index=0, label_smoothing=0.0)
                    monitor_loss = test_loss.item()
                    
                    t_pred = t_logits.argmax(dim=-1)
                    if t_mask is not None:
                        t_correct = (t_pred == t_tgt) & t_mask
                        t_total = t_mask.sum()
                        monitor_acc = (t_correct.sum().float() / t_total).item() if t_total > 0 else 0.0
                    else:
                        monitor_acc = (t_pred == t_tgt).float().mean().item()

                self.train()
                # Save best loss checkpoint
                if monitor_loss < best_loss - min_delta:
                    best_loss = monitor_loss
                    loss_patience = 0
                    if checkpoint_path:
                        torch.save(self.state_dict(), os.path.join(checkpoint_path, "model_best.pt"))
                else:
                    loss_patience += 1
                
                if loss_early_stopping and loss_patience >= (patience_limit_steps // eval_interval):
                    early_stop = True
                    early_stop_step = step
                    break

            if icl_eval_fn and step >= icl_min_step and step % icl_check_interval == 0:
                progress.set_description("Evaluating ICL...")
                current_icl_acc, current_icl_logprob = _icl_result(icl_eval_fn(dataset=fixed_icl_val_ds) if fixed_icl_val_ds is not None else icl_eval_fn())
                progress.set_description("Training (Infinite)" if steps is None else "Training")
                
                # Save best ICL checkpoint
                if current_icl_acc > best_icl_acc:
                    best_icl_acc = current_icl_acc
                    icl_patience = 0
                    if checkpoint_path:
                        torch.save(self.state_dict(), os.path.join(checkpoint_path, "model_best_icl.pt"))
                        print(f" -> New best ICL accuracy: {best_icl_acc:.4f} (Step {step})")
                else:
                    icl_patience += 1

                if icl_early_stopping and icl_patience >= icl_patience_limit:
                    print(f" -> ICL early stopping triggered (patience {icl_patience_limit} exceeded).")
                    early_stop = True
                    early_stop_step = step
                    break
                    
                if icl_halt and current_icl_acc >= 1.0:
                    print(f" -> 100% ICL Accuracy achieved! Halting training at step {step}.")
                    early_stop = True
                    early_stop_step = step
                    break

            # Log metrics
            if log_file and step % log_interval == 0 and step > 0:
                metric_entry = {
                    "step": step,
                    "loss": round(loss.item(), 4),
                    "accuracy": round(accuracy.item(), 4),
                    "icl_accuracy": round(current_icl_acc, 4),
                    "lr": round(scheduler.get_last_lr()[0], 6)
                }
                if current_icl_logprob is not None:
                    metric_entry["icl_logprob"] = round(current_icl_logprob, 4)
                if test_data_fn and eval_ran:
                    metric_entry["test_loss"] = round(monitor_loss, 4)
                    metric_entry["test_accuracy"] = round(monitor_acc, 4)
                metrics.append(metric_entry)
                write_log()

            if checkpoint_path and step > 0 and (step % checkpoint_interval == 0 or step == pause_at):
                torch.save(self.state_dict(), checkpoint_path + f"model-step-{step}.pt")
                save_train_state(step)

            if step == pause_at:
                break

            if step % 50 == 0:    
                progress.set_postfix({
                    "loss": f"{loss.item():.3f}", 
                    "acc": f"{accuracy.item():.3f}", 
                    "icl": f"{current_icl_acc:.3f}", 
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}"
                })

        paused = pause_at is not None and not early_stop and step == pause_at
        final_step = early_stop_step if early_stop else (pause_at if paused else (step if steps is None else steps))

        # Final evaluation and logging if not early stopped (a paused run is not finished)
        if not early_stop and not paused:
            self.eval()
            with torch.no_grad():
                # Final Test Metrics
                if test_data_fn:
                    t_data = test_data_fn(batch_size)
                    if len(t_data) == 3:
                        t_inp, t_tgt, t_mask = t_data
                        t_mask = t_mask.to(device)
                    else:
                        t_inp, t_tgt = t_data
                        t_mask = None
                    t_inp, t_tgt = t_inp.to(device), t_tgt.to(device)
                    t_logits = self(t_inp)
                    # Same pure cross-entropy as the periodic test evaluations
                    test_loss = F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), t_tgt.reshape(-1), ignore_index=0, label_smoothing=0.0)
                    monitor_loss = test_loss.item()
                    
                    t_pred = t_logits.argmax(dim=-1)
                    if t_mask is not None:
                        t_correct = (t_pred == t_tgt) & t_mask
                        monitor_acc = (t_correct.sum().float() / t_mask.sum()).item() if t_mask.sum() > 0 else 0.0
                    else:
                        monitor_acc = (t_pred == t_tgt).float().mean().item()
                
                # Final ICL Metrics
                if icl_eval_fn:
                    current_icl_acc, current_icl_logprob = _icl_result(icl_eval_fn(dataset=fixed_icl_val_ds) if fixed_icl_val_ds is not None else icl_eval_fn())

            # Final Log Entry
            if log_file:
                metric_entry = {
                    "step": final_step,
                    "loss": round(loss.item(), 4),
                    "accuracy": round(accuracy.item(), 4),
                    "icl_accuracy": round(current_icl_acc, 4),
                    "lr": round(scheduler.get_last_lr()[0], 6)
                }
                if current_icl_logprob is not None:
                    metric_entry["icl_logprob"] = round(current_icl_logprob, 4)
                if test_data_fn:
                    metric_entry["test_loss"] = round(monitor_loss, 4)
                    metric_entry["test_accuracy"] = round(monitor_acc, 4)
                metrics.append(metric_entry)
        if early_stop:
            print(f"\nEarly stopping triggered at step {final_step}.")
        if paused:
            print(f"\nPaused at step {final_step} (exact-resume checkpoint saved).")
        if log_file:
            write_log()
        if dynamics_fn is not None and not paused:
            # Closing record on the final model (after step + 1 updates when stopped early)
            log_dynamics(step + 1 if early_stop else final_step)
            write_dynamics(complete=True)
        return final_step
