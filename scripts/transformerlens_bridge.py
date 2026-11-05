"""
Bridge to real models (Phase 5): replicate the induction-head ablation on a small pretrained model with TransformerLens.

For a pretrained HookedTransformer (default "attn-only-2l", or e.g. "gpt2-small"):
  1. Attention-pattern scores on random tokens (same definitions as src/evaluation/circuits.py):
       induction score   attention from the second occurrence of a token to the token that followed its first
                         occurrence, on [BOS][A][A] repeated random sequences
       previous-token    attention from position t to t-1 on random sequences
  2. Zero / mean ablation of each top induction head (or every head with --all_heads) through hook_z, measuring
       - the increase in loss on the second repeat of [A][A] (in-context copying), and
       - the k-shot (k = 0..5) exact-match accuracy and log p(answer) drop on a few-shot "lookup" prompt task:
         k lines "key -> label" with random single-token keys/labels, then a query key taken from the context.
         It is the natural-language analogue of the tiny models' decoding task (only solvable in context).
  3. Joint ablation of the top induction heads vs the same number of random other heads (a control).

    pip install -r requirements-bridge.txt
    python scripts/transformerlens_bridge.py                                   # attn-only-2l, zero ablation
    python scripts/transformerlens_bridge.py --model gpt2-small --mode mean --top_k 8
    python scripts/transformerlens_bridge.py --compare_with results/seed0/interpretability/ablation/decoding_tt-49k_zero.json

Writes results/seed{N}/interpretability/ablation/{task}_tl-{model}_{mode}.json (same fields as scripts/ablate_heads.py:
baseline, heads, ranking, ranking_by_attention, attention_scores, spearman, plus repeat-loss fields) and
results/seed{N}/plots/interpretability/ablation_{task}_tl-{model}_{mode}.png (+ _curves.png, _compare.png).
transformer_lens is imported lazily, so --help works without it.
"""
import os
import sys
# Add project root to sys.path for robust imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from src.runs import DEFAULT_SEED, interp_dir, results_dir, build_run_meta

SHOTS = (0, 1, 2, 3, 4, 5)
TASK = "lookup"
INSTALL_HINT = ("transformer_lens is not installed. Install the optional bridge dependencies with\n"
                "    .venv/bin/pip install -r requirements-bridge.txt      (or: pip install transformer_lens)")

# Candidate keys / labels for the lookup task; only words that are a single token (with a leading space) are used
KEY_WORDS = ("apple chair river house paper stone cloud bread horse table glass phone money train water music field "
             "plant light story garden window doctor letter island forest coffee bottle camera rabbit button pencil "
             "shirt mouse candle wallet ticket jacket violin rocket tiger lemon sugar silver castle desert engine "
             "bridge mirror pillow carpet ladder needle basket wheel spoon brush tower").split()
LABEL_WORDS = ("red blue green black white brown pink gray gold one two three four five six seven eight nine ten "
               "north south east west up down left right hot cold big small old new fast slow").split()


def require_transformer_lens():
    try:
        import transformer_lens
    except ImportError:
        sys.exit(INSTALL_HINT)
    return transformer_lens


def config_name(model_name):
    """Name used in place of a tiny config key in file names, e.g. 'tl-attn-only-2l'."""
    return "tl-" + model_name.replace("/", "_")


# --- Data ---

def special_ids(tokenizer):
    ids = {getattr(tokenizer, a, None) for a in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")}
    return {i for i in ids if i is not None}


def random_token_pool(d_vocab, tokenizer=None, max_id=None):
    """Token ids to sample random sequences from (all ids below max_id except special tokens)."""
    excl = special_ids(tokenizer) if tokenizer is not None else set()
    hi = min(d_vocab, max_id) if max_id else d_vocab
    return torch.tensor([i for i in range(hi) if i not in excl], dtype=torch.long)


def random_tokens(pool, n_batch, seq_len, generator=None):
    return pool[torch.randint(len(pool), (n_batch, seq_len), generator=generator)]


def repeated_tokens(pool, n_batch, half_len, bos_id=None, generator=None):
    """[BOS][A][A] with A random tokens (BOS only when the model has one)."""
    a = random_tokens(pool, n_batch, half_len, generator)
    seq = torch.cat([a, a], dim=1)
    if bos_id is not None:
        seq = torch.cat([torch.full((n_batch, 1), bos_id, dtype=torch.long), seq], dim=1)
    return seq


def single_token_words(encode, words):
    """{word: token id} for the words that encode (with a leading space) to exactly one token."""
    out = {}
    for w in words:
        ids = encode(" " + w)
        if len(ids) == 1:
            out[w] = int(ids[0])
    return out


def build_lookup_prompts(key_ids, label_ids, sep_ids, nl_ids, k, n_samples, bos_id=None, rng=None):
    """
    k-shot lookup prompts as token ids, all of the same length: [BOS] (key sep label nl) x k, key_q sep.
    The query key is one of the k context keys (a random key for k = 0) and the answer is its label.
    Returns (tokens [n, T] long tensor, answers [n] long tensor).
    """
    rng = rng or random.Random(0)
    if k > len(key_ids):
        raise ValueError(f"{k}-shot prompts need {k} distinct keys, only {len(key_ids)} available.")
    rows, answers = [], []
    for _ in range(n_samples):
        keys = rng.sample(key_ids, k) if k else []
        labels = [rng.choice(label_ids) for _ in keys]
        if k:
            j = rng.randrange(k)
            q, a = keys[j], labels[j]
        else:
            q, a = rng.choice(key_ids), rng.choice(label_ids)
        toks = [bos_id] if bos_id is not None else []
        for kk, ll in zip(keys, labels):
            toks += [kk, *sep_ids, ll, *nl_ids]
        toks += [q, *sep_ids]
        rows.append(toks)
        answers.append(a)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(answers, dtype=torch.long)


# --- Scores from attention patterns ([batch, head, query, key]) ---

def induction_score_from_pattern(pattern, half_len, offset):
    """Mean attention from second-repeat position q to q - half_len + 1 (offset = 1 with a BOS token, else 0)."""
    q = torch.arange(offset + half_len, offset + 2 * half_len)
    return pattern[:, :, q, q - half_len + 1].mean(dim=(0, 2))


def prev_token_score_from_pattern(pattern, offset):
    """Mean attention from position t to t - 1 (positions after the BOS token)."""
    q = torch.arange(offset + 1, pattern.shape[-1])
    return pattern[:, :, q, q - 1].mean(dim=(0, 2))


def repeat_losses(logits, tokens, half_len, offset):
    """
    Mean next-token cross-entropy on the first and the second repeat of [BOS][A][A], h - 1 tokens each.
    The first token of each repeat is excluded: A[0] of the first repeat has no context, and A[0] of the
    second follows A[-1], which has no earlier successor, so it is not induction-predictable.
    """
    lp = F.log_softmax(logits[:, :-1].float(), dim=-1).gather(-1, tokens[:, 1:, None].to(logits.device))[..., 0]
    # lp[:, i] scores the token at position i + 1, so tokens at positions [a, b) are lp[:, a - 1:b - 1]
    first = lp[:, offset:offset + half_len - 1]                       # tokens offset+1 .. offset+h-1
    second = lp[:, offset + half_len:offset + 2 * half_len - 1]       # tokens offset+h+1 .. offset+2h-1
    return float(-first.mean()), float(-second.mean())


def answer_metrics(logits, answers):
    """Exact match (%) of the argmax at the last position and the mean log p(answer)."""
    last = F.log_softmax(logits[:, -1].float(), dim=-1)
    answers = answers.to(last.device)
    acc = float((last.argmax(-1) == answers).float().mean()) * 100.0
    lp = float(last.gather(-1, answers[:, None]).mean())
    return {"accuracy": acc, "logprob": lp, "token_logprob": lp}


# --- TransformerLens model wrappers ---

def load_pretrained(name, device):
    """
    Loads a pretrained model with hook_z / hook_pattern hook points. Returns (model, api).
    TransformerLens < 4: HookedTransformer.from_pretrained. TransformerLens >= 4 removed HookedTransformer:
    TransformerBridge.boot_tl_legacy for the legacy TL-format repos (NeelNanda/*: attn-only-*, solu-*), otherwise
    TransformerBridge.boot_transformers + enable_compatibility_mode() (HookedTransformer-equivalent numerics).
    Both expose run_with_hooks / run_with_cache with blocks.{l}.attn.hook_z = [batch, pos, head, d_head].
    """
    try:
        from transformer_lens import HookedTransformer
    except ImportError:
        HookedTransformer = None
    if HookedTransformer is not None:
        model, api = HookedTransformer.from_pretrained(name, device=device), "HookedTransformer"
    else:
        from transformer_lens import TransformerBridge
        from transformer_lens import supported_models
        from transformer_lens.model_bridge.sources import tl_legacy
        try:
            official = supported_models.get_official_model_name(name)
        except Exception:
            official = name
        if official.startswith(tl_legacy.TL_LEGACY_PREFIXES):
            # NeelNanda/* toy models (attn-only-2l, ...) are TransformerLens-format repos, not HF models
            model, api = tl_legacy.boot(official, device=device), "TransformerBridge.boot_tl_legacy"
        else:
            model, api = TransformerBridge.boot_transformers(official, device=device), "TransformerBridge.boot_transformers"
            model.enable_compatibility_mode()
    model.eval()
    return model, api


class Bridge:
    """Thin wrapper around a HookedTransformer: batched runs with head ablations through blocks.{l}.attn.hook_z."""

    def __init__(self, model, batch_size=32, device="cpu"):
        self.model = model
        self.n_layers, self.n_heads = model.cfg.n_layers, model.cfg.n_heads
        self.batch_size = batch_size
        self.device = device
        self.head_mean = None  # {layer: [n_heads, d_head]}
        tok = getattr(model, "tokenizer", None)
        self.bos_id = tok.bos_token_id if tok is not None and getattr(model.cfg, "default_prepend_bos", True) else None

    def encode(self, text):
        return self.model.to_tokens(text, prepend_bos=False)[0].tolist()

    def _ablation_hooks(self, heads, mode):
        by_layer = {}
        for l, h in heads:
            by_layer.setdefault(l, []).append(h)
        hooks = []
        for l, hs in by_layer.items():
            def fn(z, hook, hs=hs, l=l):  # z: [batch, pos, head, d_head]
                z = z.clone()
                for h in hs:
                    if mode == "zero":
                        z[:, :, h] = 0.0
                    else:
                        z[:, :, h] = self.head_mean[l][h].to(z.device, z.dtype)
                return z
            hooks.append((f"blocks.{l}.attn.hook_z", fn))
        return hooks

    @torch.no_grad()
    def logits(self, tokens, ablate=(), mode="zero"):
        if mode == "mean" and ablate and self.head_mean is None:
            raise RuntimeError("Mean ablation needs compute_head_means() first.")
        hooks = self._ablation_hooks(ablate, mode) if ablate else []
        out = []
        for i in range(0, len(tokens), self.batch_size):
            b = tokens[i:i + self.batch_size].to(self.device)
            out.append(self.model.run_with_hooks(b, return_type="logits", fwd_hooks=hooks).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def patterns(self, tokens):
        """[n_layers] list of [batch, head, q, k] attention patterns."""
        acc = [[] for _ in range(self.n_layers)]
        for i in range(0, len(tokens), self.batch_size):
            _, cache = self.model.run_with_cache(tokens[i:i + self.batch_size].to(self.device),
                                                 names_filter=lambda n: n.endswith("attn.hook_pattern"))
            for l in range(self.n_layers):
                acc[l].append(cache[f"blocks.{l}.attn.hook_pattern"].cpu())
        return [torch.cat(a) for a in acc]

    @torch.no_grad()
    def compute_head_means(self, reference_batches):
        """Mean hook_z per (layer, head) over every position after BOS of the reference batches."""
        sums, count = [None] * self.n_layers, 0
        for tokens in reference_batches:
            for i in range(0, len(tokens), self.batch_size):
                b = tokens[i:i + self.batch_size].to(self.device)
                _, cache = self.model.run_with_cache(b, names_filter=lambda n: n.endswith("attn.hook_z"))
                start = 1 if self.bos_id is not None else 0
                for l in range(self.n_layers):
                    z = cache[f"blocks.{l}.attn.hook_z"][:, start:].float().sum(dim=(0, 1)).cpu()
                    sums[l] = z if sums[l] is None else sums[l] + z
                count += b.shape[0] * (b.shape[1] - start)
        self.head_mean = {l: sums[l] / count for l in range(self.n_layers)}


def evaluate(bridge, data, ablate=(), mode="zero"):
    """Repeat losses and per-k lookup metrics for one (possibly ablated) model."""
    offset = 1 if bridge.bos_id is not None else 0
    first, second = repeat_losses(bridge.logits(data["repeat"], ablate, mode), data["repeat"], data["half_len"], offset)
    shots = {k: answer_metrics(bridge.logits(toks, ablate, mode), ans) for k, (toks, ans) in data["lookup"].items()}
    return {"repeat_loss_first": first, "repeat_loss_second": second, "icl_loss_gap": first - second, "shots": shots}


def build_data(bridge, args):
    g = torch.Generator().manual_seed(args.data_seed)
    tok = getattr(bridge.model, "tokenizer", None)
    pool = random_token_pool(bridge.model.cfg.d_vocab, tok, max_id=args.max_token_id)
    rep = repeated_tokens(pool, args.n_batch, args.half_len, bridge.bos_id, g)
    rand = random_tokens(pool, args.n_batch, 2 * args.half_len, g)
    if bridge.bos_id is not None:
        rand = torch.cat([torch.full((args.n_batch, 1), bridge.bos_id, dtype=torch.long), rand], dim=1)

    keys = single_token_words(bridge.encode, KEY_WORDS)
    labels = single_token_words(bridge.encode, LABEL_WORDS)
    labels = {w: i for w, i in labels.items() if i not in set(keys.values())}
    if len(keys) < max(args.shots) or len(labels) < 2:
        raise RuntimeError(f"Tokenizer has too few single-token words (keys {len(keys)}, labels {len(labels)}).")
    sep, nl = bridge.encode(args.separator), bridge.encode("\n")
    rng = random.Random(args.data_seed)
    lookup = {k: build_lookup_prompts(list(keys.values()), list(labels.values()), sep, nl, k, args.n_samples, bridge.bos_id, rng)
              for k in args.shots}
    ref = None
    if args.mode == "mean":
        # Reference batch for mean activations: other random repeats and 1..5-shot lookup prompts
        g_ref = torch.Generator().manual_seed(args.data_seed + 1)
        rng_ref = random.Random(args.data_seed + 1)
        ref = [repeated_tokens(pool, args.mean_samples, args.half_len, bridge.bos_id, g_ref)]
        ref += [build_lookup_prompts(list(keys.values()), list(labels.values()), sep, nl, k, max(1, args.mean_samples // 5),
                                     bridge.bos_id, rng_ref)[0] for k in range(1, 6)]
    return {"repeat": rep, "random": rand, "half_len": args.half_len, "lookup": lookup, "ref": ref,
            "n_keys": len(keys), "n_labels": len(labels)}


# --- Study ---

def head_record(base, abl, shots, head=None):
    icl_ks = [k for k in shots if k >= 1]
    acc_drop = {k: base["shots"][k]["accuracy"] - abl["shots"][k]["accuracy"] for k in shots}
    lp_drop = {k: base["shots"][k]["logprob"] - abl["shots"][k]["logprob"] for k in shots}
    mean_acc = float(np.mean([acc_drop[k] for k in icl_ks])) if icl_ks else float(np.mean(list(acc_drop.values())))
    mean_lp = float(np.mean([lp_drop[k] for k in icl_ks])) if icl_ks else None
    r = {} if head is None else {"head": list(head)}
    r.update({
        "ablated": {str(k): v for k, v in abl["shots"].items()},
        "accuracy_drop": {str(k): v for k, v in acc_drop.items()},
        "logprob_drop": {str(k): v for k, v in lp_drop.items()},
        "accuracy_drop_mean_k1plus": mean_acc,
        "logprob_drop_mean_k1plus": mean_lp,
        "icl_specific_accuracy_drop": mean_acc - acc_drop[0] if 0 in acc_drop and icl_ks else None,
        "repeat_loss_second": abl["repeat_loss_second"],
        # Damage to in-context copying: loss increase on the second repeat (nats/token)
        "repeat_loss_increase": abl["repeat_loss_second"] - base["repeat_loss_second"],
        "repeat_loss_first_increase": abl["repeat_loss_first"] - base["repeat_loss_first"],
    })
    return r


RANK_KEYS = {"repeat_loss": "repeat_loss_increase", "accuracy": "accuracy_drop_mean_k1plus", "logprob": "logprob_drop_mean_k1plus"}


def bridge_study(bridge, data, args):
    L, H = bridge.n_layers, bridge.n_heads
    offset = 1 if bridge.bos_id is not None else 0
    pat_rep, pat_rand = bridge.patterns(data["repeat"]), bridge.patterns(data["random"])
    ind = np.stack([induction_score_from_pattern(p, data["half_len"], offset).numpy() for p in pat_rep])
    prev = np.stack([prev_token_score_from_pattern(p, offset).numpy() for p in pat_rand])
    by_attn = sorted(((l, h) for l in range(L) for h in range(H)), key=lambda x: -ind[x])
    targets = by_attn if args.all_heads else by_attn[:args.top_k]

    if args.mode == "mean":
        bridge.compute_head_means(data["ref"])
    base = evaluate(bridge, data)
    heads = []
    for i, hd in enumerate(targets):
        r = head_record(base, evaluate(bridge, data, [hd], args.mode), args.shots, hd)
        r.update(induction_repeated=float(ind[hd]), prev_token=float(prev[hd]))
        heads.append(r)
        print(f"  [{i + 1}/{len(targets)}] L{hd[0]}H{hd[1]}: repeat loss {r['repeat_loss_increase']:+.3f}, "
              f"acc drop k>=1 {r['accuracy_drop_mean_k1plus']:.1f}pp")
    key = RANK_KEYS[args.rank_by]
    order = sorted(heads, key=lambda r: (-(r[key] or 0.0), -(r["repeat_loss_increase"] or 0.0)))
    for rank, r in enumerate(order):
        r["causal_rank"] = rank + 1

    # Joint ablation: top-k induction heads together vs the same number of random other heads
    n_joint = min(args.top_k, L * H)
    top = by_attn[:n_joint]
    # The control excludes the top previous-token heads too: they are part of the induction circuit
    by_prev = sorted(((l, h) for l in range(L) for h in range(H)), key=lambda x: -prev[x])[:n_joint]
    others = [x for x in by_attn if x not in top and x not in by_prev] or [x for x in by_attn if x not in top]
    rng = random.Random(args.data_seed)
    control = rng.sample(others, min(n_joint, len(others)))
    joint = {"induction_heads": {"heads": [list(x) for x in top], **head_record(base, evaluate(bridge, data, top, args.mode), args.shots)}}
    if control:
        joint["random_heads"] = {"heads": [list(x) for x in control], **head_record(base, evaluate(bridge, data, control, args.mode), args.shots)}
    return base, heads, [r["head"] for r in order], ind, prev, joint


# --- Plots ---

def plot_bridge(report, path):
    from src.plots.interp_plots import head_heatmap, save, SHOT_COLORS
    import matplotlib.pyplot as plt
    L, H = report["n_layers"], report["n_heads"]
    grid = lambda field: np.array([[next((r[field] for r in report["heads"] if r["head"] == [l, h]), np.nan) for h in range(H)]
                                   for l in range(L)], dtype=float)
    top = [tuple(report["ranking"][0])] if report["ranking"] else []
    big = L * H > 128
    fig, axes = plt.subplots(2, 3, figsize=(15 + 0.25 * max(0, H - 8), 4 + 1.2 * L))
    ax = axes[0]
    head_heatmap(ax[0], grid("repeat_loss_increase"), "Loss increase on 2nd repeat (nats/token)", diverging=True, highlight=top, annotate=not big)
    head_heatmap(ax[1], grid("accuracy_drop_mean_k1plus"), "Lookup accuracy drop, mean k>=1 (pp)", diverging=True, fmt=".1f", highlight=top, annotate=not big)
    head_heatmap(ax[2], grid("logprob_drop_mean_k1plus"), "Log p(answer) drop, mean k>=1 (nats)", diverging=True, highlight=top, annotate=not big)
    ax = axes[1]
    head_heatmap(ax[0], np.asarray(report["attention_scores"]["induction_repeated"]), "Induction score (repeated random tokens)", vmin=0, vmax=1, annotate=not big)
    head_heatmap(ax[1], np.asarray(report["attention_scores"]["prev_token"]), "Previous-token score (random tokens)", vmin=0, vmax=1, annotate=not big)
    shots = report["shots"]
    per_k = np.array([[r["accuracy_drop"][str(k)] for k in shots] for r in report["heads"]], dtype=float)
    head_heatmap(ax[2], per_k, "Accuracy drop per k-shot (pp)", diverging=True, fmt=".0f", xlabel="k-shot", ylabel="Head (layer.head)",
                 xticklabels=shots, yticklabels=[f"{r['head'][0]}.{r['head'][1]}" for r in report["heads"]], annotate=len(report["heads"]) <= 20)
    fig.suptitle(f"{report['model']} | {report['task']} | {report['mode']} ablation  "
                 f"(Spearman repeat-loss effect vs induction score: {_fmt(report['spearman']['repeat_loss_vs_induction_repeated'])})", fontsize=11)
    save(fig, path)

    # Accuracy vs k: unablated, the three most causal heads, and the joint ablations
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(shots, [report["baseline"][str(k)]["accuracy"] for k in shots], color="#0b0b0b", linewidth=2, marker="o", label="unablated")
    for i, hd in enumerate(report["ranking"][:3]):
        r = next(r for r in report["heads"] if r["head"] == hd)
        ax.plot(shots, [r["ablated"][str(k)]["accuracy"] for k in shots], color=SHOT_COLORS[i], linewidth=2, marker="os^"[i],
                label=f"ablate L{hd[0]}H{hd[1]}")
    for i, (name, style) in enumerate((("induction_heads", "-"), ("random_heads", "--"))):
        if name in report["joint"]:
            j = report["joint"][name]
            ax.plot(shots, [j["ablated"][str(k)]["accuracy"] for k in shots], color=SHOT_COLORS[3 + i], linewidth=2, linestyle=style,
                    marker="Dv"[i], label=f"ablate {len(j['heads'])} {name.replace('_', ' ')}")
    ax.set_xlabel("k-shot")
    ax.set_ylabel("Exact-match accuracy (%)")
    ax.set_title(f"Most causal heads: {report['model']} | {report['task']}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    save(fig, path.replace(".png", "_curves.png"))


def plot_compare(report, tiny, path):
    """Side by side: causal effect vs induction score per head, real model (left) and tiny model (right)."""
    from src.plots.interp_plots import save, SHOT_COLORS, MUTED
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [(report, "repeat_loss_increase", "Loss increase on 2nd repeat (nats/token)", report["model"]),
              (report, "accuracy_drop_mean_k1plus", "Lookup accuracy drop, mean k>=1 (pp)", report["model"]),
              (tiny, "accuracy_drop_mean_k1plus", f"{tiny['task']} accuracy drop, mean k>=1 (pp)", f"{tiny['config']} (seed {tiny['seed']})")]
    for ax, (rep, field, ylabel, name) in zip(axes, panels):
        xs = [r.get("induction_repeated", np.nan) for r in rep["heads"]]
        ys = [r[field] for r in rep["heads"]]
        ax.scatter(xs, ys, color=SHOT_COLORS[0], s=30)
        for r, x, y in zip(rep["heads"], xs, ys):
            if r.get("causal_rank", 99) <= 3:
                ax.annotate(f"L{r['head'][0]}H{r['head'][1]}", (x, y), fontsize=8, color=MUTED, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xlabel("Induction score (repeated random tokens)", color=MUTED)
        ax.set_ylabel(ylabel, color=MUTED)
        ax.set_title(f"{name} | {rep['mode']} ablation", fontsize=10)
        ax.grid(alpha=0.3)
    save(fig, path)


def _fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Induction-head detection and ablation on a pretrained TransformerLens model (bridge to real models).")
    parser.add_argument("--model", type=str, default="attn-only-2l", help="TransformerLens model name (e.g. attn-only-2l, attn-only-1l, gpt2-small).")
    parser.add_argument("--mode", type=str, choices=['zero', 'mean'], default='zero', help="Ablation: zero the head's hook_z or replace it with its mean.")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top induction heads (by attention score) to ablate one at a time and jointly.")
    parser.add_argument("--all_heads", action="store_true", help="Ablate every head one at a time (full causal heatmap; 144 heads for gpt2-small).")
    parser.add_argument("--n_batch", type=int, default=32, help="Random sequences per score / repeat-loss estimate.")
    parser.add_argument("--half_len", type=int, default=50, help="Length of each repeat in [BOS][A][A].")
    parser.add_argument("--max_token_id", type=int, default=None, help="Only sample random tokens below this id (default: whole vocab).")
    parser.add_argument("--shots", type=int, nargs="+", default=list(SHOTS), help="k-shot values for the lookup task.")
    parser.add_argument("--n_samples", type=int, default=100, help="Prompts per k-shot lookup set.")
    parser.add_argument("--separator", type=str, default=" ->", help="Separator between key and label in lookup prompts.")
    parser.add_argument("--mean_samples", type=int, default=100, help="Sequences in the reference batch for mean ablation.")
    parser.add_argument("--rank_by", type=str, choices=list(RANK_KEYS), default='repeat_loss', help="Causal-effect measure used for the ranking.")
    parser.add_argument("--batch_size", type=int, default=32, help="Forward-pass batch size.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Results directory seed (results/seed{N}/) and torch seed.")
    parser.add_argument("--data_seed", type=int, default=0, help="Seed for the random sequences and lookup prompts (shared by all heads).")
    parser.add_argument("--device", type=str, default=None, help="Device (default cuda if available, else cpu).")
    parser.add_argument("--compare_with", type=str, default=None, help="A scripts/ablate_heads.py JSON to plot side by side with this model.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default results/seed{N}/interpretability/ablation).")
    parser.add_argument("--no_plots", action="store_true", help="Skip plotting.")
    args = parser.parse_args()

    tl = require_transformer_lens()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    try:
        model, api = load_pretrained(args.model, device)
    except Exception as e:  # unknown name, unsupported architecture, no network / no Hugging Face cache
        sys.exit(f"Could not load '{args.model}' with TransformerLens {getattr(tl, '__version__', '?')} ({type(e).__name__}: {e}).\n"
                 f"The weights are downloaded from Hugging Face on first use; check the network or HF_HUB_OFFLINE / the HF cache.")
    bridge = Bridge(model, batch_size=args.batch_size, device=device)
    cfg_name = config_name(args.model)
    print(f"\n--- TransformerLens bridge ({args.mode}) | {args.model} | {bridge.n_layers} layers x {bridge.n_heads} heads | {device} ---")

    data = build_data(bridge, args)
    base, heads, ranking, ind, prev, joint = bridge_study(bridge, data, args)
    causal = [r[RANK_KEYS[args.rank_by]] for r in heads]
    rep_eff = [r["repeat_loss_increase"] for r in heads]
    flat = lambda a: [float(a[r["head"][0], r["head"][1]]) for r in heads]
    from src.evaluation.circuits import spearman
    report = {
        "meta": build_run_meta(args.seed, configkey=cfg_name, task=TASK, flags=args, device=device, model=args.model,
                               transformer_lens_version=getattr(tl, "__version__", None), transformer_lens_api=api),
        "seed": args.seed, "config": cfg_name, "model": args.model, "task": TASK, "mode": args.mode, "rank_by": args.rank_by,
        "n_layers": bridge.n_layers, "n_heads": bridge.n_heads,
        "shots": args.shots, "n_samples": args.n_samples, "n_batch": args.n_batch, "half_len": args.half_len,
        "n_keys": data["n_keys"], "n_labels": data["n_labels"], "all_heads": args.all_heads,
        "baseline": {str(k): v for k, v in base["shots"].items()},
        "baseline_repeat": {"loss_first": base["repeat_loss_first"], "loss_second": base["repeat_loss_second"], "icl_loss_gap": base["icl_loss_gap"]},
        "heads": heads,
        "ranking": ranking,
        "ranking_by_attention": [r["head"] for r in sorted(heads, key=lambda r: -r["induction_repeated"])],
        "attention_scores": {
            "induction_repeated": ind.tolist(),
            "prev_token": prev.tolist(),
        },
        "spearman": {
            "vs_induction_repeated": spearman(causal, flat(ind)),
            "vs_prev_token": spearman(causal, flat(prev)),
            "repeat_loss_vs_induction_repeated": spearman(rep_eff, flat(ind)),
        },
        "joint": joint,
    }
    out_dir = args.out_dir or os.path.join(interp_dir(args.seed), "ablation")
    path = os.path.join(out_dir, f"{TASK}_{cfg_name}_{args.mode}.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved bridge report: {path}")

    print(f"Repeat loss: first {base['repeat_loss_first']:.3f}, second {base['repeat_loss_second']:.3f} nats/token "
          f"(in-context gain {base['icl_loss_gap']:.3f})")
    print("Baseline lookup accuracy (%): " + ", ".join(f"{k}-shot {base['shots'][k]['accuracy']:.1f}" for k in args.shots))
    print(f"{'rank':>4}  {'head':>6}  {'rep. loss +':>11}  {'acc drop k>=1':>13}  {'logp drop k>=1':>14}  {'rep ind.':>8}  {'prev tok':>8}")
    for rank, hd in enumerate(ranking[:10]):
        r = next(r for r in heads if r["head"] == hd)
        print(f"{rank + 1:>4}  L{hd[0]}H{hd[1]:<3}  {r['repeat_loss_increase']:>11.3f}  {r['accuracy_drop_mean_k1plus']:>13.2f}  "
              f"{r['logprob_drop_mean_k1plus']:>14.3f}  {r['induction_repeated']:>8.3f}  {r['prev_token']:>8.3f}")
    for name, j in joint.items():
        print(f"Joint ablation of {len(j['heads'])} {name.replace('_', ' ')}: repeat loss {j['repeat_loss_increase']:+.3f}, "
              f"acc drop k>=1 {j['accuracy_drop_mean_k1plus']:.1f}pp, logp drop k>=1 {j['logprob_drop_mean_k1plus']:.3f}")
    if not args.no_plots:
        plot_dir = os.path.join(results_dir(args.seed), "plots", "interpretability")
        png = os.path.join(plot_dir, f"ablation_{TASK}_{cfg_name}_{args.mode}.png")
        plot_bridge(report, png)
        if args.compare_with:
            with open(args.compare_with) as f:
                plot_compare(report, json.load(f), png.replace(".png", "_compare.png"))


if __name__ == "__main__":
    main()
