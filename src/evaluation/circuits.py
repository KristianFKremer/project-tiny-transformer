"""
Causal-interpretability tools for the induction-head circuit (Phase 3).

Attention-pattern scores (computed on random tokens, task-independent):
    previous_token_scores  mean attention from position t to t-1 on random sequences
    induction_scores       mean attention from the second occurrence of a token to the token that
                           followed its first occurrence, on [A][A] repeated random sequences
Weight-based composition (Elhage et al. 2021, "A Mathematical Framework for Transformer Circuits"):
    composition_scores     K-/Q-/V-composition between an earlier head's OV circuit and a later head's QK / OV circuit
Causal checks (use the ablation hooks of TinyTransformer):
    find_induction_circuit ablate the top previous-token head and measure the drop in the induction head's score
Task-prompt measures (used by scripts/answer_sources.py and scripts/ablate_heads.py):
    classify_answer        is a prediction the correct answer, another in-context example's answer, or neither
    answer_attention       attention from the answer position to the matching example's answer / key and to the
                           other examples' answers, on task prompts
Helpers shared by scripts/ablate_heads.py, scripts/activation_patching.py, experiment.py --log_dynamics
and scripts/plot_dynamics.py: batched answer log-probs, clean/corrupted prompt pairs, a training-dynamics
callback, log-spaced step schedules, transient-ICL detection and Spearman correlation.

Conventions: heads are (layer, head); residual-stream vectors are rows, so a head computes
    scores = x_dst W_Q R(t_dst - t_src) W_K^T x_src^T   and writes   (A x) W_V W_O   into the stream.
"""
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from src.model.tiny_transformer import rotate_half

SHOTS = (0, 1, 2, 3, 4, 5)


# --- Random token batches ---

def token_pool(stoi, exclude=('<pad>', '\n')):
    """Token ids used for random sequences (padding and the line separator are excluded)."""
    return sorted(i for ch, i in stoi.items() if ch not in exclude)


def random_tokens(stoi, n_batch, seq_len, generator=None):
    """[n_batch, seq_len] random tokens; each row has distinct tokens while seq_len <= pool size."""
    pool = torch.tensor(token_pool(stoi))
    rows = []
    for _ in range(n_batch):
        if seq_len <= len(pool):
            rows.append(pool[torch.randperm(len(pool), generator=generator)[:seq_len]])
        else:
            rows.append(pool[torch.randint(len(pool), (seq_len,), generator=generator)])
    return torch.stack(rows)


def repeated_random_tokens(stoi, n_batch, half_len, generator=None):
    """[n_batch, 2 * half_len]: a random sequence of distinct tokens followed by an exact repeat."""
    first = random_tokens(stoi, n_batch, half_len, generator)
    return torch.cat([first, first], dim=1)


def default_half_len(model, cap=32):
    return max(2, min(cap, model.max_len // 2, len(token_pool(model.stoi))))


@contextmanager
def preserved_rng():
    """Restores the python / numpy / torch global RNG states on exit (keeps training runs unperturbed)."""
    py, npy, th = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npy)
        torch.set_rng_state(th)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


# --- Attention-pattern scores ---

@torch.no_grad()
def attention_patterns(model, idx, device='cpu'):
    """Attention weights of every layer, [B, n_heads, T, T] each (model put in eval mode)."""
    model.eval()
    model(idx.to(device))
    return model.get_attention_maps()


@torch.no_grad()
def previous_token_scores(model, idx=None, n_batch=16, seq_len=None, device='cpu', generator=None):
    """[n_layers, n_heads]: mean attention weight from position t to t-1 (t >= 1) on random sequences."""
    if idx is None:
        seq_len = seq_len or 2 * default_half_len(model)
        idx = random_tokens(model.stoi, n_batch, seq_len, generator)
    T = idx.shape[1]
    t = torch.arange(1, T)
    return np.stack([a[:, :, t, t - 1].mean(dim=(0, 2)).cpu().numpy() for a in attention_patterns(model, idx, device)])


@torch.no_grad()
def induction_scores(model, idx=None, half_len=None, n_batch=16, device='cpu', generator=None):
    """
    [n_layers, n_heads]: mean attention from position t in the repeated half of an [A][A] sequence to
    t - half_len + 1, the token that followed the previous occurrence of the current token.
    """
    if idx is None:
        half_len = half_len or default_half_len(model)
        idx = repeated_random_tokens(model.stoi, n_batch, half_len, generator)
    half_len = half_len or idx.shape[1] // 2
    t = torch.arange(half_len, 2 * half_len)
    return np.stack([a[:, :, t, t - half_len + 1].mean(dim=(0, 2)).cpu().numpy() for a in attention_patterns(model, idx, device)])


def head_scores(model, n_batch=16, half_len=None, seed=0, device='cpu'):
    """Previous-token and induction scores on fixed random batches (seeded generator, global RNG untouched)."""
    half_len = half_len or default_half_len(model)
    g = torch.Generator().manual_seed(seed)
    rand_idx = random_tokens(model.stoi, n_batch, 2 * half_len, g)
    rep_idx = repeated_random_tokens(model.stoi, n_batch, half_len, g)
    return {
        "prev_token": previous_token_scores(model, rand_idx, device=device),
        "induction": induction_scores(model, rep_idx, half_len=half_len, device=device),
    }


def top_head(scores, min_layer=0, max_layer=None):
    """(layer, head) with the highest score among layers min_layer..max_layer-1, or None if that range is empty."""
    scores = np.asarray(scores)
    sub = scores[min_layer:max_layer]
    if sub.size == 0:
        return None
    l, h = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return (int(l) + min_layer, int(h))


# --- Weight-based composition ---

def head_weights(model, layer, head, fold_ln=True):
    """
    Per-head weight matrices in row-vector convention:
        W_Q, W_K, W_V: [dim, head_dim]   (q = ln1(x) @ W_Q, ...)
        W_O:           [head_dim, dim]   (head output written to the residual stream = z @ W_O)
    With fold_ln the ln1 gain of the layer is folded into W_Q/W_K/W_V (centering and bias are ignored).
    """
    attn = model.blocks[layer].attn
    D, hd = attn.dim, attn.head_dim
    W = attn.qkv.weight.detach().float()
    sl = slice(head * hd, (head + 1) * hd)
    W_Q, W_K, W_V = (W[i * D:(i + 1) * D][sl].T for i in range(3))
    W_O = attn.proj.weight.detach().float()[:, sl].T
    if fold_ln:
        g = model.blocks[layer].ln1.weight.detach().float()[:, None]
        W_Q, W_K, W_V = g * W_Q, g * W_K, g * W_V
    return W_Q, W_K, W_V, W_O


def rope_rotation(model, offset):
    """
    [head_dim, head_dim] matrix M with rope(x, p) = x @ M_p. Rotations compose, so the RoPE score
    rope(q, m) . rope(k, n) = q M_(m-n) k^T depends only on the offset m - n. Identity without RoPE.
    """
    hd = model.blocks[0].attn.head_dim
    device = model.blocks[0].attn.qkv.weight.device
    eye = torch.eye(hd, device=device)
    if model.rope is None:
        return eye
    freqs = offset * model.rope.inv_freq.detach().float().to(device)
    emb = torch.cat((freqs, freqs))
    return eye * emb.cos()[None, :] + rotate_half(eye) * emb.sin()[None, :]


def qk_circuit(model, layer, head, offset=0, fold_ln=True):
    """[dim, dim] W_QK(offset) = W_Q M_offset W_K^T: score = x_dst W_QK x_src^T for t_dst - t_src = offset."""
    W_Q, W_K, _, _ = head_weights(model, layer, head, fold_ln)
    return W_Q @ rope_rotation(model, offset) @ W_K.T


def ov_circuit(model, layer, head, fold_ln=True):
    """[dim, dim] W_OV = W_V W_O: maps a source residual vector to what the head writes."""
    _, _, W_V, W_O = head_weights(model, layer, head, fold_ln)
    return W_V @ W_O


def composition_score(A, B):
    """||A B||_F / (||A||_F ||B||_F)."""
    return float(torch.linalg.matrix_norm(A @ B) / (torch.linalg.matrix_norm(A) * torch.linalg.matrix_norm(B) + 1e-12))


def composition_scores(model, kind="K", rope_offsets=(0, 1, 2, 3, 4, 5, 6, 7), fold_ln=True):
    """
    Composition between every earlier head h1 (layer l1) and later head h2 (layer l2 > l1), following
    Elhage et al. (2021), written for row vectors (their ||W_QK^T W_OV||_F in column convention):
        K-composition: ||W_QK(h2) W_OV(h1)^T||_F / (||W_QK(h2)||_F ||W_OV(h1)||_F)  (h1 output feeds h2's keys)
        Q-composition: ||W_OV(h1) W_QK(h2)||_F   / (...)                              (h1 output feeds h2's queries)
        V-composition: ||W_OV(h1) W_OV(h2)||_F   / (...)                              (h1 output feeds h2's values)
    Returns an array [L, H, L, H] (NaN where l2 <= l1).

    RoPE caveat: with rotary embeddings the QK circuit is not a single bilinear form - the score between
    positions m >= n is x_m W_Q R(m - n) W_K^T x_n^T, so W_QK depends on the relative offset. We average the
    composition score over rope_offsets (default 0..7, the short range a previous-token -> induction circuit
    uses); offset 0 alone is the "no rotation" reading. Unlike absolute positional embeddings, RoPE adds
    no positional vector to the residual stream, so a previous-token head's output carries content of the
    previous token but no position, which K-composition then matches against the query's content.
    LayerNorm is only partly accounted for (its gain is folded in, its data-dependent scale is not).
    Compare scores against composition_baseline() for random matrices of the same shape.
    """
    L, H = len(model.blocks), model.blocks[0].attn.n_heads
    offsets = list(rope_offsets) if (model.rope is not None and kind in ("K", "Q")) else [0]
    out = np.full((L, H, L, H), np.nan)
    ov = {(l, h): ov_circuit(model, l, h, fold_ln) for l in range(L) for h in range(H)}
    for l2 in range(1, L):
        for h2 in range(H):
            qks = [qk_circuit(model, l2, h2, d, fold_ln) for d in offsets] if kind in ("K", "Q") else None
            for l1 in range(l2):
                for h1 in range(H):
                    if kind == "K":
                        s = np.mean([composition_score(qk, ov[(l1, h1)].T) for qk in qks])
                    elif kind == "Q":
                        s = np.mean([composition_score(ov[(l1, h1)], qk) for qk in qks])
                    elif kind == "V":
                        s = composition_score(ov[(l1, h1)], ov[(l2, h2)])
                    else:
                        raise ValueError(f"Unknown composition kind {kind!r}")
                    out[l1, h1, l2, h2] = s
    return out


def composition_baseline(dim, head_dim, kind="K", n=200, seed=0):
    """Mean composition score of random Gaussian head matrices of the same shapes (the chance level)."""
    g = torch.Generator().manual_seed(seed)
    r = lambda a, b: torch.randn(a, b, generator=g)
    vals = []
    for _ in range(n):
        qk = r(dim, head_dim) @ r(head_dim, dim)
        ov1 = r(dim, head_dim) @ r(head_dim, dim)
        ov2 = r(dim, head_dim) @ r(head_dim, dim)
        vals.append(composition_score(qk, ov1.T) if kind == "K" else composition_score(ov1, qk) if kind == "Q" else composition_score(ov1, ov2))
    return float(np.mean(vals))


# --- Circuit report ---

def find_induction_circuit(model, mode="zero", n_batch=16, half_len=None, seed=0, device='cpu', rope_offsets=(0, 1, 2, 3, 4, 5, 6, 7), min_drop=0.01):
    """
    Locates a previous-token -> induction-head circuit and tests it causally:
      1. induction head = highest induction score in layers >= 1 (an induction head needs an earlier head)
      2. previous-token head = highest previous-token score in an earlier layer
      3. K-composition of every earlier head into the induction head (weights) and the drop in the induction
         head's induction score when that earlier head is ablated (causal); the circuit passes the causal check
         if ablating the previous-token head lowers the induction score by more than min_drop (attention weight).
    Mean ablation uses head means from the repeated random-token batch.
    """
    model.eval()
    model.to(device)
    half_len = half_len or default_half_len(model)
    g = torch.Generator().manual_seed(seed)
    rand_idx = random_tokens(model.stoi, n_batch, 2 * half_len, g).to(device)
    rep_idx = repeated_random_tokens(model.stoi, n_batch, half_len, g).to(device)
    prev = previous_token_scores(model, rand_idx, device=device)
    ind = induction_scores(model, rep_idx, half_len=half_len, device=device)
    L, H = ind.shape
    D, hd = model.blocks[0].attn.dim, model.blocks[0].attn.head_dim
    report = {
        "n_layers": L, "n_heads": H, "half_len": half_len, "n_batch": n_batch, "ablation_mode": mode,
        "prev_token_scores": prev.tolist(), "induction_scores": ind.tolist(),
        "top_prev_token_head_overall": top_head(prev), "top_induction_head_overall": top_head(ind),
    }
    if L < 2:
        report["note"] = "Single-layer model: no earlier head can feed an induction head (K-composition needs >= 2 layers)."
        return report
    if mode == "mean":
        model.compute_head_means(rep_idx, pad_id=None)

    kcomp = composition_scores(model, "K", rope_offsets=rope_offsets)
    report["k_composition"] = np.nan_to_num(kcomp, nan=-1.0).tolist()   # -1 marks invalid (l2 <= l1) pairs
    report["k_composition_baseline"] = composition_baseline(D, hd, "K")
    report["rope_offsets"] = list(rope_offsets) if model.rope is not None else [0]

    ind_head = top_head(ind, min_layer=1)
    prev_head = top_head(prev, max_layer=ind_head[0])
    li, hi = ind_head
    base = float(ind[li, hi])
    upstream = []
    for l1 in range(li):
        for h1 in range(H):
            with model.ablate_heads({(l1, h1): mode}):
                abl = float(induction_scores(model, rep_idx, half_len=half_len, device=device)[li, hi])
            upstream.append({
                "head": [l1, h1], "prev_token_score": float(prev[l1, h1]),
                "k_composition": float(kcomp[l1, h1, li, hi]),
                "induction_score_ablated": abl, "induction_drop": base - abl,
            })
    upstream.sort(key=lambda r: -r["induction_drop"])
    for rank, r in enumerate(upstream):
        r["causal_rank"] = rank + 1
    pt = next(r for r in upstream if tuple(r["head"]) == prev_head)
    kc_rank = 1 + sum(r["k_composition"] > pt["k_composition"] for r in upstream)
    report.update({
        "induction_head": list(ind_head), "induction_score": base,
        "prev_token_head": list(prev_head), "prev_token_score": float(prev[prev_head]),
        "upstream_ablation": upstream,
        "spearman_kcomp_vs_drop": spearman([r["k_composition"] for r in upstream], [r["induction_drop"] for r in upstream]),
        "spearman_prevtoken_vs_drop": spearman([r["prev_token_score"] for r in upstream], [r["induction_drop"] for r in upstream]),
        "causal_check": {
            "ablated_head": list(prev_head), "target_head": list(ind_head), "mode": mode,
            "induction_score_clean": base, "induction_score_ablated": pt["induction_score_ablated"],
            "drop": pt["induction_drop"], "relative_drop": pt["induction_drop"] / base if base > 0 else None,
            "causal_rank_among_upstream": pt["causal_rank"], "k_composition": pt["k_composition"],
            "k_composition_rank_among_upstream": kc_rank,
            "min_drop": min_drop, "passes": pt["induction_drop"] > min_drop,
        },
    })
    return report


# --- Batched answer log-probabilities ---

def encode_items(stoi, items, max_len):
    """
    Teacher-forcing batch for [{'prompt', 'answer'}] items: returns (inp [B, T], tgt [B, T], spans), where
    spans[b] = (start, end) indexes the positions whose logits predict the answer tokens, and prompt
    lengths. Sequences are right-padded with 0 (causal attention keeps padding from affecting them).
    """
    seqs, spans, plens = [], [], []
    for it in items:
        p = [stoi.get(c, 0) for c in it['prompt']]
        a = [stoi.get(c, 0) for c in it['answer']]
        full = (p + a)[:max_len]
        seqs.append(full)
        spans.append((max(0, len(p) - 1), len(full) - 1))
        plens.append(len(p))
    T = max(len(s) for s in seqs) - 1
    pad = [s + [0] * (T + 1 - len(s)) for s in seqs]
    t = torch.tensor(pad, dtype=torch.long)
    return t[:, :-1], t[:, 1:], spans, plens


def answer_logprobs_from_logits(logits, tgt, spans):
    """[B] summed log p of the answer tokens (natural log)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    tok = logp.gather(-1, tgt[..., None].to(logp.device))[..., 0]
    return torch.stack([tok[b, s:e].sum() if e > s else tok.new_zeros(()) for b, (s, e) in enumerate(spans)])


@torch.no_grad()
def answer_logprobs(model, items, device='cpu', batch_size=64):
    """Teacher-forced log p(answer | prompt) per item (numpy [N])."""
    model.eval()
    out = []
    for i in range(0, len(items), batch_size):
        inp, tgt, spans, _ = encode_items(model.stoi, items[i:i + batch_size], model.max_len)
        out.append(answer_logprobs_from_logits(model(inp.to(device)), tgt, spans).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


# --- Clean / corrupted prompt pairs ---

SEPARATORS = (" == ", " => ", " -> ", " = ", ":")


def _split_prompt(prompt):
    """(example lines as (lhs, rhs), query lhs, separator) or None if the format is not recognised."""
    lines = prompt.split("\n")
    query = lines[-1]
    sep = next((s for s in SEPARATORS if query.endswith(s)), None)
    if sep is None:
        return None
    examples = []
    for ln in lines[:-1]:
        if not ln:
            continue
        if sep not in ln:
            return None
        lhs, rhs = ln.rsplit(sep, 1)
        examples.append((lhs, rhs))
    return examples, query[:-len(sep)], sep


def _same_shape_random(s, rng):
    """Random string with the same length and character classes (digit / upper / lower) as s."""
    out = []
    for c in s:
        if c.isdigit():
            out.append(rng.choice("0123456789" if out or len(s) == 1 else "123456789"))
        elif c.isupper():
            out.append(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        elif c.islower():
            out.append(rng.choice("abcdefghijklmnopqrstuvwxyz"))
        else:
            out.append(c)
    return "".join(out)


def corrupt_item(item, task, rng, max_tries=200):
    """
    Corrupted copy of a clean {'prompt', 'answer'} item with the same token length, in which the in-context
    example answers are changed so that they imply a different answer for the query:
      decoding  the example whose key equals the query key gets a different value letter (and other examples
                keep their values, so only the induction-relevant information changes)
      mapping   all example answers are recomputed with a different linear rule a'x + b' (same digit counts,
                different query answer); falls back to random same-length answers
      other     every example answer is replaced by a random string of the same length and character class
    Returns {'prompt', 'answer' (the clean answer), 'corrupt_answer' (what the corrupted context implies,
    or None)} or None if no length-preserving corruption was found.
    """
    parsed = _split_prompt(item['prompt'])
    if parsed is None or not parsed[0]:
        return None
    examples, q_lhs, sep = parsed
    clean_ans = item['answer']
    build = lambda exs: "\n".join(f"{l}{sep}{r}" for l, r in exs) + "\n" + q_lhs + sep

    if task == "decoding":
        hits = [i for i, (l, _) in enumerate(examples) if l == q_lhs]
        if not hits:
            return None
        new = list(examples)
        used = {r for _, r in examples}
        choices = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in used] or [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c != examples[hits[0]][1]]
        v = rng.choice(choices)
        for i in hits:
            new[i] = (examples[i][0], v)
        return {"prompt": build(new), "answer": clean_ans, "corrupt_answer": v + "\n"}

    if task == "mapping":
        try:
            xs = [int(l) for l, _ in examples]
            qx = int(q_lhs)
            ys = [int(r) for _, r in examples]
            for _ in range(max_tries):
                a, b = rng.randint(1, 15), rng.randint(0, 99)
                new_ys = [a * x + b for x in xs]
                if all(len(str(n)) == len(str(o)) for n, o in zip(new_ys, ys)) and new_ys != ys \
                        and str(a * qx + b) != clean_ans.strip():
                    return {"prompt": build([(l, str(y)) for (l, _), y in zip(examples, new_ys)]),
                            "answer": clean_ans, "corrupt_answer": f"{a * qx + b}\n"}
        except ValueError:
            pass

    for _ in range(max_tries):
        new = [(l, _same_shape_random(r, rng)) for l, r in examples]
        if new != examples:
            return {"prompt": build(new), "answer": clean_ans, "corrupt_answer": None}
    return None


def make_patching_pairs(task, n_pairs, n_shots=3, seed=0, max_len=None, **dataset_kwargs):
    """
    (clean_items, corrupted_items) of equal token lengths for activation patching. Uses its own RNGs, so the
    global random state is left unchanged.
    """
    from src.dataset.synthetic_dataset import SyntheticICLDataset
    rng = random.Random(seed)
    clean, corrupt = [], []
    with preserved_rng():
        random.seed(seed)
        ds = SyntheticICLDataset(task=task, n_samples=1, n_context=n_shots, **dataset_kwargs)
        tries = 0
        while len(clean) < n_pairs and tries < 50 * n_pairs:
            tries += 1
            item = ds.generate_sequence(return_answer=True)
            if max_len and len(item['prompt']) + len(item['answer']) > max_len:
                continue
            c = corrupt_item(item, task, rng)
            if c is None or len(c['prompt']) != len(item['prompt']):
                continue
            clean.append({"prompt": item['prompt'], "answer": item['answer']})
            corrupt.append(c)
    return clean, corrupt


# --- Where the answer comes from ---

def example_layout(prompt):
    """
    Character layout of a k-shot prompt "l1 -> r1\\n...\\nq -> " (the models are character-level, so a
    character offset is a token position). Returns None if the format is not recognised, else
        {"examples": [(lhs, rhs)], "query": lhs, "lhs_pos": [...], "rhs_pos": [...], "match": i or None}
    where lhs_pos[i] / rhs_pos[i] are the offsets of example i's first key / answer character and match is
    the last example whose key equals the query (None if the query key is not in the context, e.g. mapping).
    """
    parsed = _split_prompt(prompt)
    if parsed is None:
        return None
    examples, q_lhs, sep = parsed
    lhs_pos, rhs_pos, pos = [], [], 0
    for lhs, rhs in examples:
        lhs_pos.append(pos)
        rhs_pos.append(pos + len(lhs) + len(sep))
        pos += len(lhs) + len(sep) + len(rhs) + 1
    hits = [i for i, (l, _) in enumerate(examples) if l == q_lhs]
    return {"examples": examples, "query": q_lhs, "lhs_pos": lhs_pos, "rhs_pos": rhs_pos, "match": hits[-1] if hits else None}


ANSWER_SOURCES = ("correct", "context", "other")


def classify_answer(prompt, answer, prediction):
    """
    Where a predicted answer comes from: ("correct", None) if it equals the true answer, ("context", i) if it
    equals the answer of in-context example i (the first such example), else ("other", None).
    """
    if prediction == answer.strip():
        return "correct", None
    lay = example_layout(prompt)
    if lay is not None:
        for i, (_, rhs) in enumerate(lay["examples"]):
            if prediction == rhs:
                return "context", i
    return "other", None


def source_fractions(items, predictions):
    """
    Fractions of items whose prediction is "correct" / "context" (another example's answer) / "other"
    (see classify_answer), plus "copied_example": per in-context example index, how many "context"
    answers came from it. None fractions for no items.
    """
    counts = dict.fromkeys(ANSWER_SOURCES, 0)
    k = max((len((example_layout(it['prompt']) or {"examples": []})["examples"]) for it in items), default=0)
    copied = [0] * k
    for it, p in zip(items, predictions):
        src, idx = classify_answer(it['prompt'], it['answer'], p)
        counts[src] += 1
        if idx is not None:
            copied[idx] += 1
    n = len(items)
    return {**{s: counts[s] / n if n else None for s in ANSWER_SOURCES}, "copied_example": copied, "n": n}


@torch.no_grad()
def answer_attention(model, items, device='cpu', batch_size=64):
    """
    Attention, per head, from the last prompt position (where the answer is predicted) to the in-context
    answers, over the items whose query key occurs in the context. Measured on real task prompts (unlike the
    single-template probe_induction_heads score). Each answer / key is represented by its first character.
    Returns, as [L, H] means over items (n_items of them):
        "answer"        attention to the matching example's answer
        "key"           attention to the matching example's key
        "other_answer"  attention to a non-matching example's answer (mean over those examples)
        "all_answers"   attention summed over every example's answer (matching + non-matching)
        "by_example"    [L, H, k] attention to example i's answer by its position i in the prompt (None unless
                        every usable item has the same k)
        "top_share"     per prompt, the largest attention to one answer divided by the attention to all answers
                        (1/k: spread over all answers in that prompt; 1: one answer per prompt)
    A head that spreads its attention evenly over the k answers has answer == other_answer and
    answer / all_answers == 1/k; a head that picks the matching answer has other_answer -> 0. Averages over
    prompts cannot tell spreading within a prompt from picking a different single answer in each prompt;
    top_share can.
    """
    model.eval()
    L, H = len(model.blocks), model.blocks[0].attn.n_heads
    ans, key, other, allans, top = (np.zeros((L, H)) for _ in range(5))
    n, n_other = 0, 0
    usable = [(it, lay) for it in items for lay in [example_layout(it['prompt'])] if lay is not None and lay["match"] is not None]
    ks = {len(lay["examples"]) for _, lay in usable}
    by_ex = np.zeros((L, H, ks.pop())) if len(ks) == 1 else None
    for i in range(0, len(usable), batch_size):
        chunk = usable[i:i + batch_size]
        inp, _, _, plens = encode_items(model.stoi, [it for it, _ in chunk], model.max_len)
        _, cache = model.run_with_cache(inp.to(device))
        for b, (_, lay) in enumerate(chunk):
            t = plens[b] - 1
            if t >= inp.shape[1]:
                continue   # prompt truncated at max_len
            m, rhs = lay["match"], lay["rhs_pos"]
            others = [p for j, p in enumerate(rhs) if j != m]
            for l in range(L):
                a = cache["attn"][l][b, :, t].float().cpu().numpy()
                ans[l] += a[:, rhs[m]]
                key[l] += a[:, lay["lhs_pos"][m]]
                tot = a[:, rhs].sum(axis=1)
                allans[l] += tot
                top[l] += np.divide(a[:, rhs].max(axis=1), tot, out=np.full(H, 1 / len(rhs)), where=tot > 0)
                if others:
                    other[l] += a[:, others].mean(axis=1)
                if by_ex is not None:
                    by_ex[l] += a[:, rhs]
            n += 1
            n_other += bool(others)
    if n:
        ans, key, allans, top = ans / n, key / n, allans / n, top / n
        if by_ex is not None:
            by_ex = by_ex / n
    if n_other:
        other = other / n_other
    return {"answer": ans, "key": key, "other_answer": other, "all_answers": allans, "by_example": by_ex, "top_share": top, "n_items": n}


# --- Training dynamics ---

def log_spaced_steps(total, n_points=30, include_zero=True):
    """Roughly n_points integer steps log-spaced in [1, total] (plus 0); duplicates removed."""
    if not total or total < 1:
        return [0] if include_zero else []
    pts = np.unique(np.round(np.geomspace(1, total, n_points)).astype(int)).tolist()
    return ([0] if include_zero else []) + [p for p in pts if p > 0]


def dynamics_eval_sets(task, n_samples=50, shots=SHOTS, seed=0, attn_shots=3, **dataset_kwargs):
    """
    The fixed prompts make_dynamics_fn evaluates on: ({k: k-shot items}, attn_shots-shot items for the answer
    attention, [] if attn_shots is None). Built inside preserved_rng(), so the global random state is
    unchanged; scripts/answer_attention_dynamics.py calls it to rebuild the same prompts from the run's flags.
    """
    from src.dataset.synthetic_dataset import SyntheticICLDataset
    with preserved_rng():
        random.seed(seed)
        eval_sets = {k: SyntheticICLDataset(task=task, n_samples=n_samples, n_context=k, **dataset_kwargs).build_dataset(return_answer=True)
                     for k in shots}
        attn_items = (SyntheticICLDataset(task=task, n_samples=n_samples, n_context=attn_shots, **dataset_kwargs).build_dataset(return_answer=True)
                      if attn_shots else [])
    return eval_sets, attn_items


def make_dynamics_fn(task, n_samples=50, shots=SHOTS, n_batch=16, half_len=None, seed=0, device='cpu', attn_shots=3, **dataset_kwargs):
    """
    Callback for TinyTransformer.fit(dynamics_fn=...). Fixed k-shot evaluation sets (k in shots) and fixed
    random-token batches are built once, inside preserved_rng(), so logging dynamics does not change the
    training run's random stream. Each call returns
        {"induction_score", "prev_token_score" (max over heads), "induction_scores", "prev_token_scores" ([L][H]),
         "icl": {k: {"accuracy", "answer_logprob", "token_logprob", "sources"}}, "icl_accuracy_mean": mean over k >= 1,
         "answer_attention", "answer_attention_heads", "other_answer_attention_heads", "all_answers_attention_heads" ([L][H])}.
    "sources" are the source_fractions of the greedy answers (correct / copied from another example / other).
    The answer attention (see answer_attention) is measured on a fixed set of attn_shots-shot prompts (None
    for tasks whose query key is not in the context); attn_shots=None turns it off.
    """
    eval_sets, attn_items = dynamics_eval_sets(task, n_samples=n_samples, shots=shots, seed=seed, attn_shots=attn_shots, **dataset_kwargs)
    state = {}

    def fn(model, step):
        if "idx" not in state:
            hl = half_len or default_half_len(model)
            g = torch.Generator().manual_seed(seed)
            state["half_len"] = hl
            state["rand"] = random_tokens(model.stoi, n_batch, 2 * hl, g)
            state["rep"] = repeated_random_tokens(model.stoi, n_batch, hl, g)
            state["idx"] = True
        model.eval()
        prev = previous_token_scores(model, state["rand"], device=device)
        ind = induction_scores(model, state["rep"], half_len=state["half_len"], device=device)
        icl = {}
        for k, ds in eval_sets.items():
            r = model.quick_icl_eval(task, model.stoi, model.itos, device=device, dataset=ds, max_len=model.max_len,
                                     return_logprob=True, return_predictions=True)
            preds = r.pop("predictions")
            icl[str(k)] = {key: round(float(v), 5) for key, v in r.items()}
            src = source_fractions(ds, preds)
            icl[str(k)]["sources"] = {**{s: None if src[s] is None else round(src[s], 5) for s in ANSWER_SOURCES},
                                      "copied_example": src["copied_example"]}
        model.eval()
        att = answer_attention(model, attn_items, device=device) if attn_items else {"n_items": 0}
        ks = [k for k in icl if int(k) >= 1]
        return {
            "induction_score": float(ind.max()), "prev_token_score": float(prev.max()),
            "induction_scores": np.round(ind, 5).tolist(), "prev_token_scores": np.round(prev, 5).tolist(),
            "icl": icl,
            "icl_accuracy_mean": float(np.mean([icl[k]["accuracy"] for k in ks])) if ks else None,
            "answer_attention": float(att["answer"].max()) if att["n_items"] else None,
            "answer_attention_heads": np.round(att["answer"], 5).tolist() if att["n_items"] else None,
            "other_answer_attention_heads": np.round(att["other_answer"], 5).tolist() if att["n_items"] else None,
            "all_answers_attention_heads": np.round(att["all_answers"], 5).tolist() if att["n_items"] else None,
        }
    return fn


def detect_transient(steps, values, tolerance=0.1, min_peak=None):
    """
    Transient ICL (Singh et al. 2023): the metric peaks and then declines by more than `tolerance`
    (absolute) while training continues. Returns {"transient", "peak", "peak_step", "final", "final_step",
    "drop"}. min_peak (default = tolerance) ignores peaks too small to matter.
    """
    steps, values = np.asarray(steps, dtype=float), np.asarray(values, dtype=float)
    ok = ~np.isnan(values)
    steps, values = steps[ok], values[ok]
    if len(values) == 0:
        return {"transient": False, "peak": None, "peak_step": None, "final": None, "final_step": None, "drop": None}
    i = int(np.argmax(values))
    peak, final = float(values[i]), float(values[-1])
    drop = peak - final
    min_peak = tolerance if min_peak is None else min_peak
    return {
        "transient": bool(i < len(values) - 1 and drop > tolerance and peak >= min_peak),
        "peak": peak, "peak_step": float(steps[i]), "final": final, "final_step": float(steps[-1]), "drop": drop,
    }


def onset_step(steps, values, frac=0.5, min_rise=0.05):
    """
    First step where values reach frac of the way from their initial value to their maximum (phase-change
    locator). None if the total rise is below min_rise (no phase change to locate).
    """
    steps, values = np.asarray(steps, dtype=float), np.asarray(values, dtype=float)
    if len(values) == 0 or np.all(np.isnan(values)):
        return None
    lo, hi = values[0], np.nanmax(values)
    if not hi - lo > min_rise:
        return None
    thresh = lo + frac * (hi - lo)
    return float(steps[np.argmax(values >= thresh)])


def first_crossing(steps, values, threshold):
    """First step at which values reach threshold (absolute), None if they never do. NaNs are skipped."""
    steps, values = np.asarray(steps, dtype=float), np.asarray(values, dtype=float)
    hit = np.nonzero(~np.isnan(values) & (values >= threshold))[0]
    return float(steps[hit[0]]) if len(hit) else None


# --- Stats ---

def _rank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    for v in np.unique(x):           # average ranks for ties
        m = x == v
        ranks[m] = ranks[m].mean()
    return ranks


def spearman(a, b):
    """Spearman rank correlation (None when undefined)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])
