"""Fast tests for Phase 5 (scripts/transformerlens_bridge.py). TransformerLens-dependent tests are skipped without it."""
import os
import sys
import random
import subprocess

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import transformerlens_bridge as tb


def test_help_works_without_importing_transformer_lens():
    code = ("import sys; sys.modules['transformer_lens'] = None; sys.argv = ['x', '--help']\n"
            "import runpy; runpy.run_path('scripts/transformerlens_bridge.py', run_name='__main__')")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "--model" in r.stdout


def test_missing_transformer_lens_gives_install_hint():
    code = ("import sys; sys.modules['transformer_lens'] = None; sys.argv = ['x']\n"
            "import runpy; runpy.run_path('scripts/transformerlens_bridge.py', run_name='__main__')")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "requirements-bridge.txt" in r.stderr


def test_lookup_prompts_same_length_and_answer_in_context():
    keys, labels, sep, nl = [10, 11, 12, 13, 14, 15], [20, 21, 22], [5], [6]
    for k in (0, 1, 3, 5):
        toks, ans = tb.build_lookup_prompts(keys, labels, sep, nl, k, 20, bos_id=1, rng=random.Random(0))
        assert toks.shape == (20, 1 + 4 * k + 2)
        assert (toks[:, 0] == 1).all() and (toks[:, -1] == 5).all()
        for row, a in zip(toks.tolist(), ans.tolist()):
            if k:
                ctx = row[1:-2]
                pairs = {ctx[i]: ctx[i + 2] for i in range(0, len(ctx), 4)}
                assert pairs[row[-2]] == a


def test_scores_on_synthetic_patterns():
    B, H, half, off = 2, 3, 5, 1
    T = off + 2 * half
    ind = torch.zeros(B, H, T, T)
    q = torch.arange(off + half, off + 2 * half)
    ind[:, 0, q, q - half + 1] = 1.0
    s = tb.induction_score_from_pattern(ind, half, off)
    assert torch.allclose(s, torch.tensor([1.0, 0.0, 0.0]))
    prev = torch.zeros(B, H, T, T)
    t = torch.arange(1, T)
    prev[:, 2, t, t - 1] = 1.0
    assert torch.allclose(tb.prev_token_score_from_pattern(prev, off), torch.tensor([0.0, 0.0, 1.0]))


def test_repeat_losses_perfect_copier():
    half, V = 6, 30
    pool = torch.arange(2, V)
    toks = tb.repeated_tokens(pool, 4, half, bos_id=0, generator=torch.Generator().manual_seed(0))
    # Uniform logits everywhere except a perfect prediction of every second-repeat token
    logits = torch.zeros(4, toks.shape[1], V)
    for p in range(1 + half, 2 * half):
        logits[torch.arange(4), p, toks[:, p + 1]] = 50.0
    first, second = tb.repeat_losses(logits, toks, half, 1)
    assert first == pytest.approx(np.log(V), rel=1e-4)
    assert second < 1e-6


@pytest.mark.parametrize("offset", [0, 1])
def test_repeat_losses_score_the_right_positions(offset):
    # Wrong-predict one target position at a time and see which slice picks it up
    half, V, B = 5, 12, 1
    T = offset + 2 * half
    toks = torch.randint(1, V, (B, T), generator=torch.Generator().manual_seed(0))
    hit_first, hit_second = [], []
    for pos in range(1, T):
        logits = torch.full((B, T, V), -50.0)
        logits[torch.arange(B)[:, None], torch.arange(T - 1)[None], toks[:, 1:]] = 50.0   # perfect everywhere
        logits[:, pos - 1] = 0.0                                                          # except token at pos
        first, second = tb.repeat_losses(logits, toks, half, offset)
        if first > 1e-3: hit_first.append(pos)
        if second > 1e-3: hit_second.append(pos)
    assert hit_first == list(range(offset + 1, offset + half))               # A[1..h-1] of the first repeat
    assert hit_second == list(range(offset + half + 1, offset + 2 * half))   # A[1..h-1] of the second repeat


def test_answer_metrics():
    logits = torch.zeros(3, 4, 10)
    logits[0, -1, 2] = 10.0
    logits[1, -1, 3] = 10.0
    m = tb.answer_metrics(logits, torch.tensor([2, 2, 5]))
    assert m["accuracy"] == pytest.approx(100 / 3)


# --- With TransformerLens (random-init model, no download) ---

def _tl_bridge():
    """Random-init attn-only 2-layer model (no download), via the TransformerLens < 4 or >= 4 API."""
    pytest.importorskip("transformer_lens")
    cfg = dict(n_layers=2, d_model=32, n_heads=4, d_head=8, n_ctx=64, d_vocab=40, attn_only=True, act_fn=None,
               normalization_type="LN", seed=0)
    try:
        from transformer_lens import HookedTransformer, HookedTransformerConfig
        model = HookedTransformer(HookedTransformerConfig(**cfg, device="cpu"))
    except ImportError:
        from transformer_lens import TransformerBridge
        import transformer_lens.model_bridge.sources.native  # noqa: F401  (registers boot_native)
        model = TransformerBridge.boot_native(cfg, device="cpu")
    model.eval()
    return tb.Bridge(model, batch_size=4)


def test_hook_z_zero_ablation_matches_zeroed_pattern():
    bridge = _tl_bridge()
    toks = torch.randint(0, 40, (5, 12), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = bridge.model(toks)
    assert torch.allclose(bridge.logits(toks), ref, atol=1e-5)
    abl = bridge.logits(toks, [(1, 2)], "zero")

    # Same effect through a different hook point: an all-zero attention pattern gives a zero head output
    def zero_pattern(p, hook):
        p = p.clone()
        p[:, 2] = 0.0
        return p
    with torch.no_grad():
        manual = bridge.model.run_with_hooks(toks, return_type="logits", fwd_hooks=[("blocks.1.attn.hook_pattern", zero_pattern)])
    assert torch.allclose(abl, manual, atol=1e-5)
    assert not torch.allclose(abl, ref, atol=1e-4)


def test_bridge_study_end_to_end():
    bridge = _tl_bridge()
    g = torch.Generator().manual_seed(0)
    pool = torch.arange(1, 40)
    half = 8
    rand = tb.random_tokens(pool, 6, 2 * half, g)
    lookup = {k: tb.build_lookup_prompts(list(range(1, 15)), list(range(20, 30)), [15], [16], k, 6, None, random.Random(k))
              for k in (0, 1, 2)}
    ref = [tb.repeated_tokens(pool, 6, half, None, g)]
    data = {"repeat": tb.repeated_tokens(pool, 6, half, None, g), "random": rand, "half_len": half, "lookup": lookup, "ref": ref}

    class A:
        pass
    args = A()
    args.mode, args.all_heads, args.top_k, args.shots, args.rank_by, args.data_seed = "mean", True, 3, [0, 1, 2], "repeat_loss", 0
    base, heads, ranking, ind, prev, joint = tb.bridge_study(bridge, data, args)
    assert len(heads) == 8 and ind.shape == (2, 4) and prev.shape == (2, 4)
    assert sorted(r["causal_rank"] for r in heads) == list(range(1, 9))
    assert set(joint) == {"induction_heads", "random_heads"} and len(joint["induction_heads"]["heads"]) == 3
    assert {"accuracy_drop_mean_k1plus", "logprob_drop_mean_k1plus", "repeat_loss_increase"} <= set(heads[0])
