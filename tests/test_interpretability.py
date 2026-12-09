"""Fast tests for Phase 3 (head ablation / patching hooks, circuit scores, training dynamics)."""
import os
import sys
import json
import random

import numpy as np
import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO_ROOT)

from src.utils import set_seed, get_task_vocab
from src.model.tiny_transformer import TinyTransformer, apply_rotary_pos_emb
from src.evaluation import circuits


def _model(dim=16, depth=2, n_heads=2, use_rope=True, seed=0):
    set_seed(seed)
    stoi, itos = get_task_vocab("decoding")
    m = TinyTransformer(vocab_size=len(stoi), dim=dim, depth=depth, n_heads=n_heads, stoi=stoi, itos=itos,
                        mlp_dim=2 * dim, max_len=64, dropout=0.1, use_rope=use_rope)
    m.eval()
    return m


def _idx(m, B=3, T=20, seed=1):
    return circuits.random_tokens(m.stoi, B, T, torch.Generator().manual_seed(seed))


# --- Hooks ---

@pytest.mark.parametrize("use_rope", [True, False])
def test_hooks_off_is_bit_identical(use_rope):
    m = _model(use_rope=use_rope)
    idx = _idx(m)
    with torch.no_grad():
        ref = m(idx)
        # Empty ablation / patch / cache contexts must not change a single bit
        with m.ablate_heads({}):
            a = m(idx)
        with m.patch_heads({}):
            b = m(idx)
        logits_c, cache = m.run_with_cache(idx)
        after = m(idx)
    for t in (a, b, logits_c, after):
        assert torch.equal(ref, t)
    assert len(cache["head_out"]) == 2 and cache["head_out"][0].shape == (3, 20, 2, 8)
    assert len(cache["resid"]) == 3 and cache["resid"][2].shape == (3, 20, 16)
    assert all(not blk.attn.hooks_active() for blk in m.blocks)


def test_zero_ablating_all_heads_removes_attention():
    m = _model(depth=3)
    idx = _idx(m)
    all_heads = [(l, h) for l in range(3) for h in range(2)]
    with torch.no_grad(), m.ablate_heads(all_heads, mode="zero"):
        ablated = m(idx)
    # Manual forward without the attention sublayer
    with torch.no_grad():
        x = m.token_emb(idx)
        for blk in m.blocks:
            x = x + blk.mlp(blk.ln2(x))
        manual = m.head(m.ln_f(x))
    assert torch.allclose(ablated, manual, atol=1e-6)
    # Ablations are restored on exit
    assert all(blk.attn.head_ablation == {} for blk in m.blocks)


def test_ablating_one_head_only_changes_that_head():
    m = _model()
    idx = _idx(m)
    with torch.no_grad():
        _, clean = m.run_with_cache(idx)
        with m.ablate_heads({(0, 1): "zero"}):
            _, abl = m.run_with_cache(idx)
    assert torch.equal(abl["head_out"][0][:, :, 0], clean["head_out"][0][:, :, 0])
    assert torch.all(abl["head_out"][0][:, :, 1] == 0)
    assert not torch.equal(abl["resid"][1], clean["resid"][1])


def test_mean_ablation():
    m = _model()
    idx = _idx(m, B=4)
    with pytest.raises(RuntimeError):
        with m.ablate_heads({(0, 0): "mean"}):
            pass
    means = m.compute_head_means(idx)
    assert means[0].shape == (2, 8)
    with torch.no_grad():
        _, clean = m.run_with_cache(idx)
        assert torch.allclose(means[1], clean["head_out"][1].mean(dim=(0, 1)), atol=1e-6)
        with m.ablate_heads({(1, 0): "mean"}):
            _, abl = m.run_with_cache(idx)
    assert torch.allclose(abl["head_out"][1][:, :, 0], means[1][0].expand(4, 20, 8))
    with pytest.raises(ValueError):
        with m.ablate_heads({(0, 0): "bogus"}):
            pass


def test_patching_restores_clean_run():
    m = _model()
    clean_idx, corrupt_idx = _idx(m, seed=1), _idx(m, seed=2)
    with torch.no_grad():
        clean_logits, cache = m.run_with_cache(clean_idx)
        corrupt_logits = m(corrupt_idx)
        # Patching the residual stream at site 0 (embeddings) everywhere reproduces the clean run
        with m.patch_resid({0: cache["resid"][0]}):
            assert torch.allclose(m(corrupt_idx), clean_logits, atol=1e-6)
        # Patching the final residual site (ln_f input) does too
        with m.patch_resid({2: cache["resid"][2]}):
            assert torch.allclose(m(corrupt_idx), clean_logits, atol=1e-6)
        # Head patch: the patched head carries the clean values at the masked positions only
        mask = torch.zeros(clean_idx.shape, dtype=torch.bool)
        mask[:, -1] = True
        with m.patch_heads({(1, 0): cache["head_out"][1][:, :, 0]}, positions=mask):
            _, pc = m.run_with_cache(corrupt_idx)
        assert torch.allclose(pc["head_out"][1][:, -1, 0], cache["head_out"][1][:, -1, 0])
        assert not torch.allclose(pc["head_out"][1][:, 0, 0], cache["head_out"][1][:, 0, 0])
        assert torch.equal(m(corrupt_idx), corrupt_logits)


def test_hooks_do_not_change_state_dict():
    m = _model()
    keys = set(m.state_dict())
    m.compute_head_means(_idx(m))
    assert set(m.state_dict()) == keys


# --- Circuit scores ---

def test_rope_rotation_matches_rope():
    m = _model()
    hd = m.blocks[0].attn.head_dim
    q, k = torch.randn(1, 1, 12, hd), torch.randn(1, 1, 12, hd)
    cos, sin = m.rope(q, seq_len=12)
    qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
    for mpos, npos in ((5, 2), (11, 0), (7, 7)):
        expect = (qr[0, 0, mpos] * kr[0, 0, npos]).sum()
        got = q[0, 0, mpos] @ circuits.rope_rotation(m, mpos - npos) @ k[0, 0, npos]
        assert torch.allclose(expect, got, atol=1e-5)


def test_qk_ov_circuits_match_forward():
    m = _model(use_rope=False)
    attn, ln = m.blocks[0].attn, m.blocks[0].ln1
    with torch.no_grad():
        ln.weight.copy_(torch.rand_like(ln.weight) + 0.5)
        ln.bias.zero_()
        x = torch.randn(1, 5, 16)
        xn = ln(x)
        normed = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + ln.eps)
        q, k, v = attn.qkv(xn).chunk(3, dim=-1)
        h = 1
        W_QK = circuits.qk_circuit(m, 0, h)
        sl = slice(h * 8, (h + 1) * 8)
        assert torch.allclose(q[0, 3, sl] @ k[0, 1, sl], normed[0, 3] @ W_QK @ normed[0, 1], atol=1e-4)
        W_OV = circuits.ov_circuit(m, 0, h)
        z = torch.zeros(1, 1, 16)
        z[0, 0, sl] = v[0, 2, sl]
        assert torch.allclose(attn.proj(z)[0, 0], normed[0, 2] @ W_OV, atol=1e-4)


def test_composition_scores_shape_and_range():
    m = _model(depth=3)
    for kind in ("K", "Q", "V"):
        c = circuits.composition_scores(m, kind, rope_offsets=(0, 1))
        assert c.shape == (3, 2, 3, 2)
        assert np.all(np.isnan(c[1, :, 0, :])) and np.all(np.isnan(c[0, :, 0, :]))
        valid = c[~np.isnan(c)]
        assert len(valid) == (1 + 2) * 2 * 2 and np.all((valid >= 0) & (valid <= 1 + 1e-6))
    assert 0 < circuits.composition_baseline(16, 8, n=20) < 1


def test_head_scores_on_handcrafted_patterns():
    m = _model()
    T, half = 20, 10
    t = torch.arange(T)
    prev = torch.zeros(T, T)
    prev[t[1:], t[1:] - 1] = 1
    prev[0, 0] = 1
    ind = torch.eye(T)
    ind[t[half:], t[half:] - half + 1] = 1
    ind[t[half:], t[half:]] = 0
    patterns = {0: prev, 1: ind}

    def fake_forward(idx):
        for l, blk in enumerate(m.blocks):
            blk.attn.attn_weights = patterns[l].expand(idx.shape[0], 2, T, T)
    orig = m.forward
    m.forward = fake_forward
    try:
        rep = circuits.repeated_random_tokens(m.stoi, 2, half)
        p = circuits.previous_token_scores(m, rep)
        i = circuits.induction_scores(m, rep, half_len=half)
    finally:
        m.forward = orig
    assert np.allclose(p[0], 1.0) and np.allclose(i[1], 1.0)
    assert np.all(p[1] < 0.2) and np.all(i[0] < 0.2)


def test_find_induction_circuit_report():
    m = _model(depth=2)
    rep = circuits.find_induction_circuit(m, n_batch=4, half_len=8)
    assert rep["induction_head"][0] >= 1 and rep["prev_token_head"][0] < rep["induction_head"][0]
    assert len(rep["upstream_ablation"]) == 2
    assert set(rep["causal_check"]) >= {"drop", "passes", "k_composition"}
    json.dumps(rep)
    rep_mean = circuits.find_induction_circuit(m, mode="mean", n_batch=4, half_len=8)
    assert rep_mean["ablation_mode"] == "mean"
    one = circuits.find_induction_circuit(_model(depth=1), n_batch=4, half_len=8)
    assert "note" in one


def test_random_tokens_distinct_and_repeated():
    m = _model()
    rep = circuits.repeated_random_tokens(m.stoi, 3, 12, torch.Generator().manual_seed(0))
    assert torch.equal(rep[:, :12], rep[:, 12:])
    assert all(len(set(r[:12].tolist())) == 12 for r in rep)
    assert 0 not in rep.tolist()[0] and m.stoi['\n'] not in rep.tolist()[0]


# --- Corruption / patching pairs ---

@pytest.mark.parametrize("task", ["decoding", "mapping", "addition"])
def test_patching_pairs_same_length_and_changed(task):
    state = random.getstate()
    clean, corrupt = circuits.make_patching_pairs(task, 10, n_shots=3, seed=0)
    assert random.getstate() == state
    assert len(clean) == len(corrupt) == 10
    for c, x in zip(clean, corrupt):
        assert len(c["prompt"]) == len(x["prompt"]) and c["prompt"] != x["prompt"]
        assert c["answer"] == x["answer"]
        # Query line unchanged
        assert c["prompt"].split("\n")[-1] == x["prompt"].split("\n")[-1]
        if task in ("decoding", "mapping"):
            assert x["corrupt_answer"] is not None and x["corrupt_answer"] != c["answer"]


def test_answer_logprobs_matches_model_method():
    m = _model()
    clean, _ = circuits.make_patching_pairs("decoding", 4, n_shots=2, seed=0)
    batched = circuits.answer_logprobs(m, clean)
    for item, lp in zip(clean, batched):
        ref, _ = m.answer_logprob([m.stoi[c] for c in item["prompt"]], [m.stoi[c] for c in item["answer"]])
        assert abs(ref - lp) < 1e-4


# --- Dynamics ---

def test_log_spaced_steps_and_transient():
    s = circuits.log_spaced_steps(1000, n_points=10)
    assert s[0] == 0 and s[-1] == 1000 and s == sorted(set(s))
    assert circuits.detect_transient([0, 1, 2, 3], [0.0, 0.8, 0.5, 0.4], tolerance=0.1)["transient"]
    assert not circuits.detect_transient([0, 1, 2, 3], [0.0, 0.5, 0.8, 0.79], tolerance=0.1)["transient"]
    assert not circuits.detect_transient([0, 1, 2], [0.0, 0.05, 0.0], tolerance=0.01, min_peak=0.1)["transient"]
    assert circuits.onset_step([0, 10, 20, 30], [0.0, 0.1, 0.9, 1.0]) == 20
    assert abs(circuits.spearman([1, 2, 3], [10, 20, 30]) - 1) < 1e-9
    assert circuits.spearman([1, 1], [2, 3]) is None


def test_fit_dynamics_logging_does_not_change_training(tmp_path):
    from src.dataset.synthetic_dataset import SyntheticICLDataset

    def train(log_dyn):
        m = _model(dim=8, depth=2, n_heads=2)
        m.train()
        set_seed(0)
        data = SyntheticICLDataset(task="decoding", n_samples=50, n_context=(1, 3)).build_dataset(return_answer=True)
        from src.evaluation.circuits import encode_items

        def data_fn(bs):
            inp, tgt, spans, _ = encode_items(m.stoi, random.choices(data, k=bs), m.max_len)
            return inp, tgt
        kwargs = {}
        if log_dyn:
            kwargs = dict(dynamics_fn=circuits.make_dynamics_fn("decoding", n_samples=3, shots=(0, 2), n_batch=2, half_len=6),
                          dynamics_steps=[0, 2, 5], dynamics_file=str(tmp_path / "dyn.json"),
                          checkpoint_path=str(tmp_path / "ckpt") + os.sep)
        m.fit(data_fn, steps=8, batch_size=4, lr=1e-3, **kwargs)
        return m

    a, b = train(False), train(True)
    for (k, va), vb in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.equal(va, vb), k
    with open(tmp_path / "dyn.json") as f:
        recs = json.load(f)["records"]
    assert [r["step"] for r in recs] == [0, 2, 5, 8]
    assert set(recs[0]["icl"]) == {"0", "2"} and "accuracy" in recs[0]["icl"]["2"]
    assert np.asarray(recs[-1]["induction_scores"]).shape == (2, 2)
    assert sorted(os.listdir(tmp_path / "ckpt" / "dynamics")) == sorted(f"model-step-{s}.pt" for s in (0, 2, 5, 8))
    src = recs[-1]["icl"]["2"]["sources"]
    assert sum(src[k] for k in circuits.ANSWER_SOURCES) == pytest.approx(1.0) and len(src["copied_example"]) == 2
    assert np.asarray(recs[-1]["answer_attention_heads"]).shape == (2, 2)
    assert recs[-1]["answer_attention"] == pytest.approx(np.max(recs[-1]["answer_attention_heads"]), abs=1e-5)


def test_source_fractions_and_first_crossing():
    items = [{"prompt": "ab -> X\ncd -> Y\nab -> ", "answer": "X"}] * 4
    f = circuits.source_fractions(items, ["X", "Y", "Y", "Q"])
    assert (f["correct"], f["context"], f["other"]) == (0.25, 0.5, 0.25)
    assert f["copied_example"] == [0, 2] and f["n"] == 4
    assert circuits.source_fractions([], [])["correct"] is None
    assert circuits.first_crossing([0, 10, 20], [0.1, float("nan"), 0.6], 0.5) == 20
    assert circuits.first_crossing([0, 10], [0.1, 0.2], 0.5) is None


def test_quick_icl_eval_predictions_match_accuracy():
    from src.dataset.synthetic_dataset import SyntheticICLDataset
    m = _model(dim=8, depth=2, n_heads=2)
    random.seed(0)
    ds = SyntheticICLDataset(task="decoding", n_samples=6, n_context=2).build_dataset(return_answer=True)
    r = m.quick_icl_eval("decoding", m.stoi, m.itos, dataset=ds, return_logprob=True, return_predictions=True)
    assert len(r["predictions"]) == 6 and set(r) == {"accuracy", "answer_logprob", "token_logprob", "predictions"}
    assert r["accuracy"] == sum(p == it["answer"].strip() for p, it in zip(r["predictions"], ds)) / 6
    assert m.quick_icl_eval("decoding", m.stoi, m.itos, dataset=ds) == r["accuracy"]


# --- Scripts (core functions on a tiny untrained model) ---

sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))


def test_ablation_study_runs_and_ranks():
    import ablate_heads
    m = _model(depth=2, n_heads=2)
    for mode in ("zero", "mean"):
        base, heads, ranking = ablate_heads.ablation_study(m, "decoding", [0, 2], 4, mode, "cpu", data_seed=0, mean_samples=8)
        assert set(base) == {0, 2} and len(heads) == 4 and len(ranking) == 4
        assert sorted(map(tuple, ranking)) == [(0, 0), (0, 1), (1, 0), (1, 1)]
        for r in heads:
            assert set(r["accuracy_drop"]) == {"0", "2"}
            assert r["logprob_drop"]["2"] == pytest.approx(base[2]["logprob"] - r["ablated"]["2"]["logprob"])
    assert all(blk.attn.head_ablation == {} for blk in m.blocks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_interpretability_runs_on_cuda():
    # The other tests run on CPU, where a tensor created on the wrong device goes unnoticed
    import ablate_heads
    import activation_patching
    for mode in ("zero", "mean"):
        cpu = circuits.find_induction_circuit(_model(depth=2), mode=mode, n_batch=4, half_len=8)
        gpu = circuits.find_induction_circuit(_model(depth=2), mode=mode, n_batch=4, half_len=8, device="cuda")
        assert np.allclose(gpu["k_composition"], cpu["k_composition"], atol=1e-4)
        assert gpu["induction_head"] == cpu["induction_head"] and gpu["prev_token_head"] == cpu["prev_token_head"]
        base, heads, _ = ablate_heads.ablation_study(_model(depth=2).to("cuda"), "decoding", [0, 2], 4, mode, "cuda", data_seed=0, mean_samples=8)
        assert set(base) == {0, 2} and len(heads) == 4
    clean, corrupt = circuits.make_patching_pairs("decoding", 6, n_shots=2, seed=0)
    res = activation_patching.patching_study(_model(depth=2).to("cuda"), clean, corrupt, device="cuda", window=24, min_gap=0.0)
    assert np.asarray(res["head_logprob"]).shape == (2, 2)


def test_patching_study_sanity():
    import activation_patching
    m = _model(depth=2, n_heads=2)
    clean, corrupt = circuits.make_patching_pairs("decoding", 6, n_shots=2, seed=0)
    res = activation_patching.patching_study(m, clean, corrupt, window=24, min_gap=0.0)
    head = np.asarray(res["head_logprob"])
    pos = np.asarray(res["resid_restored"])
    assert head.shape == (2, 2) and pos.shape == (3, len(res["positions"]))
    # Patching the full embedding stream at every position the prompts differ restores exactly the clean run;
    # positions where clean and corrupted tokens agree leave the embedding site unchanged (restored 0)
    same = [j for j, d in enumerate(res["position_token_differs"]) if d == 0]
    assert np.allclose(pos[0, same], 0.0, atol=1e-5)
    assert any(d > 0 for d in res["position_token_differs"])
    assert res["position_token_differs"][-1] == 0.0      # the query line is never corrupted


def test_plot_dynamics_summary(tmp_path):
    import plot_dynamics
    from src.runs import dynamics_log_path
    root = str(tmp_path / "results")
    curves = {0: [0.0, 0.2, 0.9, 0.5], 1: [0.0, 0.1, 0.8, 0.8]}
    for seed, acc in curves.items():
        recs = [{"step": s, "induction_score": [0.0, 0.1, 0.7, 0.7][i], "prev_token_score": 0.3, "icl_accuracy_mean": acc[i],
                 "icl": {str(k): {"accuracy": acc[i] if k else 0.0, "answer_logprob": -3.0 + acc[i]} for k in range(3)}}
                for i, s in enumerate([0, 10, 100, 1000])]
        path = dynamics_log_path("decoding", "tt-5k", seed, root=root)
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            json.dump({"meta": {}, "records": recs}, f)
    tasks, configs, seeds = plot_dynamics.discover(root)
    assert (tasks, configs, seeds) == (["decoding"], ["tt-5k"], [0, 1])
    per_seed = {s: plot_dynamics.series(plot_dynamics.load_dynamics("decoding", "tt-5k", s, root=root), [0, 1, 2]) for s in seeds}
    summ = plot_dynamics.summarize(per_seed, [0, 1, 2], tolerance=0.1, min_peak=None)
    assert summ["seeds"]["0"]["any_transient"] and not summ["seeds"]["1"]["any_transient"]
    assert summ["n_seeds_transient"] == 1
    assert summ["seeds"]["0"]["induction_onset_step"] == 100
    g, mean, std, n = plot_dynamics.aggregate(per_seed, "icl_accuracy_mean")
    assert list(g) == [0, 10, 100, 1000] and mean[-1] == pytest.approx(0.65) and std[-1] > 0
    plot_dynamics.plot_one("decoding", "tt-5k", per_seed, [0, 1, 2], summ, str(tmp_path / "p.png"))
    assert os.path.exists(tmp_path / "p.png")


def test_plot_dynamics_answer_source_onsets(tmp_path):
    import plot_dynamics
    from src.runs import dynamics_log_path
    root = str(tmp_path / "results")
    steps = [0, 100, 200, 300]
    # seed 0: copies from step 100, matches keys from step 300; seed 1: copies from step 200, never matches
    other = {0: [1.0, 0.2, 0.0, 0.0], 1: [1.0, 0.9, 0.1, 0.0]}
    correct = {0: [0.0, 0.3, 0.33, 0.9], 1: [0.0, 0.03, 0.3, 0.33]}
    for seed in (0, 1):
        recs = []
        for i, s in enumerate(steps):
            srcs = {"correct": correct[seed][i], "other": other[seed][i], "context": 1 - correct[seed][i] - other[seed][i], "copied_example": [0, 0, 0]}
            recs.append({"step": s, "induction_score": 0.05, "prev_token_score": 0.3, "icl_accuracy_mean": correct[seed][i],
                         "answer_attention": 0.9 * correct[seed][i],
                         "icl": {str(k): {"accuracy": correct[seed][i], "answer_logprob": -1.0, "sources": srcs} for k in (2, 3)}})
        path = dynamics_log_path("decoding", "tt-92k-lr3e-3", seed, root=root)
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            json.dump({"meta": {}, "records": recs, "complete": True}, f)
    per_seed = {s: plot_dynamics.series(plot_dynamics.load_dynamics("decoding", "tt-92k-lr3e-3", s, root=root), [2, 3]) for s in (0, 1)}
    summ = plot_dynamics.summarize(per_seed, [2, 3], tolerance=0.1, min_peak=None)
    on0, on1 = summ["seeds"]["0"]["onsets"], summ["seeds"]["1"]["onsets"]
    assert on0["copy"]["3"] == 100 and on0["match"]["3"] == 300 and on0["answer_attention"] == 300
    assert on1["copy"]["3"] == 200 and on1["match"]["3"] is None and on1["answer_attention"] is None
    assert "2" in on0["copy"] and "2" not in on0["match"]          # copying alone reaches 50% at k = 2
    assert summ["onset_steps"]["copy"]["3"] == {"mean": 150.0, "std": pytest.approx(70.71, abs=0.01), "n": 2}
    assert summ["onset_steps"]["match"]["3"]["n"] == 1
    assert on1["final_sources"]["3"] == {"correct": 0.33, "context": pytest.approx(0.67), "other": 0.0}
    plot_dynamics.plot_one("decoding", "tt-92k-lr3e-3", per_seed, [2, 3], summ, str(tmp_path / "p.png"))
    assert os.path.exists(tmp_path / "p.png")


def test_dynamics_sweep_registered():
    import run_sweep
    assert "--log_dynamics" in run_sweep.SWEEPS["dynamics"]["train_args"]
    plan = run_sweep.build_plan("dynamics", configs=["tt-2k"], tasks=["mapping"], seeds=[0], checkpoint_root="/nonexistent/checkpoints")
    assert len(plan) == 1 and not plan[0].done


def test_dynamics_lr_sweep_uses_the_chosen_lrs():
    import run_sweep
    from aggregate_seeds import selected_lr_configs
    spec = run_sweep.SWEEPS["dynamics_lr"]
    assert spec["configs"] == selected_lr_configs("scaling_lr_probe", "decoding", os.path.join(REPO_ROOT, "results"))
    assert len(spec["configs"]) == 9 and all("-lr" in c for c in spec["configs"])
    assert spec["tasks"] == ["decoding"] and "--log_dynamics" in spec["train_args"] and "--no_eval" in spec["train_args"]
    assert selected_lr_configs("no_such_sweep", "decoding") == []
    mapping = run_sweep.SWEEPS["dynamics_lr_mapping"]
    assert mapping["configs"] == selected_lr_configs("scaling_lr_probe", "mapping", os.path.join(REPO_ROOT, "results"))
    assert len(mapping["configs"]) == 9 and mapping["tasks"] == ["mapping"]
    assert {k: v for k, v in mapping.items() if k not in ("description", "configs", "tasks")} == \
           {k: v for k, v in spec.items() if k not in ("description", "configs", "tasks")}


def test_load_run_model_roundtrip(tmp_path):
    from src.runs import load_run_model, checkpoint_dir
    m = _model(dim=8, depth=2, n_heads=2)
    root = str(tmp_path / "checkpoints")
    d = checkpoint_dir("decoding", "tt-2k", 3, root=root)
    os.makedirs(d)
    from src.configs.model_configs import config
    cfg = config("tt-2k")
    stoi, itos = get_task_vocab("decoding")
    ref = TinyTransformer(len(stoi), cfg['dim'], cfg['depth'], cfg['n_heads'], stoi=stoi, itos=itos, mlp_dim=cfg['mlp_dim'],
                          max_len=cfg['max_len'], use_rope=True)
    torch.save(ref.state_dict(), os.path.join(d, "model_latest.pt"))
    loaded, path = load_run_model("decoding", "tt-2k", 3, root=root)
    assert path.endswith("model_latest.pt") and loaded.rope is not None
    with pytest.raises(FileNotFoundError):
        load_run_model("decoding", "tt-2k", 4, root=root)


# --- Answer sources / answer attention ---

def test_example_layout_and_classify_answer():
    prompt = "L -> Z\nN -> C\nK -> X\nN -> "
    lay = circuits.example_layout(prompt)
    assert lay["examples"] == [("L", "Z"), ("N", "C"), ("K", "X")] and lay["query"] == "N" and lay["match"] == 1
    for i, (l, r) in enumerate(lay["examples"]):
        assert prompt[lay["lhs_pos"][i]] == l and prompt[lay["rhs_pos"][i]] == r
    assert circuits.classify_answer(prompt, "C\n", "C") == ("correct", None)
    assert circuits.classify_answer(prompt, "C\n", "X") == ("context", 2)
    assert circuits.classify_answer(prompt, "C\n", "Q") == ("other", None)
    # Query key not in the context (mapping-like): no match, so no answer attention
    assert circuits.example_layout("12 -> 25\n3 -> 7\n5 -> ")["match"] is None
    assert circuits.example_layout("no separator here") is None


def test_answer_attention_matches_cache():
    m = _model(depth=2, n_heads=2)
    random.seed(0)
    from src.dataset.synthetic_dataset import SyntheticICLDataset
    items = SyntheticICLDataset(task="decoding", n_samples=5, n_context=3).build_dataset(return_answer=True)
    res = circuits.answer_attention(m, items, batch_size=2)
    assert res["n_items"] == 5 and res["answer"].shape == (2, 2) and res["key"].shape == (2, 2)
    # Recompute by hand, one prompt at a time
    ans = np.zeros((2, 2))
    for it in items:
        lay = circuits.example_layout(it["prompt"])
        idx = torch.tensor([[m.stoi[c] for c in it["prompt"]]])
        _, cache = m.run_with_cache(idx)
        for l in range(2):
            ans[l] += cache["attn"][l][0, :, -1, lay["rhs_pos"][lay["match"]]].numpy()
    assert np.allclose(res["answer"], ans / 5, atol=1e-5)
    assert ((res["answer"] >= 0) & (res["answer"] <= 1)).all()
    # Other / all answers and the per-position breakdown, recomputed by hand
    other, allans, top, by_ex = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2, 3))
    for it in items:
        lay = circuits.example_layout(it["prompt"])
        idx = torch.tensor([[m.stoi[c] for c in it["prompt"]]])
        _, cache = m.run_with_cache(idx)
        for l in range(2):
            a = cache["attn"][l][0, :, -1].numpy()
            rhs = lay["rhs_pos"]
            other[l] += np.mean([a[:, p] for j, p in enumerate(rhs) if j != lay["match"]], axis=0)
            allans[l] += a[:, rhs].sum(axis=1)
            top[l] += a[:, rhs].max(axis=1) / a[:, rhs].sum(axis=1)
            by_ex[l] += a[:, rhs]
    assert np.allclose(res["other_answer"], other / 5, atol=1e-5)
    assert np.allclose(res["all_answers"], allans / 5, atol=1e-5)
    assert res["by_example"].shape == (2, 2, 3) and np.allclose(res["by_example"], by_ex / 5, atol=1e-5)
    assert np.allclose(res["top_share"], top / 5, atol=1e-5) and ((res["top_share"] >= 1 / 3 - 1e-6) & (res["top_share"] <= 1 + 1e-6)).all()
    # k = 3 for every item: match + 2 others = all answers
    assert np.allclose(res["answer"] + 2 * res["other_answer"], res["all_answers"], atol=1e-5)
    assert (res["all_answers"] <= 1 + 1e-6).all()


def test_answer_attention_mixed_k_has_no_by_example():
    m = _model(depth=2, n_heads=2)
    random.seed(0)
    from src.dataset.synthetic_dataset import SyntheticICLDataset
    items = (SyntheticICLDataset(task="decoding", n_samples=3, n_context=2).build_dataset(return_answer=True)
             + SyntheticICLDataset(task="decoding", n_samples=3, n_context=3).build_dataset(return_answer=True))
    res = circuits.answer_attention(m, items)
    assert res["n_items"] == 6 and res["by_example"] is None and res["other_answer"].shape == (2, 2)


def test_dynamics_eval_sets_match_the_callback():
    # The dynamics callback evaluates on dynamics_eval_sets' prompts, and building them leaves the global RNG alone
    m = _model(depth=2, n_heads=2)
    random.seed(123)
    before = random.getstate()
    sets, attn_items = circuits.dynamics_eval_sets("decoding", n_samples=4, shots=(0, 2), seed=7)
    assert random.getstate() == before and set(sets) == {0, 2} and len(attn_items) == 4
    rec = circuits.make_dynamics_fn("decoding", n_samples=4, shots=(0, 2), n_batch=2, half_len=6, seed=7)(m, 0)
    att = circuits.answer_attention(m, attn_items)
    assert np.allclose(rec["answer_attention_heads"], att["answer"], atol=1e-5)
    assert np.allclose(rec["other_answer_attention_heads"], att["other_answer"], atol=1e-5)
    assert np.allclose(rec["all_answers_attention_heads"], att["all_answers"], atol=1e-5)


def test_answer_attention_dynamics_replays_the_log(tmp_path):
    # A tiny tt-2k run with dynamics checkpoints in the real layout; the replay must reproduce the logged attention,
    # also at a checkpoint-interval step where model-step-{N}.pt (one update later) sits next to dynamics/
    import answer_attention_dynamics as aad
    from src.configs.model_configs import config
    from src.dataset.synthetic_dataset import SyntheticICLDataset
    from src.runs import checkpoint_dir, dynamics_log_path, build_run_meta
    cfg = config("tt-2k")
    stoi, itos = get_task_vocab("decoding")
    set_seed(3)
    m = TinyTransformer(vocab_size=len(stoi), dim=cfg["dim"], depth=cfg["depth"], n_heads=cfg["n_heads"], stoi=stoi, itos=itos,
                        configkey="tt-2k", mlp_dim=cfg["mlp_dim"], dropout=cfg.get("dropout", 0.1), max_len=cfg.get("max_len", 256))
    data = SyntheticICLDataset(task="decoding", n_samples=40, n_context=(1, 3)).build_dataset(return_answer=True)

    def data_fn(bs):
        inp, tgt, _, _ = circuits.encode_items(m.stoi, random.choices(data, k=bs), m.max_len)
        return inp, tgt
    res, ck = str(tmp_path / "results"), str(tmp_path / "checkpoints")
    dyn = dynamics_log_path("decoding", "tt-2k", 3, root=res)
    os.makedirs(os.path.dirname(dyn))
    meta = build_run_meta(3, configkey="tt-2k", task="decoding", flags={"dynamics_samples": 5, "decoding_reversal": False})
    m.fit(data_fn, steps=6, batch_size=4, lr=3e-3, checkpoint_path=checkpoint_dir("decoding", "tt-2k", 3, root=ck), checkpoint_interval=2,
          log_meta=meta, dynamics_fn=circuits.make_dynamics_fn("decoding", n_samples=5, shots=(0, 3), n_batch=2, half_len=6, seed=3),
          dynamics_steps=[0, 2, 4], dynamics_file=dyn)
    rep = aad.replay("decoding", "tt-2k", 3, res, ck, "cpu")
    assert [r["step"] for r in rep["records"]] == [0, 2, 4, 6] and rep["n_items"] == 5
    assert rep["max_abs_diff_logged"] < 1e-5
    rec = rep["records"][-1]
    assert np.asarray(rec["by_example"]).shape == (cfg["depth"], cfg["n_heads"], 3) and set(rec["sources"]) >= {"correct", "context"}
    row = aad.summarize(rep)
    assert row["answer_head_final_answer"] == pytest.approx(np.max(rec["answer"]), abs=1e-4) and row["uniform_share"] == pytest.approx(1 / 3)
    # Main entry point: per-run JSON, CSV and plot
    aad.main(["--configs", "tt-2k", "--seeds", "3", "--results_root", res, "--checkpoint_root", ck, "--out_root", str(tmp_path / "out")])
    assert (tmp_path / "out" / "seed3" / "interpretability" / "answer_attention_dynamics" / "decoding_tt-2k.json").exists()
    assert (tmp_path / "out" / "aggregate" / "custom_answer_attention_dynamics.csv").exists()
    assert (tmp_path / "out" / "plots" / "dynamics" / "answer_attention_decoding_tt-2k.png").exists()
    assert aad.replay("decoding", "tt-2k", 4, res, ck, "cpu") is None   # no such run
    # --sweep resolves the registry's configs (no runs under these roots: everything is skipped, nothing written)
    aad.main(["--sweep", "dynamics_lr", "--seeds", "0", "--results_root", str(tmp_path / "none"), "--checkpoint_root", ck, "--no_plots"])
    assert not (tmp_path / "none").exists()


def test_answer_sources_study_and_aggregate(tmp_path):
    import answer_sources
    m = _model(depth=2, n_heads=2)
    rep = answer_sources.study(m, "decoding", [1, 3], 6, 3, [1, 2, 4], 2, "mean", "cpu", data_seed=0, mean_samples=8)
    for k in (1, 3):
        b = rep["baseline"][k]
        assert sum(b[s] for s in answer_sources.SOURCES) == pytest.approx(100.0) and b["n"] == 6
        assert len(b["copied_example"]) == k
    # 4 heads in total: at most 2 ablated together, and every draw ablates distinct heads
    assert set(rep["joint"]) == {1, 2} and set(rep["random"]) == {1, 2}
    assert rep["joint"][2]["heads"] == rep["top_heads"][:2]
    assert all(len({tuple(h) for h in d["heads"]}) == 2 for d in rep["random"][2])
    assert all(blk.attn.head_ablation == {} for blk in m.blocks)
    rep = json.loads(json.dumps(rep))
    src, heads = answer_sources.aggregate({("decoding", "tt-2k"): {0: rep, 1: rep}}, attn_shots=3)
    assert [r["k_shot"] for r in src] == [1, 3] and src[1]["chance_context_copy"] == pytest.approx(100 / 3)
    assert src[0]["correct_std"] == 0.0 and heads[0]["n_seeds"] == 2 and "top2_correct_mean" in heads[0]
    answer_sources.plot_sources(src, "decoding", str(tmp_path / "p.png"))
    assert (tmp_path / "p.png").exists()


def test_aggregate_interp_answer_attention_fields():
    import aggregate_interp
    fake = {"heads": [{"head": [0, 0], "accuracy_drop_mean_k1plus": 5.0}], "ranking": [[0, 0], [1, 1]],
            "ranking_by_attention": [[1, 1], [0, 0]], "ranking_by_answer_attention": [[0, 0], [1, 1]],
            "spearman": {"vs_induction_template": -0.5, "vs_answer_attention": 0.7}, "shots": [1], "baseline": {"1": {"accuracy": 50.0}}}
    sc = aggregate_interp.ablation_scalars(fake)
    assert sc["top_causal_induction_rank"] == 2 and sc["top_causal_answer_attention_rank"] == 1
    assert sc["top_causal_is_top_answer_attention"] is True and sc["spearman_causal_vs_answer_attention"] == 0.7
    old = dict(fake, ranking_by_answer_attention=None)   # reports written before answer attention existed
    assert aggregate_interp.ablation_scalars(old)["top_causal_answer_attention_rank"] is None
