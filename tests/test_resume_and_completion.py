"""Fast tests for run bookkeeping: exact resume, dynamics-log completeness, evaluated-run checks, step lookup."""
import os
import sys
import json

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO_ROOT)

from src import runs
from src.utils import set_seed, get_task_vocab
from src.model.tiny_transformer import TinyTransformer


def _touch(path, content=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


# --- Checkpoint lookup ---

def test_find_checkpoint_step_looks_in_dynamics_and_accepts_step_zero(tmp_path):
    d = str(tmp_path) + os.sep
    _touch(os.path.join(d, "model_latest.pt"))
    _touch(os.path.join(d, "dynamics", "model-step-0.pt"))
    _touch(os.path.join(d, "dynamics", "model-step-16.pt"))
    assert runs.find_checkpoint(d, step=16) == os.path.join(d, "dynamics", "model-step-16.pt")
    assert runs.find_checkpoint(d, step=0) == os.path.join(d, "dynamics", "model-step-0.pt")   # not best/latest
    assert runs.find_checkpoint(d, step=5) is None
    # The seed directory wins over dynamics/
    _touch(os.path.join(d, "model-step-16.pt"))
    assert runs.find_checkpoint(d, step=16) == os.path.join(d, "model-step-16.pt")
    assert runs.find_checkpoint(d).endswith("model_latest.pt")


# --- Completeness ---

def test_dynamics_log_finished():
    assert not runs.dynamics_log_finished(None)
    assert runs.dynamics_log_finished({"records": [{"step": 3}], "complete": True})
    assert not runs.dynamics_log_finished({"records": [{"step": 400}], "complete": False})
    # Logs without the flag: finished iff the last record reaches meta["steps"]
    assert runs.dynamics_log_finished({"meta": {"steps": 400}, "records": [{"step": 0}, {"step": 400}]})
    assert not runs.dynamics_log_finished({"meta": {"steps": 400}, "records": [{"step": 0}, {"step": 22}]})
    assert not runs.dynamics_log_finished({"meta": {"steps": None}, "records": [{"step": 22}]})


def test_interrupted_dynamics_retrain_is_not_complete(tmp_path):
    ck, res = str(tmp_path / "checkpoints"), str(tmp_path / "results")
    _touch(os.path.join(runs.checkpoint_dir("mapping", "tt-2k", 7, ck), runs.FINAL_CHECKPOINT))
    dyn = runs.dynamics_log_path("mapping", "tt-2k", 7, res)
    assert not runs.is_dynamics_complete("mapping", "tt-2k", 7, results_root=res, checkpoint_root=ck)
    _write_json(dyn, {"meta": {"steps": 400}, "records": [{"step": s} for s in list(range(20)) + [22]], "complete": False})
    assert not runs.is_dynamics_complete("mapping", "tt-2k", 7, results_root=res, checkpoint_root=ck)
    _write_json(dyn, {"meta": {"steps": 400}, "records": [{"step": 0}, {"step": 400}], "complete": True})
    assert runs.is_dynamics_complete("mapping", "tt-2k", 7, results_root=res, checkpoint_root=ck)


def test_training_log_atomic_write_and_retried_read(tmp_path, monkeypatch):
    path = str(tmp_path / "training_log.json")
    runs.write_json_atomic(path, {"meta": {"seed": 3}, "metrics": [{"step": 500}]})
    assert os.listdir(tmp_path) == ["training_log.json"]   # no temp file left behind
    assert runs.load_training_log(path) == ({"seed": 3}, [{"step": 500}])
    # A read that catches a rewrite half-done (empty file) is retried until the log is whole again
    _touch(path, b"")
    sleeps = []
    def finish_rewrite(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            runs.write_json_atomic(path, {"meta": {}, "metrics": [{"step": 1000}]})
    monkeypatch.setattr(runs.time, "sleep", finish_rewrite)
    assert runs.load_training_log(path) == ({}, [{"step": 1000}]) and len(sleeps) == 2
    # A log that stays broken still raises once the attempts are used up
    _touch(path, b"{")
    with pytest.raises(ValueError):
        runs.load_training_log(path, attempts=3)


def test_is_run_evaluated(tmp_path):
    res = str(tmp_path / "results")
    assert not runs.is_run_evaluated("mapping", "tt-2k", 0, res)
    _write_json(runs.suite_path("mapping", 0, res), {"tt-5k": {"1_shot_accuracy": 10.0}})
    assert not runs.is_run_evaluated("mapping", "tt-2k", 0, res)
    _write_json(runs.suite_path("mapping", 0, res), {"tt-2k": {"1_shot_accuracy": 10.0}})
    assert runs.is_run_evaluated("mapping", "tt-2k", 0, res)
    assert not runs.is_run_evaluated("mapping", "tt-2k", 1, res)


# --- Exact resume ---

def _model():
    stoi, itos = get_task_vocab("mapping")
    return TinyTransformer(vocab_size=len(stoi), dim=8, depth=2, n_heads=2, stoi=stoi, itos=itos,
                           configkey="tt-test", mlp_dim=16, max_len=16, use_rope=True, dropout=0.1)


class _Interrupt(Exception):
    pass


def _data_fn(stop_at=None):
    calls = {"n": 0}

    def fn(bs):
        if stop_at is not None and calls["n"] == stop_at:
            raise _Interrupt()
        calls["n"] += 1
        x = torch.randint(1, 20, (bs, 16))   # consumes the torch RNG, like dropout does
        return x[:, :-1], x[:, 1:]
    return fn


def test_fit_resume_is_exact(tmp_path):
    kw = dict(steps=12, batch_size=4, lr=1e-2, device="cpu", checkpoint_interval=4, log_interval=1)

    set_seed(0)
    ref = _model()
    ref.fit(_data_fn(), checkpoint_path=str(tmp_path / "a") + os.sep, log_file=str(tmp_path / "a.json"), **kw)

    # Interrupted during iteration 7 (after the checkpoint at step 4), then resumed in a fresh process-like state
    ck = str(tmp_path / "b") + os.sep
    set_seed(0)
    m = _model()
    with pytest.raises(_Interrupt):
        m.fit(_data_fn(stop_at=7), checkpoint_path=ck, log_file=str(tmp_path / "b.json"), **kw)
    assert sorted(f for f in os.listdir(ck) if f.startswith("train_state")) == ["train_state-step-4.pt"]
    set_seed(0)   # experiment.py re-seeds before every run
    m = _model()
    m.load_state_dict(torch.load(ck + "model-step-4.pt"))
    m.fit(_data_fn(), checkpoint_path=ck, log_file=str(tmp_path / "b.json"), start_step=4, **kw)

    for (k, va), vb in zip(ref.state_dict().items(), m.state_dict().values()):
        assert torch.equal(va, vb), k
    meta, metrics = runs.load_training_log(str(tmp_path / "b.json"))
    assert meta["resume_exact"] is True and meta["resumed_from_step"] == 4
    steps = [e["step"] for e in metrics]
    assert steps == sorted(set(steps))   # no duplicated entries after the resume
    assert steps == [e["step"] for e in runs.load_training_log(str(tmp_path / "a.json"))[1]]


def test_fit_pause_then_continue_is_exact(tmp_path):
    # An LR probe pauses at step 6 (between checkpoint steps) under the 12-step schedule; continuing it
    # must give the uninterrupted run's model and log
    kw = dict(steps=12, batch_size=4, lr=1e-2, device="cpu", checkpoint_interval=4, log_interval=1)
    set_seed(0)
    ref = _model()
    ref.fit(_data_fn(), checkpoint_path=str(tmp_path / "a") + os.sep, log_file=str(tmp_path / "a.json"), **kw)

    ck, log = str(tmp_path / "b") + os.sep, str(tmp_path / "b.json")
    set_seed(0)
    m = _model()
    assert m.fit(_data_fn(), checkpoint_path=ck, log_file=log, pause_at=6, **kw) == 6
    assert os.path.exists(ck + "model-step-6.pt") and os.listdir(ck).count("train_state-step-6.pt") == 1
    assert [e["step"] for e in runs.load_training_log(log)[1]] == list(range(1, 7))   # no final entry
    set_seed(0)
    m = _model()
    m.load_state_dict(torch.load(ck + "model-step-6.pt"))
    m.fit(_data_fn(), checkpoint_path=ck, log_file=log, start_step=6, **kw)

    for (k, va), vb in zip(ref.state_dict().items(), m.state_dict().values()):
        assert torch.equal(va, vb), k
    assert runs.load_training_log(log)[1] == runs.load_training_log(str(tmp_path / "a.json"))[1]
    for bad in (dict(pause_at=6), dict(pause_at=12, checkpoint_path=ck), dict(pause_at=4, checkpoint_path=ck, start_step=6)):
        with pytest.raises(ValueError):
            _model().fit(_data_fn(), **{**kw, **bad})


def test_fit_resume_without_state_is_flagged(tmp_path):
    ck = str(tmp_path / "c") + os.sep
    set_seed(0)
    m = _model()
    m.fit(_data_fn(), steps=6, batch_size=4, device="cpu", checkpoint_path=ck, checkpoint_interval=4, log_file=str(tmp_path / "c.json"))
    os.remove(ck + "train_state-step-4.pt")
    m.fit(_data_fn(), steps=6, batch_size=4, device="cpu", checkpoint_path=ck, checkpoint_interval=4,
          log_file=str(tmp_path / "c.json"), start_step=4)
    meta, _ = runs.load_training_log(str(tmp_path / "c.json"))
    assert meta["resume_exact"] is False and meta["resumed_from_step"] == 4


def test_fit_marks_dynamics_log_complete(tmp_path):
    dyn = str(tmp_path / "dyn.json")
    set_seed(0)
    m = _model()
    m.fit(_data_fn(), steps=5, batch_size=4, device="cpu", dynamics_fn=lambda model, step: {"x": step},
          dynamics_steps=[0, 2], dynamics_file=dyn, log_meta={"steps": 5})
    data = runs.load_dynamics_log(dyn)
    assert data["complete"] is True and [r["step"] for r in data["records"]] == [0, 2, 5]

    set_seed(0)
    m = _model()
    with pytest.raises(_Interrupt):
        m.fit(_data_fn(stop_at=3), steps=5, batch_size=4, device="cpu", dynamics_fn=lambda model, step: {"x": step},
              dynamics_steps=[0, 2], dynamics_file=dyn, log_meta={"steps": 5})
    data = runs.load_dynamics_log(dyn)
    assert data["complete"] is False and not runs.dynamics_log_finished(data)


# --- Interpretability aggregation ---

def test_aggregate_interp_on_fake_reports(tmp_path):
    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import aggregate_interp
    root = str(tmp_path / "results")
    for seed, (top, drop, passes) in {0: ([1, 0], 40.0, True), 1: ([0, 1], 20.0, False)}.items():
        d = runs.interp_dir(seed, root)
        heads = [{"head": [l, h], "accuracy_drop_mean_k1plus": (drop if [l, h] == top else 1.0), "logprob_drop_mean_k1plus": 0.5}
                 for l in range(2) for h in range(2)]
        _write_json(os.path.join(d, "ablation", "decoding_tt-9k_zero.json"), {
            "shots": [0, 1, 2], "baseline": {"0": {"accuracy": 5.0}, "1": {"accuracy": 50.0}, "2": {"accuracy": 70.0}},
            "heads": heads, "ranking": [top] + [r["head"] for r in heads if r["head"] != top],
            "ranking_by_attention": [[1, 0], [0, 1], [0, 0], [1, 1]], "spearman": {"vs_induction_template": 0.5 + 0.2 * seed}})
        _write_json(os.path.join(d, "patching", "decoding_tt-9k.json"), {"results": {
            "head_restored": [[0.1, float("nan")], [0.8 - 0.2 * seed, 0.0]], "gap_too_small": False,
            "logprob_clean": -0.5, "logprob_corrupt": -3.0}})
        _write_json(os.path.join(d, "circuit", "decoding_tt-9k_zero.json"), {
            "induction_scores": [[0.0, 0.1], [0.6, 0.2]], "causal_check": {"passes": passes, "relative_drop": 0.5}})
    assert aggregate_interp.main(["--configs", "tt-9k", "--tasks", "decoding", "--seeds", "0", "1", "--results_root", root]) == 0
    with open(os.path.join(root, "aggregate", "custom_interp.json")) as f:
        rows = {(r["analysis"], r["mode"]): r for r in json.load(f)["rows"]}
    abl = rows[("ablation", "zero")]
    assert abl["n_seeds"] == 2 and abl["max_accuracy_drop_mean"] == pytest.approx(30.0)
    assert abl["top_causal_induction_rank_mean"] == pytest.approx(1.5) and abl["top_causal_is_top_induction_rate"] == 0.5
    assert abl["spearman_causal_vs_attention_mean"] == pytest.approx(0.6)
    assert rows[("patching", "")]["best_head_restored_mean"] == pytest.approx(0.7)
    assert rows[("circuit", "zero")]["causal_check_passes_rate"] == 0.5
    assert os.path.exists(os.path.join(root, "aggregate", "custom_interp.csv"))
