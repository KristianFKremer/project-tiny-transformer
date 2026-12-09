"""Fast tests for Phase 2 (controlled width/depth configs, fixed LR, log-prob metrics, seed aggregation)."""
import os
import sys
import csv
import json
import math

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from src.configs import model_configs as mc
from src.configs.model_configs import config, count_params
from src.utils import set_seed, get_task_vocab
from src.model.tiny_transformer import TinyTransformer
from src.evaluation.suite import evaluate_model
from src.dataset.synthetic_dataset import SyntheticICLDataset
import run_sweep
import aggregate_seeds


def _model(configkey, use_rope=True):
    cfg = config(configkey)
    stoi, itos = get_task_vocab("mapping")
    return TinyTransformer(
        vocab_size=len(stoi), dim=cfg['dim'], depth=cfg['depth'], n_heads=cfg['n_heads'],
        stoi=stoi, itos=itos, configkey=configkey, mlp_dim=cfg['mlp_dim'],
        dropout=cfg['dropout'], max_len=cfg['max_len'], use_rope=use_rope
    )


# --- Configs ---

@pytest.mark.parametrize("key", ["tt-2k", "tt-92k", "tt-w8-d3", "tt-w128-d3", "tt-w64-d1", "tt-w64-d8"])
def test_count_params_matches_model(key):
    for rope in (True, False):
        n = sum(p.numel() for p in _model(key, use_rope=rope).parameters())
        assert count_params(key, use_rope=rope) == n


def test_controlled_sweeps_vary_one_factor():
    for configs, factor in ((mc.WIDTH_SWEEP_CONFIGS, "dim"), (mc.DEPTH_SWEEP_CONFIGS, "depth")):
        cfgs = [config(k) for k in configs]
        assert len({c[factor] for c in cfgs}) == len(cfgs)
        for key in ("n_heads", "batch_size", "train_steps", "dropout", "learning_rate", "max_len", "lr_finder"):
            assert len({c[key] for c in cfgs}) == 1, key
        for c in cfgs:
            assert c["mlp_dim"] == mc.CONTROLLED_BASE["mlp_ratio"] * c["dim"]
            assert c["dim"] % c["n_heads"] == 0 and (c["dim"] // c["n_heads"]) % 2 == 0
            assert c["lr_finder"] is False
    assert {config(k)["depth"] for k in mc.WIDTH_SWEEP_CONFIGS} == {3}
    assert {config(k)["dim"] for k in mc.DEPTH_SWEEP_CONFIGS} == {64}
    assert [config(k)["dim"] for k in mc.WIDTH_SWEEP_CONFIGS] == [8, 16, 32, 64, 128]
    assert [config(k)["depth"] for k in mc.DEPTH_SWEEP_CONFIGS] == list(range(1, 9))
    # Old configs are untouched and still don't skip the LR finder
    assert config("tt-5k")["depth"] == 2 and "lr_finder" not in config("tt-5k")


def test_lr_grid_configs():
    assert mc.lr_configkey("tt-14k", 3e-4) == "tt-14k-lr3e-4" and mc.lr_configkey("tt-3M", 1e-3) == "tt-3M-lr1e-3"
    assert mc.split_lr_configkey("tt-14k") == ("tt-14k", None)
    assert mc.split_lr_configkey("tt-w64-d3") == ("tt-w64-d3", None)
    assert set(mc.SCALING_LR_EXTRA) <= set(run_sweep.SCALING_CONFIGS)
    assert not {lr for lrs in mc.SCALING_LR_EXTRA.values() for lr in lrs} & set(mc.SCALING_LR_GRID)
    for base in run_sweep.SCALING_CONFIGS:
        for lr in mc.SCALING_LR_GRID + mc.SCALING_LR_EXTRA.get(base, []):
            key = mc.lr_configkey(base, lr)
            assert mc.split_lr_configkey(key) == (base, lr)
            cfg = config(key)
            # Only the LR changes, and it is used as-is (no LR finder)
            assert cfg["learning_rate"] == lr and cfg["lr_finder"] is False
            assert {k: v for k, v in cfg.items() if k not in ("learning_rate", "lr_finder")} == \
                   {k: v for k, v in config(base).items() if k != "learning_rate"}
            assert count_params(key) == count_params(base)
    with pytest.raises(ValueError):
        config("tt-nope-lr1e-3")
    sweep = run_sweep.SWEEPS["scaling_lr"]
    assert len(sweep["configs"]) == len(run_sweep.SCALING_CONFIGS) * len(mc.SCALING_LR_GRID) + 5
    assert "tt-5k-lr1e-2" in sweep["configs"] and "tt-14k-lr1e-2" not in sweep["configs"]
    assert "--no_lr_finder" not in sweep["train_args"]   # the configs themselves skip the LR finder
    probe = run_sweep.SWEEPS["scaling_lr_probe"]
    assert set(sweep["configs"]) < set(probe["configs"])   # full scaling_lr runs count as probed
    assert all(config(c)["lr_finder"] is False for c in probe["configs"])
    assert len(probe["configs"]) == len(run_sweep.SCALING_CONFIGS) * len(mc.SCALING_LR_PROBE_GRID) + 5
    assert "tt-14k-lr3e-2" in probe["configs"] and "tt-92k-lr3e-2" not in probe["configs"]
    assert config("tt-14k-lr3e-2")["learning_rate"] == 3e-2 and mc.split_lr_configkey("tt-14k-lr3e-2") == ("tt-14k", 3e-2)
    assert not {lr for lrs in mc.SCALING_LR_PROBE_EXTRA.values() for lr in lrs} & set(mc.SCALING_LR_PROBE_GRID)
    # fit checks the validation set every 500 steps from step 2000 on: the probe must stop on such a step
    assert probe["probe_steps"] >= 2000 and probe["probe_steps"] % 500 == 0
    assert all(probe["probe_steps"] < config(c)["train_steps"] for c in probe["configs"])


def test_width_depth_sweeps_registered_with_fixed_lr():
    for name, configs in (("width", mc.WIDTH_SWEEP_CONFIGS), ("depth", mc.DEPTH_SWEEP_CONFIGS)):
        spec = run_sweep.SWEEPS[name]
        assert spec["configs"] == configs and spec["seeds"] == [0, 1, 2, 3, 4]
        assert "--no_lr_finder" in spec["train_args"]
        cmd = run_sweep.build_command(run_sweep.Run(0, configs[0], "mapping"), "python", spec["train_args"])
        assert "--no_lr_finder" in cmd


def test_width_depth_lr_probe_sweeps_registered():
    width, depth = run_sweep.SWEEPS["width_lr_probe"], run_sweep.SWEEPS["depth_lr_probe"]
    grid = mc.SCALING_LR_PROBE_GRID
    assert len(width["configs"]) == len(mc.WIDTH_SWEEP_CONFIGS) * len(grid) + 3
    assert len(depth["configs"]) == len(mc.DEPTH_SWEEP_CONFIGS) * len(grid)
    assert {mc.split_lr_configkey(c)[0] for c in width["configs"]} == set(mc.WIDTH_SWEEP_CONFIGS)
    assert {mc.split_lr_configkey(c)[0] for c in depth["configs"]} == set(mc.DEPTH_SWEEP_CONFIGS)
    # the shared config has the same LR-grid runs in both sweeps, so it is trained once
    shared = {c for c in width["configs"] if c.startswith("tt-w64-d3-")}
    assert shared == {c for c in depth["configs"] if c.startswith("tt-w64-d3-")} == {mc.lr_configkey("tt-w64-d3", lr) for lr in grid}
    assert "tt-w8-d3-lr3e-2" in width["configs"] and "tt-w64-d3-lr3e-2" not in width["configs"]
    assert not {lr for lrs in mc.CONTROLLED_LR_PROBE_EXTRA.values() for lr in lrs} & set(grid)
    for spec in (width, depth):
        assert spec["seeds"] == [0, 1, 2, 3, 4] and spec["probe_steps"] == run_sweep.SWEEPS["scaling_lr_probe"]["probe_steps"]
        assert "--no_lr_finder" not in spec["train_args"]   # the LR-grid configs skip the LR finder themselves
        for c in spec["configs"]:
            base, lr = mc.split_lr_configkey(c)
            cfg = config(c)
            assert cfg["learning_rate"] == lr and cfg["lr_finder"] is False
            assert {k: v for k, v in cfg.items() if k != "learning_rate"} == {k: v for k, v in config(base).items() if k != "learning_rate"}
            assert spec["probe_steps"] < cfg["train_steps"]


def test_width_depth_full_lr_grid_sweeps_registered():
    # width_lr / depth_lr: the probe sweeps' runs, every LR to the end (chosen on final validation)
    for name in ("width", "depth"):
        full, probe = run_sweep.SWEEPS[f"{name}_lr"], run_sweep.SWEEPS[f"{name}_lr_probe"]
        assert full["configs"] == probe["configs"] and full["tasks"] == probe["tasks"] and full["seeds"] == probe["seeds"]
        assert "probe_steps" not in full and full["train_args"] == []
        plan = run_sweep.build_plan(f"{name}_lr", None, ["decoding"], [0], train_args=[])
        assert [r.config for r in plan] == full["configs"]


def test_config_names_in_code_exist():
    # Defaults and lists that name a tt-<size> config must point at a real one (catches stale names after renames)
    import re
    pattern = re.compile(r"""['"](tt-[0-9]+[kKmM]?)['"]""")
    unknown = []
    for root in ("src", "scripts"):
        for dirpath, _, files in os.walk(os.path.join(REPO_ROOT, root)):
            for name in files:
                if name.endswith(".py"):
                    path = os.path.join(dirpath, name)
                    with open(path) as f:
                        unknown += [f"{os.path.relpath(path, REPO_ROOT)}: {k}" for k in pattern.findall(f.read()) if k not in mc.CONFIGS]
    with open(os.path.join(REPO_ROOT, "experiment.py")) as f:
        unknown += [f"experiment.py: {k}" for k in pattern.findall(f.read()) if k not in mc.CONFIGS]
    assert not unknown, unknown


def test_parse_params_handles_controlled_names():
    from src.plots.visualize import parse_params
    assert parse_params("tt-92k") == 92000  # nominal name-based value for the tt-* scaling configs
    assert parse_params("tt-w8-d3") == count_params("tt-w8-d3")
    assert parse_params("not-a-config") == 0


def test_per_seed_plots_skip_lr_grid_variants(tmp_path, monkeypatch):
    # LR-grid runs share a seed's suite JSON with their base configs; only aggregate_seeds.py plots them
    import matplotlib.pyplot as plt
    import plot_global_scaling
    from src.plots import visualize
    row = {"exact_match_accuracy": 50.0, "avg_edit_distance": 1.0, "ood_accuracy": 10.0}
    (tmp_path / "suite_decoding.json").write_text(json.dumps({k: row for k in ("tt-26k", "tt-14k-lr1e-3", "tt-14k")}))
    labels, xs = [], []
    monkeypatch.setattr(plt, "text", lambda x, y, s, **kw: labels.append(s))
    monkeypatch.setattr(plt, "semilogx", lambda x, y, **kw: xs.append(list(x)))
    suite_glob, plots_dir = str(tmp_path / "suite_*.json"), str(tmp_path / "plots")
    visualize.plot_model_scaling_metrics(suite_glob, plots_dir)
    visualize.plot_ood_accuracy(suite_glob, plots_dir)
    plot_global_scaling.plot_global_scaling(str(tmp_path), plots_dir)
    assert xs == [[14000, 26000]] * 4  # scaling accuracy, scaling distance, OOD, global
    assert "tt-14k-lr1e-3" not in labels and {"tt-14k", "tt-26k"} <= set(labels)
    assert visualize.get_sorted_models({"tt-26k": {}, "tt-3M-lr3e-4": {}, "tt-w8-d3": {}}) == ["tt-w8-d3", "tt-26k"]


# --- Log-probability metrics ---

def test_evaluate_model_logprob_matches_direct_computation():
    set_seed(0)
    model = _model("tt-2k")
    ds = SyntheticICLDataset(task="mapping", n_samples=6, n_context=2).build_dataset(return_answer=True)
    res = evaluate_model(model, ds, "mapping", batch_size=4, device="cpu")
    for key in ("avg_answer_logprob", "avg_token_logprob", "avg_answer_prob", "exact_match_accuracy"):
        assert key in res
    stoi = model.stoi
    direct = [model.answer_logprob([stoi.get(c, 0) for c in it['prompt']], [stoi.get(c, 0) for c in it['answer']]) for it in ds]
    assert res["avg_answer_logprob"] == pytest.approx(sum(lp for lp, _ in direct) / len(ds), abs=1e-4)
    assert res["avg_token_logprob"] == pytest.approx(sum(lp / n for lp, n in direct) / len(ds), abs=1e-4)
    assert res["avg_answer_prob"] == pytest.approx(sum(math.exp(lp) for lp, _ in direct) / len(ds), abs=1e-6)
    assert res["avg_answer_logprob"] < 0 and res["avg_answer_logprob"] <= res["avg_token_logprob"]


def test_greedy_generate_matches_one_sequence_at_a_time():
    set_seed(0)
    model = _model("tt-2k").eval()
    stop_id = model.stoi['\n']
    g = torch.Generator().manual_seed(0)
    # Mixed lengths so padding matters; the last prompt leaves room for only 3 new tokens
    prompts = [torch.randint(1, len(model.stoi), (n,), generator=g).tolist() for n in (3, 17, 9, 40, model.max_len - 3)]

    def one_at_a_time(p):
        toks = list(p)
        for _ in range(min(20, model.max_len - len(toks))):
            with torch.no_grad():
                nxt = model(torch.tensor([toks]))[0, -1].argmax().item()
            toks.append(nxt)
            if nxt in (0, stop_id) or len(toks) >= model.max_len:
                break
        return toks[len(p):]

    out = model.greedy_generate(prompts, stop_id=stop_id)
    assert out == [one_at_a_time(p) for p in prompts]
    assert len(out[-1]) <= 3
    # max_total caps prompt + generated tokens (quick_icl_eval passes its own max_len)
    assert len(model.greedy_generate([prompts[1]], max_total=len(prompts[1]) + 2)[0]) <= 2


def test_quick_icl_eval_logprob_and_fit_logs_it(tmp_path):
    set_seed(0)
    model = _model("tt-2k")
    ds = SyntheticICLDataset(task="mapping", n_samples=4, n_context=2).build_dataset(return_answer=True)
    acc = model.quick_icl_eval("mapping", model.stoi, model.itos, dataset=ds)
    res = model.quick_icl_eval("mapping", model.stoi, model.itos, dataset=ds, return_logprob=True)
    assert isinstance(acc, float) and res["accuracy"] == acc and res["answer_logprob"] < 0

    def data_fn(bs):
        x = torch.randint(1, 80, (bs, 17))
        return x[:, :-1], x[:, 1:], torch.ones(bs, 16, dtype=torch.bool)
    log_file = str(tmp_path / "log.json")
    model.fit(data_fn, steps=3, batch_size=2, log_file=log_file,
              icl_eval_fn=lambda dataset=None: model.quick_icl_eval("mapping", model.stoi, model.itos, dataset=dataset, return_logprob=True),
              fixed_icl_val_ds=ds)
    with open(log_file) as f:
        metrics = json.load(f)["metrics"]
    assert "icl_logprob" in metrics[-1]


def test_fit_icl_halt_can_be_disabled():
    def data_fn(bs):
        x = torch.randint(1, 80, (bs, 17))
        return x[:, :-1], x[:, 1:], torch.ones(bs, 16, dtype=torch.bool)
    perfect = lambda dataset=None: 1.0
    # The first ICL check is at step 2000; with the halt the run stops there, without it runs all steps
    for icl_halt, expected in ((True, 2000), (False, 2001)):
        set_seed(0)
        model = _model("tt-2k")
        assert model.fit(data_fn, steps=2001, batch_size=2, icl_eval_fn=perfect, icl_halt=icl_halt) == expected


# --- Aggregation ---

def test_estimate_threshold():
    est = aggregate_seeds.estimate_threshold
    # Geometric midpoint between 100 and 400 when crossing halfway
    v, s = est([100, 400, 1600], [0, 50, 100], 25)
    assert s == "crossed" and v == pytest.approx(200)
    assert est([100, 400], [60, 90], 50) == (100.0, "at_or_below_min")
    assert est([100, 400], [10, 20], 50) == (None, "not_reached")
    # First crossing wins for non-monotonic curves
    assert est([1, 2, 4, 8], [0, 100, 0, 100], 50)[0] == pytest.approx(math.sqrt(2))


def _write_fake_suite(root, seed, task, accs_by_config, logprob_offset=0.0):
    path = os.path.join(root, f"seed{seed}", "evaluation", f"suite_{task}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {}
    for c, acc in accs_by_config.items():
        entry = {"model_scale": c, "task": task, "seed": seed, "induction_score": acc / 100}
        for k in (0, 5):
            a = acc if k == 5 else 0.0
            entry[f"{k}_shot_accuracy"] = a
            entry[f"{k}_shot_logprob"] = -5.0 + a / 25 + logprob_offset
            entry[f"{k}_shot_token_logprob"] = (-5.0 + a / 25) / 2
            entry[f"{k}_shot_answer_prob"] = a / 100
        data[c] = entry
    with open(path, "w") as f:
        json.dump(data, f)


def test_aggregate_seeds_on_fake_results(tmp_path):
    root = str(tmp_path / "results")
    w = mc.WIDTH_SWEEP_CONFIGS  # dims 8, 16, 32, 64, 128
    # Seed 0 crosses 50% exactly at dim 32, seed 1 halfway (geometrically) between 32 and 64, seed 2 never
    _write_fake_suite(root, 0, "mapping", dict(zip(w, [0, 10, 50, 90, 100])), logprob_offset=0.0)
    _write_fake_suite(root, 1, "mapping", dict(zip(w, [0, 0, 0, 100, 100])), logprob_offset=1.0)
    _write_fake_suite(root, 2, "mapping", dict(zip(w, [0, 0, 0, 0, 10])), logprob_offset=2.0)
    # A seed outside the requested set must be ignored
    _write_fake_suite(root, 9, "mapping", dict(zip(w, [100] * 5)))

    rc = aggregate_seeds.main(["--sweep", "width", "--tasks", "mapping", "--seeds", "0", "1", "2", "--results_root", root])
    assert rc == 0
    out = os.path.join(root, "aggregate")
    with open(os.path.join(out, "width_table.json")) as f:
        result = json.load(f)
    assert result["seeds"] == [0, 1, 2] and result["meta"]["seeds_found"] == [0, 1, 2]
    assert result["axes"] == ["params", "dim"]  # depth is constant in the width sweep

    row = next(r for r in result["table"] if r["config"] == "tt-w64-d3" and r["k_shot"] == 5)
    assert row["n_seeds"] == 3 and row["dim"] == 64 and row["depth"] == 3 and row["params"] == count_params("tt-w64-d3")
    assert row["accuracy_mean"] == pytest.approx(190 / 3)
    assert row["accuracy_std"] == pytest.approx(torch.tensor([90., 100., 0.]).std().item())
    assert (row["accuracy_min"], row["accuracy_max"], row["accuracy_n"]) == (0, 100, 3)
    assert row["logprob_mean"] == pytest.approx(((-5 + 3.6) + (-5 + 4 + 1) + (-5 + 0 + 2)) / 3)
    scal = next(r for r in result["scalars"] if r["config"] == "tt-w64-d3")
    assert scal["induction_score_mean"] == pytest.approx(190 / 300)

    thr = next(t for t in result["thresholds"] if t["k_shot"] == 5 and t["axis"] == "dim")
    assert thr["per_seed"]["0"] == {"value": pytest.approx(32.0), "status": "crossed"}
    assert thr["per_seed"]["1"]["value"] == pytest.approx(math.sqrt(32 * 64))
    assert thr["per_seed"]["2"] == {"value": None, "status": "not_reached"}
    assert (thr["n"], thr["n_seeds"], thr["n_not_reached"]) == (2, 3, 1)
    assert thr["mean"] == pytest.approx((32 + math.sqrt(32 * 64)) / 2)
    # 0-shot never reaches the threshold
    thr0 = next(t for t in result["thresholds"] if t["k_shot"] == 0 and t["axis"] == "params")
    assert thr0["mean"] is None and thr0["n_not_reached"] == 3

    with open(os.path.join(out, "width_table.csv")) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(w) * 2 and "accuracy_std" in rows[0] and "logprob_mean" in rows[0]
    with open(os.path.join(out, "width_thresholds.csv")) as f:
        trows = list(csv.DictReader(f))
    assert trows and "per_seed" not in trows[0]
    for axis in ("params", "dim"):
        assert os.path.exists(os.path.join(root, "plots", "aggregate", f"width_mapping_{axis}.png"))


def _write_fake_final_log(root, seed, task, configkey, icl_accuracy, icl_logprob):
    from src.runs import training_log_path
    path = training_log_path(task, configkey, seed, root=root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": {}, "metrics": [{"step": 10, "icl_accuracy": 0.0},
                                           {"step": 20, "icl_accuracy": icl_accuracy, "icl_logprob": icl_logprob}]}, f)


def test_aggregate_selects_lr_on_validation(tmp_path):
    root = str(tmp_path / "results")
    lrk = mc.lr_configkey
    # tt-2k: 1e-3 is best on validation, 3e-3 is best on the test prompts -> 1e-3 must win (inside the grid).
    # tt-5k: validation accuracy ties, the log-prob tie-break picks 3e-3 (the grid edge).
    test_acc = {lrk("tt-2k", 3e-4): 0, lrk("tt-2k", 1e-3): 40, lrk("tt-2k", 3e-3): 100,
                lrk("tt-5k", 1e-3): 70, lrk("tt-5k", 3e-3): 80}
    val = {lrk("tt-2k", 3e-4): (0.1, -3.0), lrk("tt-2k", 1e-3): (0.6, -1.0), lrk("tt-2k", 3e-3): (0.2, -2.0),
           lrk("tt-5k", 1e-3): (0.9, -0.5), lrk("tt-5k", 3e-3): (0.9, -0.2)}
    for seed in (0, 1):
        _write_fake_suite(root, seed, "decoding", test_acc)
        for key, (acc, lp) in val.items():
            _write_fake_final_log(root, seed, "decoding", key, acc, lp)

    rc = aggregate_seeds.main(["--configs", *test_acc, "--tasks", "decoding", "--seeds", "0", "1",
                               "--results_root", root, "--name", "lrtest", "--no_plots"])
    assert rc == 0
    out = os.path.join(root, "aggregate")
    with open(os.path.join(out, "lrtest_lr_selection.csv")) as f:
        sel = {(r["config"], float(r["lr"])): r for r in csv.DictReader(f)}
    assert len(sel) == 5
    assert sel[("tt-2k", 1e-3)]["selected"] == "True" and sel[("tt-2k", 1e-3)]["at_grid_edge"] == "False"
    assert sel[("tt-2k", 3e-3)]["selected"] == "False"
    assert float(sel[("tt-2k", 1e-3)]["val_icl_accuracy_mean"]) == pytest.approx(0.6)
    assert sel[("tt-5k", 3e-3)]["selected"] == "True" and sel[("tt-5k", 3e-3)]["at_grid_edge"] == "True"

    with open(os.path.join(out, "lrtest_table.json")) as f:
        result = json.load(f)
    rows = {r["config"]: r for r in result["table"] if r["k_shot"] == 5}
    # Reported under the base config, with the chosen LR's test numbers
    assert set(rows) == {"tt-2k", "tt-5k"}
    assert rows["tt-2k"]["lr"] == 1e-3 and rows["tt-2k"]["accuracy_mean"] == 40
    assert rows["tt-5k"]["lr"] == 3e-3 and rows["tt-5k"]["accuracy_mean"] == 80
    assert rows["tt-2k"]["params"] == count_params("tt-2k")
    assert len(result["lr_selection"]) == 5
    with open(os.path.join(out, "lrtest_by_lr_table.csv")) as f:
        assert {r["config"] for r in csv.DictReader(f)} == set(test_acc)


def _write_fake_log(root, seed, task, configkey, entries):
    from src.runs import training_log_path
    path = training_log_path(task, configkey, seed, root=root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": {}, "metrics": [{"step": st, "icl_accuracy": a, "icl_logprob": lp} for st, a, lp in entries]}, f)


def test_aggregate_selects_lr_at_probe_step(tmp_path):
    # 3e-3 is best on the final validation, 1e-3 at step 3000; 1e-2 was only probed (no suite results)
    root = str(tmp_path / "results")
    lrk = mc.lr_configkey
    logs = {lrk("tt-2k", 1e-3): [(3000, 0.5, -1.0), (10000, 0.6, -0.9)],
            lrk("tt-2k", 3e-3): [(3000, 0.3, -2.0), (10000, 0.9, -0.5)],
            lrk("tt-2k", 1e-2): [(3000, 0.4, -1.5)]}
    for seed in (0, 1):
        _write_fake_suite(root, seed, "decoding", {lrk("tt-2k", 1e-3): 40, lrk("tt-2k", 3e-3): 90})
        for key, entries in logs.items():
            _write_fake_log(root, seed, "decoding", key, entries)
    common = ["--configs", *logs, "--tasks", "decoding", "--seeds", "0", "1", "--results_root", root, "--no_plots"]

    def selection(name):
        with open(os.path.join(root, "aggregate", f"{name}_lr_selection.csv")) as f:
            return {float(r["lr"]): r for r in csv.DictReader(f)}

    assert aggregate_seeds.main(common + ["--name", "final"]) == 0
    final = selection("final")
    assert set(final) == {1e-3, 3e-3} and final[3e-3]["selected"] == "True" and final[3e-3]["val_step"] == "final"
    # The probe sweep ranks on step 3000 and includes the probed-only LR
    assert aggregate_seeds.main(["--sweep", "scaling_lr_probe", "--name", "probe"] + common) == 0
    probe = selection("probe")
    assert set(probe) == {1e-3, 3e-3, 1e-2} and probe[1e-3]["selected"] == "True" and probe[1e-3]["at_grid_edge"] == "True"   # smallest LR tried
    assert float(probe[1e-2]["val_icl_accuracy_mean"]) == pytest.approx(0.4) and probe[1e-3]["val_step"] == "3000"
    with open(os.path.join(root, "aggregate", "probe_table.json")) as f:
        rows = [r for r in json.load(f)["table"] if r["k_shot"] == 5]
    assert [(r["config"], r["lr"], r["accuracy_mean"]) for r in rows] == [("tt-2k", 1e-3, 40)]


def test_probe_sweep_continues_the_lr_chosen_on_all_seeds(tmp_path, monkeypatch):
    import types
    from src import runs
    lrk = mc.lr_configkey
    # Validation accuracy at the probe step per (config, seed). tt-2k: seed 0 alone would pick 3e-3, both
    # seeds together pick 1e-3. tt-5k: 1e-3 on both seeds.
    val = {(lrk("tt-2k", 1e-3), 0): 0.3, (lrk("tt-2k", 3e-3), 0): 0.6, (lrk("tt-2k", 1e-3), 1): 0.9, (lrk("tt-2k", 3e-3), 1): 0.0,
           (lrk("tt-5k", 1e-3), 0): 0.8, (lrk("tt-5k", 3e-3), 0): 0.2, (lrk("tt-5k", 1e-3), 1): 0.7, (lrk("tt-5k", 3e-3), 1): 0.1}
    configs = sorted({c for c, _ in val})
    monkeypatch.setitem(run_sweep.SWEEPS, "probe_test", {"description": "test", "configs": configs, "tasks": ["decoding"],
                                                         "seeds": [0, 1], "train_args": [], "probe_steps": 3000})
    monkeypatch.setattr(run_sweep, "REPO_ROOT", str(tmp_path))
    res, ck = str(tmp_path / "results"), str(tmp_path / "checkpoints")
    calls = []

    def fake_experiment(cmd, cwd=None, env=None):
        if cmd[1] == "experiment.py":   # a paused run logs up to the probe step; a full run is trained and evaluated
            c, s = cmd[cmd.index("--configs") + 1], int(cmd[cmd.index("--seed") + 1])
            pause = cmd[cmd.index("--pause_at_step") + 1] if "--pause_at_step" in cmd else "full"
            calls.append((c, s, pause))
            entries = [(3000, val[(c, s)], -1.0)] + ([(10000, 1.0, -0.1)] if pause == "full" else [])
            _write_fake_log(res, s, "decoding", c, entries)
            if pause == "full":
                os.makedirs(runs.checkpoint_dir("decoding", c, s, ck), exist_ok=True)
                open(os.path.join(runs.checkpoint_dir("decoding", c, s, ck), runs.FINAL_CHECKPOINT), "w").close()
                suite = runs.suite_path("decoding", s, res)
                data = json.load(open(suite)) if os.path.exists(suite) else {}
                os.makedirs(os.path.dirname(suite), exist_ok=True)
                json.dump({**data, c: {"5_shot_accuracy": 50.0}}, open(suite, "w"))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_sweep.subprocess, "run", fake_experiment)

    def sweep(*extra):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["run_sweep.py", "--sweep", "probe_test", "--no_plots", *extra])
        run_sweep.main()
        return sorted(calls)

    # Seed 0 alone is probed, but the choice waits for seed 1's probes
    assert sweep("--seeds", "0") == sorted((c, 0, "3000") for c in configs)
    # Seed 1: its probes, then its chosen LRs to the end
    assert sweep("--seeds", "1") == sorted([(c, 1, "3000") for c in configs] + [(lrk("tt-2k", 1e-3), 1, "full"), (lrk("tt-5k", 1e-3), 1, "full")])
    # All seeds: only seed 0's chosen LRs are left; then nothing
    assert sweep() == [(lrk("tt-2k", 1e-3), 0, "full"), (lrk("tt-5k", 1e-3), 0, "full")]
    with open(os.path.join(res, "sweeps", "probe_test.json")) as f:
        record = json.load(f)
    assert {(p["config"], p["chosen"]) for p in record["probe_choices"]} == {("tt-2k", lrk("tt-2k", 1e-3)), ("tt-5k", lrk("tt-5k", 1e-3))}
    status = {(r["config"], r["seed"]): r["status"] for r in record["runs"]}
    assert status[(lrk("tt-2k", 3e-3), 0)] == "probed" and status[(lrk("tt-2k", 1e-3), 0)] == "ok"
    assert sweep() == []


def test_aggregate_seeds_no_results(tmp_path):
    assert aggregate_seeds.main(["--sweep", "depth", "--results_root", str(tmp_path), "--no_plots"]) == 1
