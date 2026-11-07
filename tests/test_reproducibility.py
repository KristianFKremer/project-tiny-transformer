"""Fast tests for Phase 1 reproducibility plumbing (seeded paths, run metadata, sweep plan, checkpoint packaging)."""
import os
import sys
import json
import hashlib
import zipfile
import subprocess

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from src import runs
from src.utils import set_seed, get_task_vocab
from src.model.tiny_transformer import TinyTransformer
import run_sweep
import package_checkpoints


def _touch(path, content=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)


# --- Paths ---

def test_seeded_paths_do_not_collide():
    a = runs.checkpoint_dir("mapping", "tt-2k", 0)
    b = runs.checkpoint_dir("mapping", "tt-2k", 1)
    assert a != b and a.endswith(os.sep) and "seed0" in a
    assert runs.training_log_path("mapping", "tt-2k", 0) != runs.training_log_path("mapping", "tt-2k", 1)
    assert runs.results_dir(3) == os.path.join("results", "seed3")
    assert runs.results_dir(None) == "results"


def test_resolve_checkpoint_dir_legacy_fallback(tmp_path):
    root = str(tmp_path / "checkpoints")
    _touch(os.path.join(root, "mapping", "tt-2k", "model_latest.pt"))
    # Default seed falls back to the pre-seed layout ...
    assert runs.resolve_checkpoint_dir("mapping", "tt-2k", runs.DEFAULT_SEED, root) == runs.legacy_checkpoint_dir("mapping", "tt-2k", root)
    # ... other seeds never do
    assert runs.resolve_checkpoint_dir("mapping", "tt-2k", 0, root) == runs.checkpoint_dir("mapping", "tt-2k", 0, root)
    # A seeded run wins over the legacy dir
    _touch(os.path.join(runs.checkpoint_dir("mapping", "tt-2k", runs.DEFAULT_SEED, root), "model_best.pt"))
    assert runs.resolve_checkpoint_dir("mapping", "tt-2k", runs.DEFAULT_SEED, root) == runs.checkpoint_dir("mapping", "tt-2k", runs.DEFAULT_SEED, root)


def test_find_checkpoint_preference(tmp_path):
    d = str(tmp_path)
    assert runs.find_checkpoint(d) is None
    _touch(os.path.join(d, "model-step-10.pt"))
    _touch(os.path.join(d, "model-step-200.pt"))
    assert runs.find_checkpoint(d).endswith("model-step-200.pt")
    assert runs.find_checkpoint(d, step=10).endswith("model-step-10.pt")
    assert runs.find_checkpoint(d, step=999) is None
    _touch(os.path.join(d, "model_best_icl.pt"))
    assert runs.find_checkpoint(d).endswith("model_best_icl.pt")
    # The final model wins once it exists
    _touch(os.path.join(d, "model_latest.pt"))
    assert runs.find_checkpoint(d).endswith("model_latest.pt")


def test_run_meta_and_log_loading(tmp_path):
    meta = runs.build_run_meta(7, configkey="tt-2k", task="mapping", flags={"steps": 30}, lr=1e-3)
    for k in ("seed", "config", "task", "git_commit", "git_dirty", "timestamp", "flags"):
        assert k in meta
    assert meta["seed"] == 7 and meta["flags"] == {"steps": 30} and meta["lr"] == 1e-3
    json.dumps(meta)  # must be serializable

    new = tmp_path / "new.json"
    new.write_text(json.dumps({"meta": meta, "metrics": [{"step": 1, "loss": 1.0}]}))
    m, metrics = runs.load_training_log(str(new))
    assert m["seed"] == 7 and metrics[0]["step"] == 1

    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps([{"step": 5, "loss": 2.0}]))
    m, metrics = runs.load_training_log(str(legacy))
    assert m == {} and metrics[0]["step"] == 5


def test_git_dirty_ignores_tracked_results(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    for rel in ("src/code.py", "results/seed0/out.json"):
        _touch(str(tmp_path / rel), b"v1")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    assert runs.get_git_info(str(tmp_path))["git_dirty"] is False
    # Runs rewrite tracked result files; that is not a code change
    _touch(str(tmp_path / "results/seed0/out.json"), b"v2")
    assert runs.get_git_info(str(tmp_path))["git_dirty"] is False
    _touch(str(tmp_path / "src/code.py"), b"v2")
    assert runs.get_git_info(str(tmp_path))["git_dirty"] is True


# --- Training ---

def _tiny_model():
    stoi, itos = get_task_vocab("mapping")
    return TinyTransformer(vocab_size=len(stoi), dim=8, depth=1, n_heads=2, stoi=stoi, itos=itos,
                           configkey="tt-test", mlp_dim=16, max_len=16, use_rope=True)


def _data_fn(bs):
    x = torch.randint(1, 20, (bs, 16))
    return x[:, :-1], x[:, 1:]


def test_fit_writes_meta_log_and_is_seed_deterministic(tmp_path):
    states = []
    for _ in range(2):
        set_seed(0)
        model = _tiny_model()
        log_file = str(tmp_path / "log.json")
        model.fit(_data_fn, steps=3, batch_size=4, device="cpu", log_file=log_file, log_meta={"seed": 0})
        states.append({k: v.clone() for k, v in model.state_dict().items()})
    for k in states[0]:
        assert torch.equal(states[0][k], states[1][k])
    with open(log_file) as f:
        data = json.load(f)
    assert data["meta"]["seed"] == 0 and data["metrics"][-1]["step"] == 3


def test_fit_final_log_entry_keeps_train_and_test_apart(tmp_path):
    set_seed(0)
    model = _tiny_model()
    test_x = torch.randint(1, 20, (4, 16))
    test_batch = lambda bs: (test_x[:, :-1], test_x[:, 1:])
    log_file = str(tmp_path / "log.json")
    model.fit(_data_fn, steps=3, batch_size=4, device="cpu", log_file=log_file, test_data_fn=test_batch)
    with open(log_file) as f:
        final = json.load(f)["metrics"][-1]
    model.eval()
    with torch.no_grad():
        logits = model(test_x[:, :-1])
    # The final test loss is pure cross-entropy, like the periodic test evaluations (no label smoothing)
    pure = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), test_x[:, 1:].reshape(-1), ignore_index=0)
    assert final["test_loss"] == round(pure.item(), 4)
    # "loss" stays the training loss of the last step (label-smoothed, on training data)
    assert final["loss"] != final["test_loss"]


def test_experiment_cli_has_seed_flags():
    out = subprocess.run([sys.executable, "experiment.py", "--help"], cwd=REPO_ROOT, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=REPO_ROOT))
    assert out.returncode == 0
    assert "--seed " in out.stdout and "--seeds" in out.stdout


# --- Sweep ---

def test_scaling_sweep_plan_and_skip(tmp_path):
    root = str(tmp_path / "checkpoints")
    plan = run_sweep.build_plan("scaling", checkpoint_root=root)
    assert len(plan) == 9 * 3 * 5
    assert {r.seed for r in plan} == {0, 1, 2, 3, 4}
    assert not any(r.done for r in plan)
    assert plan[0].seed == 0 and plan[-1].seed == 4  # seed-major

    _touch(os.path.join(runs.checkpoint_dir("mapping", "tt-2k", 0, root), runs.FINAL_CHECKPOINT))
    # Trained but not evaluated: not done (the re-run only evaluates), unless --no_eval is passed through
    plan = run_sweep.build_plan("scaling", checkpoint_root=root)
    assert not any(r.done for r in plan)
    assert [(r.seed, r.config, r.task) for r in plan if r.trained] == [(0, "tt-2k", "mapping")]
    plan = run_sweep.build_plan("scaling", checkpoint_root=root, train_args=["--no_eval"])
    assert [(r.seed, r.config, r.task) for r in plan if r.done] == [(0, "tt-2k", "mapping")]

    suite = runs.suite_path("mapping", 0, str(tmp_path / "results"))
    os.makedirs(os.path.dirname(suite), exist_ok=True)
    with open(suite, "w") as f:
        json.dump({"tt-5k": {"1_shot_accuracy": 0.0}}, f)
    assert not any(r.done for r in run_sweep.build_plan("scaling", checkpoint_root=root))
    with open(suite, "w") as f:
        json.dump({"tt-2k": {"1_shot_accuracy": 0.0}}, f)
    plan = run_sweep.build_plan("scaling", checkpoint_root=root)
    done = [r for r in plan if r.done]
    assert [(r.seed, r.config, r.task) for r in done] == [(0, "tt-2k", "mapping")]

    sub = run_sweep.build_plan("scaling", configs=["tt-5k"], tasks=["addition"], seeds=[2], checkpoint_root=root)
    assert [(r.seed, r.config, r.task) for r in sub] == [(2, "tt-5k", "addition")]


def test_sweep_command_passthrough():
    cmd = run_sweep.build_command(run_sweep.Run(3, "tt-9k", "decoding"), "python", ["--steps", "30", "--infinite"])
    assert cmd[:2] == ["python", "experiment.py"]
    assert cmd[cmd.index("--seed") + 1] == "3" and cmd[cmd.index("--configs") + 1] == "tt-9k"
    assert cmd[-3:] == ["--steps", "30", "--infinite"]


def test_sweep_dry_run_cli():
    out = subprocess.run([sys.executable, "scripts/run_sweep.py", "--dry_run", "--seeds", "0", "--tasks", "mapping", "--steps", "30"],
                         cwd=REPO_ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    commands = [l for l in out.stdout.splitlines() if "$ python experiment.py" in l]
    assert len(commands) == 9 and all(l.endswith("--steps 30") for l in commands)
    bad = subprocess.run([sys.executable, "scripts/run_sweep.py", "--dry_run", "--seed", "1"],
                         cwd=REPO_ROOT, capture_output=True, text=True)
    assert bad.returncode != 0


# --- Packaging ---

def test_package_checkpoints_only_final_with_manifest(tmp_path):
    root = str(tmp_path / "checkpoints")
    seeded = runs.checkpoint_dir("mapping", "tt-2k", 4, root)
    _touch(os.path.join(seeded, "model_latest.pt"), b"latest")
    _touch(os.path.join(seeded, "model_best.pt"), b"best")
    _touch(os.path.join(seeded, "model-step-1000.pt"), b"step")
    _touch(os.path.join(runs.legacy_checkpoint_dir("decoding", "tt-5k", root), "model_latest.pt"), b"legacy")

    entries = package_checkpoints.collect_checkpoints(root)
    assert sorted(e["file"] for e in entries) == ["model_best.pt", "model_latest.pt", "model_latest.pt"]

    zip_path, manifest_path, manifest = package_checkpoints.package(entries, str(tmp_path / "dist"), "test-tag")
    by_seed = {(f["task"], f["seed"], f["file"]): f for f in manifest["files"]}
    f = by_seed[("mapping", 4, "model_latest.pt")]
    assert f["config"] == "tt-2k" and f["sha256"] == hashlib.sha256(b"latest").hexdigest()
    assert by_seed[("decoding", None, "model_latest.pt")]["legacy_layout"] is True
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert not any("model-step" in n for n in names)
        assert zf.read(f["path"]) == b"latest"

    only_seed4 = package_checkpoints.collect_checkpoints(root, seeds=[4])
    assert {e["seed"] for e in only_seed4} == {4}
