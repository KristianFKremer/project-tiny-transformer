"""
Run bookkeeping shared by training, evaluation, plotting and sweep scripts.

Layout (one directory per seed so seeded runs never overwrite each other):
    checkpoints/{task}/{config}/seed{N}/model_latest.pt, model_best*.pt, model-step-*.pt
    results/seed{N}/logs/{task}/{config}/training_log.json
    results/seed{N}/evaluation/suite_{task}.json
    results/seed{N}/logs/{task}/{config}/dynamics_log.json   (--log_dynamics; models in checkpoints/.../seed{N}/dynamics/)
    results/seed{N}/interpretability/...                       (ablation, patching, circuit reports)
    results/seed{N}/plots/...

Runs made before seeding existed live in the legacy layout (checkpoints/{task}/{config}/
and results/ directly). They were trained with set_seed(1337), so loaders asked for
the default seed fall back to the legacy layout when no seeded run exists.
"""
import os
import re
import glob
import json
import subprocess
import time
from datetime import datetime, timezone

DEFAULT_SEED = 1337
# Seed for the evaluation prompts. Fixed and shared by every training seed, so seed-to-seed
# spread in the suite reflects training only, and re-evaluating a run reproduces its numbers.
EVAL_SEED = 0
CHECKPOINT_ROOT = "checkpoints"
RESULTS_ROOT = "results"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Checkpoints that count as a "finished" run, in order of preference for evaluation. The final model
# comes first: model_best_icl.pt is picked on the 3-shot validation set, which favours 3-shot over 4-5-shot.
PREFERRED_CHECKPOINTS = ("model_latest.pt", "model_best_icl.pt", "model_best.pt")
FINAL_CHECKPOINT = "model_latest.pt"


def seed_tag(seed):
    return f"seed{seed}"


def parse_seed_tag(name):
    m = re.fullmatch(r"seed(\d+)", name)
    return int(m.group(1)) if m else None


# --- Checkpoints ---

def checkpoint_dir(task, configkey, seed=DEFAULT_SEED, root=CHECKPOINT_ROOT):
    """Directory a (task, config, seed) run writes its checkpoints to (trailing slash kept for glob/concat users)."""
    return os.path.join(root, task, configkey, seed_tag(seed)) + os.sep


def legacy_checkpoint_dir(task, configkey, root=CHECKPOINT_ROOT):
    return os.path.join(root, task, configkey) + os.sep


def _has_checkpoints(d):
    return bool(glob.glob(os.path.join(d, "*.pt")))


def resolve_checkpoint_dir(task, configkey, seed=DEFAULT_SEED, root=CHECKPOINT_ROOT):
    """Seeded dir if it holds checkpoints; for the default seed fall back to the pre-seed layout."""
    seeded = checkpoint_dir(task, configkey, seed, root)
    if _has_checkpoints(seeded):
        return seeded
    legacy = legacy_checkpoint_dir(task, configkey, root)
    if seed == DEFAULT_SEED and _has_checkpoints(legacy):
        return legacy
    return seeded


def find_checkpoint(ckpt_dir, step=None, preferred=PREFERRED_CHECKPOINTS):
    """
    Pick a checkpoint file in ckpt_dir: a specific step (model-step-{step}.pt, then the --log_dynamics
    copy in dynamics/), else best/latest, else highest step. None if nothing found.
    """
    if step is not None:
        for path in (os.path.join(ckpt_dir, f"model-step-{step}.pt"),
                     os.path.join(ckpt_dir, "dynamics", f"model-step-{step}.pt")):
            if os.path.exists(path):
                return path
        return None
    for name in preferred:
        path = os.path.join(ckpt_dir, name)
        if os.path.exists(path):
            return path
    ckpts = glob.glob(os.path.join(ckpt_dir, "model-step-*.pt"))
    if ckpts:
        return max(ckpts, key=lambda x: int(re.search(r"model-step-(\d+)", x).group(1)))
    return None


def is_run_complete(task, configkey, seed, root=CHECKPOINT_ROOT):
    """A run is trained once experiment.py has written its final model_latest.pt (evaluation may still be missing)."""
    return os.path.exists(os.path.join(checkpoint_dir(task, configkey, seed, root), FINAL_CHECKPOINT))


def discover_seeds(task=None, configkey=None, root=CHECKPOINT_ROOT):
    """Seeds that have a checkpoint directory (optionally filtered by task/config)."""
    pattern = os.path.join(root, task or "*", configkey or "*", "seed*")
    seeds = {parse_seed_tag(os.path.basename(p)) for p in glob.glob(pattern) if os.path.isdir(p)}
    return sorted(s for s in seeds if s is not None)


# --- Results ---

def results_dir(seed=DEFAULT_SEED, root=RESULTS_ROOT):
    """Results root for one seed. seed=None gives the legacy (unseeded) root."""
    return root if seed is None else os.path.join(root, seed_tag(seed))


def resolve_results_dir(seed=DEFAULT_SEED, root=RESULTS_ROOT):
    """Seeded results dir if it exists; for the default seed fall back to legacy results/ contents."""
    seeded = results_dir(seed, root)
    if os.path.isdir(seeded):
        return seeded
    if seed == DEFAULT_SEED and any(os.path.isdir(os.path.join(root, d)) for d in ("evaluation", "logs")):
        return root
    return seeded


def training_log_path(task, configkey, seed=DEFAULT_SEED, infinite=False, root=RESULTS_ROOT):
    return os.path.join(results_dir(seed, root), "logs", task, configkey,
                        f"training_log{'_infinite' if infinite else ''}.json")


def dynamics_log_path(task, configkey, seed=DEFAULT_SEED, root=RESULTS_ROOT):
    """Training-dynamics log (induction / previous-token scores and k-shot ICL over steps)."""
    return os.path.join(results_dir(seed, root), "logs", task, configkey, "dynamics_log.json")


def load_dynamics_log(path):
    """Returns the dynamics log dict ({"meta", "records", "complete"?}) or None if missing / unreadable."""
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def dynamics_log_finished(data):
    """
    True if a dynamics log covers its whole run. fit() sets "complete" after the closing record; logs
    without the flag count as finished if their last record reaches meta["steps"].
    An interrupted log (training killed mid-run) is not finished.
    """
    if not data:
        return False
    if "complete" in data:
        return bool(data["complete"])
    records, steps = data.get("records") or [], (data.get("meta") or {}).get("steps")
    return bool(records) and steps is not None and records[-1].get("step", -1) >= steps


def is_dynamics_complete(task, configkey, seed, results_root=RESULTS_ROOT, checkpoint_root=CHECKPOINT_ROOT):
    """A --log_dynamics run is complete once its final checkpoint exists and its dynamics log covers the whole run."""
    return is_run_complete(task, configkey, seed, root=checkpoint_root) and \
        dynamics_log_finished(load_dynamics_log(dynamics_log_path(task, configkey, seed, root=results_root)))


def suite_path(task, seed=DEFAULT_SEED, root=RESULTS_ROOT):
    return os.path.join(results_dir(seed, root), "evaluation", f"suite_{task}.json")


def is_run_evaluated(task, configkey, seed, results_root=RESULTS_ROOT):
    """True once run_suite has stored this config in results/seed{N}/evaluation/suite_{task}.json."""
    try:
        with open(suite_path(task, seed, results_root), "r") as f:
            return isinstance(json.load(f).get(configkey), dict)
    except (OSError, ValueError, AttributeError):
        return False


def interp_dir(seed=DEFAULT_SEED, root=RESULTS_ROOT):
    """Where the causal-interpretability scripts write their JSON reports and plots for one seed."""
    return os.path.join(results_dir(seed, root), "interpretability")


# --- Metadata ---

def get_git_info(repo_root=REPO_ROOT):
    """Commit hash and dirty flag of the source tree, or None values if git is unavailable.
    Tracked files under results/ are outputs that runs rewrite, so they don't count as dirty."""
    info = {"git_commit": None, "git_dirty": None}
    try:
        info["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"], cwd=repo_root,
            capture_output=True, text=True, timeout=10, check=True
        ).stdout
        info["git_dirty"] = bool(status.strip())
    except Exception:
        pass
    return info


def _json_safe(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    return str(v)


def build_run_meta(seed, configkey=None, task=None, flags=None, **extra):
    """Metadata block written into every result JSON so each number can be traced to its run."""
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    meta = {
        "seed": seed,
        "config": configkey,
        "task": task,
        **get_git_info(),
        "torch_version": torch_version,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if flags is not None:
        meta["flags"] = _json_safe(vars(flags) if hasattr(flags, "__dict__") else flags)
    meta.update(_json_safe(extra))
    return meta


def write_json_atomic(path, data):
    """json.dump to a temp file next to path, then os.replace it over path: a reader never sees a
    half-written file (run_sweep reads other seeds' training logs while their runs rewrite them)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def load_training_log(path, attempts=5):
    """
    Returns (meta, metrics). Handles the new {"meta", "metrics"} format and legacy bare lists.
    On the Windows-mounted results dir a read that overlaps a rewrite can still fail for a moment
    (ENOENT or ENODATA during os.replace, or a truncated file from code before write_json_atomic),
    so a failed read is retried; the last attempt's error is raised.
    """
    for attempt in range(attempts):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            break
        except (OSError, ValueError):
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)
    if isinstance(data, list):
        return {}, data
    return data.get("meta", {}) or {}, data.get("metrics", []) or []


# --- Model loading ---

def load_run_model(task, configkey, seed=DEFAULT_SEED, device="cpu", checkpoint=None, step=None, root=CHECKPOINT_ROOT):
    """
    Builds the TinyTransformer of a (task, config, seed) run and loads its checkpoint
    (explicit path, a model-step-{step}.pt, or best/latest via find_checkpoint).
    RoPE vs learned positions is inferred from the state dict. Returns (model, checkpoint_path); raises FileNotFoundError.
    """
    import torch
    from src.model.tiny_transformer import TinyTransformer
    from src.configs.model_configs import config
    from src.utils import get_task_vocab

    path = checkpoint or find_checkpoint(resolve_checkpoint_dir(task, configkey, seed, root), step=step)
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"No checkpoint for {configkey} on {task} (seed {seed}, step {step}).")
    state = torch.load(path, map_location=device)
    cfg = config(configkey)
    stoi, itos = get_task_vocab(task)
    model = TinyTransformer(
        vocab_size=len(stoi), dim=cfg['dim'], depth=cfg['depth'], n_heads=cfg['n_heads'],
        stoi=stoi, itos=itos, configkey=configkey, mlp_dim=cfg['mlp_dim'],
        dropout=cfg.get('dropout', 0.1), max_len=cfg.get('max_len', 256), use_rope="pos_emb" not in state,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, path
