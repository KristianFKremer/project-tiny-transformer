"""
One command to run a named multi-seed sweep of experiment.py.

    python scripts/run_sweep.py                                  # scaling sweep: 9 configs x 3 tasks x seeds 0-4
    python scripts/run_sweep.py --dry_run                        # print the plan (and which runs are already done)
    python scripts/run_sweep.py --seeds 0 1 --tasks mapping      # subset of the sweep
    python scripts/run_sweep.py --steps 30 --no_eval             # unknown flags are passed through to experiment.py

Each (seed, config, task) is one experiment.py process. A run counts as done once its final
checkpoint (checkpoints/{task}/{config}/seed{N}/model_latest.pt) exists AND its config is in
results/seed{N}/evaluation/suite_{task}.json (unless --no_eval is passed through); dynamics runs
also need a dynamics log that covers the whole run. Done runs are skipped, so an interrupted sweep
can simply be re-launched: a run that was trained but not evaluated is re-run, which resumes at its
final step and only evaluates, and an interrupted run resumes from its last checkpoint (exactly, via
the saved training state, see TinyTransformer.fit). Progress is recorded in results/sweeps/{sweep}.json.

Probe sweeps (an entry with "probe_steps", e.g. scaling_lr_probe) train in two phases. First every LR
of the grid runs to step probe_steps under the full run's LR schedule (experiment.py --pause_at_step)
and pauses there with an exact-resume checkpoint. Then, per task and base config, the LR with the best
validation at that step, pooled over all of the sweep's seeds (aggregate_seeds.rank_lrs), is trained
to the end; that resumed run is identical to an uninterrupted one. The other LRs stay paused. Runs
that are already past probe_steps (e.g. full scaling_lr runs: same config names) count as probed. A
sweep run on a subset of the seeds stops after its probes until the other seeds are probed too; run
it again then, to continue the chosen LRs.

Registered sweeps: scaling (the original tt-* configs), scaling_lr (the same configs on a fixed LR
grid instead of the LR finder), scaling_lr_probe (that grid plus 1e-2, probed for 3000 steps),
width (depth 3, dim 8 -> 128), depth (dim 64, depth 1 -> 8), width_lr_probe / depth_lr_probe (the
same configs with the LR probe instead of a fixed LR) and dynamics (configs around the ICL threshold trained with
--log_dynamics, then plotted by scripts/plot_dynamics.py); `--list` shows them. New sweeps are added by registering an
entry in SWEEPS. At the end the per-seed results are aggregated (mean ± std, emergence
thresholds) by scripts/aggregate_seeds.py --sweep NAME, which can also be run on its own.
"""
import os
import sys
# Add project root to sys.path for robust imports
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(REPO_ROOT)

import argparse
import itertools
import json
import shlex
import subprocess
import time
from dataclasses import dataclass, asdict

from src.runs import CHECKPOINT_ROOT, RESULTS_ROOT, is_run_complete, is_dynamics_complete, is_run_evaluated, build_run_meta
from src.configs.model_configs import (WIDTH_SWEEP_CONFIGS, DEPTH_SWEEP_CONFIGS, SCALING_LR_GRID, SCALING_LR_EXTRA,
                                       SCALING_LR_PROBE_GRID, SCALING_LR_PROBE_EXTRA, CONTROLLED_LR_PROBE_EXTRA,
                                       lr_configkey, split_lr_configkey)
from aggregate_seeds import validation_at, rank_lrs, selected_lr_configs

SCALING_CONFIGS = ['tt-2k', 'tt-5k', 'tt-9k', 'tt-14k', 'tt-26k', 'tt-92k', 'tt-141k', 'tt-808k', 'tt-3M']

# Registry of named sweeps. Each entry: configs x tasks x seeds, plus extra experiment.py flags.
SWEEPS = {
    "scaling": {
        "description": "9-config parameter-scaling sweep (depth/width/heads vary together) on mapping, decoding, addition.",
        "configs": SCALING_CONFIGS,
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": [],
    },
    # The scaling configs at each LR of a fixed grid instead of the LR finder (tt-14k-lr1e-3, ...; see
    # SCALING_LR_GRID, plus SCALING_LR_EXTRA). aggregate_seeds.py picks one LR per config on validation data.
    "scaling_lr": {
        "description": "Scaling configs x fixed LR grid (3e-4, 1e-3, 3e-3; 1e-2 too for tt-2k ... tt-92k), best LR per config chosen on validation, on mapping, decoding, addition.",
        "configs": [lr_configkey(c, lr) for c in SCALING_CONFIGS for lr in SCALING_LR_GRID + SCALING_LR_EXTRA.get(c, [])],
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": [],
    },
    # The same configs, but every LR only trains its first probe_steps steps; per config the best LR on
    # validation at that step is trained to the end (see the module docstring). About half the steps of
    # the full grid; on decoding a 3000-step probe picked the full grid's LR for 5 of 9 configs.
    "scaling_lr_probe": {
        "description": "Scaling configs x LR grid (3e-4 ... 1e-2; 3e-2 too for tt-2k ... tt-26k) probed for 3000 steps, only the best LR per config (on validation) trained to the end, on mapping, decoding, addition.",
        "configs": [lr_configkey(c, lr) for c in SCALING_CONFIGS for lr in SCALING_LR_PROBE_GRID + SCALING_LR_PROBE_EXTRA.get(c, [])],
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": [],
        "probe_steps": 3000,
    },
    # Controlled sweeps: one architectural factor varies, everything else (heads, mlp ratio,
    # batch, steps, dropout, LR) is fixed. --no_lr_finder keeps the LR identical across runs.
    "width": {
        "description": "Width sweep at fixed depth 3 (dim 8 -> 128), fixed LR, on mapping, decoding, addition.",
        "configs": WIDTH_SWEEP_CONFIGS,
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": ["--no_lr_finder"],
    },
    "depth": {
        "description": "Depth sweep at fixed width 64 (depth 1 -> 8), fixed LR, on mapping, decoding, addition.",
        "configs": DEPTH_SWEEP_CONFIGS,
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": ["--no_lr_finder"],
    },
    # The width / depth configs with the LR probe of scaling_lr_probe instead of the fixed 3e-3, so that
    # each config is compared at its own best LR (CONTROLLED_LR_PROBE_EXTRA). tt-w64-d3-lr* is in both
    # sweeps and trained once.
    "width_lr_probe": {
        "description": "Width sweep (depth 3, dim 8 -> 128) x LR grid (3e-4 ... 1e-2; 3e-2 too for dim 8-32) probed for 3000 steps, only the best LR per config trained to the end, on mapping, decoding, addition.",
        "configs": [lr_configkey(c, lr) for c in WIDTH_SWEEP_CONFIGS for lr in SCALING_LR_PROBE_GRID + CONTROLLED_LR_PROBE_EXTRA.get(c, [])],
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": [],
        "probe_steps": 3000,
    },
    "depth_lr_probe": {
        "description": "Depth sweep (dim 64, depth 1 -> 8) x LR grid (3e-4 ... 1e-2) probed for 3000 steps, only the best LR per config trained to the end, on mapping, decoding, addition.",
        "configs": [lr_configkey(c, lr) for c in DEPTH_SWEEP_CONFIGS for lr in SCALING_LR_PROBE_GRID + CONTROLLED_LR_PROBE_EXTRA.get(c, [])],
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": [],
        "probe_steps": 3000,
    },
    # The same LR grids with every LR trained to the end (no probe), so the LR is chosen on the final
    # validation. On decoding the 3000-step probe missed that choice for tt-w64-d5 and tt-w64-d8.
    # Same config names as the probe sweeps: runs finished there count as done here.
    "width_lr": {
        "description": "Width sweep (depth 3, dim 8 -> 128) x LR grid (3e-4 ... 1e-2; 3e-2 too for dim 8-32), every LR trained to the end, best LR per config chosen on final validation.",
        "configs": [lr_configkey(c, lr) for c in WIDTH_SWEEP_CONFIGS for lr in SCALING_LR_PROBE_GRID + CONTROLLED_LR_PROBE_EXTRA.get(c, [])],
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": [],
    },
    "depth_lr": {
        "description": "Depth sweep (dim 64, depth 1 -> 8) x LR grid (3e-4 ... 1e-2), every LR trained to the end, best LR per config chosen on final validation.",
        "configs": [lr_configkey(c, lr) for c in DEPTH_SWEEP_CONFIGS for lr in SCALING_LR_PROBE_GRID + CONTROLLED_LR_PROBE_EXTRA.get(c, [])],
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": [],
    },
    # Training dynamics around the threshold: induction / previous-token scores and 0-5-shot ICL over
    # log-spaced steps (phase change, transient ICL). Shares checkpoints with the sweeps above; a run that is
    # already trained but has no dynamics log is retrained from step 0 (the same run, see experiment.py).
    "dynamics": {
        "description": "Training dynamics (--log_dynamics) for configs around the ICL threshold, incl. depth 1 vs 2 at width 64.",
        "configs": ['tt-5k', 'tt-9k', 'tt-14k', 'tt-w64-d1', 'tt-w64-d2'],
        "tasks": ['mapping', 'decoding', 'addition'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": ["--log_dynamics"],
        "complete": "dynamics",
    },
    # The decoding runs of scaling_lr_probe at their chosen LR, retrained from step 0 with dynamics logged
    # every 500 steps plus the log-spaced steps: answer sources (copying vs key matching) and answer
    # attention over training. --no_eval: the retrained run is the same run, its evaluation is already done.
    "dynamics_lr": {
        "description": "Training dynamics incl. answer sources and answer attention for the decoding runs at the LR scaling_lr_probe chose.",
        "configs": selected_lr_configs("scaling_lr_probe", "decoding", os.path.join(REPO_ROOT, RESULTS_ROOT)),
        "tasks": ['decoding'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": ["--log_dynamics", "--dynamics_interval", "500", "--dynamics_samples", "100", "--no_eval"],
        "complete": "dynamics",
        "aggregate": False,
    },
    # The same for mapping (Q4 beyond decoding). Answer attention is not defined there (the query x is not
    # in the context), so the log has accuracy, log p, answer sources and the induction score.
    "dynamics_lr_mapping": {
        "description": "Training dynamics incl. answer sources for the mapping runs at the LR scaling_lr_probe chose.",
        "configs": selected_lr_configs("scaling_lr_probe", "mapping", os.path.join(REPO_ROOT, RESULTS_ROOT)),
        "tasks": ['mapping'],
        "seeds": [0, 1, 2, 3, 4],
        "train_args": ["--log_dynamics", "--dynamics_interval", "500", "--dynamics_samples", "100", "--no_eval"],
        "complete": "dynamics",
        "aggregate": False,
    },
}

# Flags run_sweep sets itself; passing them through would conflict with the plan.
RESERVED_FLAGS = {"--configs", "--tasks", "--seed", "--seeds"}


@dataclass
class Run:
    seed: int
    config: str
    task: str
    done: bool = False
    trained: bool = False   # final checkpoint exists (a trained-but-unevaluated run only needs evaluation)


def build_plan(sweep, configs=None, tasks=None, seeds=None, checkpoint_root=None, train_args=None):
    """All runs of a sweep, seed-major so a complete sweep for seed 0 lands before seed 1 starts."""
    spec = SWEEPS[sweep]
    needs_eval = "--no_eval" not in (train_args if train_args is not None else spec["train_args"])
    checkpoint_root = checkpoint_root or os.path.join(REPO_ROOT, CHECKPOINT_ROOT)
    results_root = os.path.join(os.path.dirname(checkpoint_root), RESULTS_ROOT)
    plan = []
    for seed, configkey, task in itertools.product(
        seeds if seeds is not None else spec["seeds"],
        configs or spec["configs"],
        tasks or spec["tasks"],
    ):
        plan.append(Run(seed, configkey, task,
                        done=run_done(spec, task, configkey, seed, checkpoint_root, results_root, needs_eval),
                        trained=is_run_complete(task, configkey, seed, root=checkpoint_root)))
    return plan


def run_done(spec, task, configkey, seed, checkpoint_root, results_root, needs_eval=True):
    """Trained (and, for dynamics sweeps, a finished dynamics log) and, unless --no_eval, evaluated."""
    if spec.get("complete") == "dynamics":
        trained = is_dynamics_complete(task, configkey, seed, results_root=results_root, checkpoint_root=checkpoint_root)
    else:
        trained = is_run_complete(task, configkey, seed, root=checkpoint_root)
    return trained and (not needs_eval or is_run_evaluated(task, configkey, seed, results_root=results_root))


def probe_reached(task, configkey, seed, step, results_root):
    """The run's validation at `step` is in its training log (paused there, or trained past it)."""
    return validation_at(task, configkey, seed, step, results_root)[0] is not None


def probe_choice(spec, task, lr_configs, results_root):
    """
    Probe sweeps: the config of one (task, base config) that is trained to the end, i.e. the LR that
    aggregate_seeds.rank_lrs picks on the validation at probe_steps over all of the sweep's seeds, or
    None while any of those probes is missing. lr_configs: {lr: configkey}.
    """
    step, seeds = spec["probe_steps"], spec["seeds"]
    if not all(probe_reached(task, c, s, step, results_root) for c in lr_configs.values() for s in seeds):
        return None
    best, _ = rank_lrs(task, {lr: [(s, c) for s in seeds] for lr, c in lr_configs.items()}, results_root, step)
    return lr_configs[best]


def build_command(run, python, train_args):
    return [
        python, "experiment.py",
        "--configs", run.config, "--tasks", run.task, "--seed", str(run.seed),
        "--no_viz",  # plots are generated once per seed at the end of the sweep
        *train_args,
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Run a named multi-seed sweep. Unknown flags are passed through to experiment.py.",
        allow_abbrev=False,
    )
    parser.add_argument("--sweep", type=str, default="scaling", choices=sorted(SWEEPS.keys()), help="Named sweep to run.")
    parser.add_argument("--configs", type=str, nargs="+", default=None, help="Override the sweep's configs.")
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="Override the sweep's tasks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override the sweep's seeds.")
    parser.add_argument("--dry_run", action="store_true", help="Print the plan and commands without running anything.")
    parser.add_argument("--list", action="store_true", help="List registered sweeps and exit.")
    parser.add_argument("--stop_on_error", action="store_true", help="Abort the sweep at the first failed run.")
    parser.add_argument("--no_plots", action="store_true", help="Skip the per-seed plotting at the end.")
    parser.add_argument("--python", type=str, default=sys.executable, help="Interpreter used for experiment.py.")
    args, passthrough = parser.parse_known_args()

    if args.list:
        for name, spec in SWEEPS.items():
            n = len(spec["configs"]) * len(spec["tasks"]) * len(spec["seeds"])
            print(f"{name:12s} {n:4d} runs  {spec['description']}")
        return

    reserved = [a for a in passthrough if a.split("=")[0] in RESERVED_FLAGS]
    if reserved:
        parser.error(f"{reserved} are set by the sweep; use run_sweep's --configs/--tasks/--seeds instead.")

    spec = SWEEPS[args.sweep]
    train_args = list(spec["train_args"]) + passthrough
    plan = build_plan(args.sweep, args.configs, args.tasks, args.seeds, train_args=train_args)
    needs_eval = "--no_eval" not in train_args
    checkpoint_root, results_root = os.path.join(REPO_ROOT, CHECKPOINT_ROOT), os.path.join(REPO_ROOT, RESULTS_ROOT)
    probe_steps = spec.get("probe_steps")
    if probe_steps:
        if any(split_lr_configkey(r.config)[1] is None for r in plan):
            parser.error(f"Probe sweep '{args.sweep}' needs LR-grid configs ({{base}}-lr{{lr}}).")
        probe_args = train_args + ["--pause_at_step", str(probe_steps)]
        to_probe = {i for i, r in enumerate(plan)
                    if not r.trained and not probe_reached(r.task, r.config, r.seed, probe_steps, results_root)}
        groups = {}   # (task, base config) -> {lr: config}
        for r in plan:
            base, lr = split_lr_configkey(r.config)
            groups.setdefault((r.task, base), {})[lr] = r.config
        print(f"Probe sweep '{args.sweep}': {len(plan)} runs, {len(plan) - len(to_probe)} already at step {probe_steps}, "
              f"{len(to_probe)} to probe; per config only the best LR is trained to the end.")
    else:
        todo = [r for r in plan if not r.done]
        print(f"Sweep '{args.sweep}': {len(plan)} runs, {len(plan) - len(todo)} already complete, {len(todo)} to run.")
    if train_args:
        print(f"Extra experiment.py flags: {' '.join(train_args)}")

    if args.dry_run:
        for i, r in enumerate(plan):
            if probe_steps:
                status = "done" if r.done else ("probe" if i in to_probe else "probed")
                cmd = build_command(r, 'python', probe_args if i in to_probe else train_args)
            else:
                status = "done" if r.done else ("eval" if r.trained and spec.get("complete") != "dynamics" else "todo")
                cmd = build_command(r, 'python', train_args)
            print(f"  [{status}] seed={r.seed:<3d} {r.config:8s} {r.task:10s} $ {shlex.join(cmd)}")
        if probe_steps:
            for (task, base), lr_configs in groups.items():
                choice = probe_choice(spec, task, lr_configs, results_root)
                print(f"  {task} {base}: " + (f"continue {choice}" if choice else f"waiting for the probes of seeds {spec['seeds']}"))
        return

    # Progress record (committed with the results so the sweep that produced them is known)
    record_path = os.path.join(REPO_ROOT, RESULTS_ROOT, "sweeps", f"{args.sweep}.json")
    os.makedirs(os.path.dirname(record_path), exist_ok=True)
    # Merge into an existing record so running a subset doesn't drop earlier runs' status
    previous = {}
    if os.path.exists(record_path):
        try:
            with open(record_path) as f:
                previous = {(e["seed"], e["config"], e["task"]): e for e in json.load(f).get("runs", [])}
        except Exception:
            previous = {}
    initial = lambda i, r: "skipped" if r.done else ("probed" if probe_steps and i not in to_probe else "pending")
    current = {(r.seed, r.config, r.task): asdict(r) | {"status": initial(i, r)} for i, r in enumerate(plan)}
    record = {
        "meta": build_run_meta(None, sweep=args.sweep, train_args=train_args, argv=sys.argv[1:]),
        "runs": list({**previous, **current}.values()),
    }

    def save_record():
        with open(record_path, "w") as f:
            json.dump(record, f, indent=2)
    save_record()

    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    failures = []

    def execute(indices, run_args, is_ok, ok_status="ok"):
        """Runs plan[i] for i in indices; is_ok(run) checks the outputs. False if stopped at an error."""
        for i in indices:
            r = plan[i]
            cmd = build_command(r, args.python, run_args)
            print(f"\n=== [{i + 1}/{len(plan)}] seed={r.seed} {r.config} {r.task} ===\n$ {shlex.join(cmd)}", flush=True)
            t0 = time.time()
            code = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
            ok = code == 0 and is_ok(r)
            current[(r.seed, r.config, r.task)].update(status=ok_status if ok else "failed", returncode=code, seconds=round(time.time() - t0, 1))
            save_record()
            if not ok:
                failures.append(r)
                print(f"  Run failed (exit code {code}).")
                if args.stop_on_error:
                    return False
        return True

    # Also check the outputs: a run only counts as ok once it is trained and (unless --no_eval) evaluated
    finished = lambda r: run_done(spec, r.task, r.config, r.seed, checkpoint_root, results_root, needs_eval)
    if not probe_steps:
        execute([i for i, r in enumerate(plan) if not r.done], train_args, finished)
    else:
        # Phase 1: every LR to probe_steps; phase 2: the LR chosen on all seeds' probes to the end
        probed = lambda r: probe_reached(r.task, r.config, r.seed, probe_steps, results_root)
        if execute(sorted(to_probe), probe_args, probed, ok_status="probed"):
            choices = {key: probe_choice(spec, key[0], lr_configs, results_root) for key, lr_configs in groups.items()}
            record["probe_choices"] = [{"task": t, "config": b, "step": probe_steps, "chosen": c} for (t, b), c in choices.items()]
            save_record()
            waiting = [f"{t}/{b}" for (t, b), c in choices.items() if c is None]
            if waiting:
                print(f"\nNot all of seeds {spec['seeds']} are probed yet for {', '.join(waiting)}: "
                      f"run the sweep again once they are, to continue the chosen LRs.")
            execute([i for i, r in enumerate(plan) if not r.done and choices[(r.task, split_lr_configkey(r.config)[0])] == r.config],
                    train_args, finished)

    if not args.no_plots and "--no_viz" not in passthrough:
        for seed in sorted({r.seed for r in plan}):
            print(f"\n--- Plotting seed {seed} ---", flush=True)
            subprocess.run([args.python, "src/plots/visualize.py", "--all", "--seed", str(seed)], cwd=REPO_ROOT, env=env)
            subprocess.run([args.python, "scripts/plot_global_scaling.py", "--seed", str(seed)], cwd=REPO_ROOT, env=env)

    # Mean ± spread across seeds, emergence thresholds and error-bar plots for the whole sweep
    if spec.get("aggregate", True):
        agg_cmd = [args.python, "scripts/aggregate_seeds.py", "--sweep", args.sweep]
        for flag, val in (("--configs", args.configs), ("--tasks", args.tasks), ("--seeds", args.seeds)):
            if val:
                agg_cmd += [flag, *map(str, val)]
        if args.no_plots or "--no_viz" in passthrough:
            agg_cmd.append("--no_plots")
        print(f"\n--- Aggregating seeds ---\n$ {shlex.join(agg_cmd)}", flush=True)
        subprocess.run(agg_cmd, cwd=REPO_ROOT, env=env)

    if "--log_dynamics" in train_args:
        # Dynamics over steps, mean ± std across seeds, phase-change onset and transient-ICL flags
        dyn_name = args.sweep if args.sweep.startswith("dynamics") else f"dynamics_{args.sweep}"
        dyn_cmd = [args.python, "scripts/plot_dynamics.py", "--name", dyn_name,
                   "--configs", *(args.configs or spec["configs"]), "--tasks", *(args.tasks or spec["tasks"]),
                   "--seeds", *map(str, args.seeds if args.seeds is not None else spec["seeds"])]
        if args.no_plots or "--no_viz" in passthrough:
            dyn_cmd.append("--no_plots")
        print(f"\n--- Training dynamics ---\n$ {shlex.join(dyn_cmd)}", flush=True)
        subprocess.run(dyn_cmd, cwd=REPO_ROOT, env=env)

    print(f"\nSweep '{args.sweep}' finished: {len(failures)} failed. Record: {record_path}")
    if failures:
        for r in failures: print(f"  failed: seed={r.seed} {r.config} {r.task}")
        sys.exit(1)


if __name__ == "__main__":
    main()
