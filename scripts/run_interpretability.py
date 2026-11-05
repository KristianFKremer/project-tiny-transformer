"""
One command to run the causal-interpretability analyses on every trained run of a sweep:
per-head ablation (zero and mean), activation patching and the induction-circuit report.

    python scripts/run_interpretability.py --sweep scaling              # all configs x tasks x seeds of the sweep
    python scripts/run_interpretability.py --sweep depth --seeds 0 --tasks decoding --dry_run
    python scripts/run_interpretability.py --sweep width --analyses circuit patching --n_samples 50

Runs whose checkpoint is missing are skipped by the analysis scripts. Outputs land in
results/seed{N}/interpretability/{ablation,patching,circuit}/ (see each script). At the end the
per-seed reports are summarised across seeds by scripts/aggregate_interp.py
(results/aggregate/{sweep}_interp.json/.csv: causal-effect sizes as mean ± std, how often the most
causal head is also the top induction head, causal-check pass rate).
"""
import os
import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(REPO_ROOT)

import argparse
import shlex
import subprocess

from run_sweep import SWEEPS

ANALYSES = ("ablation", "patching", "circuit")


def build_commands(python, configs, tasks, seed, analyses, modes, n_samples=None, n_pairs=None, no_plots=False):
    common = ["--configs", *configs, "--tasks", *tasks, "--seed", str(seed)] + (["--no_plots"] if no_plots else [])
    cmds = []
    if "ablation" in analyses:
        for mode in modes:
            cmds.append([python, "scripts/ablate_heads.py", *common, "--mode", mode] + (["--n_samples", str(n_samples)] if n_samples else []))
    if "patching" in analyses:
        cmds.append([python, "scripts/activation_patching.py", *common] + (["--n_pairs", str(n_pairs)] if n_pairs else []))
    if "circuit" in analyses:
        for mode in modes:
            cmds.append([python, "scripts/induction_circuit.py", *common, "--mode", mode])
    return cmds


def main():
    parser = argparse.ArgumentParser(description="Run head ablation, activation patching and the induction-circuit report for a sweep.")
    parser.add_argument("--sweep", type=str, default="scaling", choices=sorted(SWEEPS.keys()), help="Sweep whose runs to analyse.")
    parser.add_argument("--configs", type=str, nargs="+", default=None, help="Override the sweep's configs.")
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="Override the sweep's tasks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override the sweep's seeds.")
    parser.add_argument("--analyses", type=str, nargs="+", default=list(ANALYSES), choices=ANALYSES, help="Analyses to run.")
    parser.add_argument("--modes", type=str, nargs="+", default=["zero", "mean"], choices=["zero", "mean"], help="Ablation modes.")
    parser.add_argument("--n_samples", type=int, default=None, help="Prompts per k-shot set for ablation (script default if omitted).")
    parser.add_argument("--n_pairs", type=int, default=None, help="Clean/corrupted pairs for patching (script default if omitted).")
    parser.add_argument("--no_plots", action="store_true", help="Skip plots.")
    parser.add_argument("--dry_run", action="store_true", help="Print the commands without running them.")
    parser.add_argument("--python", type=str, default=sys.executable, help="Interpreter for the analysis scripts.")
    args = parser.parse_args()

    spec = SWEEPS[args.sweep]
    configs, tasks = args.configs or spec["configs"], args.tasks or spec["tasks"]
    seeds = args.seeds if args.seeds is not None else spec["seeds"]
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    failed = 0
    for seed in seeds:
        for cmd in build_commands(args.python, configs, tasks, seed, args.analyses, args.modes, args.n_samples, args.n_pairs, args.no_plots):
            print(f"$ {shlex.join(cmd)}", flush=True)
            if not args.dry_run:
                failed += subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode != 0
    # Cross-seed summary of the per-seed reports
    agg_cmd = [args.python, "scripts/aggregate_interp.py", "--sweep", args.sweep,
               "--configs", *configs, "--tasks", *tasks, "--seeds", *map(str, seeds)]
    print(f"$ {shlex.join(agg_cmd)}", flush=True)
    if not args.dry_run:
        subprocess.run(agg_cmd, cwd=REPO_ROOT, env=env)
    if failed:
        print(f"{failed} analysis command(s) failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
