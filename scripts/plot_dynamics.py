"""
Plots training dynamics logged by experiment.py --log_dynamics, aggregated over seeds (mean ± std bands):
k-shot ICL accuracy and log p(answer) (k = 0..5), and the max induction / previous-token scores over steps.

Also locates the phase change (step where the induction score / ICL accuracy reach half their rise) and flags
transient ICL (Singh et al. 2023): ICL accuracy peaks and later declines by more than --tolerance while
training continues - per seed and on the seed mean.

    python scripts/plot_dynamics.py --tasks decoding --configs tt-9k tt-14k --seeds 0 1 2 3 4

Reads results/seed{N}/logs/{task}/{config}/dynamics_log.json. Writes plots to
results/plots/dynamics/{task}_{config}.png and a summary to results/aggregate/{name}.json.
"""
import os
import sys
# Add project root to sys.path for robust imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import glob
import json
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.circuits import detect_transient, onset_step, SHOTS
from src.plots.interp_plots import SHOT_COLORS, SHOT_MARKERS, INK, MUTED, save
from src.runs import RESULTS_ROOT, dynamics_log_path, parse_seed_tag, build_run_meta


def load_dynamics(task, configkey, seed, root=RESULTS_ROOT):
    path = dynamics_log_path(task, configkey, seed, root=root)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        recs = sorted(json.load(f).get("records", []), key=lambda r: r["step"])
    return recs or None


def series(recs, shots):
    """{name: (steps, values)} for every logged quantity."""
    steps = np.array([r["step"] for r in recs], dtype=float)
    out = {
        "induction_score": [r.get("induction_score") for r in recs],
        "prev_token_score": [r.get("prev_token_score") for r in recs],
        "icl_accuracy_mean": [r.get("icl_accuracy_mean") for r in recs],
    }
    for k in shots:
        out[f"acc_{k}"] = [r.get("icl", {}).get(str(k), {}).get("accuracy") for r in recs]
        out[f"logprob_{k}"] = [r.get("icl", {}).get(str(k), {}).get("answer_logprob") for r in recs]
    return {name: (steps, np.array([np.nan if v is None else v for v in vals], dtype=float)) for name, vals in out.items()}


def aggregate(per_seed, name):
    """Interpolates every seed onto the union of logged steps (NaN outside a seed's range) -> grid, mean, std, n."""
    grid = np.unique(np.concatenate([s[name][0] for s in per_seed.values()]))
    rows = []
    for s in per_seed.values():
        x, y = s[name]
        ok = ~np.isnan(y)
        row = np.full(len(grid), np.nan)
        if ok.sum() >= 1:
            inside = (grid >= x[ok].min()) & (grid <= x[ok].max())
            row[inside] = np.interp(grid[inside], x[ok], y[ok])
        rows.append(row)
    rows = np.array(rows)
    n = np.sum(~np.isnan(rows), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
        mean = np.nanmean(rows, axis=0)
        std = np.where(n >= 2, np.nanstd(rows, axis=0, ddof=1), 0.0) if rows.shape[0] >= 2 else np.zeros(len(grid))
    return grid, mean, np.nan_to_num(std), n


def plot_one(task, configkey, per_seed, shots, summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    x_of = lambda g: g + 1   # log axis: plot step + 1 so step 0 (initialisation) is shown

    def band(ax, name, color, marker, label, linestyle="-"):
        g, m, s, _ = aggregate(per_seed, name)
        ax.plot(x_of(g), m, color=color, linewidth=2, marker=marker, markersize=4, label=label, linestyle=linestyle)
        if len(per_seed) > 1:
            ax.fill_between(x_of(g), m - s, m + s, color=color, alpha=0.15, linewidth=0)

    for i, k in enumerate(shots):
        band(axes[0], f"acc_{k}", SHOT_COLORS[i % len(SHOT_COLORS)], SHOT_MARKERS[i % len(SHOT_MARKERS)], f"{k}-shot")
        band(axes[1], f"logprob_{k}", SHOT_COLORS[i % len(SHOT_COLORS)], SHOT_MARKERS[i % len(SHOT_MARKERS)], f"{k}-shot")
    band(axes[2], "induction_score", SHOT_COLORS[0], "o", "induction score (max head)")
    band(axes[2], "prev_token_score", SHOT_COLORS[1], "s", "previous-token score (max head)")

    onset = summary["mean_curve"]["induction_onset_step"]
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
        ax.set_xlabel("Training step + 1 (log)", color=MUTED)
        if onset is not None:
            ax.axvline(onset + 1, color=MUTED, linestyle="--", linewidth=1)
    # Mark the transient peak(s) of the mean ICL curve
    for k, t in summary["mean_curve"]["transient"].items():
        if t["transient"]:
            axes[0].annotate("transient", (t["peak_step"] + 1, t["peak"]), textcoords="offset points", xytext=(0, 8),
                             ha="center", fontsize=7, color=INK)
    axes[0].set_ylabel("Exact-match ICL accuracy", color=MUTED)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_title("ICL accuracy by k-shot", color=INK, fontsize=10)
    axes[1].set_ylabel("log p(correct answer) (nats)", color=MUTED)
    axes[1].set_title("Answer log-probability by k-shot", color=INK, fontsize=10)
    axes[2].set_ylabel("Attention score", color=MUTED)
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_title("Induction / previous-token heads" + (" (dashed: induction onset)" if onset is not None else ""), color=INK, fontsize=10)
    for ax in axes:
        ax.legend(frameon=False, fontsize=7)
    n_tr = summary["n_seeds_transient"]
    fig.suptitle(f"{configkey} | {task} | {len(per_seed)} seed(s), mean ± std | transient ICL in {n_tr}/{len(per_seed)} seeds "
                 f"(tolerance {summary['tolerance']})", fontsize=11)
    save(fig, path)


def summarize(per_seed, shots, tolerance, min_peak):
    icl_names = ["icl_accuracy_mean"] + [f"acc_{k}" for k in shots if k >= 1]
    seeds = {}
    for seed, s in per_seed.items():
        tr = {n: detect_transient(*s[n], tolerance=tolerance, min_peak=min_peak) for n in icl_names}
        seeds[str(seed)] = {
            "induction_onset_step": onset_step(*s["induction_score"]),
            "icl_onset_step": onset_step(*s["icl_accuracy_mean"]),
            "final_step": float(s["induction_score"][0][-1]),
            "transient": tr,
            "any_transient": any(t["transient"] for t in tr.values()),
        }
    mean_curve = {"transient": {}}
    for n in icl_names:
        g, m, _, _ = aggregate(per_seed, n)
        mean_curve["transient"][n] = detect_transient(g, m, tolerance=tolerance, min_peak=min_peak)
    g, m, _, _ = aggregate(per_seed, "induction_score")
    mean_curve["induction_onset_step"] = onset_step(g, m)
    g, m, _, _ = aggregate(per_seed, "icl_accuracy_mean")
    mean_curve["icl_onset_step"] = onset_step(g, m)
    onsets = [v["induction_onset_step"] for v in seeds.values() if v["induction_onset_step"] is not None]
    icl_onsets = [v["icl_onset_step"] for v in seeds.values() if v["icl_onset_step"] is not None]
    stat = lambda a: {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, "n": len(a)} if a else None
    return {
        "tolerance": tolerance, "min_peak": min_peak,
        "seeds": seeds, "mean_curve": mean_curve,
        "induction_onset_step": stat(onsets), "icl_onset_step": stat(icl_onsets),
        "n_seeds_transient": sum(v["any_transient"] for v in seeds.values()),
    }


def discover(root, tasks=None, configs=None):
    """(tasks, configs, seeds) that have dynamics logs."""
    found = glob.glob(os.path.join(root, "seed*", "logs", "*", "*", "dynamics_log.json"))
    t, c, s = set(), set(), set()
    for p in found:
        parts = p.split(os.sep)
        seed = parse_seed_tag(parts[-5])
        if seed is None:
            continue
        t.add(parts[-3]); c.add(parts[-2]); s.add(seed)
    return tasks or sorted(t), configs or sorted(c), sorted(s)


def main():
    parser = argparse.ArgumentParser(description="Plot training dynamics (ICL accuracy / log-prob, induction scores) over steps, mean ± std over seeds.")
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="Tasks (default: all with dynamics logs).")
    parser.add_argument("--configs", type=str, nargs="+", default=None, help="Configs (default: all with dynamics logs).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds (default: all with dynamics logs).")
    parser.add_argument("--shots", type=int, nargs="+", default=list(SHOTS), help="k-shot curves to plot.")
    parser.add_argument("--tolerance", type=float, default=0.1, help="Absolute accuracy decline after the peak that counts as transient ICL.")
    parser.add_argument("--min_peak", type=float, default=None, help="Ignore peaks below this accuracy (default: tolerance).")
    parser.add_argument("--results_root", type=str, default=RESULTS_ROOT, help="Root holding seed{N}/ result directories.")
    parser.add_argument("--plot_dir", type=str, default=None, help="Plot directory (default {results_root}/plots/dynamics).")
    parser.add_argument("--name", type=str, default="dynamics_summary", help="Summary file name (in {results_root}/aggregate/).")
    parser.add_argument("--no_plots", action="store_true", help="Only write the summary.")
    args = parser.parse_args()

    tasks, configs, seeds = discover(args.results_root, args.tasks, args.configs)
    seeds = args.seeds or seeds
    plot_dir = args.plot_dir or os.path.join(args.results_root, "plots", "dynamics")
    summary = {"meta": build_run_meta(None, flags=args, seeds=seeds), "runs": {}}
    for task in tasks:
        for configkey in configs:
            per_seed = {}
            for seed in seeds:
                recs = load_dynamics(task, configkey, seed, root=args.results_root)
                if recs:
                    per_seed[seed] = series(recs, args.shots)
            if not per_seed:
                continue
            s = summarize(per_seed, args.shots, args.tolerance, args.min_peak)
            summary["runs"][f"{task}/{configkey}"] = {"task": task, "config": configkey, "seeds_found": sorted(per_seed), **s}
            ind = s["induction_onset_step"]
            ind_txt = "n/a" if ind is None else f"{ind['mean']:.0f} ± {ind['std']:.0f}"
            print(f"{configkey:10s} {task:10s} seeds {sorted(per_seed)} | induction onset {ind_txt} "
                  f"| transient ICL in {s['n_seeds_transient']}/{len(per_seed)} seeds")
            if not args.no_plots:
                plot_one(task, configkey, per_seed, args.shots, s, os.path.join(plot_dir, f"{task}_{configkey}.png"))
    if not summary["runs"]:
        print("No dynamics logs found (train with experiment.py --log_dynamics).")
        return
    out = os.path.join(args.results_root, "aggregate", f"{args.name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved dynamics summary: {out}")


if __name__ == "__main__":
    main()
