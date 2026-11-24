"""
Aggregate per-seed evaluation results of a sweep into mean ± spread tables, emergence
thresholds and error-bar plots.

    python scripts/aggregate_seeds.py --sweep width                 # seeds/configs/tasks from run_sweep.SWEEPS
    python scripts/aggregate_seeds.py --sweep scaling --threshold 0.8
    python scripts/aggregate_seeds.py --configs tt-2k tt-5k --tasks mapping --seeds 0 1 --name custom

Reads results/seed{N}/evaluation/suite_{task}.json (written by src/evaluation/suite.py) and writes
    results/aggregate/{name}_table.csv / .json     mean, std, min, max, n per config/task/k-shot
    results/aggregate/{name}_thresholds.csv        emergence threshold per task/k-shot/axis (across seeds)
    results/plots/aggregate/{name}_{task}_{axis}.png

LR-grid sweeps (configs named {base}-lr{lr}, e.g. scaling_lr): one LR per task and config is kept,
chosen on validation data (see select_lrs), and reported under the base config name. The choice is
in {name}_lr_selection.csv, every LR's numbers in {name}_by_lr_table.csv. Probe sweeps (probe_steps
in run_sweep.SWEEPS, e.g. scaling_lr_probe) choose on the validation at that step, as run_sweep did;
--select_step N does the same for any LR-grid sweep (what an N-step probe would have picked).

Metrics: accuracy = exact match in % (as stored in the suite JSON), logprob = mean teacher-forced
log p(correct answer) (natural log, summed over answer tokens), token_logprob = per-token mean,
answer_prob = mean p(correct answer). std is the sample std (ddof=1; 0 for a single seed).

Emergence threshold (per seed): configs are ordered along an axis (params, dim or depth); the
threshold is the first point where k-shot accuracy reaches --threshold (a fraction, 0.5 = 50%),
log-interpolated between the last config below and the first config at/above it. A seed whose
smallest config already passes is reported at that config ("at_or_below_min", an upper bound);
a seed that never passes is "not_reached" and is left out of the mean (but counted).
"""
import os
import sys
# Add project root (and scripts/) to sys.path for robust imports
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(REPO_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import glob
import json
import math
import re

import numpy as np

from src.configs.model_configs import config, count_params, split_lr_configkey, lr_configkey
from src.runs import RESULTS_ROOT, parse_seed_tag, resolve_results_dir, build_run_meta, training_log_path, load_training_log

METRICS = {
    # name in the table -> key template in suite_{task}.json
    "accuracy": "{k}_shot_accuracy",
    "logprob": "{k}_shot_logprob",
    "token_logprob": "{k}_shot_token_logprob",
    "answer_prob": "{k}_shot_answer_prob",
}
# Per-config scalars (not per k-shot) that are aggregated as well
SCALAR_METRICS = ["induction_score", "lcs_score", "flip_score"]
AXES = ("params", "dim", "depth")
AXIS_LABELS = {"params": "Parameters", "dim": "Width (d_model)", "depth": "Depth (layers)"}


# --- Loading ---

def config_info(configkey):
    """params / dim / depth of a config; None values for configs not in model_configs."""
    try:
        cfg = config(configkey)
    except ValueError:
        return {"params": None, "dim": None, "depth": None}
    return {"params": count_params(cfg), "dim": cfg["dim"], "depth": cfg["depth"]}


def selected_lr_configs(sweep, task, results_root=RESULTS_ROOT):
    """LR-grid config names ({base}-lr{lr}) chosen for a task in {sweep}_lr_selection.csv, in file order ([] without the file)."""
    path = os.path.join(results_root, "aggregate", f"{sweep}_lr_selection.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == task and r["selected"] == "True"]
    return [lr_configkey(r["config"], float(r["lr"])) for r in rows]


def discover_seeds(results_root=RESULTS_ROOT):
    seeds = {parse_seed_tag(os.path.basename(p)) for p in glob.glob(os.path.join(results_root, "seed*")) if os.path.isdir(p)}
    return sorted(s for s in seeds if s is not None)


def load_suite_results(seeds, tasks, configs=None, results_root=RESULTS_ROOT):
    """{(task, config, seed): suite entry} for every seed/task file that exists."""
    records = {}
    for seed in seeds:
        res_dir = resolve_results_dir(seed, results_root)
        for task in tasks:
            path = os.path.join(res_dir, "evaluation", f"suite_{task}.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                data = json.load(f)
            for configkey, entry in data.items():
                if not isinstance(entry, dict) or (configs and configkey not in configs):
                    continue
                records[(task, configkey, seed)] = entry
    return records


def shots_in(entry):
    return sorted(int(m.group(1)) for k in entry for m in [re.fullmatch(r"(\d+)_shot_accuracy", k)] if m)


# --- LR selection (LR-grid sweeps) ---

def validation_at(task, configkey, seed, step=None, results_root=RESULTS_ROOT):
    """(icl_accuracy, icl_logprob) of the training-log entry at `step` (None: the last entry, i.e. the
    final model), or (None, None) if the log or that entry is missing."""
    path = training_log_path(task, configkey, seed, root=results_root)
    if not os.path.exists(path):
        return None, None
    _, metrics = load_training_log(path)
    entry = metrics[-1] if metrics and step is None else next((m for m in metrics if m.get("step") == step), None)
    if entry is None:
        return None, None
    return entry.get("icl_accuracy"), entry.get("icl_logprob")


def rank_lrs(task, runs_by_lr, results_root=RESULTS_ROOT, step=None):
    """
    The selection rule for one (task, base config): the LR with the highest mean validation ICL accuracy
    over seeds, ties broken by the mean validation answer log-prob, at training step `step` (None: final).
    runs_by_lr: {lr: [(seed, configkey), ...]}. Returns (best lr, {lr: (accuracy summary, log-prob summary)}).
    """
    scores = {}
    for lr, runs in runs_by_lr.items():
        vals = [validation_at(task, c, s, step, results_root) for s, c in runs]
        scores[lr] = (summarize([a for a, _ in vals]), summarize([lp for _, lp in vals]))
    rank = lambda lr: tuple(-math.inf if st["mean"] is None else st["mean"] for st in scores[lr])
    return max(scores, key=rank), scores


def select_lrs(records, results_root=RESULTS_ROOT, step=None, candidates=()):
    """
    One LR per (task, base config) for LR-grid configs ({base}-lr{lr}), chosen by rank_lrs on the
    validation at `step` (None: the final model). The validation set is the 3-shot ICL set checked
    during training (200 prompts drawn from the training seed's stream), so the suite's test prompts
    play no part in the choice. at_grid_edge marks a choice at the smallest or largest LR tried (the
    best LR may lie outside the grid). candidates: further (task, config, seed) runs to rank although
    they have no suite results (LR probes that were paused and not continued, see run_sweep.py).
    Returns (selection rows, records with each chosen LR renamed to its base config). Records of
    configs without an LR suffix are passed through unchanged.
    """
    groups, chosen_records = {}, {}
    for (task, c, s), entry in records.items():
        base, lr = split_lr_configkey(c)
        if lr is None:
            chosen_records[(task, c, s)] = entry
        else:
            groups.setdefault((task, base), {}).setdefault(lr, set()).add((s, c))
    for task, c, s in candidates:
        base, lr = split_lr_configkey(c)
        if lr is not None and os.path.exists(training_log_path(task, c, s, root=results_root)):
            groups.setdefault((task, base), {}).setdefault(lr, set()).add((s, c))

    rows = []
    for (task, base), by_lr in sorted(groups.items(), key=lambda kv: (kv[0][0], config_info(kv[0][1])["params"] or 0, kv[0][1])):
        by_lr = {lr: sorted(runs) for lr, runs in by_lr.items()}
        best, scores = rank_lrs(task, by_lr, results_root, step)
        edge = len(scores) > 1 and best in (min(scores), max(scores))
        for lr in sorted(scores):
            acc, lp = scores[lr]
            rows.append({"task": task, "config": base, "lr": lr, "selected": lr == best, "at_grid_edge": edge,
                         "val_step": "final" if step is None else step,
                         "val_icl_accuracy_mean": acc["mean"], "val_icl_accuracy_std": acc["std"],
                         "val_icl_logprob_mean": lp["mean"], "n_seeds": acc["n"]})
        for s, c in by_lr[best]:
            if (task, c, s) in records:
                chosen_records[(task, base, s)] = records[(task, c, s)]
    return rows, chosen_records


# --- Statistics ---

def summarize(values):
    """mean/std/min/max/n of the finite values (std: ddof=1, 0 for one value). None-filled if empty."""
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    arr = np.array(vals)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": len(arr),
    }


def estimate_threshold(xs, accs, threshold):
    """
    First crossing of `threshold` along xs (sorted ascending, all > 0), log-interpolated.
    accs must be in the same units as threshold. Returns (value, status).
    """
    pts = [(x, a) for x, a in zip(xs, accs) if x is not None and a is not None]
    if not pts:
        return None, "no_data"
    for i, (x, a) in enumerate(pts):
        if a >= threshold:
            if i == 0:
                return float(x), "at_or_below_min"
            x0, a0 = pts[i - 1]
            if x0 == x or a == a0:
                return float(x), "crossed"
            frac = (threshold - a0) / (a - a0)
            return float(math.exp(math.log(x0) + frac * (math.log(x) - math.log(x0)))), "crossed"
    return None, "not_reached"


def aggregate(records, threshold=0.5, axes=None):
    """Build table rows, scalar rows and threshold rows from loaded records."""
    tasks = sorted({t for t, _, _ in records})
    configs = sorted({c for _, c, _ in records}, key=lambda c: (config_info(c)["params"] or 0, c))
    seeds = sorted({s for _, _, s in records})
    info = {c: config_info(c) for c in configs}

    table, scalars = [], []
    for task in tasks:
        for c in configs:
            seed_entries = {s: records[(task, c, s)] for s in seeds if (task, c, s) in records}
            if not seed_entries:
                continue
            base = {"task": task, "config": c, **info[c], "n_seeds": len(seed_entries), "seeds": sorted(seed_entries)}
            shots = sorted({k for e in seed_entries.values() for k in shots_in(e)})
            for k in shots:
                row = {**base, "k_shot": k}
                for name, tmpl in METRICS.items():
                    st = summarize([e.get(tmpl.format(k=k)) for e in seed_entries.values()])
                    row.update({f"{name}_{stat}": v for stat, v in st.items()})
                table.append(row)
            row = dict(base)
            for name in SCALAR_METRICS:
                st = summarize([e.get(name) for e in seed_entries.values()])
                row.update({f"{name}_{stat}": v for stat, v in st.items()})
            scalars.append(row)

    # Axes to estimate thresholds along: params always, dim/depth only where they vary
    if axes is None:
        axes = ["params"] + [a for a in ("dim", "depth") if len({info[c][a] for c in configs if info[c][a] is not None}) > 1]
    thresholds = []
    thr_pct = threshold * 100  # suite JSONs store accuracy in %
    for task in tasks:
        all_shots = sorted({k for (t, _, _), e in records.items() if t == task for k in shots_in(e)})
        for k in all_shots:
            for axis in axes:
                per_seed = {}
                for s in seeds:
                    cs = [c for c in configs if (task, c, s) in records and info[c][axis] is not None]
                    cs.sort(key=lambda c: (info[c][axis], info[c]["params"] or 0))
                    accs = [records[(task, c, s)].get(f"{k}_shot_accuracy") for c in cs]
                    if not cs:
                        continue
                    val, status = estimate_threshold([info[c][axis] for c in cs], accs, thr_pct)
                    per_seed[s] = {"value": val, "status": status}
                if not per_seed:
                    continue
                vals = [v["value"] for v in per_seed.values() if v["value"] is not None]
                st = summarize(vals)
                statuses = [v["status"] for v in per_seed.values()]
                thresholds.append({
                    "task": task, "k_shot": k, "axis": axis, "threshold": threshold,
                    **st,
                    "median": float(np.median(vals)) if vals else None,
                    "geo_mean": float(np.exp(np.mean(np.log(vals)))) if vals else None,
                    "n_seeds": len(per_seed),
                    "n_not_reached": statuses.count("not_reached"),
                    "n_at_or_below_min": statuses.count("at_or_below_min"),
                    "per_seed": {str(s): v for s, v in sorted(per_seed.items())},
                })
    return {"table": table, "scalars": scalars, "thresholds": thresholds, "axes": axes, "seeds": seeds}


# --- Output ---

def write_csv(path, rows, drop=()):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        open(path, "w").close()
        return
    fields = [k for k in rows[0] if k not in drop]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (" ".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items() if k in fields})


def plot_aggregate(result, name, plot_dir, threshold=0.5, shots=None):
    """Accuracy and answer log-prob vs each axis, one line per k-shot, error bars = std across seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Sequential single-hue ramp (k-shot is ordered): light -> dark blue
    ramp = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#1c5cab", "#104281", "#0d366b"]
    os.makedirs(plot_dir, exist_ok=True)
    written = []
    table = result["table"]
    for task in sorted({r["task"] for r in table}):
        rows = [r for r in table if r["task"] == task]
        ks = sorted({r["k_shot"] for r in rows})
        if shots:
            ks = [k for k in ks if k in shots]
        for axis in result["axes"]:
            fig, (ax_acc, ax_lp) = plt.subplots(1, 2, figsize=(12, 4.5))
            for i, k in enumerate(ks):
                color = ramp[min(len(ramp) - 1, int(round(i * (len(ramp) - 1) / max(1, len(ks) - 1))))]
                pts = sorted((r for r in rows if r["k_shot"] == k and r[axis] is not None), key=lambda r: (r[axis], r["params"] or 0))
                if not pts:
                    continue
                xs = [r[axis] for r in pts]
                for ax, m in ((ax_acc, "accuracy"), (ax_lp, "logprob")):
                    sel = [(x, r[f"{m}_mean"], r[f"{m}_std"]) for x, r in zip(xs, pts) if r[f"{m}_mean"] is not None]
                    if sel:
                        ax.errorbar([p[0] for p in sel], [p[1] for p in sel], yerr=[p[2] for p in sel],
                                    color=color, lw=2, marker="o", ms=5, capsize=3, label=f"{k}-shot")
            ax_acc.axhline(threshold * 100, color="#8a8986", ls="--", lw=1, label=f"threshold {threshold:.0%}")
            ax_acc.set_ylabel("Exact-match accuracy (%)")
            ax_acc.set_ylim(-2, 102)
            ax_lp.set_ylabel("log p(correct answer)")
            for ax in (ax_acc, ax_lp):
                ax.set_xscale("log", base=10 if axis == "params" else 2)
                if axis != "params":
                    # Label the swept values themselves (8, 16, ... / 1, 2, ...) instead of powers of two
                    ticks = sorted({r[axis] for r in rows if r[axis] is not None})
                    ax.set_xticks(ticks, [str(t) for t in ticks])
                    ax.minorticks_off()
                ax.set_xlabel(AXIS_LABELS[axis])
                ax.grid(True, color="#e6e5e0", lw=0.8)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
            ax_acc.legend(frameon=False, fontsize=8)
            n_seeds = len(result["seeds"])
            fig.suptitle(f"{name}: {task} vs {AXIS_LABELS[axis].lower()} (mean ± std over {n_seeds} seed{'s' if n_seeds != 1 else ''})")
            fig.tight_layout()
            path = os.path.join(plot_dir, f"{name}_{task}_{axis}.png")
            fig.savefig(path, dpi=120)
            plt.close(fig)
            written.append(path)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate per-seed suite results into mean ± spread tables, thresholds and plots.")
    parser.add_argument("--sweep", type=str, default=None, help="Named sweep from scripts/run_sweep.py (sets configs/tasks/seeds).")
    parser.add_argument("--configs", type=str, nargs="+", default=None, help="Override / set the configs.")
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="Override / set the tasks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override the seeds (default: the sweep's, else every results/seed*/).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Accuracy fraction that counts as 'emerged' (0.5 = 50%%).")
    parser.add_argument("--axes", type=str, nargs="+", choices=AXES, default=None, help="Threshold/plot axes (default: params + every axis that varies).")
    parser.add_argument("--plot_shots", type=int, nargs="+", default=None, help="k-shot curves to plot (default: all).")
    parser.add_argument("--results_root", type=str, default=RESULTS_ROOT, help="Root holding seed{N}/ result dirs.")
    parser.add_argument("--out_dir", type=str, default=None, help="Table output dir (default: {results_root}/aggregate).")
    parser.add_argument("--plot_dir", type=str, default=None, help="Plot output dir (default: {results_root}/plots/aggregate).")
    parser.add_argument("--name", type=str, default=None, help="Output file prefix (default: the sweep name, else 'custom').")
    parser.add_argument("--select_step", type=int, default=None, help="LR-grid sweeps: choose the LR on the validation at this training step (default: the sweep's probe_steps, else the final model).")
    parser.add_argument("--no_plots", action="store_true", help="Only write the tables.")
    args = parser.parse_args(argv)

    spec = {}
    if args.sweep:
        from run_sweep import SWEEPS
        if args.sweep not in SWEEPS:
            parser.error(f"Unknown sweep '{args.sweep}'. Registered: {sorted(SWEEPS)}")
        spec = SWEEPS[args.sweep]
    configs = args.configs or spec.get("configs")
    tasks = args.tasks or spec.get("tasks") or ['addition', 'arithmetic', 'arithmetic_symbolic', 'mapping', 'decoding']
    seeds = args.seeds if args.seeds is not None else (spec.get("seeds") or discover_seeds(args.results_root))
    name = args.name or args.sweep or "custom"
    out_dir = args.out_dir or os.path.join(args.results_root, "aggregate")
    plot_dir = args.plot_dir or os.path.join(args.results_root, "plots", "aggregate")

    all_records = load_suite_results(seeds, tasks, configs, args.results_root)
    if not all_records:
        print(f"No suite results found for seeds {seeds} / tasks {tasks} under {args.results_root}/seed*/evaluation/.")
        return 1
    # LR-grid configs: keep one LR per config (chosen on validation), named after the base config.
    # In a probe sweep the LRs that were not continued have no suite results but are ranked as well.
    select_step = args.select_step if args.select_step is not None else spec.get("probe_steps")
    candidates = [(t, c, s) for t in tasks for c in configs for s in seeds] if configs and spec.get("probe_steps") else []
    lr_rows, records = select_lrs(all_records, args.results_root, step=select_step, candidates=candidates)
    result = aggregate(records, threshold=args.threshold, axes=args.axes)
    if lr_rows:
        chosen = {(r["task"], r["config"]): r["lr"] for r in lr_rows if r["selected"]}
        for row in result["table"] + result["scalars"]:
            row["lr"] = chosen.get((row["task"], row["config"]))
    found = sorted({s for _, _, s in records})
    missing = sorted(set(seeds) - set(found))
    print(f"Aggregating '{name}': {len(records)} (task, config, seed) results, seeds found {found}" + (f", missing {missing}" if missing else ""))

    meta = build_run_meta(None, sweep=args.sweep, name=name, threshold=args.threshold, seeds_requested=seeds,
                          seeds_found=found, tasks=tasks, configs=configs, results_root=args.results_root)
    json_path = os.path.join(out_dir, f"{name}_table.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump({"meta": meta, **result, **({"lr_selection": lr_rows} if lr_rows else {})}, f, indent=2)
    write_csv(os.path.join(out_dir, f"{name}_table.csv"), result["table"])
    write_csv(os.path.join(out_dir, f"{name}_thresholds.csv"), result["thresholds"], drop=("per_seed",))
    print(f"  Tables: {json_path}, {name}_table.csv, {name}_thresholds.csv")
    if lr_rows:
        # Every LR of the grid, for comparison (thresholds and plots use the chosen LR only)
        write_csv(os.path.join(out_dir, f"{name}_lr_selection.csv"), lr_rows)
        write_csv(os.path.join(out_dir, f"{name}_by_lr_table.csv"), aggregate(all_records, threshold=args.threshold, axes=["params"])["table"])
        print(f"  LR selection: {name}_lr_selection.csv, every LR: {name}_by_lr_table.csv")
        for r in lr_rows:
            if r["selected"]:
                others = ", ".join(f"{o['lr']:g}: {o['val_icl_accuracy_mean']:.2f}" for o in lr_rows
                                   if (o["task"], o["config"]) == (r["task"], r["config"]) and not o["selected"]
                                   and o["val_icl_accuracy_mean"] is not None)
                acc = "n/a" if r["val_icl_accuracy_mean"] is None else f"{r['val_icl_accuracy_mean']:.2f}"
                print(f"  lr {r['task']:10s} {r['config']:8s}: {r['lr']:g} (val ICL acc {acc} at step {r['val_step']}; {others or 'no other LR'})"
                      + ("  [at grid edge]" if r["at_grid_edge"] else ""))

    for t in result["thresholds"]:
        if t["mean"] is None:
            msg = "not reached by any seed"
        else:
            msg = f"{t['mean']:.4g} ± {t['std']:.3g} (min {t['min']:.4g}, max {t['max']:.4g})"
        print(f"  threshold {t['task']:10s} {t['k_shot']}-shot {t['axis']:6s}: {msg}"
              f"  [n={t['n']}/{t['n_seeds']}, not reached {t['n_not_reached']}, at/below min {t['n_at_or_below_min']}]")

    if not args.no_plots:
        written = plot_aggregate(result, name, plot_dir, threshold=args.threshold, shots=args.plot_shots)
        print(f"  {len(written)} plots in {plot_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
