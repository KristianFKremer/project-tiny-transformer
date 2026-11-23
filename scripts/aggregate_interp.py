"""
Aggregate the per-seed causal-interpretability reports of a sweep across seeds.

    python scripts/aggregate_interp.py --sweep scaling                     # configs/tasks/seeds from run_sweep.SWEEPS
    python scripts/aggregate_interp.py --configs tt-9k tt-92k --tasks decoding --seeds 0 1 --name custom

Reads results/seed{N}/interpretability/{ablation,patching,circuit}/*.json (written by
ablate_heads.py, activation_patching.py, induction_circuit.py) and writes
    results/aggregate/{name}_interp.json / _interp.csv     one row per task/config/analysis/mode

Per (task, config) and ablation mode, over seeds (mean / std / min / max / n, std with ddof=1):
  ablation:  max k>=1 accuracy drop of the most causal head; its rank by the single-template attention
             induction score (1 = it is also the top induction head) and how often that happens; the same
             for answer attention on real task prompts (decoding); Spearman(causal effect, each score);
             unablated mean k>=1 accuracy.
  patching:  best head's restored fraction of log p(clean answer); share of seeds where the
             clean/corrupt gap was too small for restored fractions to be meaningful.
  circuit:   max induction score; causal-check pass rate (ablating the previous-token head lowers
             the induction head's score); relative induction-score drop when it is ablated.
"""
import os
import sys
# Add project root (and scripts/) to sys.path for robust imports
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(REPO_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import math

import numpy as np

from src.runs import RESULTS_ROOT, interp_dir, build_run_meta
from aggregate_seeds import summarize, write_csv, discover_seeds, config_info

MODES = ("zero", "mean")


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _rate(flags):
    flags = [bool(f) for f in flags if f is not None]
    return {"rate": (sum(flags) / len(flags)) if flags else None, "n": len(flags)}


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


# --- Per-report scalars ---

def ablation_scalars(rep):
    """Scalars of one ablate_heads.py report (None where undefined)."""
    heads = {tuple(r["head"]): r for r in rep.get("heads", [])}
    ranking = [tuple(h) for h in rep.get("ranking", [])]
    by_attn = [tuple(h) for h in rep.get("ranking_by_attention", [])]
    by_ans = [tuple(h) for h in (rep.get("ranking_by_answer_attention") or [])]
    top = ranking[0] if ranking else None
    shots = [k for k in rep.get("shots", []) if k >= 1]
    base = [rep["baseline"][str(k)]["accuracy"] for k in shots if str(k) in rep.get("baseline", {})]
    return {
        "top_causal_head": list(top) if top else None,
        "max_accuracy_drop": heads[top]["accuracy_drop_mean_k1plus"] if top in heads else None,
        "max_logprob_drop": heads[top].get("logprob_drop_mean_k1plus") if top in heads else None,
        "top_causal_induction_rank": (by_attn.index(top) + 1) if top in by_attn else None,
        "top_causal_is_top_induction": (by_attn[0] == top) if (top and by_attn) else None,
        "spearman_causal_vs_attention": (rep.get("spearman") or {}).get("vs_induction_template"),
        "top_causal_answer_attention_rank": (by_ans.index(top) + 1) if top in by_ans else None,
        "top_causal_is_top_answer_attention": (by_ans[0] == top) if (top and by_ans) else None,
        "spearman_causal_vs_answer_attention": (rep.get("spearman") or {}).get("vs_answer_attention"),
        "baseline_accuracy_k1plus": float(np.mean(base)) if base else None,
    }


def patching_scalars(rep):
    res = rep.get("results", {})
    head = np.asarray(res.get("head_restored", []), dtype=float)
    best = float(np.nanmax(head)) if head.size and np.isfinite(head).any() else None
    top = [int(i) for i in np.unravel_index(np.nanargmax(head), head.shape)] if best is not None else None
    return {
        "best_head_restored": best,
        "best_patching_head": top,
        "gap_too_small": res.get("gap_too_small"),
        "logprob_gap": (res["logprob_clean"] - res["logprob_corrupt"]) if _finite(res.get("logprob_clean")) and _finite(res.get("logprob_corrupt")) else None,
    }


def circuit_scalars(rep):
    ind = np.asarray(rep.get("induction_scores", []), dtype=float)
    cc = rep.get("causal_check")
    return {
        "max_induction_score": float(ind.max()) if ind.size else None,
        "has_circuit": cc is not None,
        "causal_check_passes": cc["passes"] if cc else None,
        "relative_induction_drop": cc.get("relative_drop") if cc else None,
    }


ANALYSES = {
    # analysis -> (subdir, file name template, scalar fn, modes or (None,))
    "ablation": ("ablation", "{task}_{config}_{mode}.json", ablation_scalars, MODES),
    "patching": ("patching", "{task}_{config}.json", patching_scalars, (None,)),
    "circuit": ("circuit", "{task}_{config}_{mode}.json", circuit_scalars, MODES),
}
RATE_FIELDS = {"top_causal_is_top_induction", "top_causal_is_top_answer_attention", "gap_too_small", "has_circuit", "causal_check_passes"}
SKIP_FIELDS = {"top_causal_head", "best_patching_head"}


def load_reports(seeds, tasks, configs, results_root=RESULTS_ROOT):
    """{(analysis, mode, task, config): {seed: scalars}} for every report that exists."""
    out = {}
    for analysis, (sub, tmpl, fn, modes) in ANALYSES.items():
        for mode in modes:
            for task in tasks:
                for c in configs:
                    for s in seeds:
                        rep = _load(os.path.join(interp_dir(s, results_root), sub, tmpl.format(task=task, config=c, mode=mode)))
                        if rep is not None:
                            out.setdefault((analysis, mode, task, c), {})[s] = fn(rep)
    return out


def aggregate(reports):
    rows = []
    for (analysis, mode, task, c), per_seed in sorted(reports.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2], config_info(kv[0][3])["params"] or 0, kv[0][3])):
        row = {"analysis": analysis, "mode": mode or "", "task": task, "config": c, **config_info(c),
               "n_seeds": len(per_seed), "seeds": sorted(per_seed)}
        fields = [k for k in next(iter(per_seed.values())) if k not in SKIP_FIELDS]
        for k in fields:
            vals = [v.get(k) for v in per_seed.values()]
            if k in RATE_FIELDS:
                r = _rate(vals)
                row[f"{k}_rate"], row[f"{k}_n"] = r["rate"], r["n"]
            else:
                row.update({f"{k}_{stat}": v for stat, v in summarize([v for v in vals if _finite(v)]).items()})
        row["per_seed"] = {str(s): v for s, v in sorted(per_seed.items())}
        rows.append(row)
    return rows


def _fmt(row, k, digits=3):
    m, s = row.get(f"{k}_mean"), row.get(f"{k}_std")
    return "n/a" if m is None else f"{m:.{digits}g} ± {s:.2g}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate per-seed ablation / patching / circuit reports across seeds.")
    parser.add_argument("--sweep", type=str, default=None, help="Named sweep from scripts/run_sweep.py (sets configs/tasks/seeds).")
    parser.add_argument("--configs", type=str, nargs="+", default=None, help="Override / set the configs.")
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="Override / set the tasks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override the seeds (default: the sweep's, else every results/seed*/).")
    parser.add_argument("--results_root", type=str, default=RESULTS_ROOT, help="Root holding seed{N}/ result dirs.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output dir (default: {results_root}/aggregate).")
    parser.add_argument("--name", type=str, default=None, help="Output file prefix (default: the sweep name, else 'custom').")
    args = parser.parse_args(argv)

    spec = {}
    if args.sweep:
        from run_sweep import SWEEPS
        if args.sweep not in SWEEPS:
            parser.error(f"Unknown sweep '{args.sweep}'. Registered: {sorted(SWEEPS)}")
        spec = SWEEPS[args.sweep]
    configs = args.configs or spec.get("configs")
    tasks = args.tasks or spec.get("tasks")
    if not configs or not tasks:
        parser.error("Give --sweep or both --configs and --tasks.")
    seeds = args.seeds if args.seeds is not None else (spec.get("seeds") or discover_seeds(args.results_root))
    name = args.name or args.sweep or "custom"
    out_dir = args.out_dir or os.path.join(args.results_root, "aggregate")

    reports = load_reports(seeds, tasks, configs, args.results_root)
    if not reports:
        print(f"No interpretability reports found for seeds {seeds} / tasks {tasks} under {args.results_root}/seed*/interpretability/.")
        return 1
    rows = aggregate(reports)
    meta = build_run_meta(None, sweep=args.sweep, name=name, seeds_requested=seeds, tasks=tasks, configs=configs,
                          results_root=args.results_root)
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{name}_interp.json")
    with open(json_path, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
    # CSV columns: union over analyses (each analysis has its own fields)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols and k != "per_seed"]
    write_csv(os.path.join(out_dir, f"{name}_interp.csv"), [{k: r.get(k) for k in cols} for r in rows])
    print(f"Interpretability aggregate '{name}': {len(rows)} rows -> {json_path}, {name}_interp.csv")

    for r in rows:
        head = f"  {r['analysis']:8s} {r['mode'] or '-':4s} {r['task']:10s} {r['config']:10s} n={r['n_seeds']}"
        if r["analysis"] == "ablation":
            rate = r.get("top_causal_is_top_induction_rate")
            print(f"{head}  max acc drop {_fmt(r, 'max_accuracy_drop')} | top causal head's induction rank {_fmt(r, 'top_causal_induction_rank')}"
                  f" | top causal = top induction {'n/a' if rate is None else f'{100 * rate:.0f}%'} | Spearman {_fmt(r, 'spearman_causal_vs_attention', 2)}"
                  + (f" | answer-attention rank {_fmt(r, 'top_causal_answer_attention_rank')}, Spearman {_fmt(r, 'spearman_causal_vs_answer_attention', 2)}"
                     if r.get("top_causal_answer_attention_rank_mean") is not None else ""))
        elif r["analysis"] == "patching":
            print(f"{head}  best head restored {_fmt(r, 'best_head_restored')} | logp gap {_fmt(r, 'logprob_gap')}")
        else:
            rate = r.get("causal_check_passes_rate")
            print(f"{head}  max induction {_fmt(r, 'max_induction_score')} | causal check pass "
                  f"{'n/a' if rate is None else f'{100 * rate:.0f}%'} of {r.get('causal_check_passes_n', 0)} | rel. drop {_fmt(r, 'relative_induction_drop')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
