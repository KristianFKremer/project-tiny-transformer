"""
Previous-token -> induction-head circuit (K-composition, after Olsson et al. 2022 / Elhage et al. 2021).

For each checkpoint this reports:
  - previous-token score per head (attention to t-1 on random tokens)
  - induction score per head (attention to the token after the previous occurrence on [A][A] random tokens)
  - K-composition between every earlier head's OV circuit and every later head's QK circuit (RoPE-averaged,
    see circuits.composition_scores), with the random-matrix baseline
  - the causal check: ablating the top previous-token head reduces the top induction head's induction score,
    plus the score drop for ablating each upstream head and its rank correlation with K-composition

    python scripts/induction_circuit.py --tasks decoding --configs tt-92k --seed 0

(Named induction_circuit.py because .gitignore ignores scripts/find_*.py.)
Writes results/seed{N}/interpretability/circuit/{task}_{config}_{mode}.json and a plot to results/seed{N}/plots/interpretability/.
"""
import os
import sys
# Add project root to sys.path for robust imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.evaluation import circuits
from src.plots.interp_plots import head_heatmap, save
from src.runs import DEFAULT_SEED, load_run_model, interp_dir, results_dir, build_run_meta
from src.utils import set_seed


def plot_circuit(report, path):
    L, H = report["n_layers"], report["n_heads"]
    prev, ind = np.asarray(report["prev_token_scores"]), np.asarray(report["induction_scores"])
    has_circuit = "induction_head" in report
    n = 3 if has_circuit else 2
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n + (0.3 * L * H if has_circuit else 0), 2.5 + 0.6 * L))
    hl_prev = [tuple(report["prev_token_head"])] if has_circuit else None
    hl_ind = [tuple(report["induction_head"])] if has_circuit else None
    head_heatmap(axes[0], prev, "Previous-token score", vmin=0, vmax=1, highlight=hl_prev)
    head_heatmap(axes[1], ind, "Induction score (repeated random tokens)", vmin=0, vmax=1, highlight=hl_ind)
    if has_circuit:
        kc = np.asarray(report["k_composition"], dtype=float).reshape(L * H, L * H)
        kc[kc < 0] = np.nan
        # Rows: earlier (source) heads of layers 0..L-2, columns: later (target) heads of layers 1..L-1
        kc = kc[: (L - 1) * H, H:]
        names = [f"{l}.{h}" for l in range(L) for h in range(H)]
        head_heatmap(axes[2], kc, f"K-composition (baseline {report['k_composition_baseline']:.2f})", vmin=0,
                     xlabel="Later head (QK)", ylabel="Earlier head (OV)", xticklabels=names[H:], yticklabels=names[:(L - 1) * H],
                     annotate=kc.size <= 64)
        cc = report["causal_check"]
        verdict = "passes" if cc["passes"] else "fails"
        fig.suptitle(f"{report['config']} | {report['task']} | seed {report['seed']}: ablating prev-token head "
                     f"L{cc['ablated_head'][0]}H{cc['ablated_head'][1]} ({cc['mode']}) changes induction head "
                     f"L{cc['target_head'][0]}H{cc['target_head'][1]} score {cc['induction_score_clean']:.2f} -> "
                     f"{cc['induction_score_ablated']:.2f} ({verdict})", fontsize=10)
    else:
        fig.suptitle(f"{report['config']} | {report['task']} | seed {report['seed']}: {report.get('note', '')}", fontsize=10)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description="Find a previous-token -> induction-head circuit (scores, K-composition, causal ablation check).")
    parser.add_argument("--tasks", type=str, nargs="+", default=['decoding'], help="Tasks whose checkpoints to analyse.")
    parser.add_argument("--configs", type=str, nargs="+", required=True, help="Model configs to analyse.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed of the training run (checkpoints/{task}/{config}/seed{N}/).")
    parser.add_argument("--mode", type=str, choices=['zero', 'mean'], default='zero', help="Ablation used for the causal check.")
    parser.add_argument("--n_batch", type=int, default=32, help="Random sequences per score.")
    parser.add_argument("--half_len", type=int, default=None, help="Length of the repeated half (default min(32, max_len/2, vocab)).")
    parser.add_argument("--rope_offsets", type=int, nargs="+", default=list(range(8)), help="Relative offsets averaged in the RoPE K-composition.")
    parser.add_argument("--min_drop", type=float, default=0.01, help="Induction-score drop (attention weight) required to pass the causal check.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path (single task/config).")
    parser.add_argument("--step", type=int, default=None, help="Use checkpoint model-step-{step}.pt instead of best/latest.")
    parser.add_argument("--data_seed", type=int, default=0, help="Seed for the random token batches.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default results/seed{N}/interpretability/circuit).")
    parser.add_argument("--no_plots", action="store_true", help="Skip plotting.")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = args.out_dir or os.path.join(interp_dir(args.seed), "circuit")
    plot_dir = os.path.join(results_dir(args.seed), "plots", "interpretability")

    for task in args.tasks:
        for configkey in args.configs:
            set_seed(args.seed)
            try:
                model, ckpt = load_run_model(task, configkey, args.seed, device, checkpoint=args.checkpoint, step=args.step)
            except FileNotFoundError as e:
                print(f"{e} Skipping.")
                continue
            print(f"\n--- Induction circuit | {configkey} | {task} | seed {args.seed} | {ckpt} ---")
            rep = circuits.find_induction_circuit(model, mode=args.mode, n_batch=args.n_batch, half_len=args.half_len,
                                                  seed=args.data_seed, device=device, rope_offsets=tuple(args.rope_offsets),
                                                  min_drop=args.min_drop)
            report = {
                "meta": build_run_meta(args.seed, configkey=configkey, task=task, flags=args, device=device, checkpoint=ckpt),
                "seed": args.seed, "config": configkey, "task": task, **rep,
            }
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"{task}_{configkey}_{args.mode}.json")
            with open(path, "w") as f:
                json.dump(report, f, indent=2)
            print(f"Saved circuit report: {path}")

            ind, prev = np.asarray(rep["induction_scores"]), np.asarray(rep["prev_token_scores"])
            print(f"Max induction score {ind.max():.3f} (L{rep['top_induction_head_overall'][0]}H{rep['top_induction_head_overall'][1]}), "
                  f"max previous-token score {prev.max():.3f} (L{rep['top_prev_token_head_overall'][0]}H{rep['top_prev_token_head_overall'][1]})")
            if "causal_check" in rep:
                cc = rep["causal_check"]
                print(f"Circuit: prev-token head L{cc['ablated_head'][0]}H{cc['ablated_head'][1]} -> induction head "
                      f"L{cc['target_head'][0]}H{cc['target_head'][1]} | K-comp {cc['k_composition']:.3f} "
                      f"(baseline {rep['k_composition_baseline']:.3f}, rank {cc['k_composition_rank_among_upstream']})")
                rel = f"{100 * cc['relative_drop']:.0f}%" if cc['relative_drop'] is not None else "n/a"
                print(f"Causal check ({cc['mode']} ablation): induction score {cc['induction_score_clean']:.3f} -> "
                      f"{cc['induction_score_ablated']:.3f} (drop {cc['drop']:.3f}, {rel}; causal rank {cc['causal_rank_among_upstream']}) "
                      f"-> {'PASS' if cc['passes'] else 'FAIL'}")
                sk = rep["spearman_kcomp_vs_drop"]
                print(f"Spearman(K-composition, ablation drop) over upstream heads: {'n/a' if sk is None else f'{sk:.2f}'}")
            else:
                print(rep.get("note", ""))
            if not args.no_plots:
                plot_circuit(report, os.path.join(plot_dir, f"circuit_{task}_{configkey}_{args.mode}.png"))


if __name__ == "__main__":
    main()
