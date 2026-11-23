"""
Per-head ablation: rank attention heads by their causal effect on in-context learning.

For every (layer, head) the head is ablated (zero or mean) and k-shot exact-match accuracy and the
teacher-forced log-probability of the correct answer (k = 0..5) are compared with the unablated model.
Heads are ranked by the mean accuracy drop over k >= 1 (or the log-prob drop with --rank_by logprob), and
the ranking is compared (Spearman) with attention-weight scores: answer attention on real 3-shot task prompts
(circuits.answer_attention; decoding only), probe_induction_heads (a single hand-built template prompt, kept for
comparison) and the repeated-random-token induction / previous-token scores of src/evaluation/circuits.py.

    python scripts/ablate_heads.py --tasks mapping --configs tt-92k --seed 0 --mode mean

Writes results/seed{N}/interpretability/ablation/{task}_{config}_{mode}.json and
results/seed{N}/plots/interpretability/ablation_{task}_{config}_{mode}.png.
"""
import os
import sys
# Add project root to sys.path for robust imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json
import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.dataset.synthetic_dataset import SyntheticICLDataset
from src.evaluation.suite import evaluate_model
from src.evaluation.metrics import probe_induction_heads
from src.evaluation import circuits
from src.plots.interp_plots import head_heatmap, save, SHOT_COLORS
from src.runs import DEFAULT_SEED, load_run_model, interp_dir, results_dir, build_run_meta
from src.utils import set_seed


def eval_shots(model, eval_sets, task, device):
    """{k: {"accuracy" (%), "logprob", "token_logprob"}} for every k-shot evaluation set."""
    out = {}
    for k, ds in eval_sets.items():
        r = evaluate_model(model, ds, task, device=device)
        out[k] = {"accuracy": r["exact_match_accuracy"], "logprob": r["avg_answer_logprob"], "token_logprob": r["avg_token_logprob"]}
    return out


def ablation_study(model, task, shots, n_samples, mode, device, data_seed, mean_samples=200, dataset_kwargs=None, rank_by="accuracy"):
    dataset_kwargs = dataset_kwargs or {}
    L, H = len(model.blocks), model.blocks[0].attn.n_heads

    # Fixed evaluation sets shared by the baseline and every ablation
    random.seed(data_seed)
    eval_sets = {k: SyntheticICLDataset(task=task, n_samples=n_samples, n_context=k, **dataset_kwargs).build_dataset(return_answer=True)
                 for k in shots}
    if mode == "mean":
        # Reference batch for mean activations: task prompts with 1-5 in-context examples
        ref = SyntheticICLDataset(task=task, n_samples=mean_samples, n_context=(1, 5), **dataset_kwargs).build_dataset(return_answer=True)
        inp, _, _, _ = circuits.encode_items(model.stoi, ref, model.max_len)
        model.compute_head_means(inp.to(device), pad_id=0)

    base = eval_shots(model, eval_sets, task, device)
    icl_ks = [k for k in shots if k >= 1]
    heads = []
    for l in range(L):
        for h in range(H):
            with model.ablate_heads({(l, h): mode}):
                abl = eval_shots(model, eval_sets, task, device)
            acc_drop = {k: base[k]["accuracy"] - abl[k]["accuracy"] for k in shots}
            lp_drop = {k: (base[k]["logprob"] - abl[k]["logprob"]) if base[k]["logprob"] is not None else None for k in shots}
            mean_acc = float(np.mean([acc_drop[k] for k in icl_ks])) if icl_ks else float(np.mean(list(acc_drop.values())))
            mean_lp = float(np.mean([lp_drop[k] for k in icl_ks if lp_drop[k] is not None])) if icl_ks else None
            heads.append({
                "head": [l, h],
                "ablated": {str(k): v for k, v in abl.items()},
                "accuracy_drop": {str(k): v for k, v in acc_drop.items()},
                "logprob_drop": {str(k): v for k, v in lp_drop.items()},
                "accuracy_drop_mean_k1plus": mean_acc,
                "logprob_drop_mean_k1plus": mean_lp,
                # ICL-specific damage: the k >= 1 drop beyond what the head costs without context
                "icl_specific_accuracy_drop": mean_acc - acc_drop[0] if 0 in acc_drop and icl_ks else None,
            })
    key = "accuracy_drop_mean_k1plus" if rank_by == "accuracy" else "logprob_drop_mean_k1plus"
    other = "logprob_drop_mean_k1plus" if rank_by == "accuracy" else "accuracy_drop_mean_k1plus"
    order = sorted(heads, key=lambda r: (-(r[key] or 0.0), -(r[other] or 0.0)))
    for rank, r in enumerate(order):
        r["causal_rank"] = rank + 1
    return base, heads, [r["head"] for r in order]


def plot_ablation(report, path):
    L, H = report["n_layers"], report["n_heads"]
    grid = lambda field: np.array([[next(r[field] for r in report["heads"] if r["head"] == [l, h]) for h in range(H)] for l in range(L)], dtype=float)
    acc, lp = grid("accuracy_drop_mean_k1plus"), grid("logprob_drop_mean_k1plus")
    attn = np.asarray(report["attention_scores"]["induction_template"])
    rep_ind = np.asarray(report["attention_scores"]["induction_repeated"])
    top = [tuple(report["ranking"][0])] if report["ranking"] else []
    fig, axes = plt.subplots(2, 3, figsize=(15, 4 + 1.2 * L))
    ax = axes[0]
    head_heatmap(ax[0], acc, f"Accuracy drop, mean k>=1 (pp)", diverging=True, fmt=".1f", highlight=top)
    head_heatmap(ax[1], lp, "Log p(answer) drop, mean k>=1 (nats)", diverging=True, highlight=top)
    head_heatmap(ax[2], attn, "Attention-weight induction score (task template)", vmin=0, vmax=1)
    ax = axes[1]
    head_heatmap(ax[0], rep_ind, "Induction score (repeated random tokens)", vmin=0, vmax=1)
    head_heatmap(ax[1], np.asarray(report["attention_scores"]["prev_token"]), "Previous-token score (random tokens)", vmin=0, vmax=1)
    # Per-head accuracy drop across k (rows = heads, cols = k)
    shots = report["shots"]
    per_k = np.array([[r["accuracy_drop"][str(k)] for k in shots] for r in report["heads"]], dtype=float)
    head_heatmap(ax[2], per_k, "Accuracy drop per k-shot (pp)", diverging=True, fmt=".0f", xlabel="k-shot", ylabel="Head (layer.head)",
                 xticklabels=shots, yticklabels=[f"{r['head'][0]}.{r['head'][1]}" for r in report["heads"]])
    fig.suptitle(f"{report['config']} | {report['task']} | seed {report['seed']} | {report['mode']} ablation  "
                 f"(Spearman causal vs attention: {_fmt(report['spearman']['vs_induction_template'])})", fontsize=11)
    save(fig, path)

    # Accuracy vs k for baseline and the three most causal heads
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(shots, [report["baseline"][str(k)]["accuracy"] for k in shots], color="#0b0b0b", linewidth=2, marker="o", label="unablated")
    for i, hd in enumerate(report["ranking"][:3]):
        r = next(r for r in report["heads"] if r["head"] == hd)
        ax.plot(shots, [r["ablated"][str(k)]["accuracy"] for k in shots], color=SHOT_COLORS[i], linewidth=2, marker="os^"[i],
                label=f"ablate L{hd[0]}H{hd[1]}")
    ax.set_xlabel("k-shot")
    ax.set_ylabel("Exact-match accuracy (%)")
    ax.set_title(f"Most causal heads: {report['config']} | {report['task']}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    save(fig, path.replace(".png", "_curves.png"))


def _fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Per-head ablation: k-shot accuracy / log-prob drop per head, ranked by causal effect.")
    parser.add_argument("--tasks", type=str, nargs="+", default=['mapping'], help="Tasks to analyse.")
    parser.add_argument("--configs", type=str, nargs="+", required=True, help="Model configs to analyse.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed of the training run (checkpoints/{task}/{config}/seed{N}/).")
    parser.add_argument("--mode", type=str, choices=['zero', 'mean'], default='zero', help="Ablation: zero the head output or replace it with its mean.")
    parser.add_argument("--shots", type=int, nargs="+", default=list(circuits.SHOTS), help="k-shot values to evaluate.")
    parser.add_argument("--n_samples", type=int, default=100, help="Prompts per k-shot evaluation set.")
    parser.add_argument("--mean_samples", type=int, default=200, help="Prompts in the reference batch for mean ablation.")
    parser.add_argument("--rank_by", type=str, choices=['accuracy', 'logprob'], default='accuracy', help="Causal-effect measure used for the ranking.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path (single task/config).")
    parser.add_argument("--step", type=int, default=None, help="Use checkpoint model-step-{step}.pt instead of best/latest.")
    parser.add_argument("--data_seed", type=int, default=0, help="Seed for the evaluation prompts (shared by all heads).")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default results/seed{N}/interpretability/ablation).")
    parser.add_argument("--no_plots", action="store_true", help="Skip plotting.")
    # Dataset variants (match the training run)
    parser.add_argument("--digit_level", action="store_true")
    parser.add_argument("--rule_diversity", action="store_true")
    parser.add_argument("--hard_icl", action="store_true")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = args.out_dir or os.path.join(interp_dir(args.seed), "ablation")
    plot_dir = os.path.join(results_dir(args.seed), "plots", "interpretability")
    dataset_kwargs = dict(digit_level=args.digit_level, rule_diversity=args.rule_diversity, hard_icl=args.hard_icl)

    for task in args.tasks:
        for configkey in args.configs:
            set_seed(args.seed)
            try:
                model, ckpt = load_run_model(task, configkey, args.seed, device, checkpoint=args.checkpoint, step=args.step)
            except FileNotFoundError as e:
                print(f"{e} Skipping.")
                continue
            print(f"\n--- Head ablation ({args.mode}) | {configkey} | {task} | seed {args.seed} | {ckpt} ---")
            base, heads, ranking = ablation_study(model, task, args.shots, args.n_samples, args.mode, device, args.data_seed,
                                                  mean_samples=args.mean_samples, dataset_kwargs=dataset_kwargs, rank_by=args.rank_by)

            # Attention-weight scores for comparison (not causal)
            random.seed(args.data_seed)
            attn_template = probe_induction_heads(model, task, device, per_head=True)
            hs = circuits.head_scores(model, seed=args.data_seed, device=device)
            # Attention to the matching example's answer on real 3-shot task prompts (empty for tasks whose
            # query key is not in the context, e.g. mapping)
            random.seed(args.data_seed)
            ans_items = SyntheticICLDataset(task=task, n_samples=args.n_samples, n_context=3, **dataset_kwargs).build_dataset(return_answer=True)
            ans_att = circuits.answer_attention(model, ans_items, device=device)
            has_ans = ans_att["n_items"] > 0
            causal = [r["accuracy_drop_mean_k1plus"] if args.rank_by == "accuracy" else r["logprob_drop_mean_k1plus"] for r in heads]
            flat = lambda a: [float(a[r["head"][0], r["head"][1]]) for r in heads]
            for r in heads:
                l, h = r["head"]
                r.update(induction_template=float(attn_template[l, h]), induction_repeated=float(hs["induction"][l, h]),
                         prev_token=float(hs["prev_token"][l, h]),
                         answer_attention=float(ans_att["answer"][l, h]) if has_ans else None)
            attn_rank = sorted(heads, key=lambda r: -r["induction_template"])
            ans_rank = sorted(heads, key=lambda r: -r["answer_attention"]) if has_ans else []
            report = {
                "meta": build_run_meta(args.seed, configkey=configkey, task=task, flags=args, device=device, checkpoint=ckpt),
                "seed": args.seed, "config": configkey, "task": task, "mode": args.mode, "rank_by": args.rank_by,
                "n_layers": len(model.blocks), "n_heads": model.blocks[0].attn.n_heads,
                "shots": args.shots, "n_samples": args.n_samples,
                "baseline": {str(k): v for k, v in base.items()},
                "heads": heads,
                "ranking": ranking,
                "ranking_by_attention": [r["head"] for r in attn_rank],
                "ranking_by_answer_attention": [r["head"] for r in ans_rank] or None,
                "attention_scores": {
                    "answer_attention": ans_att["answer"].tolist() if has_ans else None,
                    "answer_attention_n_items": ans_att["n_items"],
                    "induction_template": attn_template.tolist(),
                    "induction_repeated": hs["induction"].tolist(),
                    "prev_token": hs["prev_token"].tolist(),
                },
                "spearman": {
                    "vs_induction_template": circuits.spearman(causal, flat(attn_template)),
                    "vs_induction_repeated": circuits.spearman(causal, flat(hs["induction"])),
                    "vs_prev_token": circuits.spearman(causal, flat(hs["prev_token"])),
                    "vs_answer_attention": circuits.spearman(causal, flat(ans_att["answer"])) if has_ans else None,
                },
            }
            path = os.path.join(out_dir, f"{task}_{configkey}_{args.mode}.json")
            os.makedirs(out_dir, exist_ok=True)
            with open(path, "w") as f:
                json.dump(report, f, indent=2)
            print(f"Saved ablation report: {path}")

            print(f"Baseline accuracy (%): " + ", ".join(f"{k}-shot {base[k]['accuracy']:.1f}" for k in args.shots))
            print(f"{'rank':>4}  {'head':>6}  {'acc drop k>=1':>13}  {'logp drop k>=1':>14}  {'attn ind.':>9}  {'rep ind.':>8}  {'prev tok':>8}")
            for rank, hd in enumerate(ranking[:10]):
                r = next(r for r in heads if r["head"] == hd)
                lp = r["logprob_drop_mean_k1plus"]
                print(f"{rank + 1:>4}  L{hd[0]}H{hd[1]:<3}  {r['accuracy_drop_mean_k1plus']:>13.2f}  {lp if lp is not None else float('nan'):>14.3f}  "
                      f"{r['induction_template']:>9.3f}  {r['induction_repeated']:>8.3f}  {r['prev_token']:>8.3f}")
            print(f"Spearman(causal, attention induction score) = {_fmt(report['spearman']['vs_induction_template'])}; "
                  f"top by attention: L{attn_rank[0]['head'][0]}H{attn_rank[0]['head'][1]}, top by ablation: L{ranking[0][0]}H{ranking[0][1]}")
            if has_ans:
                print(f"Spearman(causal, answer attention on task prompts) = {_fmt(report['spearman']['vs_answer_attention'])}; "
                      f"top by answer attention: L{ans_rank[0]['head'][0]}H{ans_rank[0]['head'][1]} ({ans_rank[0]['answer_attention']:.2f})")
            if not args.no_plots:
                plot_ablation(report, os.path.join(plot_dir, f"ablation_{task}_{configkey}_{args.mode}.png"))


if __name__ == "__main__":
    main()
