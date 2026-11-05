"""
Activation patching between clean and corrupted prompts, to locate the ICL circuit.

Clean prompt: a normal k-shot prompt. Corrupted prompt: the same prompt (same length, same query) with the
in-context example answers changed so that they imply a different query answer (see
circuits.corrupt_item). The clean run's per-head outputs and residual streams are cached and patched,
one site at a time, into the corrupted run; we measure how much of the clean answer's log-probability is
restored:
    restored = (logp_patched - logp_corrupt) / (logp_clean - logp_corrupt)     (means over pairs)
1 = the patched activation alone carries everything the clean context contributed, 0 = nothing.

    python scripts/activation_patching.py --tasks decoding --configs tt-49k --seed 0

Writes results/seed{N}/interpretability/patching/{task}_{config}.json and heatmaps (per layer x head,
per residual site x position counted back from the end of the prompt) to results/seed{N}/plots/interpretability/.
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


def restored_fraction(lp_patched, lp_clean, lp_corrupt, min_gap=1e-9):
    """None when the clean/corrupted gap is too small for the ratio to mean anything."""
    gap = lp_clean - lp_corrupt
    return float((lp_patched - lp_corrupt) / gap) if abs(gap) > min_gap else None


@torch.no_grad()
def patching_study(model, clean, corrupt, device='cpu', window=24, min_gap=0.05):
    """
    Per-head and per-(residual site, relative position) restored fractions. Returns a dict.
    If |logp_clean - logp_corrupt| <= min_gap (nats) the fractions are NaN; the raw patched log-probs are always kept.
    """
    model.eval()
    inp_c, tgt, spans, plens = circuits.encode_items(model.stoi, clean, model.max_len)
    inp_x, tgt_x, spans_x, plens_x = circuits.encode_items(model.stoi, corrupt, model.max_len)
    assert inp_c.shape == inp_x.shape and plens == plens_x, "clean and corrupted prompts must have equal token lengths"
    inp_c, inp_x = inp_c.to(device), inp_x.to(device)
    lp = lambda logits: circuits.answer_logprobs_from_logits(logits, tgt, spans).mean().item()

    logits_c, cache = model.run_with_cache(inp_c)
    logits_x = model(inp_x)
    lp_c, lp_x = lp(logits_c), lp(logits_x)
    per_item_c = circuits.answer_logprobs_from_logits(logits_c, tgt, spans).cpu().numpy()
    per_item_x = circuits.answer_logprobs_from_logits(logits_x, tgt, spans).cpu().numpy()

    L, H = len(model.blocks), model.blocks[0].attn.n_heads
    head_res = np.zeros((L, H))
    head_lp = np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            with model.patch_heads({(l, h): cache["head_out"][l][:, :, h]}):
                v = lp(model(inp_x))
            head_lp[l, h] = v
            f = restored_fraction(v, lp_c, lp_x, min_gap)
            head_res[l, h] = np.nan if f is None else f

    # Residual stream: sites 0..L (block inputs, then ln_f input) x positions counted back from the prompt end
    T = inp_c.shape[1]
    window = min(window, min(plens))
    rel = list(range(-window + 1, 1))         # 0 = last prompt token (predicts the first answer token)
    pos_res = np.zeros((L + 1, len(rel)))
    pos_lp = np.zeros((L + 1, len(rel)))
    differs = []
    for j, r in enumerate(rel):
        mask = torch.zeros(inp_c.shape, dtype=torch.bool, device=device)
        for b, p in enumerate(plens):
            if 0 <= p - 1 + r < T:
                mask[b, p - 1 + r] = True
        differs.append(float((inp_c[mask] != inp_x[mask]).float().mean().item()) if mask.any() else 0.0)
        for site in range(L + 1):
            with model.patch_resid({site: cache["resid"][site]}, positions=mask):
                v = lp(model(inp_x))
            pos_lp[site, j] = v
            f = restored_fraction(v, lp_c, lp_x, min_gap)
            pos_res[site, j] = np.nan if f is None else f

    first = clean[0]["prompt"]
    labels = [repr(first[len(first) - 1 + r])[1:-1] if len(first) - 1 + r >= 0 else "" for r in rel]
    return {
        "n_pairs": len(clean),
        "logprob_clean": lp_c, "logprob_corrupt": lp_x, "min_gap": min_gap,
        "gap_too_small": bool(abs(lp_c - lp_x) <= min_gap),
        "frac_pairs_clean_better": float(np.mean(per_item_c > per_item_x)),
        "head_restored": head_res.tolist(), "head_logprob": head_lp.tolist(),
        "resid_sites": [f"block{l}_in" for l in range(L)] + ["ln_f_in"],
        "positions": rel, "position_tokens_example": labels, "position_token_differs": differs,
        "resid_restored": pos_res.tolist(), "resid_logprob": pos_lp.tolist(),
    }


def plot_patching(report, path):
    res = report["results"]
    L, H = report["n_layers"], report["n_heads"]
    head = np.asarray(res["head_restored"], dtype=float)
    pos = np.asarray(res["resid_restored"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(5 + 0.45 * pos.shape[1] + 0.6 * H, 2.5 + 0.7 * (L + 1)),
                             gridspec_kw={"width_ratios": [max(H, 2), max(pos.shape[1], 4)]})
    top = np.unravel_index(np.nanargmax(head), head.shape) if np.isfinite(head).any() else None
    head_heatmap(axes[0], head, "Restored log p (clean answer)\nper head (all positions)", diverging=True, vmin=-1, vmax=1,
                 highlight=[tuple(int(i) for i in top)] if top is not None else None)
    xt = [f"{p}\n{t}" for p, t in zip(res["positions"], res["position_tokens_example"])]
    head_heatmap(axes[1], pos, "Restored log p, residual stream per site x position", diverging=True, vmin=-1, vmax=1,
                 xlabel="Position from prompt end (example token)", ylabel="Residual site", xticklabels=xt,
                 yticklabels=res["resid_sites"], fmt=".1f", annotate=pos.size <= 128)
    fig.suptitle(f"{report['config']} | {report['task']} | seed {report['seed']} | {report['n_shots']}-shot | "
                 f"log p clean {res['logprob_clean']:.2f} vs corrupt {res['logprob_corrupt']:.2f}", fontsize=10)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description="Activation patching (clean -> corrupted prompts) per head and per residual-stream position.")
    parser.add_argument("--tasks", type=str, nargs="+", default=['decoding'], help="Tasks to analyse.")
    parser.add_argument("--configs", type=str, nargs="+", required=True, help="Model configs to analyse.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed of the training run (checkpoints/{task}/{config}/seed{N}/).")
    parser.add_argument("--n_pairs", type=int, default=100, help="Clean/corrupted prompt pairs.")
    parser.add_argument("--n_shots", type=int, default=3, help="In-context examples per prompt.")
    parser.add_argument("--window", type=int, default=24, help="Residual positions patched, counted back from the end of the prompt.")
    parser.add_argument("--min_gap", type=float, default=0.05, help="Minimum clean-corrupt log-prob gap (nats) for restored fractions to be reported.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path (single task/config).")
    parser.add_argument("--step", type=int, default=None, help="Use checkpoint model-step-{step}.pt instead of best/latest.")
    parser.add_argument("--data_seed", type=int, default=0, help="Seed for the prompt pairs.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default results/seed{N}/interpretability/patching).")
    parser.add_argument("--no_plots", action="store_true", help="Skip plotting.")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = args.out_dir or os.path.join(interp_dir(args.seed), "patching")
    plot_dir = os.path.join(results_dir(args.seed), "plots", "interpretability")

    for task in args.tasks:
        for configkey in args.configs:
            set_seed(args.seed)
            try:
                model, ckpt = load_run_model(task, configkey, args.seed, device, checkpoint=args.checkpoint, step=args.step)
            except FileNotFoundError as e:
                print(f"{e} Skipping.")
                continue
            print(f"\n--- Activation patching | {configkey} | {task} | seed {args.seed} | {ckpt} ---")
            clean, corrupt = circuits.make_patching_pairs(task, args.n_pairs, n_shots=args.n_shots, seed=args.data_seed, max_len=model.max_len)
            if not clean:
                print(f"Could not build clean/corrupted pairs for {task}. Skipping.")
                continue
            res = patching_study(model, clean, corrupt, device=device, window=args.window, min_gap=args.min_gap)
            report = {
                "meta": build_run_meta(args.seed, configkey=configkey, task=task, flags=args, device=device, checkpoint=ckpt),
                "seed": args.seed, "config": configkey, "task": task, "n_shots": args.n_shots,
                "n_layers": len(model.blocks), "n_heads": model.blocks[0].attn.n_heads,
                "metric": "restored = (logp_patched - logp_corrupt) / (logp_clean - logp_corrupt), logp of the clean answer, means over pairs",
                "example_pair": {"clean": clean[0], "corrupt": corrupt[0]},
                "results": res,
            }
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"{task}_{configkey}.json")
            with open(path, "w") as f:
                json.dump(report, f, indent=2)
            print(f"Saved patching report: {path}")
            print(f"log p(clean answer): clean {res['logprob_clean']:.3f} | corrupted {res['logprob_corrupt']:.3f} "
                  f"| clean better on {100 * res['frac_pairs_clean_better']:.0f}% of {res['n_pairs']} pairs")
            if res["gap_too_small"]:
                print(f"Warning: the corruption changes log p(clean answer) by <= {args.min_gap} nats (the model ignores the context); "
                      f"restored fractions are not reported, raw patched log-probs are in the JSON.")
            elif res["logprob_clean"] - res["logprob_corrupt"] < 0.5:
                print("Warning: small clean/corrupt gap; restored fractions are noisy.")
            head = np.asarray(res["head_restored"], dtype=float)
            order = np.argsort(-np.nan_to_num(head, nan=-np.inf), axis=None)[:5]
            if np.isfinite(head).any():
                print("Top heads by restored log p: " + ", ".join(f"L{l}H{h} {head[l, h]:.2f}" for l, h in (np.unravel_index(i, head.shape) for i in order)))
            if not args.no_plots:
                plot_patching(report, os.path.join(plot_dir, f"patching_{task}_{configkey}.png"))


if __name__ == "__main__":
    main()
