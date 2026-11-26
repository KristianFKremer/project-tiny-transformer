"""
How the answer attention develops: is the top head's attention spread evenly over the in-context answers while
the model copies (accuracy ~1/k), and does it then concentrate on the matching answer once key matching starts?

The dynamics logs (experiment.py --log_dynamics) only store the attention to the *matching* answer. This script
replays the run's dynamics checkpoints (checkpoints/{task}/{config}/seed{N}/dynamics/model-step-*.pt; runs made
with --no_dynamics_checkpoints, e.g. tt-808k / tt-3M in dynamics_lr, have none) on the same fixed prompts the
dynamics callback used (circuits.dynamics_eval_sets with the run's flags) and records, per head, the attention
from the answer position to (circuits.answer_attention)
    answer        the matching example's answer
    other_answer  a non-matching example's answer (mean over them)
    all_answers   all k answers together
    top_share     per prompt, max over answers / all answers (1/k = spread within the prompt, 1 = one answer)
    by_example    each example's answer by its position in the prompt
As a check, the max over heads of "answer" must reproduce the logged answer_attention (max_abs_diff_logged).

Phases come from the logged k-shot answer sources: copy phase = steps where at least half the answers come from
the context (correct + another example's answer) and accuracy is still below 50%; final = the last step.
Heads: the "answer head" has the highest final answer attention; the "copy head" has the highest all_answers
attention averaged over the copy phase. Uniform spreading gives answer = other_answer and share
(answer / all_answers) = 1/k.

    python scripts/answer_attention_dynamics.py --configs tt-141k-lr3e-3 --seeds 0 1 2 3 4
    python scripts/answer_attention_dynamics.py --sweep dynamics_lr --checkpoint_root ../project-tiny-transformer/checkpoints \\
        --results_root ../project-tiny-transformer/results --out_root results

Reads results_root/seed{N}/logs/{task}/{config}/dynamics_log.json. Writes (under --out_root, default --results_root)
    seed{N}/interpretability/answer_attention_dynamics/{task}_{config}.json    per run (all steps, all heads)
    aggregate/{name}_answer_attention_dynamics.csv                             copy phase / final values per run
    plots/dynamics/answer_attention_{task}_{config}.png                        per config, mean ± std over seeds
"""
import os
import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(REPO_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import glob
import json
import re

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation import circuits
from src.plots.interp_plots import SHOT_COLORS, SHOT_MARKERS, INK, MUTED, save
from src.runs import (RESULTS_ROOT, CHECKPOINT_ROOT, dynamics_log_path, load_dynamics_log, resolve_checkpoint_dir,
                      load_run_model, build_run_meta, interp_dir)

FIELDS = ("answer", "other_answer", "all_answers", "top_share")
DATASET_FLAGS = ("digit_level", "rule_diversity", "mapping_ood_type", "decoding_reversal", "hard_icl", "exclude_family_idx")


def dynamics_checkpoints(task, config, seed, root):
    """{step: path} of the run's dynamics checkpoints. Loaded by path: find_checkpoint(step=...) prefers the regular
    model-step-{step}.pt, which at multiples of the checkpoint interval is a different model (saved at another point
    of the step) and does not reproduce the logged dynamics."""
    d = os.path.join(resolve_checkpoint_dir(task, config, seed, root), "dynamics")
    return {int(re.search(r"model-step-(\d+)\.pt$", p).group(1)): p for p in glob.glob(os.path.join(d, "model-step-*.pt"))}


def attn_items_for(task, log, attn_shots=3):
    """The answer-attention prompts the run's dynamics callback used: same seed, sample count, dataset flags and
    k-shot sets (read from the logged icl keys; they are drawn before the attention prompts)."""
    meta = log["meta"]
    flags = meta.get("flags") or {}
    kw = {f: flags[f] for f in DATASET_FLAGS if f in flags}
    shots = tuple(int(k) for k in log["records"][0].get("icl", {}))   # insertion order = the order they were drawn in
    _, items = circuits.dynamics_eval_sets(task, n_samples=flags.get("dynamics_samples", 50), shots=shots, seed=meta["seed"],
                                           attn_shots=attn_shots, **kw)
    return items


def replay(task, config, seed, results_root, checkpoint_root, device, attn_shots=3):
    """Per-step attention breakdown for one run, or None if it has no dynamics log or no dynamics checkpoints."""
    path = dynamics_log_path(task, config, seed, root=results_root)
    if not os.path.exists(path):
        return None
    log = load_dynamics_log(path)
    if log is None:
        return None
    logged = {r["step"]: r for r in log.get("records", [])}
    ckpts = dynamics_checkpoints(task, config, seed, checkpoint_root)
    steps = sorted(s for s in ckpts if s in logged)
    if not steps:
        return None
    items = attn_items_for(task, log, attn_shots)
    recs, diffs = [], []
    for step in steps:
        model, _ = load_run_model(task, config, seed, device, checkpoint=ckpts[step])
        att = circuits.answer_attention(model, items, device=device)
        if not att["n_items"]:
            return None   # query key never in the context (e.g. mapping)
        lr = logged[step]
        if lr.get("answer_attention") is not None:
            diffs.append(abs(float(att["answer"].max()) - lr["answer_attention"]))
        src = (lr.get("icl", {}).get(str(attn_shots)) or {})
        recs.append({"step": step, **{f: np.round(att[f], 5).tolist() for f in FIELDS},
                     "by_example": None if att["by_example"] is None else np.round(att["by_example"], 5).tolist(),
                     "accuracy": src.get("accuracy"), "sources": src.get("sources")})
    return {"task": task, "config": config, "seed": seed, "attn_shots": attn_shots, "n_items": att["n_items"],
            "max_abs_diff_logged": max(diffs) if diffs else None, "records": recs}


def copy_phase(rep):
    """Indices of the copy-phase records: >= half the answers from the context, accuracy still < 50%."""
    out = []
    for i, r in enumerate(rep["records"]):
        s, acc = r.get("sources") or {}, r.get("accuracy")
        if s.get("correct") is None or acc is None:
            continue
        if s["correct"] + s["context"] >= 0.5 and acc < 0.5:
            out.append(i)
    return out


def head_series(rep, head):
    """{field: array over steps} for one head (layer, head), plus share = answer / all_answers."""
    l, h = head
    out = {f: np.array([r[f][l][h] for r in rep["records"]]) for f in FIELDS}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["share"] = np.where(out["all_answers"] > 0, out["answer"] / out["all_answers"], np.nan)
    return out


def summarize(rep):
    """Copy-phase and final values for the answer head and the copy head (see the module docstring)."""
    recs, k = rep["records"], rep["attn_shots"]
    final = np.asarray(recs[-1]["answer"])
    answer_head = tuple(int(x) for x in np.unravel_index(np.argmax(final), final.shape))
    cp = copy_phase(rep)
    row = {"task": rep["task"], "config": rep["config"], "seed": rep["seed"], "k": k, "uniform_share": 1 / k,
           "n_copy_steps": len(cp), "copy_from": recs[cp[0]]["step"] if cp else None, "copy_to": recs[cp[-1]]["step"] if cp else None,
           "max_abs_diff_logged": rep["max_abs_diff_logged"], "answer_head": f"L{answer_head[0]}H{answer_head[1]}"}
    heads = {"answer_head": answer_head}
    if cp:
        mean_all = np.mean([np.asarray(recs[i]["all_answers"]) for i in cp], axis=0)
        ch = tuple(int(x) for x in np.unravel_index(np.argmax(mean_all), mean_all.shape))
        heads["copy_head"] = ch
        row["copy_head"] = f"L{ch[0]}H{ch[1]}"
    for name, head in heads.items():
        s = head_series(rep, head)
        for f in (*FIELDS, "share"):
            row[f"{name}_final_{f}"] = round(float(s[f][-1]), 4)
            row[f"{name}_copy_{f}"] = round(float(np.nanmean(s[f][cp])), 4) if cp else None
    if cp and recs[0]["by_example"] is not None:   # where the copy head looks during copying, by example position
        l, h = heads["copy_head"]
        by = np.mean([np.asarray(recs[i]["by_example"])[l, h] for i in cp], axis=0)
        row["copy_head_copy_by_example"] = " ".join(f"{v:.3f}" for v in by)
    return row


def plot_config(task, config, reps, path):
    """Answer head's attention to the matching / other / all answers over training, plus the k-shot sources."""
    from plot_dynamics import aggregate
    k = next(iter(reps.values()))["attn_shots"]
    per_seed = {}
    for seed, rep in reps.items():
        row = summarize(rep)
        head = tuple(int(x) for x in re.findall(r"\d+", row["answer_head"]))
        steps = np.array([r["step"] for r in rep["records"]], dtype=float)
        s = head_series(rep, head)
        src = [r.get("sources") or {} for r in rep["records"]]
        per_seed[seed] = {**{f: (steps, s[f]) for f in (*FIELDS, "share")},
                          "correct": (steps, np.array([np.nan if x.get("correct") is None else x["correct"] for x in src])),
                          "context": (steps, np.array([np.nan if x.get("context") is None else x["context"] for x in src]))}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    x_of = lambda g: g + 1

    def band(ax, name, i, label):
        g, m, sd, _ = aggregate(per_seed, name)
        ax.plot(x_of(g), m, color=SHOT_COLORS[i], marker=SHOT_MARKERS[i], markersize=4, linewidth=2, label=label)
        if len(per_seed) > 1:
            ax.fill_between(x_of(g), m - sd, m + sd, color=SHOT_COLORS[i], alpha=0.15, linewidth=0)

    band(axes[0], "answer", 0, "matching answer")
    band(axes[0], "other_answer", 1, "a non-matching answer (mean)")
    band(axes[0], "all_answers", 2, f"all {k} answers (sum)")
    axes[0].axhline(1 / k, color=MUTED, linestyle=":", linewidth=1)
    axes[0].set_title(f"Answer head (top final answer attention, per seed); dotted 1/{k}", color=INK, fontsize=10)
    axes[0].set_ylabel("Attention from the answer position", color=MUTED)
    band(axes[1], "share", 0, "matching / all answers")
    band(axes[1], "top_share", 1, "largest answer / all answers, per prompt")
    axes[1].axhline(1 / k, color=MUTED, linestyle=":", linewidth=1)
    axes[1].set_title(f"Selectivity of the answer head (1/{k} = spread evenly, 1 = one answer)", color=INK, fontsize=10)
    axes[1].set_ylabel("Share of answer attention on the match", color=MUTED)
    band(axes[2], "correct", 0, "correct")
    band(axes[2], "context", 1, "another example's answer")
    axes[2].axhline(1 / k, color=MUTED, linestyle=":", linewidth=1)
    axes[2].set_title(f"Answer sources, {k}-shot (from the dynamics log)", color=INK, fontsize=10)
    axes[2].set_ylabel("Fraction of greedy answers", color=MUTED)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.set_xlabel("Training step + 1 (log)", color=MUTED)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"{config} | {task} | {len(per_seed)} seed(s), mean ± std", color=INK)
    save(fig, path)


def main(argv=None):
    p = argparse.ArgumentParser(description="Replay dynamics checkpoints: attention to the matching vs the other in-context answers over training.")
    p.add_argument("--task", default="decoding")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--configs", nargs="+")
    g.add_argument("--sweep", help="Use this sweep's configs (src.configs.model_configs.SWEEPS).")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--attn_shots", type=int, default=3)
    p.add_argument("--results_root", default=RESULTS_ROOT, help="Where the dynamics logs are.")
    p.add_argument("--checkpoint_root", default=CHECKPOINT_ROOT)
    p.add_argument("--out_root", default=None, help="Where to write (default: --results_root).")
    p.add_argument("--name", default=None, help="Aggregate file prefix (default: --sweep, else 'custom').")
    p.add_argument("--device", default="cpu")
    p.add_argument("--no_plots", action="store_true")
    args = p.parse_args(argv)
    out_root = args.out_root or args.results_root
    name = args.name or args.sweep or "custom"
    if args.sweep:
        from src.configs.model_configs import SWEEPS
        configs = list(SWEEPS[args.sweep]["configs"])
    else:
        configs = args.configs

    rows = []
    for config in configs:
        reps = {}
        for seed in args.seeds:
            rep = replay(args.task, config, seed, args.results_root, args.checkpoint_root, args.device, args.attn_shots)
            if rep is None:
                print(f"{config} seed {seed}: no dynamics log or dynamics checkpoints, skipped", flush=True)
                continue
            rep["meta"] = build_run_meta(seed, configkey=config, task=args.task, flags=args, device=args.device)
            path = os.path.join(interp_dir(seed, out_root), "answer_attention_dynamics", f"{args.task}_{config}.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(rep, f)
            reps[seed] = rep
            row = summarize(rep)
            rows.append(row)
            cp = (f"copy {row['copy_from']}-{row['copy_to']}: {row['copy_head']} all {row['copy_head_copy_all_answers']:.2f} "
                  f"share {row['copy_head_copy_share']:.2f} top {row['copy_head_copy_top_share']:.2f} by example [{row.get('copy_head_copy_by_example')}]"
                  if row["n_copy_steps"] else "no copy phase")
            print(f"{config} seed {seed}: {cp} | final {row['answer_head']} match {row['answer_head_final_answer']:.2f} "
                  f"other {row['answer_head_final_other_answer']:.2f} share {row['answer_head_final_share']:.2f} "
                  f"| check {row['max_abs_diff_logged']:.1e}", flush=True)
        if reps and not args.no_plots:
            plot_config(args.task, config, reps, os.path.join(out_root, "plots", "dynamics", f"answer_attention_{args.task}_{config}.png"))
    if rows:
        out = os.path.join(out_root, "aggregate", f"{name}_answer_attention_dynamics.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
