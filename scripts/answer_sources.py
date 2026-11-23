"""
Where do a model's answers come from, and which heads fetch them?

For every run (task x config x seed):
  1. Answer sources: greedy answers to k-shot prompts (k = 1..5) are classified as
       correct   the true answer
       context   the answer of another in-context example (copied from the context, wrong key)
       other     anything else
     A model that copies a value from the context without matching the key scores ~1/k.
  2. Answer attention: per head, the mean attention from the answer position to the matching example's
     answer and to its key, on real --attn_shots-shot prompts (tasks whose query key occurs in the
     context, i.e. decoding; for mapping it is empty).
  3. Joint ablation: the top-n heads by answer attention are ablated together (n in --joint_n) and the
     answer sources are measured again; --n_random draws of n random heads serve as the control.
     Single-head ablation (ablate_heads.py) misses heads that back each other up.

    python scripts/answer_sources.py --tasks decoding --configs tt-92k-lr3e-3 --seeds 0
    python scripts/answer_sources.py --tasks decoding --selected_from scaling_lr_probe --seeds 0 1 2 3 4

--selected_from SWEEP uses, per task, the LR chosen in results/aggregate/{SWEEP}_lr_selection.csv
(configs {base}-lr{lr}). Writes
    results/seed{N}/interpretability/answer_sources/{task}_{config}.json     per run
    results/aggregate/{name}_answer_sources.json / .csv                       sources per task/config/k, mean ± std over seeds
    results/aggregate/{name}_answer_heads.csv                                 answer attention and joint ablation per task/config
    results/plots/aggregate/{name}_answer_sources_{task}.png
({name}: --name, else the --selected_from sweep, else 'custom'.)
"""
import os
import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(REPO_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import json
import random

import numpy as np
import torch

from src.dataset.synthetic_dataset import SyntheticICLDataset
from src.evaluation import circuits
from src.configs.model_configs import lr_configkey
from src.runs import RESULTS_ROOT, interp_dir, load_run_model, build_run_meta
from src.utils import set_seed
from aggregate_seeds import summarize, write_csv, config_info

SOURCES = circuits.ANSWER_SOURCES


# --- Per run ---

@torch.no_grad()
def predict(model, items, device, batch_size=100):
    """Greedy answer (up to the first newline, stripped) for every {'prompt', 'answer'} item."""
    model.eval()
    stoi, itos = model.stoi, model.itos
    max_new = max(len(it['answer']) for it in items) + 1
    out = []
    for i in range(0, len(items), batch_size):
        prompts = [[stoi.get(c, 0) for c in it['prompt']] for it in items[i:i + batch_size]]
        gens = model.greedy_generate(prompts, device=device, max_new=max_new, stop_id=stoi.get('\n', -1))
        out += [''.join(itos.get(t, '') for t in g if t != 0).split('\n')[0].strip() for g in gens]
    return out


def answer_sources(items, predictions):
    """{"correct"/"context"/"other": % of items, "copied_example": counts per example index of context answers, "n"}."""
    counts = dict.fromkeys(SOURCES, 0)
    k = max((len((circuits.example_layout(it['prompt']) or {"examples": []})["examples"]) for it in items), default=0)
    copied = [0] * k
    for it, p in zip(items, predictions):
        src, idx = circuits.classify_answer(it['prompt'], it['answer'], p)
        counts[src] += 1
        if idx is not None:
            copied[idx] += 1
    n = len(items)
    return {**{s: 100.0 * counts[s] / n if n else None for s in SOURCES}, "copied_example": copied, "n": n}


def sources_by_k(model, eval_sets, device):
    return {k: answer_sources(items, predict(model, items, device)) for k, items in eval_sets.items()}


def study(model, task, shots, n_samples, attn_shots, joint_n, n_random, mode, device, data_seed, mean_samples=200):
    """Answer sources, answer attention and joint ablation of one model (see the module docstring)."""
    L, H = len(model.blocks), model.blocks[0].attn.n_heads
    random.seed(data_seed)
    eval_sets = {k: SyntheticICLDataset(task=task, n_samples=n_samples, n_context=k).build_dataset(return_answer=True) for k in shots}
    attn_items = SyntheticICLDataset(task=task, n_samples=n_samples, n_context=attn_shots).build_dataset(return_answer=True)
    if mode == "mean":
        ref = SyntheticICLDataset(task=task, n_samples=mean_samples, n_context=(1, 5)).build_dataset(return_answer=True)
        inp, _, _, _ = circuits.encode_items(model.stoi, ref, model.max_len)
        model.compute_head_means(inp.to(device), pad_id=0)

    base = sources_by_k(model, eval_sets, device)
    att = circuits.answer_attention(model, attn_items, device=device)
    report = {"baseline": base, "attention": {"answer": att["answer"].tolist(), "key": att["key"].tolist(), "n_items": att["n_items"]},
              "joint": {}, "random": {}}
    if not att["n_items"]:
        return report
    order = [(int(l), int(h)) for l, h in zip(*np.unravel_index(np.argsort(-att["answer"], axis=None, kind="stable"), (L, H)))]
    report["top_heads"] = [list(h) for h in order]
    rng = np.random.default_rng(data_seed)
    all_heads = [(l, h) for l in range(L) for h in range(H)]
    for n in joint_n:
        if n > (L * H) // 2:
            continue
        heads = order[:n]
        with model.ablate_heads({hd: mode for hd in heads}):
            report["joint"][n] = {"heads": [list(h) for h in heads], "sources": sources_by_k(model, eval_sets, device)}
        draws = []
        for _ in range(n_random):
            pick = [all_heads[i] for i in rng.choice(len(all_heads), n, replace=False)]
            with model.ablate_heads({hd: mode for hd in pick}):
                draws.append({"heads": [list(h) for h in pick], "sources": sources_by_k(model, eval_sets, device)})
        report["random"][n] = draws
    return report


# --- Across seeds ---

def selected_configs(sweep, task, results_root=RESULTS_ROOT):
    """LR-grid config names chosen for a task in {sweep}_lr_selection.csv, in file order."""
    with open(os.path.join(results_root, "aggregate", f"{sweep}_lr_selection.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == task and r["selected"] == "True"]
    return [lr_configkey(r["config"], float(r["lr"])) for r in rows]


def aggregate(reports, attn_shots):
    """reports: {(task, config): {seed: report}} -> (source rows per task/config/k, head rows per task/config)."""
    src_rows, head_rows = [], []
    for (task, config), by_seed in reports.items():
        info = {"task": task, "config": config, **config_info(config), "n_seeds": len(by_seed), "seeds": " ".join(map(str, sorted(by_seed)))}
        ks = sorted({int(k) for r in by_seed.values() for k in r["baseline"]})
        for k in ks:
            row = {**info, "k_shot": k, "chance_context_copy": 100.0 / k}
            for s in SOURCES:
                st = summarize([r["baseline"][str(k)][s] for r in by_seed.values() if str(k) in r["baseline"]])
                row.update({f"{s}_{m}": v for m, v in st.items() if m != "n"})
            src_rows.append(row)
        att = [np.asarray(r["attention"]["answer"]) for r in by_seed.values() if r["attention"]["n_items"]]
        hrow = dict(info)
        for name, vals in (("max_answer_attention", [a.max() for a in att]),
                           ("heads_over_half", [int((a > 0.5).sum()) for a in att]),
                           ("max_key_attention", [np.asarray(r["attention"]["key"]).max() for r in by_seed.values() if r["attention"]["n_items"]])):
            hrow.update({f"{name}_{m}": v for m, v in summarize(vals).items() if m != "n"})
        k = str(attn_shots)
        hrow.update({f"baseline_correct_{m}": v for m, v in summarize([r["baseline"][k]["correct"] for r in by_seed.values() if k in r["baseline"]]).items() if m != "n"})
        ns = sorted({int(n) for r in by_seed.values() for n in r["joint"]})
        for n in ns:
            top = [r["joint"][str(n)]["sources"][k]["correct"] for r in by_seed.values() if str(n) in r["joint"]]
            rnd = [float(np.mean([d["sources"][k]["correct"] for d in r["random"][str(n)]])) for r in by_seed.values() if r["random"].get(str(n))]
            hrow.update({f"top{n}_correct_mean": summarize(top)["mean"], f"top{n}_correct_std": summarize(top)["std"],
                         f"random{n}_correct_mean": summarize(rnd)["mean"], f"random{n}_correct_std": summarize(rnd)["std"]})
        head_rows.append(hrow)
    # Small models skip the larger n (at most half of all heads): same columns for every row
    cols = list(dict.fromkeys(c for r in head_rows for c in r))
    head_rows = [{c: r.get(c) for c in cols} for r in head_rows]
    return src_rows, head_rows


def plot_sources(rows, task, path, ks=(2, 3, 5)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in rows if r["task"] == task and r["params"]]
    ks = [k for k in ks if any(r["k_shot"] == k for r in rows)]
    if not ks:
        return
    colors = {"correct": "#2a7ab0", "context": "#e0a030", "other": "#b0b0b0"}
    labels = {"correct": "correct answer", "context": "another example's answer", "other": "not in the context"}
    fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 3.6), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ks):
        rk = sorted((r for r in rows if r["k_shot"] == k), key=lambda r: r["params"])
        x = np.arange(len(rk))
        bottom = np.zeros(len(rk))
        for s in SOURCES:
            v = np.array([r[f"{s}_mean"] or 0.0 for r in rk])
            ax.bar(x, v, bottom=bottom, color=colors[s], width=0.8, label=labels[s], edgecolor="white", linewidth=0.5)
            bottom += v
        ax.axhline(100.0 / k, color="#333333", linestyle="--", linewidth=1)
        ax.text(len(rk) - 0.5, 100.0 / k + 1.5, f"1/{k}", ha="right", va="bottom", fontsize=8, color="#333333")
        ax.set_xticks(x, [r["config"].split("-lr")[0] for r in rk], rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{k}-shot", fontsize=10)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("share of answers (%), mean over seeds")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    fig.suptitle(f"{task}: where the greedy answer comes from", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Answer sources (correct / copied from another example / other), answer attention and joint ablation of the answer heads.")
    p.add_argument("--tasks", nargs="+", default=["decoding"])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--configs", nargs="+", help="Configs to analyse (same for every task).")
    g.add_argument("--selected_from", help="Sweep whose {sweep}_lr_selection.csv gives the chosen-LR config per task.")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--shots", nargs="+", type=int, default=[1, 2, 3, 4, 5], help="k-shot sets for the answer sources.")
    p.add_argument("--n_samples", type=int, default=300, help="Prompts per k-shot set.")
    p.add_argument("--attn_shots", type=int, default=3, help="k of the prompts used for answer attention and as the headline k.")
    p.add_argument("--joint_n", nargs="+", type=int, default=[1, 2, 4, 8], help="Numbers of top answer-attention heads ablated together (at most half of all heads).")
    p.add_argument("--n_random", type=int, default=3, help="Random-head draws per n (control).")
    p.add_argument("--mode", choices=["zero", "mean"], default="mean")
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--results_root", default=RESULTS_ROOT)
    p.add_argument("--aggregate_only", action="store_true", help="Only aggregate existing per-run reports.")
    p.add_argument("--no_plots", action="store_true")
    args = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = args.name or args.selected_from or "custom"
    configs = {t: (args.configs or selected_configs(args.selected_from, t, args.results_root)) for t in args.tasks}

    reports = {}
    for task in args.tasks:
        for config in configs[task]:
            for seed in args.seeds:
                path = os.path.join(interp_dir(seed, args.results_root), "answer_sources", f"{task}_{config}.json")
                if args.aggregate_only:
                    if os.path.exists(path):
                        with open(path) as f:
                            reports.setdefault((task, config), {})[seed] = json.load(f)
                    continue
                set_seed(seed)
                try:
                    model, ckpt = load_run_model(task, config, seed, device)
                except FileNotFoundError as e:
                    print(f"{e} Skipping.")
                    continue
                rep = study(model, task, args.shots, args.n_samples, args.attn_shots, args.joint_n, args.n_random, args.mode, device, args.data_seed)
                rep = {"meta": build_run_meta(seed, configkey=config, task=task, flags=args, device=device, checkpoint=ckpt),
                       "task": task, "config": config, "seed": seed, "mode": args.mode, "attn_shots": args.attn_shots,
                       "n_layers": len(model.blocks), "n_heads": model.blocks[0].attn.n_heads, **rep}
                rep = json.loads(json.dumps(rep))   # int keys -> str, as when read back
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    json.dump(rep, f, indent=2)
                reports.setdefault((task, config), {})[seed] = rep
                k = str(args.attn_shots)
                b = rep["baseline"].get(k)
                att = np.asarray(rep["attention"]["answer"])
                joint = " ".join(f"top{n} {j['sources'][k]['correct']:.0f} (random {np.mean([d['sources'][k]['correct'] for d in rep['random'][n]]):.0f})"
                                 for n, j in rep["joint"].items()) if b else ""
                print(f"{task} {config} seed {seed}: {k}-shot correct/context/other {b['correct']:.0f}/{b['context']:.0f}/{b['other']:.0f}"
                      f" | max answer attention {att.max():.2f}, {(att > 0.5).sum()} heads > 0.5 | {joint}", flush=True)

    src_rows, head_rows = aggregate(reports, args.attn_shots)
    out_dir = os.path.join(args.results_root, "aggregate")
    meta = build_run_meta(None, name=name, seeds_requested=args.seeds, tasks=args.tasks, configs=configs, flags=args, device=device)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}_answer_sources.json"), "w") as f:
        json.dump({"meta": meta, "sources": src_rows, "heads": head_rows}, f, indent=2)
    write_csv(os.path.join(out_dir, f"{name}_answer_sources.csv"), src_rows)
    write_csv(os.path.join(out_dir, f"{name}_answer_heads.csv"), head_rows)
    print(f"Answer sources '{name}': {len(src_rows)} rows -> {out_dir}/{name}_answer_sources.csv, {name}_answer_heads.csv")
    if not args.no_plots:
        for task in args.tasks:
            plot_sources(src_rows, task, os.path.join(args.results_root, "plots", "aggregate", f"{name}_answer_sources_{task}.png"))


if __name__ == "__main__":
    main()
