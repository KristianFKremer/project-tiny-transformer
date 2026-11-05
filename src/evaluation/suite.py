import math
import torch
import json
import os
import re
import argparse
import glob
import sys
import subprocess

from src.model.tiny_transformer import TinyTransformer
from src.configs.model_configs import config
from src.dataset.synthetic_dataset import SyntheticICLDataset
from src.plots.visualize import (
    plot_training_progress, plot_icl_results, plot_emergence_results, 
    plot_model_scaling_metrics, plot_noise_robustness, plot_ood_accuracy, plot_induction_heads,
    parse_params
)

from src.evaluation.metrics import (
    calculate_edit_distance,
    calculate_lcs, 
    probe_induction_heads, 
    evaluate_icl_scaling
)
from src.evaluation.probes import (
    evaluate_label_flipping, 
    evaluate_noise_robustness, 
    evaluate_generalization, 
    generate_analysis_summary
)
from src.utils import get_task_vocab, set_seed
from src.runs import DEFAULT_SEED, EVAL_SEED, resolve_checkpoint_dir, find_checkpoint, results_dir, build_run_meta
from src.evaluation.circuits import preserved_rng


# --- Core Evaluation Functions ---

@torch.no_grad()
def greedy_generate(model, prompts, device='cpu', max_new=20, stop_id=-1):
    """
    Greedy continuation of every token list in prompts, all sequences decoded together.
    Sequences are right-padded, so under the causal mask the logits at each sequence's last real
    position are those of a single-sequence forward pass. Per sequence: at most max_new tokens and
    model.max_len in total; stops after generating the pad token (0) or stop_id.
    Returns the generated tokens per prompt (prompt excluded).
    """
    gens = [list(p) for p in prompts]
    budget = [min(max_new, model.max_len - len(p)) for p in prompts]
    out = [[] for _ in prompts]
    active = [i for i, b in enumerate(budget) if b > 0]
    while active:
        lens = [len(gens[i]) for i in active]
        T = max(lens)
        x = torch.tensor([gens[i] + [0] * (T - len(gens[i])) for i in active], device=device)
        logits = model(x)
        nxt = logits[torch.arange(len(active)), torch.tensor(lens) - 1].argmax(dim=-1).tolist()
        still = []
        for i, t in zip(active, nxt):
            gens[i].append(t)
            out[i].append(t)
            if not (t == 0 or t == stop_id or len(gens[i]) >= model.max_len or len(out[i]) >= budget[i]):
                still.append(i)
        active = still
    return out


def evaluate_model(model, dataset, task, batch_size=32, max_len=256, device='cpu', model_scale=None, json_path=None):
    """
    Standard Exact Match and Token Accuracy evaluation, plus the teacher-forced
    log-probability of the correct answer (natural log, answer tokens incl. the closing newline):
    avg_answer_logprob = mean over items of sum_t log p(a_t | prompt, a_<t)  (log p of the whole answer)
    avg_token_logprob  = mean over items of the per-token mean of the same terms
    avg_answer_prob    = mean over items of p(answer) = exp(answer log-prob)
    These are continuous counterparts of exact match (cf. Schaeffer et al., "emergence" as a metric artifact).
    """
    stoi, itos = model.stoi, model.itos
    model.eval()
    
    total_exact_matches = 0
    total_tokens, correct_tokens = 0, 0
    total_edit_distance = 0
    total_logprob, total_token_logprob, total_prob, n_scored = 0.0, 0.0, 0.0, 0
    
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i+batch_size]
            full_seqs, prompt_lens = [], []
            for item in batch:
                p_toks, a_toks = [stoi.get(c, 0) for c in item['prompt']], [stoi.get(c, 0) for c in item['answer']]
                full_seqs.append((p_toks + a_toks)[:max_len])
                prompt_lens.append(len(p_toks))
            
            max_batch_len = max(len(s) for s in full_seqs)
            padded = torch.tensor([s + [0]*(max_batch_len - len(s)) for s in full_seqs]).to(device)
            logits = model(padded[:, :-1])
            tgt = padded[:, 1:]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            gen_prompts = {}   # b_idx -> prompt tokens, for the items that are scored

            for b_idx in range(len(batch)):
                start, end = max(0, prompt_lens[b_idx] - 1), len(full_seqs[b_idx]) - 1
                if end > start:
                    pred = logits[b_idx, start:end].argmax(dim=-1)
                    actual = tgt[b_idx, start:end]
                    correct_tokens += (pred == actual).sum().item()
                    total_tokens += (end - start)

                    # Teacher-forced log-probability of the correct answer tokens
                    ans_lp = log_probs[b_idx, start:end].gather(-1, actual[:, None]).sum().item()
                    total_logprob += ans_lp
                    total_token_logprob += ans_lp / (end - start)
                    total_prob += math.exp(ans_lp)
                    n_scored += 1
                    gen_prompts[b_idx] = padded[b_idx, :prompt_lens[b_idx]].tolist()

            # Greedy generation for exact match and edit distance (whole batch at once)
            generated = greedy_generate(model, list(gen_prompts.values()), device=device, stop_id=stoi.get('\n', -1))
            for (b_idx, prompt), gen in zip(gen_prompts.items(), generated):
                gen_answer = ''.join([itos.get(t, '') for t in (prompt + gen)[prompt_lens[b_idx]:] if t != 0])
                true_answer = batch[b_idx]['answer'].strip()
                # Universal extraction: everything up to the first newline
                extracted_answer = gen_answer.split('\n')[0].strip()

                # Calculate edit distance on the extracted answer part
                total_edit_distance += calculate_edit_distance(extracted_answer, true_answer)

                if extracted_answer == true_answer:
                    total_exact_matches += 1
            
    results = {
        "exact_match_accuracy": (total_exact_matches / len(dataset)) * 100,
        "token_accuracy": (correct_tokens / total_tokens) * 100 if total_tokens > 0 else 0,
        "avg_edit_distance": total_edit_distance / len(dataset) if len(dataset) > 0 else 0,
        "avg_answer_logprob": total_logprob / n_scored if n_scored > 0 else None,
        "avg_token_logprob": total_token_logprob / n_scored if n_scored > 0 else None,
        "avg_answer_prob": total_prob / n_scored if n_scored > 0 else None,
        "n_samples": len(dataset),
    }

    if json_path and model_scale:
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        all_data = {}
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                try: all_data = json.load(f)
                except: all_data = {}
        
        if task not in all_data: all_data[task] = {}
        all_data[task][model_scale] = results
        with open(json_path, 'w') as f:
            json.dump(all_data, f, indent=2)

    return results

def save_raw_predictions(model, dataset, task, model_scale, device='cpu', n_samples=20, suffix="", results_root="results", meta=None):
    """Saves raw prompts and model outputs to a JSON file for manual inspection."""
    stoi, itos = model.stoi, model.itos
    model.eval()
    
    samples = dataset[:n_samples]
    predictions = []
    
    desc = f"{model_scale} {suffix}".strip()
    print(f"  Logging {len(samples)} raw predictions for {desc}...")
    
    with torch.no_grad():
        for item in samples:
            prompt_text = item['prompt']
            # Only present when a rule family was sampled (rule_diversity / family OOD)
            rule_family_idx = item.get('rule_family_idx')
            expected_answer = item['answer'].strip()
            
            p_toks = [stoi.get(c, 0) for c in prompt_text]
            gen_toks = list(p_toks)
            
            # Greedy generation
            max_gen = min(20, model.max_len - len(p_toks))
            stop_id = stoi.get('\n', -1)
            for _ in range(max_gen):
                out = model(torch.tensor([gen_toks]).to(device))
                nxt = out[0, -1, :].argmax().item()
                gen_toks.append(nxt)
                if nxt == 0 or nxt == stop_id or len(gen_toks) >= model.max_len: break
                
            gen_text = ''.join([itos.get(t, '') for t in gen_toks[len(p_toks):] if t != 0])
            
            # Universal extraction: everything up to the first newline
            extracted_answer = gen_text.split('\n')[0].strip()
            prediction = {
                "prompt": prompt_text,
                "expected_answer": expected_answer,
                "generated_text": gen_text,
                "extracted_answer": extracted_answer,
                "is_correct": extracted_answer == expected_answer,
            }
            if task == "mapping" and rule_family_idx is not None:
                prediction["rule_family_idx"] = rule_family_idx
            predictions.append(prediction)
            
    save_dir = os.path.join(results_root, "evaluation", "raw_predictions")
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{task}_{model_scale}_{suffix}.json" if suffix else f"{task}_{model_scale}.json"
    save_path = os.path.join(save_dir, filename)

    with open(save_path, "w") as f:
        json.dump({"meta": meta or {}, "predictions": predictions}, f, indent=2)
    print(f"  Raw predictions logged to {save_path}")


# --- Main Entry Point ---

def run_suite(model_scale, task, device='cpu', step=None,
              digit_level=False, rule_diversity=False,
              mapping_ood_type='extrapolation', decoding_reversal=False,
              hard_icl=False, exclude_family_idx=None, seed=DEFAULT_SEED, flags=None, eval_seed=EVAL_SEED):
    """
    Full evaluation of one (config, task, seed) run. Every evaluation set is drawn after
    set_seed(eval_seed), so standalone and in-training evaluation see identical prompts and all
    training seeds are scored on the same prompts. The caller's RNG state is restored afterwards.
    """
    with preserved_rng():
        set_seed(eval_seed)
        return _run_suite(model_scale, task, device=device, step=step, digit_level=digit_level,
                          rule_diversity=rule_diversity, mapping_ood_type=mapping_ood_type,
                          decoding_reversal=decoding_reversal, hard_icl=hard_icl,
                          exclude_family_idx=exclude_family_idx, seed=seed, flags=flags, eval_seed=eval_seed)


def _run_suite(model_scale, task, device='cpu', step=None,
               digit_level=False, rule_diversity=False,
               mapping_ood_type='extrapolation', decoding_reversal=False,
               hard_icl=False, exclude_family_idx=None, seed=DEFAULT_SEED, flags=None, eval_seed=EVAL_SEED):
    print(f"\n--- Running Evaluation Suite: {model_scale} | Task: {task} | Seed: {seed} | Eval seed: {eval_seed} ---")
    cfg = config(model_scale)

    # Vocabulary setup (consistent with training)
    stoi, itos = get_task_vocab(task)

    model = TinyTransformer(
        vocab_size=len(stoi), dim=cfg['dim'], depth=cfg['depth'], n_heads=cfg['n_heads'],
        stoi=stoi, itos=itos, configkey=model_scale, mlp_dim=cfg['mlp_dim'],
        max_len=cfg.get('max_len', 256), use_rope=True
    ).to(device)

    # Seeded layout checkpoints/{task}/{config}/seed{N}/ (falls back to the legacy dir for the default seed)
    ckpt_dir = resolve_checkpoint_dir(task, model_scale, seed)

    # Smart Checkpoint Loading: specific step, else best ICL -> best loss -> latest -> highest step
    target_ckpt = find_checkpoint(ckpt_dir, step=step)

    if not target_ckpt or not os.path.exists(target_ckpt):
        print(f"Skipping: No suitable checkpoint found in {ckpt_dir}"); return

    print(f"Loading checkpoint: {target_ckpt}")
    model.load_state_dict(torch.load(target_ckpt, map_location=device))

    # All outputs of this run go under results/seed{N}/
    res_dir = results_dir(seed)
    eval_glob = os.path.join(res_dir, "evaluation", "suite_*.json")
    plots_dir = os.path.join(res_dir, "plots")
    meta = build_run_meta(
        seed, configkey=model_scale, task=task, flags=flags,
        checkpoint=target_ckpt, step=step, eval_seed=eval_seed, digit_level=digit_level, rule_diversity=rule_diversity,
        mapping_ood_type=mapping_ood_type, decoding_reversal=decoding_reversal,
        hard_icl=hard_icl, exclude_family_idx=exclude_family_idx
    )

    flip_score, _ = evaluate_label_flipping(model, task, device=device, hard_icl=hard_icl)
    max_induction = probe_induction_heads(model, task, device)
    # Automatically generate induction head heatmap
    plot_induction_heads(model, model_scale, task, device=device, output_dir=os.path.join(plots_dir, "induction_heads"))
    lcs = calculate_lcs(model, task, device=device, digit_level=digit_level)
    noise_results = evaluate_noise_robustness(model, task, device=device, digit_level=digit_level, rule_diversity=rule_diversity, hard_icl=hard_icl)
    generalization_results = evaluate_generalization(
        model, task, evaluate_model, device=device,
        digit_level=digit_level, rule_diversity=rule_diversity,
        mapping_ood_type=mapping_ood_type, decoding_reversal=decoding_reversal,
        hard_icl=hard_icl, exclude_family_idx=exclude_family_idx
    )

    results = {
        "model_scale": model_scale,
        "task": task,
        "seed": seed,
        "eval_seed": eval_seed,
        "checkpoint": os.path.basename(target_ckpt),
        "lcs_score": lcs,
        "induction_score": max_induction,
        **evaluate_icl_scaling(model, task, evaluate_model, device=device, digit_level=digit_level, rule_diversity=rule_diversity, hard_icl=hard_icl),
        "flip_score": flip_score,
        **noise_results,
        **generalization_results,
        "meta": meta
    }

    # --- Logging Raw Predictions ---
    # 1. In-Distribution (ID) samples
    logging_ds_id = SyntheticICLDataset(
        task=task, n_samples=50, n_context=5, is_ood=False,
        digit_level=digit_level, rule_diversity=rule_diversity,
        mapping_ood_type=mapping_ood_type, decoding_reversal=decoding_reversal,
        hard_icl=hard_icl, exclude_family_idx=exclude_family_idx
    ).build_dataset(return_answer=True)
    save_raw_predictions(model, logging_ds_id, task, model_scale, device=device, suffix="id", results_root=res_dir, meta=meta)

    # 2. Out-of-Distribution (OOD) samples
    logging_ds_ood = SyntheticICLDataset(
        task=task, n_samples=50, n_context=5, is_ood=True,
        digit_level=digit_level, rule_diversity=rule_diversity,
        mapping_ood_type=mapping_ood_type, decoding_reversal=decoding_reversal,
        hard_icl=hard_icl, rule_family_idx=exclude_family_idx
    ).build_dataset(return_answer=True)
    save_raw_predictions(model, logging_ds_ood, task, model_scale, device=device, suffix="ood", results_root=res_dir, meta=meta)

    # 1. Standard Suite Results
    save_path = os.path.join(res_dir, "evaluation", f"suite_{task}.json")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    all_data = {}
    if os.path.exists(save_path):
        with open(save_path, "r") as f: all_data = json.load(f)
    all_data[model_scale] = results
    # Sort correctly by parameter count before saving
    all_data = {k: all_data[k] for k in sorted(all_data.keys(), key=parse_params)}
    with open(save_path, "w") as f: json.dump(all_data, f, indent=2)

    # 2. Emergence Results (consolidated for all tasks/scales as expected by visualize.py)
    emergence_path = os.path.join(res_dir, "icl_emergence_results.json")
    emerg_data = {}
    if os.path.exists(emergence_path):
        with open(emergence_path, "r") as f: emerg_data = json.load(f)

    if task not in emerg_data: emerg_data[task] = {}
    emerg_data[task][model_scale] = {
        "flip_score": flip_score,
        "lcs_score": lcs,
        "max_induction_score": max_induction,
        "seed": seed,
        "meta": meta
    }
    # Sort tasks and scales correctly by parameter count
    emerg_data[task] = {k: emerg_data[task][k] for k in sorted(emerg_data[task].keys(), key=parse_params)}
    with open(emergence_path, "w") as f: json.dump(emerg_data, f, indent=2)

    # 3. Generate analysis summary
    generate_analysis_summary(emerg_data, results_dir=res_dir)

    print(f"Results saved to {save_path}")
    for k, v in results.items():
        if k != "meta": print(f"  {k}: {v}")

    # Automatically update scaling plots
    print("  Updating scaling plots...")
    plot_model_scaling_metrics(results_path=eval_glob, output_dir=plots_dir)

    # Update consolidated noise JSON for this task with the current model's noise results
    try:
        noise_out = os.path.join(res_dir, "evaluation", f"noise_robustness_{task}.json")
        consolidated = {}
        if os.path.exists(noise_out):
            with open(noise_out, 'r') as f:
                try: consolidated = json.load(f)
                except: consolidated = {}

        # noise_results contains keys like 'noise_0.0_accuracy'
        if isinstance(noise_results, dict) and noise_results:
            model_map = {}
            for k, v in noise_results.items():
                m = re.search(r'noise_([0-9.]+)', k)
                if m:
                    model_map[m.group(1)] = v
                else:
                    try:
                        model_map[str(float(k))] = v
                    except Exception:
                        continue

            if model_map:
                consolidated[model_scale] = {kk: model_map[kk] for kk in sorted(model_map.keys(), key=lambda x: float(x))}
                consolidated[model_scale]["meta"] = meta
                # Sort consolidated by model scale correctly
                consolidated = {k: consolidated[k] for k in sorted(consolidated.keys(), key=parse_params)}
                os.makedirs(os.path.dirname(noise_out), exist_ok=True)
                with open(noise_out, 'w') as f:
                    json.dump(consolidated, f, indent=2)
                print(f"  Updated noise JSON: {noise_out}")
    except Exception as e:
        print(f"  Warning: failed to update noise JSON for {task}/{model_scale}: {e}")

    # Generate noise robustness plot for this task (safe to call repeatedly)
    try:
        print("\nGenerating plots...")
        plot_training_progress(log_dir=os.path.join(res_dir, "logs"), output_dir=plots_dir)
        plot_icl_results(results_path=eval_glob, output_dir=plots_dir)
        plot_emergence_results(results_path=emergence_path, output_dir=plots_dir)
        plot_model_scaling_metrics(results_path=eval_glob, output_dir=plots_dir)
        plot_noise_robustness(results_path=eval_glob, output_dir=plots_dir)
        plot_ood_accuracy(results_path=eval_glob, output_dir=plots_dir)
    except Exception as e:
        print(f"  Warning: failed to generate plots: {e}")

if __name__ == "__main__":
    # Automatically switch to venv if not already inside it
    if not sys.prefix.endswith('.venv'):
        venv_exe = os.path.join(os.getcwd(), '.venv', 'Scripts', 'python.exe') if os.name == 'nt' else os.path.join(os.getcwd(), '.venv', 'bin', 'python')
        if os.path.exists(venv_exe):
            print(f"  --> Redirecting to Virtual Environment: {venv_exe}")
            os.environ['PYTHONPATH'] = os.getcwd()
            sys.exit(subprocess.run([venv_exe] + sys.argv).returncode)

    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=['tt-8k', 'tt-26k', 'tt-150k'])
    parser.add_argument("--tasks", nargs="+", default=['addition', 'arithmetic_symbolic', 'mapping', 'decoding'])
    parser.add_argument("--step", type=int, default=None, help="Evaluate a specific step.")

    # Generalization-V2 Flags
    parser.add_argument("--digit_level", action="store_true", help="Use digit-level formatting for addition.")
    parser.add_argument("--rule_diversity", action="store_true", help="Enable rule diversity for mapping.")
    parser.add_argument("--mapping_ood_type", type=str, choices=['exponential', 'extrapolation', 'modulo'], default='extrapolation', help="OOD type for mapping.")
    parser.add_argument("--decoding_reversal", action="store_true", help="Enable soft reversal for decoding OOD.")
    parser.add_argument("--hard_icl", action="store_true", help="Enable strict ICL mode with symbolic ops and jitter.")

    # Reproducibility
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed of the training run to evaluate (checkpoints/{task}/{config}/seed{N}/).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Evaluate several seeds (overrides --seed).")
    parser.add_argument("--eval_seed", type=int, default=EVAL_SEED, help="Seed for the evaluation prompts (shared by all training seeds).")
    parser.add_argument("--exclude_family_idx", type=int, default=None, help="Rule family excluded in training (match the training run).")

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seeds = args.seeds if args.seeds else [args.seed]
    for seed in seeds:
        for task in args.tasks:
            for cfg in args.configs:
                run_suite(
                    cfg, task, device, step=args.step,
                    digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                    mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                    hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx,
                    seed=seed, flags=args, eval_seed=args.eval_seed
                )
