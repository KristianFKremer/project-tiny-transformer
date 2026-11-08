import argparse
import os
import glob
import re
import torch
import random
import math
import numpy as np
import json
import sys
import subprocess
import itertools
import torch.nn.functional as F
from tqdm import tqdm

from src.model.tiny_transformer import TinyTransformer
from src.configs.model_configs import config
from src.dataset.synthetic_dataset import SyntheticICLDataset
from src.utils import set_seed, get_task_vocab
from src.lr_finder import LRFinder
from src.runs import (DEFAULT_SEED, EVAL_SEED, checkpoint_dir, training_log_path, results_dir, build_run_meta,
                      dynamics_log_path, load_dynamics_log, dynamics_log_finished)
from src.evaluation.circuits import make_dynamics_fn, log_spaced_steps

# Optional imports for evaluation
try:
    from src.evaluation.suite import evaluate_model, run_suite, probe_induction_heads
    from src.plots.visualize import plot_training_progress, plot_icl_results
    HAS_EVAL = True
except ImportError:
    HAS_EVAL = False

def main():
    # Automatically switch to venv if not already inside it
    if not sys.prefix.endswith('.venv'):
        venv_exe = os.path.join(os.getcwd(), '.venv', 'Scripts', 'python.exe') if os.name == 'nt' else os.path.join(os.getcwd(), '.venv', 'bin', 'python')
        if os.path.exists(venv_exe):
            print(f"  --> Redirecting to Virtual Environment: {venv_exe}")
            os.environ['PYTHONPATH'] = os.getcwd()
            sys.exit(subprocess.run([venv_exe] + sys.argv).returncode)
    parser = argparse.ArgumentParser(description="Train TinyTransformer models on synthetic ICL tasks.")
    parser.add_argument("--configs", type=str, nargs="+", default=['tt-92k', 'tt-141k', 'tt-808k'], help="Model scales to train.")
    parser.add_argument("--tasks", type=str, nargs="+", default=['addition', 'arithmetic', 'arithmetic_symbolic', 'mapping', 'decoding'], help="Tasks to train on.")
    parser.add_argument("--infinite", action="store_true", help="Use infinite on-the-fly data generation.")
    parser.add_argument("--no_rope", action="store_true", help="Disable Rotary Positional Embeddings.")
    parser.add_argument("--no_eval", action="store_true", help="Disable automated evaluation after training.")
    parser.add_argument("--no_viz", action="store_true", help="Disable plotting after training.")
    parser.add_argument("--icl_early_stopping", action="store_true", help="Use ICL accuracy for early stopping.")
    parser.add_argument("--loss_early_stopping", action="store_true", help="Use validation loss for early stopping.")
    parser.add_argument("--steps", type=int, default=None, help="Override default training steps.")
    parser.add_argument("--train_until_convergence", action="store_true", help="Train infinitely until early stopping patience or 100%% ICL accuracy is reached.")
    parser.add_argument("--icl_halt", action="store_true", help="Stop training once the 3-shot ICL validation set reaches 100%% (default: train the full step budget; implied by --train_until_convergence).")
    parser.add_argument("--pause_at_step", type=int, default=None, help="Stop at this step under the full run's LR schedule, with an exact-resume checkpoint and without evaluation; running again without the flag continues the run (LR probes, see scripts/run_sweep.py).")
    # Generalization-V2 Flags
    parser.add_argument("--digit_level", action="store_true", help="Use digit-level formatting for addition.")
    parser.add_argument("--rule_diversity", action="store_true", help="Enable rule diversity for mapping.")
    parser.add_argument("--exclude_family_idx", type=int, default=None, help="Exclude specific rule family index from training (Split-Family strategy).")
    parser.add_argument("--mapping_ood_type", type=str, choices=['exponential', 'extrapolation', 'modulo'], default='extrapolation', help="OOD type for mapping.")
    parser.add_argument("--decoding_reversal", action="store_true", help="Enable soft reversal for decoding OOD.")
    parser.add_argument("--hard_icl", action="store_true", help="Enable strict ICL mode with symbolic ops and jitter.")
    # Reproducibility
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (re-applied before every config/task run).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Loop over several seeds in one invocation (overrides --seed).")
    parser.add_argument("--eval_seed", type=int, default=EVAL_SEED, help="Seed for the evaluation-suite prompts (shared by all training seeds).")
    # Learning rate (the per-run LR finder is itself a confound in controlled sweeps)
    parser.add_argument("--no_lr_finder", action="store_true", help="Skip the LR finder and train with the config's learning_rate.")
    parser.add_argument("--lr", type=float, default=None, help="Fixed learning rate for every run (implies --no_lr_finder).")
    # Training dynamics (phase change / transient ICL): induction & previous-token scores and k-shot ICL over steps
    parser.add_argument("--log_dynamics", action="store_true", help="Log induction / previous-token scores and 0-5-shot ICL accuracy + log-prob over training, with checkpoints at those steps.")
    parser.add_argument("--dynamics_interval", type=int, default=None, help="Also log dynamics every N steps (in addition to the log-spaced steps).")
    parser.add_argument("--dynamics_points", type=int, default=40, help="Number of log-spaced steps at which dynamics are logged.")
    parser.add_argument("--dynamics_samples", type=int, default=50, help="Prompts per k-shot set for the dynamics ICL evaluation.")
    parser.add_argument("--no_dynamics_checkpoints", action="store_true", help="Log dynamics without saving a checkpoint at every dynamics step.")
    args = parser.parse_args()
    if args.pause_at_step is not None:
        # A paused run must be a prefix of the full run: nothing may end it early or need its end
        clash = [f for f in ("icl_halt", "icl_early_stopping", "loss_early_stopping", "train_until_convergence", "log_dynamics") if getattr(args, f)]
        if clash:
            parser.error(f"--pause_at_step cannot be combined with {', '.join('--' + f for f in clash)}.")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seeds = args.seeds if args.seeds else [args.seed]
    print(f"Device: {device} | Seeds: {seeds}")

    use_loss_early_stopping = args.loss_early_stopping or args.train_until_convergence
    use_icl_early_stopping = args.icl_early_stopping or args.train_until_convergence
    use_icl_halt = args.icl_halt or args.train_until_convergence

    if args.train_until_convergence:
        print("Train-until-convergence enabled: using automatic early stopping.")

    for seed, configkey in itertools.product(seeds, args.configs):
        model_cfg = config(configkey)
        if args.train_until_convergence:
            steps = None
        else:
            steps = args.steps if args.steps else model_cfg['train_steps']
        # A pause at or beyond the step budget is just the full run
        pause_at = args.pause_at_step if args.pause_at_step is not None and args.pause_at_step < steps else None
        batch_size = model_cfg['batch_size']
        lr = args.lr if args.lr is not None else model_cfg['learning_rate']
        # Controlled-sweep configs set 'lr_finder': False so every run in a sweep shares one LR
        use_lr_finder = not args.no_lr_finder and args.lr is None and model_cfg.get('lr_finder', True)
        max_len = model_cfg.get('max_len', 256)
        
        for task in args.tasks:
            # Seed every run independently so results don't depend on run order or skipped runs
            set_seed(seed)
            run_results_dir = results_dir(seed)
            run_meta = build_run_meta(seed, configkey=configkey, task=task, flags=args, device=device)
            checkpoint_path = checkpoint_dir(task, configkey, seed)
            os.makedirs(checkpoint_path, exist_ok=True)
            print(f"\n--- Training {configkey} | Task: {task} | Seed: {seed} | Infinite: {args.infinite} ---")
            
            # Setup Datasets
            n_samples = 100
            n_context_train = (1, 5)
            n_context_test = (1, 5)
            
            # Build vocab helper
            stoi, itos = get_task_vocab(task)
            
            def tokenize(s):
                return [stoi.get(ch, 0) for ch in s]

            # Data functions
            if args.infinite:
                train_ds = SyntheticICLDataset(
                    task=task, n_samples=1, n_context=n_context_train,
                    digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                    mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                    hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx
                )
                test_ds = SyntheticICLDataset(
                    task=task, n_samples=n_samples, n_context=n_context_test,
                    digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                    mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                    hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx
                )
                test_data_list = test_ds.build_dataset(return_answer=True)

                def data_fn(bs):
                    full_sequences, masks = [], []
                    for _ in range(bs):
                        item = train_ds.generate_sequence(return_answer=True)
                        p_tokens, a_tokens = tokenize(item['prompt']), tokenize(item['answer'])
                        full = (p_tokens + a_tokens)[:max_len]
                        full_sequences.append(full)
                        m = [0] * (len(full) - 1)
                        for i in range(max(0, len(p_tokens)-1), len(m)): m[i] = 1
                        masks.append(m)
                    full_sequences = [s + [0]*(max_len - len(s)) for s in full_sequences]
                    masks = [m + [0]*(max_len - 1 - len(m)) for m in masks]
                    return torch.tensor(full_sequences)[:, :-1], torch.tensor(full_sequences)[:, 1:], torch.tensor(masks, dtype=torch.bool)

                def test_data_fn(bs):
                    batch = random.choices(test_data_list, k=bs)
                    full_sequences, masks = [], []
                    for item in batch:
                        p_tokens, a_tokens = tokenize(item['prompt']), tokenize(item['answer'])
                        full = (p_tokens + a_tokens)[:max_len]
                        full_sequences.append(full)
                        m = [0] * (len(full) - 1)
                        for i in range(max(0, len(p_tokens)-1), len(m)): m[i] = 1
                        masks.append(m)
                    full_sequences = [s + [0]*(max_len - len(s)) for s in full_sequences]
                    masks = [m + [0]*(max_len - 1 - len(m)) for m in masks]
                    return torch.tensor(full_sequences)[:, :-1], torch.tensor(full_sequences)[:, 1:], torch.tensor(masks, dtype=torch.bool)
            else:
                train_data = SyntheticICLDataset(
                    task=task, n_samples=100000, n_context=n_context_train,
                    digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                    mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                    hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx
                ).build_dataset(return_answer=True)
                test_data = SyntheticICLDataset(
                    task=task, n_samples=100, n_context=n_context_test,
                    digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                    mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                    hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx
                ).build_dataset(return_answer=True)

                def data_fn(bs):
                    items = random.choices(train_data, k=bs)
                    full_sequences, masks = [], []
                    for item in items:
                        p_tokens, a_tokens = tokenize(item['prompt']), tokenize(item['answer'])
                        full = (p_tokens + a_tokens)[:max_len]
                        full_sequences.append(full)
                        m = [0] * (len(full) - 1)
                        for i in range(max(0, len(p_tokens) - 1), len(m)):
                            m[i] = 1
                        masks.append(m)
                    full_sequences = [s + [0] * (max_len - len(s)) for s in full_sequences]
                    masks = [m + [0] * (max_len - 1 - len(m)) for m in masks]
                    t = torch.tensor(full_sequences)
                    mask_t = torch.tensor(masks, dtype=torch.bool)
                    return t[:, :-1], t[:, 1:], mask_t

                def test_data_fn(bs):
                    items = random.choices(test_data, k=bs)
                    full_sequences, masks = [], []
                    for item in items:
                        p_tokens, a_tokens = tokenize(item['prompt']), tokenize(item['answer'])
                        full = (p_tokens + a_tokens)[:max_len]
                        full_sequences.append(full)
                        m = [0] * (len(full) - 1)
                        for i in range(max(0, len(p_tokens) - 1), len(m)):
                            m[i] = 1
                        masks.append(m)
                    full_sequences = [s + [0] * (max_len - len(s)) for s in full_sequences]
                    masks = [m + [0] * (max_len - 1 - len(m)) for m in masks]
                    t = torch.tensor(full_sequences)
                    mask_t = torch.tensor(masks, dtype=torch.bool)
                    return t[:, :-1], t[:, 1:], mask_t

            # Model (RNG state captured so a --log_dynamics retrain can rebuild the identical run)
            rng_before_model = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            model = TinyTransformer(
                vocab_size=len(stoi), dim=model_cfg['dim'], depth=model_cfg['depth'],
                n_heads=model_cfg['n_heads'], stoi=stoi, itos=itos, configkey=configkey,
                mlp_dim=model_cfg['mlp_dim'], dropout=model_cfg.get('dropout', 0.1),
                max_len=max_len, use_rope=not args.no_rope
            )

            # Checkpoint loading
            latest_step = 0
            checkpoints = glob.glob(f"{checkpoint_path}model-step-*.pt")
            if checkpoints:
                latest_ckpt = max(checkpoints, key=lambda x: int(re.search(r"model-step-(\d+)", x).group(1)))
                latest_step = int(re.search(r"model-step-(\d+)", latest_ckpt).group(1))
                print(f"Resuming from {latest_ckpt}")
                model.load_state_dict(torch.load(latest_ckpt, map_location=device))
            if pause_at is not None and latest_step >= pause_at:
                print(f"Already trained to step {latest_step} (--pause_at_step {pause_at}): nothing to do.")
                continue

            # Dynamics logs must cover the whole run. If the log is missing, or was interrupted before
            # reaching the checkpoint we would resume from (e.g. a killed retrain of a finished run), training
            # restarts from the latest exactly-resumable step the log covers, else from step 0.
            # Dynamics logging leaves the RNG stream untouched, so the retrained model is the same run.
            dynamics_file = dynamics_log_path(task, configkey, seed) if args.log_dynamics else None
            dyn_log = load_dynamics_log(dynamics_file) if dynamics_file else None
            dyn_last = dyn_log["records"][-1].get("step", -1) if dyn_log and dyn_log.get("records") else -1
            if dynamics_file and latest_step > 0 and not dynamics_log_finished(dyn_log) and dyn_last < latest_step:
                # Exact-resume points (model + training state) the partial dynamics log already covers
                states = glob.glob(f"{checkpoint_path}train_state-step-*.pt")
                resumable = sorted(k for k in (int(re.search(r"train_state-step-(\d+)", p).group(1)) for p in states)
                                   if k <= dyn_last and os.path.exists(f"{checkpoint_path}model-step-{k}.pt"))
                if resumable:
                    latest_step = resumable[-1]
                    print(f"Dynamics log stops at step {dyn_last}: resuming from step {latest_step} to complete it.")
                    model.load_state_dict(torch.load(f"{checkpoint_path}model-step-{latest_step}.pt", map_location=device))
                else:
                    print(f"No complete dynamics log for this run (last logged step {dyn_last}): retraining from step 0 to record it.")
                    latest_step = 0
                    random.setstate(rng_before_model[0]); np.random.set_state(rng_before_model[1]); torch.set_rng_state(rng_before_model[2])
                    model = TinyTransformer(
                        vocab_size=len(stoi), dim=model_cfg['dim'], depth=model_cfg['depth'],
                        n_heads=model_cfg['n_heads'], stoi=stoi, itos=itos, configkey=configkey,
                        mlp_dim=model_cfg['mlp_dim'], dropout=model_cfg.get('dropout', 0.1),
                        max_len=max_len, use_rope=not args.no_rope
                    )
            dynamics_kwargs = {}
            if dynamics_file:
                dynamics_kwargs = dict(
                    dynamics_fn=make_dynamics_fn(
                        task, n_samples=args.dynamics_samples, seed=seed, device=device,
                        digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                        mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                        hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx
                    ),
                    dynamics_steps=log_spaced_steps(steps if steps is not None else 50000, n_points=args.dynamics_points),
                    dynamics_interval=args.dynamics_interval,
                    dynamics_file=dynamics_file,
                    dynamics_checkpoints=not args.no_dynamics_checkpoints,
                )

            log_file = training_log_path(task, configkey, seed, infinite=args.infinite)
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            
            icl_eval_set = SyntheticICLDataset(
                task=task, n_samples=200, n_context=3,
                digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx
            ).build_dataset(return_answer=True)
            icl_eval_fn = lambda dataset=None, t=task, s=stoi, i=itos: model.quick_icl_eval(t, s, i, device=device, dataset=dataset, return_logprob=True)
            # Find optimal learning rate (only if starting fresh and not using a fixed LR)
            run_lr = lr
            lr_source = "fixed_cli" if args.lr is not None else "config"
            if latest_step == 0 and use_lr_finder:
                print(f"Running LR finder for {configkey} | {task}...")
                _tmp_opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
                finder = LRFinder(model, _tmp_opt, device=device)
                suggested_lr, lr_history = finder.range_test(
                    data_fn=data_fn,
                    start_lr=1e-7,
                    end_lr=1.0,
                    num_iter=100,
                    batch_size=batch_size,
                )
                # Save the LR finder plot
                lr_plot_path = os.path.join(run_results_dir, "lr_finder", task, f"{configkey}_lr_finder.png")
                finder.plot(save_path=lr_plot_path, show=False)
                print(f"LR finder complete. Using lr={suggested_lr:.2e} (config default was {lr:.2e})")
                run_lr = suggested_lr
                lr_source = "lr_finder"
            elif latest_step > 0:
                print(f"Resuming from step {latest_step}, skipping LR finder (lr={run_lr:.2e}).")
            else:
                print(f"LR finder disabled. Using fixed lr={run_lr:.2e} ({lr_source}).")

            actual_steps = model.fit(
                data_fn=data_fn, steps=steps, batch_size=batch_size,
                lr=run_lr, device=device, checkpoint_path=checkpoint_path,
                start_step=latest_step, log_file=log_file, test_data_fn=test_data_fn,
                loss_early_stopping=use_loss_early_stopping,
                icl_early_stopping=use_icl_early_stopping, 
                icl_eval_fn=icl_eval_fn,
                fixed_icl_val_ds=icl_eval_set,
                label_smoothing=0.0 if task == "mapping" else 0.1,
                log_meta={**run_meta, "lr": run_lr, "lr_source": lr_source, "steps": steps, "batch_size": batch_size, "start_step": latest_step},
                icl_halt=use_icl_halt,
                pause_at=pause_at,
                **dynamics_kwargs
            )
            if pause_at is not None:
                # fit saved the exact-resume checkpoint; no model_latest.pt, so the run is not complete
                print(f"Paused at step {actual_steps}: run again without --pause_at_step to continue to step {steps}.")
                continue

            torch.save(model.state_dict(), checkpoint_path + f"model-step-{actual_steps}.pt")
            torch.save(model.state_dict(), checkpoint_path + f"model_latest.pt")

            if not args.no_eval and HAS_EVAL:
                print("Running evaluation...")
                eval_data = test_data_list if args.infinite else test_data
                evaluate_model(model, eval_data, task, batch_size=batch_size, max_len=max_len, device=device, model_scale=configkey)
                run_suite(
                    configkey, task, device=device, seed=seed, flags=args, eval_seed=args.eval_seed,
                    digit_level=args.digit_level, rule_diversity=args.rule_diversity,
                    mapping_ood_type=args.mapping_ood_type, decoding_reversal=args.decoding_reversal,
                    hard_icl=args.hard_icl, exclude_family_idx=args.exclude_family_idx
                )

    if not args.no_viz and HAS_EVAL:
        for seed in seeds:
            plot_training_progress(log_dir=os.path.join(results_dir(seed), "logs"), output_dir=os.path.join(results_dir(seed), "plots"))
            plot_icl_results(results_path=os.path.join(results_dir(seed), "evaluation", "suite_*.json"), output_dir=os.path.join(results_dir(seed), "plots"))

if __name__ == "__main__":
    main()
