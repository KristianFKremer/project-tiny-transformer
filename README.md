# Project Tiny Transformer: Exploring In-Context Learning

When does a transformer start to learn from its prompt, and which circuit does it use? This project trains transformers from scratch (~2k to ~3M parameters in the main scaling ladder, plus a ~19M config) on synthetic **in-context learning (ICL)** tasks. It measures where ICL emerges along size, width and depth across 5 seeds, then tests causally which attention heads carry it.

**Tasks** (each sequence is a few `input -> output` examples followed by a query):
- `decoding`: a fresh random letter cipher in every sequence. The answer can only be copied from the context, which is the classic job of an induction head.
- `mapping`: a fresh linear rule `y = a*x + b` in every sequence, to be inferred from the examples.
- `addition`: `x + y = z`. Solvable without the context, so it serves as the baseline.

## 🔬 Research questions

| # | Question | Measured by | Sweep / script |
|---|---|---|---|
| 1 | At what size does ICL emerge, and is the jump real or an artefact of a thresholded metric? | k-shot exact match **and** log p(correct answer); per-seed thresholds, mean ± std | `scaling`, `aggregate_seeds.py` |
| 2 | Is it size, width or depth? | Controlled sweeps varying one factor at a fixed LR | `width`, `depth` |
| 3 | Which heads does the model *need* for ICL, and are they the induction heads? | Per-head ablation, activation patching, previous-token → induction circuit (K-composition) | `run_interpretability.py` |
| 4 | When during training does ICL appear, and does it last? | Induction onset, phase change and transient ICL over ~40 log-spaced steps | `dynamics`, `plot_dynamics.py` |
| 5 | Do the same results hold in a real pretrained model? | The same ablation on `attn-only-2l` / GPT-2 small via TransformerLens | `transformerlens_bridge.py` |

## 📈 Results

> **Status (November 2026):** the framework for all five questions is implemented and covered by 66 CPU tests. The 5-seed sweeps (about 400 runs) come next; this section is filled in as each sweep finishes. Earlier single-seed runs (seed 1337) are not reported here: they predate the multi-seed setup and the log-prob metrics.

<!-- Per sweep: headline number (mean ± std over seeds), one figure from results/plots/aggregate/, and the git commit from the result JSON's meta block. -->

## 🚀 Quick Start

### 1. Installation
`requirements.txt` pins CUDA 13.0 builds (`torch==2.9.1+cu130`, `torchvision==0.24.1+cu130`), which are only available from the PyTorch index.
```bash
python -m venv .venv
# GPU (CUDA 13.0):
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
# CPU only (smoke tests, small configs): install the CPU wheel first, then the rest
.venv/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install tqdm matplotlib numpy seaborn pandas pytest
```
`experiment.py` and `src/evaluation/suite.py` automatically re-launch themselves inside `.venv` if started with another interpreter. Run commands from the repo root (set `PYTHONPATH=.` when invoking modules directly).

### 2. Training
Use `experiment.py` to train models on synthetic tasks. Supports infinite data, automatic LR finding, and convergence-based early stopping.
```powershell
# Train until 100% ICL accuracy or convergence
python experiment.py --configs tt-26k tt-141k --tasks mapping arithmetic_symbolic --train_until_convergence --infinite
```
Every run is seeded (`--seed`, default `1337`; `--seeds 0 1 2` loops over several seeds in one invocation). The seed is re-applied before every config/task run, so a run's result does not depend on what else was in the same command.

### 3. Evaluation
Run the modular evaluation suite to calculate LCS, Induction Scores, and OOD robustness.
```bash
python src/evaluation/suite.py --configs tt-26k tt-141k --tasks mapping arithmetic_symbolic --seed 1337
```
All evaluation scripts (`src/evaluation/suite.py`, `scripts/evaluate_*.py`, `scripts/probe_induction_heads.py`, `src/plots/visualize.py`, `scripts/plot_global_scaling.py`) take `--seed` to select the run.

---

## 🔁 Reproduce

One command runs the full scaling sweep: 9 configs (`tt-2k` ... `tt-3M`) x 3 tasks (mapping, decoding, addition) x 5 seeds (0-4) = 135 runs.
```bash
python scripts/run_sweep.py              # needs a GPU and days of compute
python scripts/run_sweep.py --dry_run    # print the plan and which runs are already done
```
- A run counts as done once its final checkpoint (`model_latest.pt`) exists **and** its config is in `results/seed{N}/evaluation/suite_{task}.json` (only the checkpoint with `--no_eval`; `--sweep dynamics` also needs a dynamics log that covers the whole run). Done runs are skipped, so an interrupted sweep is resumed by running the same command again. A run that was trained but not evaluated is re-run and only evaluates (`[eval]` in `--dry_run`).
- **Exact resume:** next to every `model-step-{N}.pt` the optimizer, scheduler, early-stopping counters and RNG states are saved (`train_state-step-{N}.pt`, latest only), so a run interrupted during training and resumed ends identical to an uninterrupted one. Runs resumed from checkpoints without that file (older runs) continue with fresh optimizer and RNG streams and are not bit-reproducible; the training log's `meta` records `resumed_from_step` and `resume_exact` for every resumed run.
- **Evaluation seed:** the suite draws all its prompts after `set_seed(--eval_seed)` (default 0, the same for every training seed and recorded as `eval_seed`), so seed-to-seed spread reflects training only and re-running `src/evaluation/suite.py` reproduces the numbers written by `experiment.py`.
- Select a subset with `--configs`, `--tasks`, `--seeds`; any other flag is passed through to `experiment.py` (e.g. `--steps 30 --no_eval` for a quick CPU smoke test, or `--infinite --train_until_convergence`).
- `--list` shows the registered sweeps; new sweeps are added to `SWEEPS` in `scripts/run_sweep.py` and selected with `--sweep <name>`.

**Where results land** (one directory per seed, so seeds never overwrite each other):
```
checkpoints/{task}/{config}/seed{N}/        model_latest.pt, model_best.pt, model_best_icl.pt, model-step-*.pt, train_state-step-*.pt  (gitignored)
results/seed{N}/logs/{task}/{config}/       training_log.json   {"meta": {...}, "metrics": [...]}
results/seed{N}/evaluation/                 suite_{task}.json, noise_robustness_{task}.json, raw_predictions/
results/seed{N}/icl_emergence_results.json
results/seed{N}/plots/                      per-task plots, induction-head heatmaps, global scaling plots
results/sweeps/{sweep}.json                 status, exit code and duration of every sweep run
```
Every result JSON carries a `meta` block with the seed, config, task, git commit (and dirty flag), torch version, timestamp and CLI flags. `results/` is tracked in git: commit the JSON reports and plots together with the code that produced them. Runs from before seeding (`checkpoints/{task}/{config}/`, `results/`) are still found when `--seed 1337` (the default) is used.

**Checkpoints** are too large for git. Package the final checkpoints of each run (best/latest only, not every step) with a sha256 manifest and upload them:
```bash
python scripts/package_checkpoints.py --tag scaling-v1          # -> dist/scaling-v1.zip + dist/scaling-v1_manifest.json
gh release create scaling-v1 --title scaling-v1 --notes "Scaling sweep checkpoints"
gh release upload scaling-v1 dist/scaling-v1.zip dist/scaling-v1_manifest.json --clobber
# or: --upload gh, or --upload hf --hf_repo <user>/<repo> (needs pip install huggingface_hub)
```
Filter with `--tasks`, `--configs`, `--seeds` to stay below GitHub's 2 GB per-asset limit.

### Controlled width / depth sweeps
The `tt-*` scaling configs change depth, width, heads, LR and steps together (`tt-5k` has 2 layers, `tt-9k`...`tt-92k` 3, `tt-141k`+ 4), so a threshold between two of them can't be attributed to size alone. Two controlled sweeps each vary a single factor:

| Sweep | Configs | Varies | Held fixed |
|---|---|---|---|
| `width` | `tt-w8-d3` ... `tt-w128-d3` | dim 8, 16, 32, 64, 128 | depth 3 |
| `depth` | `tt-w64-d1` ... `tt-w64-d8` | depth 1 ... 8 | dim 64 |

Both share n_heads 4, mlp_dim = 4 x dim, batch 32, 10k steps, dropout 0.1 and a **fixed** LR of 3e-3. The per-run LR finder would itself be a confound, so these configs skip it (`'lr_finder': False`). `tt-w64-d3` belongs to both sweeps and is trained only once. `python -m src.configs.model_configs` prints exact parameter counts for every config.
```bash
python scripts/run_sweep.py --sweep width     # 75 runs
python scripts/run_sweep.py --sweep depth     # 120 runs
```
`experiment.py --no_lr_finder` trains any config with its own `learning_rate`; `--lr X` sets one fixed LR for every run. The LR that was used, and where it came from (`lr_finder` / `config` / `fixed_cli`), is recorded in the training log's `meta`.

### Mean ± spread across seeds
Next to exact-match accuracy, evaluation records the teacher-forced **log-probability of the correct answer**: `{k}_shot_logprob` (summed over answer tokens, including the closing newline), `{k}_shot_token_logprob` (per-token mean) and `{k}_shot_answer_prob`. These are continuous metrics, so they show whether an "emergent" jump in accuracy is a smooth improvement that a thresholded metric hides (Schaeffer et al.). Training logs also get `icl_logprob` next to `icl_accuracy`.
```bash
python scripts/aggregate_seeds.py --sweep width                  # or depth / scaling; --threshold 0.8, --seeds, --tasks ...
```
- `results/aggregate/{sweep}_table.csv|json`: mean, std, min, max and n_seeds per config/task/k-shot, for accuracy and the log-prob metrics.
- `results/aggregate/{sweep}_thresholds.csv`: the emergence threshold per task/k-shot along params, dim and/or depth. It is computed per seed (first config where accuracy >= `--threshold`, log-interpolated) and reported as mean ± std, with min/max and counts of seeds that never reach it.
- `results/plots/aggregate/{sweep}_{task}_{axis}.png`: accuracy and log p(answer) vs the axis, with error bars.

### Causal interpretability (induction heads)
The attention-weight induction score (`probe_induction_heads`) says where a head *looks*, not whether the model *needs* it. These tools measure causal effects:

```bash
python scripts/ablate_heads.py --tasks decoding --configs tt-92k --seed 0 --mode mean   # per-head ablation
python scripts/activation_patching.py --tasks decoding --configs tt-92k --seed 0       # clean -> corrupted patching
python scripts/induction_circuit.py --tasks decoding --configs tt-92k --seed 0         # prev-token -> induction circuit
python scripts/run_interpretability.py --sweep scaling                                 # all three, every run of a sweep
python scripts/aggregate_interp.py --sweep scaling                                     # cross-seed summary (run by the line above)
```
- **Hooks** (`src/model/tiny_transformer.py`): each `TinySelfAttention` can zero- or mean-ablate, read and overwrite single heads' outputs (before the output projection). `with model.ablate_heads({(layer, head): 'zero'}): ...`, `model.compute_head_means(reference_batch)` (needed for `'mean'`), `model.run_with_cache(idx)` (per-head outputs, residual streams, attention), `model.patch_heads(...)`, `model.patch_resid(...)`. With no hook set the forward pass is bit-identical and checkpoints are unchanged.
- **Ablation** (`results/seed{N}/interpretability/ablation/`): k-shot (k = 0..5) exact-match and log p(answer) drop per ablated head. Heads are ranked by the mean accuracy drop over k >= 1 (`--rank_by logprob` for the log-prob drop) and compared (Spearman) with the attention-weight scores.
- **Activation patching** (`.../patching/`): corrupted prompts keep the query and the length but change the in-context answers. For decoding, the matching example gets a different letter; for mapping, the examples follow a different rule `a'x + b'`. Clean per-head outputs and residual streams are patched into the corrupted run one at a time; we report `(logp_patched - logp_corrupt) / (logp_clean - logp_corrupt)` per layer x head and per residual site x position.
- **Across seeds** (`results/aggregate/{sweep}_interp.json|csv`, `scripts/aggregate_interp.py`): per config/task/mode, the most causal head's accuracy drop and its attention-weight induction rank as mean ± std, how often the most causal head is also the top induction head, Spearman(causal, attention), the best patched head's restored fraction, and the circuit causal-check pass rate.
- **Circuit** (`.../circuit/`, `src/evaluation/circuits.py`): previous-token scores, induction scores on repeated random tokens, and K-composition between earlier heads' OV and later heads' QK (Elhage et al. 2021) against a random-matrix baseline. With RoPE the score is averaged over relative offsets; see the docstring for this caveat. The causal check ablates the top previous-token head and requires the top induction head's induction score to drop.

### Training dynamics (phase change, transient ICL)
```bash
python experiment.py --configs tt-9k --tasks decoding --seed 0 --log_dynamics   # one run
python scripts/run_sweep.py --sweep dynamics                                      # 5 configs around the threshold x 3 tasks x 5 seeds
python scripts/plot_dynamics.py --tasks decoding --configs tt-9k --tolerance 0.1
```
`--log_dynamics` logs, at about 40 log-spaced steps (`--dynamics_points`, plus every `--dynamics_interval`), the induction and previous-token scores per head and the 0..5-shot ICL accuracy and log p(answer) to `results/seed{N}/logs/{task}/{config}/dynamics_log.json`. It also saves `checkpoints/{task}/{config}/seed{N}/dynamics/model-step-{step}.pt` at the same steps, so every analysis script above can be run on them with `--step {step}` (looked up in the seed directory first, then in `dynamics/`) or `--checkpoint`. Logging does not touch the training RNG, so a logged run is the same run as an unlogged one. A finished run without a complete dynamics log is therefore retrained to record one: from step 0, or from the latest exactly-resumable checkpoint an interrupted log already covers. The closing record sets `"complete": true`; an interrupted log is never counted as done. `plot_dynamics.py` plots mean ± std over seeds, marks the induction onset (the step where the score reaches half its rise) and flags **transient ICL**: accuracy peaks and then falls by more than `--tolerance` while training continues (Singh et al. 2023). Results go to `results/plots/dynamics/` and `results/aggregate/dynamics_summary.json`.

### Bridge to pretrained models (TransformerLens)
`scripts/transformerlens_bridge.py` repeats the induction-head ablation on a small pretrained model, so the tiny-model results can be checked against a real one. It needs the optional dependency (`.venv/bin/pip install -r requirements-bridge.txt`); without it the script prints the install command, and `--help` still works.
```bash
python scripts/transformerlens_bridge.py                                    # attn-only-2l, zero ablation of the top 5 induction heads
python scripts/transformerlens_bridge.py --model gpt2-small --mode mean --top_k 8
python scripts/transformerlens_bridge.py --all_heads --compare_with results/seed0/interpretability/ablation/decoding_tt-92k_zero.json
```
- **Scores:** induction scores on `[BOS][A][A]` repeated random tokens and previous-token scores on random tokens, with the same definitions as `src/evaluation/circuits.py`.
- **Ablation:** each top induction head (`--top_k`, or every head with `--all_heads`) is zero- or mean-ablated through `blocks.{l}.attn.hook_z`. Two effects are measured: the loss increase on the second repeat, and the k-shot (k = 0..5) accuracy and log p(answer) drop on a few-shot `lookup` task (`key -> label` lines with random single-token words, then a query key from the context). The lookup task is the natural-language analogue of `decoding`.
- **Control:** the top-k induction heads are also ablated jointly and compared with the same number of random other heads. The top-k previous-token heads are left out of that random pool, since they belong to the circuit.
- **Output:** `results/seed{N}/interpretability/ablation/lookup_tl-{model}_{mode}.json`, with the same fields as `ablate_heads.py` (`baseline`, `heads`, `ranking`, `ranking_by_attention`, `attention_scores`, `spearman`) plus `repeat_loss_*` and `joint`. Plots go to `results/seed{N}/plots/interpretability/ablation_lookup_tl-{model}_{mode}.png` (+ `_curves.png`). With `--compare_with`, a `_compare.png` shows causal effect vs induction score for the real and the tiny model side by side.
- **Download:** model weights come from Hugging Face on first use, so the first run needs network access (or a filled HF cache).

### Scripts reference
| Script | What it does | Example |
|---|---|---|
| `experiment.py` | Train configs on tasks (seeded; `--log_dynamics`, `--lr`, `--no_lr_finder`) | `python experiment.py --configs tt-9k --tasks decoding --seed 0` |
| `src/evaluation/suite.py` | Evaluation suite: k-shot accuracy, log p(answer), LCS, induction, noise | `python src/evaluation/suite.py --configs tt-9k --tasks decoding --seed 0` |
| `scripts/run_sweep.py` | One command per sweep (`scaling`, `width`, `depth`, `dynamics`); resumable | `python scripts/run_sweep.py --sweep width --dry_run` |
| `scripts/aggregate_seeds.py` | Mean ± std across seeds and per-seed emergence thresholds, with plots | `python scripts/aggregate_seeds.py --sweep width` |
| `scripts/aggregate_interp.py` | Ablation / patching / circuit reports summarised across seeds | `python scripts/aggregate_interp.py --sweep scaling` |
| `scripts/package_checkpoints.py` | Zip final checkpoints with a sha256 manifest; upload to GitHub Releases / HF | `python scripts/package_checkpoints.py --tag scaling-v1` |
| `scripts/ablate_heads.py` | Per-head zero/mean ablation, ranked by k-shot accuracy drop | `python scripts/ablate_heads.py --tasks decoding --configs tt-92k --seed 0 --mode mean` |
| `scripts/activation_patching.py` | Clean -> corrupted patching per head and per residual site | `python scripts/activation_patching.py --tasks decoding --configs tt-92k --seed 0` |
| `scripts/induction_circuit.py` | Previous-token -> induction circuit: scores, K-composition, causal check | `python scripts/induction_circuit.py --tasks decoding --configs tt-92k --seed 0` |
| `scripts/run_interpretability.py` | Ablation, patching and circuit report for every run of a sweep | `python scripts/run_interpretability.py --sweep scaling` |
| `scripts/plot_dynamics.py` | Phase change and transient ICL over training steps, mean ± std over seeds | `python scripts/plot_dynamics.py --tasks decoding --configs tt-9k` |
| `scripts/transformerlens_bridge.py` | Induction-head detection and ablation on a pretrained model | `python scripts/transformerlens_bridge.py --model attn-only-2l` |
| `scripts/probe_induction_heads.py` | Attention-weight induction-head heatmaps for the task template | `python scripts/probe_induction_heads.py --tasks decoding --configs tt-92k --seed 0` |
| `scripts/evaluate_icl_emergence.py` | ICL emergence across configs | `python scripts/evaluate_icl_emergence.py --configs tt-9k tt-92k --tasks decoding --seed 0` |
| `scripts/evaluate_generalization.py` / `evaluate_noise.py` | OOD generalization / noise robustness | `python scripts/evaluate_noise.py --configs tt-92k --tasks addition --seed 0` |
| `scripts/plot_global_scaling.py`, `src/plots/visualize.py` | Scaling plots across configs; per-task plots | `python src/plots/visualize.py --all --seed 0` |
| `src/configs/model_configs.py` | Print every config with exact parameter counts | `python -m src.configs.model_configs` |

**Tests:** `python -m pytest -q tests`

---

## 🏗️ Architectural Scaling
- **Config families** (`python -m src.configs.model_configs` prints exact counts):
  - `tt-2k` ... `tt-3M`: the original scaling ladder, ~2k to ~3.2M parameters, depth 2-4. Width, depth, heads, LR and steps change together, so it confounds size with depth. Names give the approximate parameter count (`tt-92k` was called `tt-49k` before 2026-11-05).
  - `tt-w{8..128}-d3` and `tt-w64-d{1..8}`: the controlled width and depth sweeps (one factor varies, everything else is fixed), up to 8 layers.
  - `tt-deep` (dim 128, 8 layers, ~1.6M) and `tt-10M` (dim 512, 6 layers, ~19M): standalone larger configs.
- No scaling law is fitted; thresholds are reported per sweep axis by `scripts/aggregate_seeds.py`.
- **RoPE**: Uses Rotary Positional Embeddings for optimal sequence handling.

## 📊 Key Features
- **Full step budget**: every run trains for its config's `train_steps`, and evaluation and the interpretability scripts use the final model (`model_latest.pt`). `--icl_halt` stops once a fixed 3-shot validation set reaches 100% (implied by `--train_until_convergence`); `--icl_early_stopping` / `--loss_early_stopping` stop on patience. Results before 2026-11-05 used the halt and the best-3-shot checkpoint, which cut tt-808k and tt-3M short.
- **LR Finder**: Automatically calibrates learning rates before training (skipped for the controlled sweeps and with `--no_lr_finder` / `--lr`).
- **Modular Evaluation**: Decoupled engine for Noise Robustness, Label Flipping, and Induction Head probing.

---

## 🏗️ Project Structure
- `src/`
  - `model/`: Core `TinyTransformer` architecture.
  - `dataset/`: Generators for Addition, Arithmetic, Mapping, and Decoding.
  - `evaluation/`: Modular engine for metrics and OOD probes.
  - `lr_finder.py`: Learning rate range tester.
- `scripts/`: Specialized research scripts (Induction probing, Scaling visualization, `run_sweep.py`, `aggregate_seeds.py`, `ablate_heads.py`, `activation_patching.py`, `induction_circuit.py`, `plot_dynamics.py`, `run_interpretability.py`).
- `src/evaluation/circuits.py`: Previous-token / induction / K-composition scores, clean-corrupted prompt pairs, dynamics callback.
- `src/configs/model_configs.py`: All configs (`tt-*` scaling, `tt-w{dim}-d{depth}` controlled sweeps) and `count_params`.
- `results/`: JSON reports and plots per seed (`results/seed{N}/plots/[task]/`).
- `src/runs.py`: Seeded checkpoint/result paths and run metadata shared by all scripts.
- `tests/`: Fast CPU tests (`python -m pytest -q tests`).

---

## License
MIT, see [LICENSE](LICENSE).
