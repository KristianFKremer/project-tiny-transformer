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
| 2 | Is it size, width or depth? | Controlled sweeps varying one factor, each config at its best LR of a grid (chosen on final validation) | `width_lr`, `depth_lr` |
| 3 | Which heads does the model *need* for ICL, and are they the induction heads? | Answer sources, answer attention on task prompts, single and joint head ablation, activation patching, previous-token → induction circuit (K-composition) | `answer_sources.py`, `run_interpretability.py` |
| 4 | When during training does ICL appear, and does it last? | Copy and key-matching onsets, answer attention, induction score and transient ICL over ~40 log-spaced steps | `dynamics_lr`, `plot_dynamics.py`, `answer_attention_dynamics.py` |
| 5 | Do the same results hold in a real pretrained model? | The same ablation on `attn-only-2l` / GPT-2 small via TransformerLens | `transformerlens_bridge.py` |

## 📈 Results

> **Status (December 2026):** question 1 is answered for all three tasks: 9 configs (`tt-2k` ... `tt-3M`), 5 seeds (0-4), learning rate chosen on validation (sections 1-5). Questions 3 and 4 are answered for `decoding` on the same 45 runs (sections 6-7 and 8), question 2 for `decoding` with controlled width and depth sweeps (section 9). Question 5 is implemented and tested but not yet run. Earlier single-seed runs (seed 1337) are not reported: they predate the multi-seed setup and the log-prob metrics.

**How to read the numbers.** Accuracy is exact match on 100 prompts per k (k = 0..5 in-context examples), drawn with the same evaluation seed for every run, so the spread across seeds comes from training only. A **threshold** is the parameter count at which a seed first reaches 50% accuracy (log-interpolated between neighbouring configs), reported as mean ± std over the 5 seeds. Every run trains its full step budget (10k steps up to `tt-141k`, 15k for `tt-808k`, 20k for `tt-3M`, batch 32) and is evaluated at its final checkpoint.

### 1. The LR finder created most of the size threshold

The first decoding sweep used an automatic LR range test (`src/lr_finder.py`) per run. Below 26k parameters every model stayed at chance. Replacing it with a fixed LR grid (3e-4, 1e-3, 3e-3, 1e-2), with the LR picked per config on a held-out validation set, moved the 1-shot threshold down by almost an order of magnitude:

| Decoding, threshold (params) | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| LR finder | 29.0k ± 13.5k | 167k ± 59k | 221k ± 84k |
| LR grid, chosen on validation | **3.4k ± 0.4k** | **61k ± 40k** | **101k ± 62k** |

| Decoding, mean accuracy % (1 / 3 / 5-shot) | tt-5k | tt-9k | tt-26k | tt-92k | tt-141k | tt-808k |
|---|---|---|---|---|---|---|
| LR finder | 4 / 4 / 5 | 3 / 4 / 5 | 67 / 19 / 14 | 100 / 32 / 24 | 100 / 56 / 36 | 100 / 100 / 98 |
| LR grid | 93 / 27 / 13 | 100 / 31 / 19 | 100 / 40 / 26 | 100 / 52 / 35 | 100 / 81 / 55 | 100 / 100 / 100 |

**Why the finder failed** (exact replay of seed 0):
- The range test runs 100 steps from initialization. In that window the loss only measures learning the `X -> Y` *format*: it bottoms out near the loss of guessing the letters at random. That part keeps getting faster up to LR ~9e-2 for small models, so the finder picks 2-9e-2.
- The in-context part of the task is learned later, after a loss plateau, and needs ~3e-3. At the finder's LRs, `tt-2k` ... `tt-14k` never leave the plateau and answer the same constant letter to every prompt. With a fixed LR they leave it around step 2000.
- A secondary error: the finder takes the steepest point of an exponentially smoothed loss curve, which lags the raw curve and lands 2-6x higher still. Fixing that alone would still leave the pick 2-6x too high.
- Large models were unaffected because their loss bottoms out early in the range test.

Takeaway: a short LR range test from initialization measures the easiest thing the model can learn first, not the capability under study.

### 2. Thresholds per task

Same 9 configs, LR chosen by a 3,000-step probe (section 4), 5 seeds:

| Threshold (params) | 1-shot | 2-shot | 3-shot | 5-shot |
|---|---|---|---|---|
| `decoding` | 4.4k ± 1.7k | 14k ± 9k | 61k ± 40k | 101k ± 62k |
| `mapping` | not reached (by design, see below) | 392k ± 50k | 235k ± 51k | 135k ± 25k |
| `addition` | 4.4k ± 1.3k | 4.3k ± 1.4k | 4.5k ± 1.3k | 4.4k ± 1.3k |

![Decoding accuracy and log p(correct answer) vs parameters, mean ± std over 5 seeds](results/plots/aggregate/scaling_lr_probe_decoding_params.png)

Three caveats are part of the result:
- **Decoding 1-shot is a copy task.** The query always asks for one of the keys in the context. With a single example there is only one possible answer, so "repeat the last value" scores 100%. Real lookup (pick the matching key among several) starts at 2 shots. This is why `tt-9k` scores 100% at 1-shot but 31% at 3-shot. The 3- and 5-shot thresholds (61k and 101k) are the in-context-learning thresholds.
- **Mapping 1-shot cannot be solved.** `y = a*x + b` has two unknowns and one example does not determine them. Unlike decoding, more examples make mapping *easier*: the threshold drops from 392k (2-shot) to 135k (5-shot).
- **Addition does not need the context.** 0-shot is already 85-99% from `tt-14k` up, so its flat thresholds are the no-ICL baseline.

### 3. Accuracy jumps, log p(correct answer) rises smoothly

For each seed, both metrics were fitted with a straight line against log10(params) over `tt-2k` ... `tt-808k`. `tt-3M` is left out because both metrics are already saturated at `tt-808k`. The "largest step" column is the biggest increase between two neighbouring configs, as a share of the total rise from `tt-2k` to `tt-808k`. Mean ± std over 5 seeds:

| | log p slope (nats per 10x params) | R² log p | R² accuracy | largest step, log p / accuracy |
|---|---|---|---|---|
| decoding 1-shot (copy) | 1.34 ± 0.14 | 0.73 ± 0.07 | 0.35 ± 0.08 | 50% / 94% |
| decoding 3-shot | 1.35 ± 0.08 | 0.96 ± 0.03 | 0.79 ± 0.12 | 37% / 59% |
| decoding 5-shot | 1.28 ± 0.08 | 0.95 ± 0.02 | 0.79 ± 0.10 | 40% / 60% |
| mapping 3-shot | 1.44 ± 0.07 | 0.95 ± 0.01 | 0.82 ± 0.02 | 34% / 55% |
| mapping 5-shot | 1.63 ± 0.05 | 0.97 ± 0.01 | 0.88 ± 0.03 | 28% / 42% |

- **At 3 and 5 shots, log p is close to linear in log params** (R² ≥ 0.95). Every 10x in parameters multiplies the probability of the correct answer by about e^1.35 ≈ 4 on decoding, and by 4-5x on mapping.
- **Accuracy fits a line less well**, and one step between neighbouring configs carries 55-60% of its rise. The multi-shot "emergence" in accuracy is therefore mostly a steady improvement read through a thresholded metric (Schaeffer et al. 2023).
- **Decoding 1-shot is the exception.** Accuracy rises in a single step: 94% of its rise happens between one pair of neighbouring configs, For seeds 1, 3 and 4 that step is `tt-2k` → `tt-5k` (to 100%), for seed 2 it is `tt-5k` → `tt-9k`, and seed 0 is at 67% at `tt-5k`. Log p jumps there too (50% of its rise). Copying the only answer in the context switches on rather than improving gradually.
- **Caveat:** neighbouring configs are 0.2-0.75 decades apart in params, so part of a large step can come from a large gap.

Addition is left out: it is solved without the context, and its log p saturates from `tt-14k` up, so a line does not describe it. Computed by `python scripts/logprob_slope.py` from `results/seed{0..4}/evaluation/suite_{task}.json`, at the LR chosen in `results/aggregate/scaling_lr_probe_lr_selection.csv`. All k = 0..5 are in `results/aggregate/scaling_lr_probe_logprob_slope.csv`.

### 4. A 3,000-step LR probe recovers most of the full grid at half the cost

The `scaling_lr_probe` sweep trains every LR for 3,000 steps, picks the best on validation (pooled over seeds) and trains only that LR to the end.
- On decoding it picks the same LR as the full grid for 6 of 9 configs.
- Its 1-shot threshold is 4.4k ± 1.7k instead of 3.4k ± 0.4k, mainly because of `tt-5k`: it picked 1e-2, which reaches 74% at 1-shot versus 93% at 3e-3. The 3- and 5-shot thresholds are identical.
- After the probes, a single LR is trained to the end instead of the whole grid, so a sweep takes about half the steps.
- Grid edges were checked by probing 3e-2 for `tt-2k` ... `tt-26k`. It won only for `addition tt-5k` (1-shot 47 → 77%, still at the top of the grid) and for `mapping tt-5k` / `tt-9k`, which stay near chance at every LR.
- On the controlled width and depth sweeps (section 9) it picked the full grid's LR for 7 of 13 configs. Four misses cost nothing (at chance, at the copy level, or within 4 points). Two changed the result: `tt-w64-d5` (3-shot 64 vs 73%) and `tt-w64-d8` (62 ± 35 vs 96 ± 8%). Section 9 therefore reports the full grid.

### 5. Near the threshold, seeds disagree

Close to a threshold the 5 seeds split into "learned" and "did not learn" rather than spreading evenly. Examples: decoding 3-shot is 21-94% for `tt-92k` and 44-99% for `tt-141k`, and addition 3-shot is 29-92% for `tt-5k`. With 1-3 seeds, a threshold in this range can move by a full config. All thresholds above are therefore reported per seed with their std, and the per-seed values are in `results/aggregate/*_thresholds.csv` (min, max and the count of seeds that never reach 50%).

### 6. Below the ICL threshold, models copy an answer from the context but not the right one

Every greedy `decoding` answer was sorted into three bins: the **correct** answer, **another example's answer** (a letter copied from the context, but from the wrong line), or **not in the context**. 300 prompts per k, at the LR chosen in section 2, mean ± std over 5 seeds:

| `decoding` 3-shot, % of answers | tt-9k | tt-14k | tt-26k | tt-92k | tt-141k | tt-808k | tt-3M |
|---|---|---|---|---|---|---|---|
| correct | 31 ± 4 | 33 ± 4 | 40 ± 14 | 52 ± 25 | 80 ± 24 | 100 | 100 |
| another example's answer | 58 ± 5 | 67 ± 4 | 60 ± 14 | 48 ± 25 | 20 ± 24 | 0 | 0 |
| not in the context | 11 ± 6 | 0 | 0 | 0 | 0 | 0 | 0 |

![Where the greedy decoding answer comes from, 2/3/5-shot, mean over 5 seeds](results/plots/aggregate/scaling_lr_probe_answer_sources_decoding.png)

- **From `tt-14k` up, every answer is a letter from the context.** Below the threshold the model picks among the in-context answers without using the key. Its accuracy is therefore 1/k: 33% at 3-shot and 19% at 5-shot for `tt-14k`. This is also why 1-shot (one answer to copy) is solved from `tt-5k` on (section 2).
- **The multi-shot threshold is the step from copying to key matching.** Copying is in place by `tt-14k`. Matching the query key to the right example appears between `tt-26k` and `tt-808k`.
- **The split between seeds in section 5 is the same step.** `tt-92k` seeds 1 and 2 match keys (3-shot 89% and 67%), seeds 0, 3 and 4 copy (34-36%, i.e. 1/3). `tt-141k`: seeds 1, 3 and 4 match (95-97%), seeds 0 and 2 are in between (44% and 68%).
- **Which wrong example gets copied depends on the seed.** `tt-9k` spreads its wrong copies over all three positions (20-53% each). Some seeds almost always copy the last example: `tt-26k` seed 1 for 99% of its wrong copies, `tt-14k` seed 2 for 85%. That amounts to a "repeat the latest answer" rule, which is also right 1/k of the time.

### 7. No generic induction heads; the lookup is spread over more heads as models grow

**No classic induction heads at any size.** On repeated random tokens (the standard test, Olsson et al. 2022), the best head of every model scores 0.03-0.05, the level of uniform attention. The previous-token → induction causal check of `induction_circuit.py` passes in 0 of 45 runs. The models never see repeated random tokens during training. Their lookup only works inside the task's `X -> Y` format.

**Answer attention on real prompts.** For every head: the mean attention from the position where the answer is predicted to the correct answer in the context, on 300 real 3-shot prompts. Then the top-n heads by this score were mean-ablated **together**, against n random heads (3 draws) as the control. 3-shot accuracy %, mean over 5 seeds:

| `decoding` | max answer attention | heads > 0.5 | intact | top 4 ablated | 4 random | top 8 ablated | 8 random |
|---|---|---|---|---|---|---|---|
| `tt-9k` (12 heads) | 0.23 | 0 | 31 | 5 | 27 | - | - |
| `tt-14k` (12) | 0.24 | 0 | 33 | 17 | 27 | - | - |
| `tt-26k` (12) | 0.27 | 0 | 40 | 32 | 30 | - | - |
| `tt-92k` (24) | 0.38 | 0.8 (0-3) | 52 | 31 | 34 | 26 | 25 |
| `tt-141k` (32) | 0.62 | 3.2 (0-5) | 80 | 42 | 55 | 24 | 36 |
| `tt-808k` (64) | 0.97 | 11.6 (7-16) | 100 | 98 | 83 | 59 | 74 |
| `tt-3M` (64) | 0.97 | 18.2 (14-22) | 100 | 100 | 96 | 95 | 77 |

The answer sources under ablation show what each group of heads does:
- **Copying models (`tt-9k`, `tt-14k`):** no head attends strongly to the answer. Ablating the 4 heads that attend most stops the copying: for `tt-9k`, 61-90% of answers are then no longer in the context (seeds 0, 2, 3, 4: 85-90%). With 4 random heads ablated it is 8-24% (one draw of seed 1: 73%).
- **Key-matching seeds of `tt-92k` / `tt-141k`:** 1-5 heads attend to the answer with more than 50% of their weight. Ablating the top 4 sends the model back to copying: `tt-92k` seed 1 drops from 89% to 32% correct, with 65% of answers now from the wrong example; `tt-141k` seed 1 from 97% to 45%.
- **`tt-808k` / `tt-3M`:** 7-22 heads put ~97% of their attention on the answer. Ablating the top 4 together costs at most 9 points (`tt-808k` seed 3), so these heads back each other up. Even 8 at once leave `tt-3M` at 95% (8 random heads: 77%). `tt-808k` varies by seed: removing its top 8 leaves 97% for seed 4 and 0% for seed 3.

**Single-head ablation misses this.** Removing one head at a time finds the head with the largest drop, but in the large models that head attends to the answer least. It ranks 41st (`tt-808k`) and 56th (`tt-3M`) of 64 heads by answer attention (Spearman -0.5 across heads). In `tt-808k` seeds 2 and 3 ablating one head (L3H3) drops 1- to 5-shot accuracy from ~100% to 0-2%, although it puts only 8-13% of its attention on the answer. Such heads are needed for something other than fetching the answer; what they do is open. Activation patching agrees: the best single head restores 71% of the clean log p in `tt-5k` but only 12% in `tt-3M`.

Method note: `ablate_heads.py` first compared heads with an attention score from a single hand-built prompt (`A -> B / X -> Y / A -> `). That score is kept in the reports for comparison, but the answer attention above is measured on real task prompts and replaces it in the summaries.

### 8. Over training, copying comes first and key matching thousands of steps later

The 45 `decoding` runs of sections 6-7 were retrained from step 0 with dynamics logging (sweep `dynamics_lr`). The retrained runs are bit-identical to the originals (checked on `tt-92k` seed 1). At about 40 log-spaced steps plus every 500 steps, 100 prompts per k were evaluated: accuracy, answer sources (section 6), answer attention (section 7) and the induction score. An **onset** is the first logged step at which a seed crosses 50%:
- **copy:** at least half of the answers are a letter from the context, right or wrong;
- **key matching:** accuracy ≥ 50%, which copying alone cannot reach at 3-shot (1/3);
- **answer attention:** the top head puts more than half of its attention on the correct answer.

| `decoding` 3-shot (LR) | copy onset | key-matching onset | answer attention > 0.5 | at the end: correct / another example / not in context, % |
|---|---|---|---|---|
| `tt-2k` (3e-4) | never | never | never | 3 / 9 / 89 |
| `tt-5k` (1e-2) | 1500-2424 (3/5 seeds) | never | never | 19 / 44 / 37 |
| `tt-9k` (3e-3) | 2424-3000 | never | never | 31 / 62 / 7 |
| `tt-14k` (3e-3) | 1194-1512 | never | never | 32 / 68 / 0 |
| `tt-26k` (3e-3) | 943-1194 | 6236 (1/5) | never | 42 / 58 / 0 |
| `tt-92k` (3e-3) | 744 | 3500 (2/5) | 3500 (2/5) | 52 / 48 / 0 |
| `tt-141k` (3e-3) | 500-588 | 3000-7897 (4/5) | 3070-8000 (4/5) | 80 / 20 / 0 |
| `tt-808k` (1e-3) | 475-608 | 996-2670 | 2000-2670 | 100 / 0 / 0 |
| `tt-3M` (3e-4) | 500-572 | 2500-3000 | 3000 | 100 / 0 / 0 |

Ranges are over the seeds that reach the stage (all 5 unless noted). After step ~1000 the log has one point every 500 steps, so onsets closer than that are not distinguishable.

![Training dynamics of tt-141k: k-shot accuracy, log p, head scores and 3-shot answer sources over training, mean ± std over 5 seeds](results/plots/dynamics/decoding_tt-141k-lr3e-3.png)

- **Two stages, in this order, in every model that reaches the second.** First the model learns to copy an answer from the context. 3-shot accuracy then sits at 1/3, and answers from the wrong example rise to ~2/3 (right panel). Key matching comes later: correct answers rise and wrong copies fall. No seed matches keys without copying first. The two stages are the two steps of section 6 (copying, then key matching), seen over training instead of over size.
- **Bigger models reach both stages earlier.** Copy onset moves from ~2400-3000 steps (`tt-9k`) to ~500 (`tt-141k` and up). The gap to key matching shrinks from 2.5-7k steps (`tt-141k`) to 0.5-2k (`tt-808k`). `tt-3M` matches later than `tt-808k` (2500-3000 vs 996-2670), probably because its chosen LR is 3x lower (3e-4 vs 1e-3); this was not tested.
- **Answer attention rises in two steps too.** For `tt-141k` it plateaus at ~1/3 during copying, then climbs to ~0.6 when key matching starts (~0.97 in `tt-808k` and `tt-3M`, section 7). Answer attention > 0.5 arrives at the key-matching onset or up to ~1.5k steps after it (`tt-92k` and up). `tt-26k` seed 0 matches keys with a top head at only 0.32.
- **No induction phase change.** The induction score on repeated random tokens (section 7) stays between 0.02 (its value at initialisation) and 0.09 at every logged step of all 45 runs. The ICL in these models appears without the induction-head bump of Olsson et al. (2022).
- **0-shot log p drops slightly once key matching starts** (`tt-141k`, `tt-808k`). The model's prior for the answer gets weaker as it relies more on the context.
- **No transient ICL claimed.** `plot_dynamics.py` flags 9 seed/k pairs in 7 seeds (`tt-5k` to `tt-92k`) where accuracy peaks and then falls by more than 10 points, e.g. `tt-92k` seed 3, 3-shot 46% at step 2000 → 31% at the end. With 100 prompts per k and the peak taken as the maximum over ~60 points, that is within noise. It would need a re-evaluation with more prompts before it counts as transient ICL (Singh et al. 2023).

**During copying, the top copy head picks one answer per prompt.** A replay of the dynamics checkpoints (`answer_attention_dynamics.py`, `tt-2k` ... `tt-141k`; the larger runs saved none) logs the attention of every head to all three in-context answers. Take the head with the most attention on the answers during the copying stage. It puts 56-87% of its attention on the three answers, and about 1/3 of that on the matching one (0.29-0.41), so it does not use the key. But per prompt it concentrates on one answer: the largest answer gets 47-63% of the head's answer attention in `tt-5k` / `tt-9k` and 55-90% from `tt-14k` up (even spread would be 33%). The 1/3 accuracy plateau is therefore "pick one answer, right 1/3 of the time", not an average over all answers.

![tt-141k: attention of the answer head to the matching and the other answers, its selectivity, and the answer sources over training](results/plots/dynamics/answer_attention_decoding_tt-141k-lr3e-3.png)

- **Some seeds pick by position.** In 4 runs the copy head attends mostly to the last example's answer: 0.57-0.73 of its attention, against 0.004-0.15 on each of the other two (`tt-26k` seed 0, `tt-92k` seed 2, `tt-141k` seeds 3 and 4). This is the "repeat the latest answer" rule of section 6, seen in the attention.
- **All 4 positional seeds later match keys**, against 3 of the 11 other seeds of `tt-26k` ... `tt-141k`. The numbers are small, but a head that already picks a single answer may be easier to turn into a key matcher.
- **Often the copy head itself becomes the matching head.** In 4 of the 7 key-matching seeds from `tt-26k` to `tt-141k`, the copy head ends with 69-92% of its answer attention on the matching answer. In the other 3 (`tt-92k` seed 1, `tt-141k` seeds 2 and 4) it stays at 33-42% and another head takes over the matching.

### 9. Key matching needs a third layer, and depth buys more than width

The `tt-*` ladder changes width, depth and heads together. Two controlled ladders change one factor each: width (dim 8 ... 128 at depth 3) and depth (1 ... 8 layers at dim 64), with 4 heads, MLP 4 x dim and 10k steps throughout ([setup](#controlled-width--depth-sweeps)). Every config was trained at every LR of a grid (3e-4 ... 1e-2, plus 3e-2 for dim 8-32) to the end, and the LR was chosen on the final validation (sweeps `width_lr`, `depth_lr`: 51 configs x 5 seeds). `decoding` only.

| `decoding`, mean accuracy % | params | LR | 1-shot | 2-shot | 3-shot (± std) | 5-shot |
|---|---|---|---|---|---|---|
| `tt-w8-d3` | 3.8k | 3e-3 | 4 | 6 | 7 ± 5 | 4 |
| `tt-w16-d3` | 12k | 3e-3 | 99 | 49 | 27 ± 4 | 19 |
| `tt-w32-d3` | 43k | 1e-2 | 100 | 51 | 34 ± 5 | 21 |
| `tt-w64-d3` | 160k | 1e-3 | 100 | 78 | 56 ± 20 | 37 |
| `tt-w128-d3` | 614k | 1e-3 | 100 | 89 | 70 ± 25 | 49 |
| `tt-w64-d1` | 60k | 3e-3 | 100 | 52 | 33 ± 8 | 22 |
| `tt-w64-d2` | 110k | 3e-4 | 100 | 47 | 36 ± 3 | 19 |
| `tt-w64-d3` (same runs as above) | 160k | 1e-3 | 100 | 78 | 56 ± 20 | 37 |
| `tt-w64-d4` | 209k | 3e-3 | 100 | 81 | 66 ± 29 | 48 |
| `tt-w64-d5` | 259k | 1e-3 | 100 | 91 | 73 ± 24 | 47 |
| `tt-w64-d6` | 309k | 1e-3 | 100 | 92 | 78 ± 19 | 57 |
| `tt-w64-d7` | 358k | 1e-3 | 100 | 98 | 87 ± 9 | 64 |
| `tt-w64-d8` | 408k | 1e-3 | 100 | 100 | 96 ± 8 | 86 |

| Threshold (mean ± std over seeds) | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| width (dim, at depth 3) | 11.2 ± 0.1 | 52 ± 17 (4/5 seeds) | 76 ± 22 (3/5 seeds) |
| depth (layers, at dim 64) | ≤ 1 | 3.1 ± 1.3 | 4.4 ± 1.2 |

2-shot is left out because copying alone scores 50%, right at the threshold.

![Decoding accuracy and log p(correct answer) vs depth at dim 64, mean ± std over 5 seeds](results/plots/aggregate/depth_lr_decoding_depth.png)

- **Copying needs width, not depth.** One layer is enough for 1-shot at dim 64. Along width, 1-shot switches on between dim 8 and 16 (threshold dim 11, ~6.7k parameters). `tt-w8-d3` stays at chance at every LR.
- **At dim 64, key matching needs at least three layers.** Depth 1 and 2 sit at the copy level (about 1/k at every k) for every LR of the grid: 3-shot 32-37% at all four LRs. From depth 3 on, 3-shot rises with every added layer, from 56 to 96%, and 5-shot from 37 to 86%.
- **Width alone gets part of the way.** At depth 3, dim 32 still only copies (3-shot 34%). Dim 64 and 128 reach 56 and 70%, but the seeds split (3-shot 33-75% and 33-96%), and one seed stays below 50% at 3-shot even at dim 128.
- **Per parameter, depth wins.** Widening `tt-w64-d3` to dim 128 adds 455k parameters and lifts 3-shot from 56 to 70 ± 25%. Adding five layers instead adds 249k and lifts it to 96 ± 8%.
- **The best LR drops with depth.** From depth 3 on the chosen LR is 1e-3, except depth 4 (3e-3, validation 0.65 vs 0.61 at 1e-3). At 3e-3 the seeds of depth 4-8 spread out (3-shot std 23-35), and at 1e-2 depth 5-8 fall below the copy level (3-shot 20-28%). Narrow models tolerate 1e-2 (dim 32: 34% vs 35% at 3e-3); only 3e-2 breaks them.
- **A 3,000-step probe misses this.** At step 3000 every run is still at the copy plateau, so the probe cannot see that 3e-3 becomes unstable later. It picked 3e-3 for depth 8 (3-shot 62 ± 35%) instead of 1e-3 (96 ± 8%), which put a false dip into the depth curve (section 4).

### Open questions and limitations
- **Step budget.** The 3/5-shot thresholds hold *at this budget*. Below `tt-26k`, decoding 3-shot levels off by 6-8k steps at any LR. Mid-size configs may still gain with longer training, and a 5-seed check at a longer budget is planned.
- **Q2 is narrow.** It covers `decoding` only, the depth ladder at dim 64 only and the width ladder at depth 3 only. Heads and MLP ratio were not varied, and the ladder hints that heads matter: `tt-92k` (3 layers, dim 48, 8 heads) reaches 3-shot 52% with 92k parameters, `tt-w64-d3` (4 heads) 56% with 160k.
- **Why three layers?** In principle two layers are enough for key matching: one head moves each key to its value's position, a second matches the query's key. Depth 2 still stays at copying at every LR. The interpretability tools of sections 6-7 could show what the third layer adds.
- **Not yet run at 5 seeds:** the TransformerLens bridge (Q5), and the interpretability and training dynamics of `mapping` and `addition` (Q3 and Q4 cover `decoding` only).
- **Open in Q3:** what the heads with a large single-ablation effect but little answer attention do (section 7).
- **Open in Q4:** in seeds without a position rule, what decides which answer the copy head picks (section 8). Whether the transient-ICL flags are real needs a re-evaluation with more prompts.
- **Checkpoint naming.** A regular checkpoint `model-step-N.pt` is saved after N+1 updates, a dynamics checkpoint `dynamics/model-step-N.pt` after N. Scripts called with `--step N` load the regular one if it exists; `answer_attention_dynamics.py` loads the dynamics checkpoints by path.

**Provenance.** LR-finder baseline: commit `b6c1723` (`results/aggregate/scaling_*`). Full LR grid: `4d56b3d` (`scaling_lr_*`). LR probe: `dea15ef`, `1ad9bf9`, `970068f` (`scaling_lr_probe_*`). Interpretability (sections 6-7): patching and circuit reports at `130ce46`, answer sources and ablation at `c1aafdf` (`results/seed{N}/interpretability/`, `results/aggregate/scaling_lr_probe_{answer_sources,answer_heads,interp}.*`). Training dynamics (section 8): runs at `461fef5`, results `c4bee5f` (`results/seed{N}/logs/decoding/*/dynamics_log.json`, `results/aggregate/dynamics_lr.json`, `dynamics_lr_onsets.csv`); answer-attention replay at `a029c6e`, results `39a5ef8` (`results/aggregate/dynamics_lr_answer_attention_dynamics.csv`). Width and depth (section 9): runs at `dbdf467` and `6553444` (same code), probe results `6553444` (`{width,depth}_lr_probe_*`), full grid `2e407b0`, aggregates `8aa88de` (`results/aggregate/{width,depth}_lr_*`). Every result JSON records the commit it was produced with in its `meta` block.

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
Use `experiment.py` to train models on the synthetic tasks. **Give every run a fixed learning rate.** The plain `tt-2k` ... `tt-3M` names still run the old LR range test first, which picks rates 7-30x too high for small models (see Results, section 1). The grid names `{base}-lr{lr}` fix the LR and keep their results separate from the base config's:
```bash
# tt-9k at a fixed LR of 3e-3: full step budget, evaluated at the final checkpoint
python experiment.py --configs tt-9k-lr3e-3 --tasks decoding --seed 0
```
`--lr X` also fixes the LR, but stores the run under the base name (e.g. `tt-9k`), where it overwrites a run with the finder. `--infinite` draws fresh data every step. `--icl_halt`, `--icl_early_stopping`, `--loss_early_stopping` and `--train_until_convergence` stop early; none of the results in this README use them.
Every run is seeded (`--seed`, default `1337`; `--seeds 0 1 2` loops over several seeds in one invocation). The seed is re-applied before every config/task run, so a run's result does not depend on what else was in the same command.

### 3. Evaluation
Run the modular evaluation suite to calculate LCS, Induction Scores, and OOD robustness.
```bash
python src/evaluation/suite.py --configs tt-9k-lr3e-3 --tasks decoding --seed 0
```
All evaluation scripts (`src/evaluation/suite.py`, `scripts/evaluate_*.py`, `scripts/probe_induction_heads.py`, `src/plots/visualize.py`, `scripts/plot_global_scaling.py`) take `--seed` to select the run.

---

## 🔁 Reproduce

The Results come from one sweep: 9 configs (`tt-2k` ... `tt-3M`) x 3 tasks (mapping, decoding, addition) x 5 seeds (0-4). Every LR of the grid is probed for 3,000 steps, and only the best LR per config is trained to the end.
```bash
python scripts/run_sweep.py --sweep scaling_lr_probe              # needs a GPU, roughly a day on one consumer card
python scripts/run_sweep.py --sweep scaling_lr_probe --dry_run    # print the plan and which runs are already done
```
- The LR choice is pooled over all seeds of the command. If you split the seeds into parallel streams (`--seeds N`), each stream stops after its probes until every seed is probed; run the streams again to continue.
- `--sweep scaling` (the default) is the LR-finder baseline and `--sweep scaling_lr` the full LR grid, both kept for Results section 1.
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
A fixed LR is itself a confound: on the `tt-*` ladder the best LR moved with size (`scaling_lr_probe` picked 1e-2 or 3e-2 up to `tt-26k` on mapping and addition, 3e-3 around 100k and 1e-3 for `tt-808k`). So question 2 runs the same configs on the LR grid of `scaling_lr_probe` (3e-4, 1e-3, 3e-3, 1e-2, plus 3e-2 for dim 8-32). `width_lr_probe` and `depth_lr_probe` probe each LR for 3000 steps and train only the best one to the end. `width_lr` and `depth_lr` train every LR to the end and choose on the final validation; Results section 9 uses these, because the probe missed the best LR for `tt-w64-d5` and `tt-w64-d8`. All four sweeps share the config names, so finished runs are reused, and `tt-w64-d3-lr*` belongs to both ladders and is trained once.
```bash
python scripts/run_sweep.py --sweep width_lr_probe --tasks decoding   # optional: the probes first
python scripts/run_sweep.py --sweep depth_lr_probe --tasks decoding
python scripts/run_sweep.py --sweep width_lr --tasks decoding         # every LR to the end: 115 runs
python scripts/run_sweep.py --sweep depth_lr --tasks decoding         # 160 runs, 20 shared with width_lr
python scripts/aggregate_seeds.py --sweep width_lr --tasks decoding
python scripts/aggregate_seeds.py --sweep depth_lr --tasks decoding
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
python scripts/answer_sources.py --tasks decoding --configs tt-92k --seeds 0          # answer sources, answer attention, joint ablation
python scripts/answer_sources.py --tasks decoding --selected_from scaling_lr_probe --seeds 0 1 2 3 4   # the chosen-LR runs (Results 6-7)
python scripts/run_interpretability.py --sweep scaling                                 # ablation, patching, circuit: every run of a sweep
python scripts/aggregate_interp.py --sweep scaling                                     # cross-seed summary (run by the line above)
```
- **Hooks** (`src/model/tiny_transformer.py`): each `TinySelfAttention` can zero- or mean-ablate, read and overwrite single heads' outputs (before the output projection). `with model.ablate_heads({(layer, head): 'zero'}): ...`, `model.compute_head_means(reference_batch)` (needed for `'mean'`), `model.run_with_cache(idx)` (per-head outputs, residual streams, attention), `model.patch_heads(...)`, `model.patch_resid(...)`. With no hook set the forward pass is bit-identical and checkpoints are unchanged.
- **Answer sources** (`results/seed{N}/interpretability/answer_sources/`, `scripts/answer_sources.py`): greedy k-shot answers sorted into correct / another in-context example's answer / not in the context; per head, the attention from the answer position to the matching example's answer and key on real prompts (`circuits.answer_attention`); the top-n heads by that score ablated together (`--joint_n`, default 1 2 4 8) against `--n_random` random draws, with the answer sources measured again. Cross-seed summary: `results/aggregate/{name}_answer_sources.csv` (per config and k), `{name}_answer_heads.csv` (attention and joint ablation), plot `results/plots/aggregate/{name}_answer_sources_{task}.png`.
- **Ablation** (`results/seed{N}/interpretability/ablation/`): k-shot (k = 0..5) exact-match and log p(answer) drop per ablated head. Heads are ranked by the mean accuracy drop over k >= 1 (`--rank_by logprob` for the log-prob drop) and compared (Spearman) with the attention-weight scores: answer attention on real 3-shot prompts (decoding), the single-template score `probe_induction_heads` (kept for comparison), and the repeated-random-token induction and previous-token scores.
- **Activation patching** (`.../patching/`): corrupted prompts keep the query and the length but change the in-context answers. For decoding, the matching example gets a different letter; for mapping, the examples follow a different rule `a'x + b'`. Clean per-head outputs and residual streams are patched into the corrupted run one at a time; we report `(logp_patched - logp_corrupt) / (logp_clean - logp_corrupt)` per layer x head and per residual site x position.
- **Across seeds** (`results/aggregate/{sweep}_interp.json|csv`, `scripts/aggregate_interp.py`): per config/task/mode, the most causal head's accuracy drop and its rank by the template induction score and by answer attention as mean ± std, how often the most causal head is also the top induction head, Spearman(causal, attention), the best patched head's restored fraction, and the circuit causal-check pass rate.
- **Circuit** (`.../circuit/`, `src/evaluation/circuits.py`): previous-token scores, induction scores on repeated random tokens, and K-composition between earlier heads' OV and later heads' QK (Elhage et al. 2021) against a random-matrix baseline. With RoPE the score is averaged over relative offsets; see the docstring for this caveat. The causal check ablates the top previous-token head and requires the top induction head's induction score to drop.

### Training dynamics (phase change, transient ICL)
```bash
python experiment.py --configs tt-9k --tasks decoding --seed 0 --log_dynamics   # one run
python scripts/run_sweep.py --sweep dynamics                                      # 5 configs around the threshold x 3 tasks x 5 seeds
python scripts/plot_dynamics.py --tasks decoding --configs tt-9k --tolerance 0.1
# section 8: the 45 decoding runs at the chosen LR, then the answer-attention replay of their checkpoints
python scripts/run_sweep.py --sweep dynamics_lr
python scripts/answer_attention_dynamics.py --sweep dynamics_lr --seeds 0 1 2 3 4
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
| `scripts/answer_sources.py` | Answer sources (correct / copied from another example / other), answer attention, joint ablation of the answer heads | `python scripts/answer_sources.py --tasks decoding --selected_from scaling_lr_probe --seeds 0 1 2 3 4` |
| `scripts/ablate_heads.py` | Per-head zero/mean ablation, ranked by k-shot accuracy drop | `python scripts/ablate_heads.py --tasks decoding --configs tt-92k --seed 0 --mode mean` |
| `scripts/activation_patching.py` | Clean -> corrupted patching per head and per residual site | `python scripts/activation_patching.py --tasks decoding --configs tt-92k --seed 0` |
| `scripts/induction_circuit.py` | Previous-token -> induction circuit: scores, K-composition, causal check | `python scripts/induction_circuit.py --tasks decoding --configs tt-92k --seed 0` |
| `scripts/run_interpretability.py` | Ablation, patching and circuit report for every run of a sweep | `python scripts/run_interpretability.py --sweep scaling` |
| `scripts/plot_dynamics.py` | Phase change and transient ICL over training steps, mean ± std over seeds | `python scripts/plot_dynamics.py --tasks decoding --configs tt-9k` |
| `scripts/answer_attention_dynamics.py` | Replays dynamics checkpoints: attention to the matching / other / all answers, per-prompt selectivity | `python scripts/answer_attention_dynamics.py --sweep dynamics_lr --seeds 0 1 2 3 4` |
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
- **LR selection on validation**: `scaling_lr` trains every LR of a fixed grid and keeps the best per config, and `scaling_lr_probe` probes each LR for 3,000 steps and trains only the best one (`scripts/aggregate_seeds.py` writes the choice to `results/aggregate/{sweep}_lr_selection.csv`). The old LR range test (`src/lr_finder.py`) is kept only as the baseline of Results section 1. It still runs for the plain `tt-*` names unless `--lr` / `--no_lr_finder` is given.
- **Modular Evaluation**: Decoupled engine for Noise Robustness, Label Flipping, and Induction Head probing.

---

## 🏗️ Project Structure
- `src/`
  - `model/`: Core `TinyTransformer` architecture.
  - `dataset/`: Generators for Addition, Arithmetic, Mapping, and Decoding.
  - `evaluation/`: Modular engine for metrics and OOD probes.
  - `lr_finder.py`: Learning rate range tester (baseline only, see Results section 1).
- `scripts/`: Specialized research scripts (Induction probing, Scaling visualization, `run_sweep.py`, `aggregate_seeds.py`, `ablate_heads.py`, `activation_patching.py`, `induction_circuit.py`, `plot_dynamics.py`, `run_interpretability.py`).
- `src/evaluation/circuits.py`: Previous-token / induction / K-composition scores, clean-corrupted prompt pairs, dynamics callback.
- `src/configs/model_configs.py`: All configs (`tt-*` scaling, `tt-w{dim}-d{depth}` controlled sweeps) and `count_params`.
- `results/`: JSON reports and plots per seed (`results/seed{N}/plots/[task]/`).
- `src/runs.py`: Seeded checkpoint/result paths and run metadata shared by all scripts.
- `tests/`: Fast CPU tests (`python -m pytest -q tests`).

---

## License
MIT, see [LICENSE](LICENSE).
