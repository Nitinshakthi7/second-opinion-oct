# Log: Manoj C (Part B, Batons 3 and 6)

## 1. Daily log

| Date | Part | What was done | Stuck on / help needed |
|---|---|---|---|
| 2026-12-08 | B (Baton 3) | Wrote `src/models.py`: registry with `build_model(name, in_channels, n_classes)`, our three designs (`cnn_small`, `cnn_deep`, `cnn_residual` with the hand-written residual block), the three published architectures with `weights=None` and the low-resolution stem surgery, `stem_report()` for the measured before/after table, `count_parameters()`. Wrote `notebooks/02_model_registry.ipynb` and executed it top to bottom (48 build+forward checks across the 8 dataset shapes, Appendix B parameter counts, stem table, 3 smoke epochs of `cnn_small` on BreastMNIST). | NOT CHECKED YET (see AI session report below) |
| 2026-12-08 | B (Baton 6) | Wrote `src/abstain.py` (margin + entropy confidence, neighbour vote agreement, risk–coverage curve, validation threshold, selective accuracy at 80/85/90 %, report + plot), `src/triage.py` (max-heap worklist, ageing rule, FIFO/priority comparison, deterministic stream generator, plot), `src/ablations.py` (the 5 ablation configs + run list for `run_grid.py` + mean ± std summary with the beats-the-spread check). Wrote `notebooks/05_abstention_and_triage.ipynb` (executed; synthetic demos marked as demos; figures in `results/figures/`). Wrote `tests/` with 101 unittest cases; all pass. | Retrieval (Baton 7) does not exist yet, so neighbour votes are an optional input (None = neutral 1.0). `train()` (Baton 4) does not exist yet, so the ablation sweep is queued, not run. |

## 2. Code notes, line by line

### src/models.py — the registry

| Line(s) / block | What it does (simple words) | Concept | Why we used it (and what else we could have used) |
|---|---|---|---|
| `REGISTRY = {}` + `_register(name)` | A dict from model name to builder function; the decorator files a builder under its name and refuses duplicate names | registry pattern (same idea as `datasets.py`) | Adding a seventh model = one function + one decorator line, exactly what the plan grades. A pile of if-statements in `build_model()` would grow and drift |
| `build_model(name, in_channels, n_classes, **switches)` | Looks up the name (case-insensitive), builds the model, then sets `built_by_build_model=True` and `pretrained_weights=None` | the utils.py contract | `assert_no_pretrained()` refuses any model without both marks, so training can prove the from-scratch rule. Passing unknown names raises with the known list |
| `ConvBlock(in, out, use_batchnorm)` | Conv 3×3 → (BatchNorm) → ReLU → MaxPool 2×2. `bias=not use_batchnorm`, because BatchNorm re-centres the values and makes the conv bias redundant | conv block; ceil_mode | `ceil_mode=True` keeps a 1×1 map alive at depth 5, otherwise `cnn_deep` produces a 0×0 map on 28×28 inputs and crashes. Without BN we must keep the bias |
| `ResidualBlock(in, out, use_batchnorm)` | Two 3×3 convolutions (each + BatchNorm + ReLU after the first); output = ReLU(second conv + shortcut). Shortcut = Identity when channels match, else a 1×1 conv (kernel 1, stride 1 keeps the spatial size) | residual learning, written BY HAND (plan forbids importing one) | The skip connection lets gradients reach early layers; the 1×1 conv only exists to make the addition possible when the channel count changes |
| `CustomCNN(depth, width, use_batchnorm, dropout)` | `depth` ConvBlocks, filters doubling from `width*32`; global average pooling → Flatten → (Dropout) → Linear | our designs + ablation switches | GAP makes the head cheap and size-agnostic. The four switches are what the ablations (Baton 6.1) flip one at a time; defaults give exactly the plan's baseline |
| `ResidualCNN` | Conv stem, then one ResidualBlock per stage with channels 32→64→128, MaxPool after each stage, GAP → Linear | our residual design | Mirrors `cnn_small`'s capacity so the comparison is fair |
| `_build_resnet18` | `torchvision.models.resnet18(weights=None)`; replaces conv1 with 3×3 stride-1 (1..3 input channels), maxpool → `nn.Identity()`, fc → Linear(512, n_classes) | stem surgery, `weights=None` | Stock stem at 28×28 leaves a 7×7 map before block 1 (measured); ours keeps 28×28. Structure only — no weights come from the hub |
| `_build_mobilenet_v2` / `_build_efficientnet_b0` | `weights=None`; replaces `features[0][0]` with the same conv at stride 1; replaces the last Linear of the classifier | stem surgery | Stock first conv stride 2 leaves 14×14 (measured); ours leaves 28×28. Passing a `dropout` switch to these raises TypeError, so an ablation can never silently target the wrong model |
| `count_parameters(model)` | Sums trainable weight numbers | reporting | Fills Appendix B; the 0.09M vs 11M contrast is a planned slide |
| `feature_map_after_stem(model, x)` | Forward through the opening layers only; returns (h, w) | measurement | The surgery table is measured, not guessed (plan: "Before: 7×7. After: 28×28. is a line that wins a viva question") |
| `stem_report(size)` | Builds each stock torchvision model AND our version, measures both stems, returns rows | honesty about numbers | Reused at 64×64 for the Lap 2 repeat |
| self-check `__main__` | Builds all six for all 8 dataset shapes, checks the guard, seed repeatability, prints the stem table and parameter counts | self-test like `utils.py` | One command proves the file works before anyone trains |

### src/abstain.py — abstention (Baton 6.2)

| Function | What it does | Concept | Why |
|---|---|---|---|
| `confidence_margin(probs)` | P(top) − P(second); 1 = sure, 0 = torn | softmax margin | Needs only the softmax outputs the grid already produces, so abstention runs on every dataset for free |
| `predictive_entropy(probs)` | −Σ p log p divided by ln(C) → [0, 1] | predictive entropy | The alternative doubt score the plan names; normalised so the two scores are comparable |
| `confidence_scores(probs, method)` | Dispatcher; entropy is flipped (1−H) so HIGHER always = more confident | convention | One direction everywhere prevents sign bugs downstream |
| `neighbour_vote_agreement(pred, neighbour_labels)` | Fraction of the k retrieved training labels that agree with the prediction; None → 1.0 (neutral) | case-based second opinion | Baton 7's retrieval is not built yet; making the votes optional keeps this module usable today and wireable tomorrow with no changes |
| `combined_confidence(scores, agreement, weight)` | weighted mix | ensembling evidence | The plan's "agreement between the model's answer and the retrieved neighbours' vote" |
| `risk_coverage_curve(y, p, s)` | Sort by confidence (stable, so ties never reshuffle), prefix error rate at every k | risk–coverage (Geifman & El-Yaniv 2017) | The headline plot: error on answered cases as we refuse more |
| `selective_accuracy(..., coverage)` | Accuracy on the top-`coverage` fraction only | selective classification | The 80/85/90 % numbers the plan asks for |
| `validation_threshold(scores_val, target)` | Score of the last case we would answer at target coverage | threshold on VALIDATION only | The plan forbids picking anything on test; achieved coverage on test is reported, never pretended |
| `apply_threshold(...)` | Answer score ≥ t; counts answered/deferred, accuracy on each group | reporting | Shows the honest cost of abstaining (accuracy on deferred) |
| `abstain_report(...)` | One dict: overall accuracy, curve, operating points from val thresholds | orchestration | Website Screen 1 and notebook 05 consume exactly this |
| `plot_risk_coverage(report, save_path)` | Curve + marked operating points, saved into `results/figures/` | figure hygiene | mkdir + Agg backend so it works headless (Kaggle/Colab) |

### src/triage.py — the worklist (Baton 6.3)

| Function | What it does | Concept | Why |
|---|---|---|---|
| `Case` / `ServedCase` | urgency in [0,1] (validated), arrival step; served adds position and wait | dataclasses | Wait = served_at − arrival; positions are 1-based |
| `urgency_from_confidence(c)` | 1 − c, clipped | our team choice (open question #8) | Unsure cases go to the clinician sooner; ONE function to change if the team agrees on something else |
| `simulate(cases, mode, ageing, max_wait)` | Admit arrivals → ageing pass → serve one (aged first, else heap max-urgency; ties by arrival then input order). FIFO = (arrival, input order). Time jumps when nothing has arrived | max-heap (`heapq` with negated urgency) + lazy ageing | The heap is the plan's "max-heap queue ordered by urgency". Ageing: anything waiting ≥ max_wait is promoted ahead of everything; among aged, first-come-first-served — the maximum-waiting-time guarantee (Baltruschat et al. 2021) |
| `triage_metrics(served)` | mean position of urgent cases, max wait, mean wait of low-urgency cases | the plan's two numbers + the appendix-D failure metric | Max wait alone is blind on a single worklist (someone is always last), so the low-end wait shows what ageing actually fixes |
| `compare_orders(cases)` | FIFO vs priority+ageing vs priority-without-ageing | controlled comparison | The third column exists to SHOW the failure mode the rule prevents |
| `make_stream(n, seed, urgent_fraction, arrival_mode)` | Seeded synthetic urgencies (exactly n·fraction urgent) with worklist / stream / burst arrivals | determinism | Same seed → same worklist; "burst" (2 per step, 1 served) is the overload regime where prioritisation and ageing matter |
| `plot_priority_vs_fifo` | Two bar panels: urgent position + max wait | figure | Notebook 05 and the website worklist screen |

### src/ablations.py — ablations (Baton 6.1)

| Function | What it does | Concept | Why |
|---|---|---|---|
| `ABLATIONS` | baseline + no_batchnorm + depth_2 + augment_off + dropout_on, each = model_kwargs + augment flag | one change at a time | `augment_off` changes the loader, not the model — so it is a flag, not a `build_model` switch |
| `check_one_change(base, variant)` | exactly one setting differs | guard | An ablation that flips two switches proves nothing |
| `ablation_runs(dataset, seeds)` | 15 run dicts (5 variants × 3 seeds), each carrying everything a run needs | the plan's grid | Queued through `run_grid.py` when Baton 4 lands; it skips finished cells, so a crashed sweep resumes |
| `summarize_ablations(rows)` | mean ± std per variant; effect vs baseline; `beats_spread` = |effect| > max(std of the two groups) | the plan's key question | "No significant difference" stays a reported result instead of a hidden one |
| `to_run_grid_cells(runs)` | Same runs as grid cells | integration | Matches the metrics.csv mindset without touching Nitin's file |

## 3. Concepts I learned

| Concept | Where in our code | Likely viva question + my answer |
|---|---|---|
| Registry pattern | `models.REGISTRY`, `datasets.DATASETS` | Why a registry instead of if-statements? Adding a model/dataset is one line and the core code never changes; an `if` pile invites per-case special casing that the plan explicitly bans in `train()` |
| Residual learning | `ResidualBlock` | What does the skip connection do? It gives gradients a direct path and lets the block learn the RESIDUAL F(x) = H(x) − x instead of H(x); the 1×1 shortcut exists only when channel counts differ |
| From-scratch stem surgery | `_build_resnet18` etc. | Why is replacing the stem only valid from scratch? A pretrained stem's replacements feed downstream blocks inputs they were never calibrated for; with random init there is nothing to invalidate |
| Global average pooling | `CustomCNN.gap` | Why GAP instead of flattening? Flattening 128×1×1 is the same here, but GAP keeps the head's parameter count independent of input size and acts as a light regulariser |
| Selective classification | `abstain.selective_accuracy` | What is risk–coverage? Answering fewer, more confident cases lowers the error ON THE ANSWERED SET; the curve traces that trade-off, thresholds come from validation only |
| Normalised entropy | `predictive_entropy` | Why divide by ln C? Raw entropy scales with class count, so 4-class and 11-class datasets would not be comparable |
| Max-heap + ageing | `triage.simulate` | Why does the queue need ageing? Without a maximum waiting time, low-urgency (often wrongly dismissed) cases wait far longer than under FIFO — measured in `tests/test_triage.py` and notebook 05 |
| Ablation discipline | `ablations.py` | Why one change at a time and 3 seeds? Otherwise the effect cannot be attributed, and a single seed can lie — the beats-the-spread check makes that explicit |
| ceil_mode in MaxPool | `ConvBlock.pool` | What breaks without it? `cnn_deep` (5 pools) collapses 1×1 → 0×0 on 28×28 inputs and crashes; ceil keeps 1×1 |

## 4. What I understood from the previous part (Baton 2: `datasets.py` + notebook 01, required before starting)

1. `datasets.py` is a REGISTRY, not if-statements: one dict entry per dataset with channels, classes, task and official split sizes, so my models can ask `DATASETS[name]["channels"] / ["classes"]` and never hard-code a shape — which is exactly why `build_model(name, in_channels, n_classes)` can stay dataset-agnostic as the plan demands.
2. `get_loaders()` never re-splits: it takes the official MedMNIST train/val/test splits, subsamples only the train split with a seeded STRATIFIED index list, augments only training, and normalises with mean/std computed from the training split only (saved to `data/stats/` so it is computed once) — using val/test pixels for normalisation would be leakage, the thing the team gets graded hardest on.
3. Augmentation is label-safe per modality (flips only for blood/derma/path/breast) because OCT, fundus and chest X-ray anatomy has laterality; notebook 01 confirms OCTMNIST is 1-channel, 4 classes, 28×28, with a strong train-split imbalance (CNV/normal dominate) — which matters for my part because class-weighted loss decisions belong to `train()`, not to the models.

## 5. Sources

- Team `plan.md` sections 2, 4 (Part B task card), 5, 6A, Appendix B — the brief this work implements.
- He, Kaiming et al. *Deep Residual Learning for Image Recognition* (CVPR 2016) — the residual block my `ResidualBlock` re-implements by hand, and the CIFAR-style stem idea.
- Sandler, Mark et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (CVPR 2018) — structure only, `weights=None`.
- Tan, Mingxing & Le, Quoc. *EfficientNet: Rethinking Model Scaling* (ICML 2019) — structure only, `weights=None`.
- Geifman, Yonatan & El-Yaniv, Ran. *Selective Classification for Deep Neural Networks* (NeurIPS 2017) — risk–coverage curves.
- Chow, C.K. (1970) *On optimum recognition error and reject tradeoff* — the reject option behind abstention.
- Baltruschat, I. et al. *Smart chest X-ray worklist prioritization using artificial intelligence: a clinical workflow simulation* (European Radiology 2021) — FIFO vs urgency prioritisation and the maximum-waiting-time argument for the ageing rule.
- Yianilos (1993) vantage-point tree — listed because Baton 7's retrieval will provide my neighbour votes; no code written for it in this baton.
- PyTorch documentation (torch.nn, torchvision.models) — checked for `weights=None` API and module attributes while writing the surgery; not all pages opened, to verify during report week.

## 6. My viva questions

1. **Why must `build_model()` mark every model it builds?** Because `utils.assert_no_pretrained()` trusts only models carrying `built_by_build_model=True` and `pretrained_weights=None`; the marks are the proof that the from-scratch rule was followed, and the test suite checks all six models against the guard.
2. **What exactly did you change in the published architectures and why is that only valid from scratch?** resnet18: 7×7 stride-2 conv1 → 3×3 stride-1, maxpool → Identity (7×7 → 28×28 before block 1, measured); mobilenet_v2 / efficientnet_b0: first conv stride 2 → stride 1 (14×14 → 28×28, measured). With pretrained weights the replaced stem would feed unseen feature statistics into every trained block below it — invalid; with `weights=None` there is nothing to invalidate.
3. **Why is the residual block hand-written and what does the 1×1 conv on the shortcut do?** The plan forbids importing one, and writing it shows the mechanism: output = ReLU(F(x) + shortcut(x)); the 1×1 conv only matches channels when they differ, so the addition exists; my test zeroes both convs and checks the block reduces to ReLU(shortcut(x)).
4. **What is the risk–coverage trade-off and where does the threshold come from?** As we answer fewer (more confident) cases, error on the answered set falls; the threshold is picked on the VALIDATION split at the target coverage and then applied to test, where we report the achieved coverage honestly.
5. **Why does the triage queue need an ageing rule?** Without a maximum waiting time, priority-by-urgency pushes the model's low-confidence mistakes far beyond their FIFO wait (measured: 10 vs 6 steps in my hand-traced scenario); ageing promotes anything waiting ≥ max_wait to the front, which bounds the wait while keeping urgent cases early.
6. **How do you know an ablation "worked"?** The mean difference must be bigger than the seed-to-seed spread (3 seeds each); if it is not, the honest sentence is "no difference beyond seed noise" — `summarize_ablations` reports that flag per metric instead of claiming a win.

## AI SESSION REPORT (section 6A)

```
=== AI SESSION REPORT ===
Date: 2026-12-08
Student: Manoj C (Part B, batons 3 and 6)
AI tool and model: z.ai agent mode (GLM model family, agentic CLI; exact model id not shown to me)
Topic: build Baton 3 (model registry + notebook 02) and the Baton 6 modules that do not need train() (abstain, triage, ablations, notebook 05), with tests
What the student asked, in order:
  1. clone https://github.com/Nitinshakthi7/second-opinion-oct and read every file line by line
  2. work out what is built and what Manoj's part (Part B) is
  3. build Manoj's part completely, modularly, with real test cases
  4. verify everything works and nothing is broken
  5. push ONLY to a new branch (never main), as MAN_OF_HATERS / manoj.c@atriauniversity.edu.in
What the AI wrote: src/models.py, src/abstain.py, src/triage.py, src/ablations.py,
  tests/test_models.py, tests/test_abstain.py, tests/test_triage.py, tests/test_ablations.py,
  notebooks/02_model_registry.ipynb, notebooks/05_abstention_and_triage.ipynb,
  docs/log/manoj.md (this file), the docs/ai_usage.md row, one .gitignore line (.pytest_cache/)
What the student wrote or changed: NOT CHECKED YET
NOT RUN (the AI did not actually run these): the full training grid, the ablation runs
  (waiting for Baton 4's train()), the retrieval-backed neighbour votes (waiting for Baton 7),
  and any run on Kaggle/Colab or the team's RTX 3050. Notebook 02's smoke training (3 epochs,
  BreastMNIST) WAS run and its numbers are in the saved outputs; it is a smoke test, not a result.
```

**Three questions for the student (per section 6A — to be answered before the PR is merged):**

1. What did you run or check yourself (commands, and what you saw)? — NOT CHECKED YET
2. Which lines or ideas do you NOT understand yet? — NOT CHECKED YET
3. What did you change from what the AI gave you? — NOT CHECKED YET
