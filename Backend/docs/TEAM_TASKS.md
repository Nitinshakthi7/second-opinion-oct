# Team tasks: Second Opinion (OCT)

Who does what, with real status. Source: `plan.md` ("L" = line). Status checked on GitHub (`main`, after PRs #5 and #6) on 2026-12-09.

**How to use this page**
1. Find your name. Do the "Do now" list first.
2. Before a baton, check "Needs first" and the hand-offs table.
3. When done, open a PR (rules in section 10) and ask the reviewer named here.
4. Change a status only in a PR, with a link as proof.

Status words: **Done** = merged on main. **Needs fix** = merged, but gaps against the plan. **Not started** = no file on any GitHub branch (laptop work not checked). **Blocked** = waits for someone.

**Training rule (2026-12-08):** Only Nitin trains. He runs the 108-run grid, the ablations, data efficiency and all GPU work, and builds the website. Rohan and Manoj write code only (models, EDA, evaluation, explainability, abstention, triage). They may run smoke tests: a few batches on a small slice, on CPU, only to check that the code runs and the shapes match. Smoke-test numbers are never results. Using a finished model on CPU (no training) is allowed. Where this page and plan.md differ, this page wins.

## 1. Baton board

| Baton | Owner | Day | Status | PR / branch | Reviewer (rule) | Blocking |
|---|---|---|---|---|---|---|
| 1 Repo + helpers | Nitin | 1 | Done | #1 `b-skeleton-nitin` | none (first PR) | Gate 1 lines not found |
| 2 Dataset registry | Rohan | 1 | Done, Needs fix | #2 `part-a-rohan` | Manoj | - |
| 3 Model registry | Manoj | 2 | Done | #5 `b-models-manoj` | Nitin | - |
| 4 Training engine | Nitin | 3 | Not started | - | Rohan | - |
| 5 Evaluation + explain | Rohan | 4 | Code merged, Needs fix; real runs Blocked | #3 `part-e-rohan` | Manoj | Batons 3, 4 |
| 6 Ablation setup + Second Opinion | Manoj | 4 | Code merged; real runs Blocked | #5 `b-models-manoj` | Nitin | Baton 4, Baton 7 retrieval |
| 7 Retrieval + stats + website | Nitin | 5 | Not started | - | Rohan | Batons 3, 4 |

Not a baton: PR #4 `b-deps-nitin` added matplotlib, scikit-learn and pandas to `Backend/requirements.txt`. It was merged on 2026-12-08 (merge commit a606174) by Nitin, without a reviewer.

Person branches (2026-12-09): `nitin` = f8fa490 (b-skeleton-nitin + b-deps-nitin), `rohan` = aacafdb (part-a-rohan, part-e-rohan, docs/rohan-ai-logs), `manoj` = 881edeb (b-models-manoj). They share older history. The old branches are kept. Current work is on `main`.

## 2. Nitin M: Part D (Batons 1, 4, 7, website, all training). RTX 3050 6GB

**Do now**
1. Update `docs/log/nitin.md` and the Baton 1 row in `docs/ai_usage.md` (both say "NOT CHECKED YET").
2. When `models.py` lands: do the Day 2 timing job, then Baton 4.

| # | Task | Files / functions | Needs first | Day / Gate | Done when | Status | Reviewer |
|---|---|---|---|---|---|---|---|
| 1.1 | Skeleton, first PR, self-merge | repo | - | Day 1 | merged | Done (#1) | - |
| 1.2 | Invite Rohan, Manoj; fill team table | `Backend/README.md` | usernames | Day 1 | names filled | Done (README team table) | - |
| 1.3 | Helpers | `src/utils.py`: `set_seed(seed)`, `get_device()`, `assert_no_pretrained(model)`, `append_result(row)`, folder paths | - | Day 1 | `python -m src.utils` runs | Done (#1) | - |
| 1.4 | Setup check | `check_setup.py` | - | Gate 1 | everyone posts the SETUP OK line | Script done; lines not checked | - |
| 1.5 | Team message | - | - | Day 1 | sent | not checked | - |
| 4.0 | Timing job: seconds per epoch, every model, OCTMNIST and PathMNIST; fill Appendix A epoch budget | RTX 3050 | Baton 3 | Day 2 | numbers posted | Done (`results/epoch_timing.csv`; budget 100, a maximum, for all 8 datasets in `datasets.py` and Appendix A) | Rohan |
| 4.1 | Read datasets.py, models.py; 3 lines | log | Batons 2, 3 | Day 3 | lines in log | Not started | Rohan |
| 4.2 | Training: no model or dataset `if`s; best-val epoch to `models/`; test once; one row to `results/metrics.csv` | `src/train.py`: `train(model_name, dataset_name, seed, fraction=1.0, epochs=None, size=28)` | Batons 2, 3 | Day 3 | correct row for any run | Not started | Rohan |
| 4.3 | Grid runner: YAML/dict of models x datasets x seeds; skip done cells; progress line | `src/run_grid.py` | 4.2 | Day 3 | resumes after crash | Not started | Rohan |
| 4.4 | Notebook 03: 2 datasets x 3 models x seed 0 | `notebooks/03_*.ipynb` | 4.3 | Day 3 | Run All | Not started | Rohan |
| 7.1 | Retrieval: penultimate embeddings, PCA, hand-built VP-tree, exact kNN | `src/retrieval.py` | Batons 3, 4 | Day 5 | same as brute force on sample queries | Not started | Rohan |
| 7.2 | Benchmark tree vs brute force as n grows | `src/retrieval.py` | 7.1 | Day 5 | numbers, even if negative | Not started | Rohan |
| 7.3 | Mean ± std; rank, Friedman, Nemenyi, CD diagram by hand | `src/aggregate.py` | metrics.csv | Day 5 | table, rank chart in `results/figures/` | Not started | Rohan |
| 7.4 | Notebook 06: tables, rank chart, retrieval plots | `notebooks/06_*.ipynb` | 7.1-7.3 | Gate 2 | Run All | Not started | Rohan |
| W.1 | Website skeleton; stub `predict(image)` gives label, confidence, 5 neighbours, verdict (AUTO-REPORT / DEFER TO CLINICIAN), reason; agree shapes of retrieval, gradcam, abstain | `Backend/app/` (FastAPI), `frontend/` | - | Day 4 | 3 screens; Screen 3 reads real metrics.csv | Not started | Rohan |
| W.2 | Wire real modules | same | Batons 5, 6, 7 | Days 6-7 | no stubs | Not started | Rohan |
| W.3 | Final weights in; test with Wi-Fi off | `Backend/models/*.pth` | Gate 3 | Gate 4 | runs offline on CPU | Not started | Rohan |
| 7.5 | Lap 2: full grid (108 runs) on RTX 3050, weights as GitHub Release, fresh-clone test, repo public | - | Gate 2 | Days 6-9 | clone + README alone runs | Not started | Rohan |
| D.1 | Data-efficiency 5/10/25/50/100% on 2+ datasets; also the 64x64 repeat if time allows | `train(..., fraction=)` | Baton 4 | Day 7 | rows in metrics.csv | Not started | - |
| 6.1r | Run Manoj's 4 ablation configs, 3 seeds each | `src/run_grid.py` | 4.3, 6.1 | Days 6-7 | rows in metrics.csv | Not started | Manoj |

Website screens: (1) single case: image, class, confidence, 5 clickable neighbours, Grad-CAM, verdict banner, one disagreement example ready; (2) triage: FIFO vs priority, mean position of urgent cases, oldest waiting case; (3) benchmark: models x datasets coloured by rank, click a cell for its confusion matrix.

- **Done when (L212):** train() writes a correct row for any run; run_grid resumes after a crash; results table and rank chart are in `results/figures/`.
- **Viva (L213):** one epoch in train(); why best epoch on validation, not test; why three seeds; what mean ± std tells you; how the VP-tree prunes and when it stops helping; why rank, not average accuracy; website predict() line by line.
- **Log and AI:** six-part log; say why `assert_no_pretrained` exists; AI SESSION REPORT for any AI help.
- **Report:** Review of all sections; Benchmark results and statistics; Retrieval index, complexity, data efficiency; check the AI-usage paragraph.
- **Demo:** 0-4 the problem, open `Backend/README.md`; 30-38 "Does it only work on OCT?"; 38-45 website (anyone).

## 3. Rohan S: Part A (Batons 2, 5). CPU: code and smoke tests only

**Do now**
1. Fix list item 1 (log and AI use).
2. Fix list item 2 while you wait for models and weights.

| # | Task | Files / functions | Needs first | Day / Gate | Done when | Status | Reviewer |
|---|---|---|---|---|---|---|---|
| 2.1 | Setup check on your laptop | `python check_setup.py` | Baton 1 | Gate 1 | lines posted | not checked | - |
| 2.2 | Registry, one dict entry per dataset | `src/datasets.py` | Baton 1 | Day 1 | new dataset = one entry | Done (#2, 8 datasets) | Manoj |
| 2.3 | Loaders; stratified train-only fraction | `get_loaders(dataset_name, fraction, seed, augment, size, batch_size)` | 2.2 | Day 1 | val/test never shrink | Done (#2) | Manoj |
| 2.4 | Norm stats from TRAIN only; log why test stats leak | `compute_train_stats` | 2.2 | Day 1 | log entry | Needs fix: log missing | Manoj |
| 2.5 | Label-safe augmentation per modality | `augment()` | 2.2 | Day 1 | argument in log | Needs fix: log missing | Manoj |
| 2.6 | EDA for EVERY dataset: class bars, imbalance, 5 images/class, channel histograms, 2-3 sentences each | `notebooks/01_data_eda.ipynb` | 2.2 | Gate 1 | Run All | Needs fix: OCTMNIST only | Manoj |
| 5.1 | Read train.py, notebook 03; 3 lines | log | Baton 4 | Day 4 | lines in log | Not started | Manoj |
| 5.2 | Confusion matrix, per-class P/R/F1, macro-F1, balanced acc, confused pairs with 3 images each | `src/evaluate.py`: `evaluate_predictions`, `plot_confusion_matrix`, `find_errors` | Baton 4 | Day 4 | figures saved | Needs fix | Manoj |
| 5.3 | Grad-CAM by hand on last conv; first correct test image per class + 1 wrong | `src/gradcam.py`: `GradCAM` | Baton 3 | Day 4 | panels saved | Needs fix | Manoj |
| 5.4 | Occlusion: hide the Grad-CAM region, check confidence drop | `src/occlusion.py`: `occlusion_test` | 5.3 | Day 4 | result + "not proof" line | Needs fix | Manoj |
| 5.5 | t-SNE: pre-last-layer features, ~2,000 test images, fixed seed, perplexity 30 | `src/visualize_tsne.py`: `plot_tsne` | Baton 4 | Day 4 | plot + what it does not show | Needs fix | Manoj |
| 5.6 | Notebook 04 on a real model | `notebooks/04_evaluation_and_explainability.ipynb` | Batons 3, 4 | Gate 2 | Run All | Blocked: sample data only; waits for Nitin's weights | Manoj |
| 5.7 | Lap 2: redo on Nitin's final weights (CPU, no training) | `results/figures/` | Gate 3 | Days 8-9 | final figures | Not started | Manoj |

**Blocked on** (from Rohan's status doc): a trained checkpoint and loading code; the training preprocessing (size, normalisation, class order); which model is final and where its files are shared. All of these come from Nitin (see hand-offs).

**Fix list** (earlier review of PRs #2 and #3)
1. `docs/log/rohan.md` has no code notes, and line 12 still says "NOT RUN" and "Repository push NOT DONE" (stale). AI rows and both AI session reports reached main through PR #6 (merged 2026-12-09 by Rohan). No Baton 5 entry.
2. Baton 2: EDA covers OCTMNIST only; no 5 images per class; no channel histograms for every dataset; `augment()` reasoning not in the log.
3. Baton 5: no balanced accuracy, AUC or confused pairs; occlusion is a generic sliding window; t-SNE has no feature extraction, no 2,000 sample, and uses perplexity `min(30, n-1)`; Grad-CAM has no selection rule.
4. Code: does not use `src/utils.py`; data goes to `~/.medmnist`, not `Backend/data`; parameter `augment` shadows `augment()`; `compute_train_stats` loads the whole train split into RAM; Grad-CAM and occlusion assume batch size 1; zero fill is not black after normalisation; `retinamnist` "ordinal-regression" has no loss.
5. "Restart kernel and Run All" not shown (not checked).
6. Your "Part E" is Baton 5 of Part A in the plan.

- **Done when (L240):** every dataset loads through one function; notebooks 01 and 04 run top to bottom; figures are in `results/figures/`.
- **Viva (L241):** leakage and how we know there is none; why train-only norm stats; label-safe augmentation per modality; how Grad-CAM works and why the last conv layer; what occlusion showed; what t-SNE does not show; why macro-F1 and balanced accuracy too.
- **Report:** final assembly, abstract, conclusion, contribution table and repo link on page 1, AI-usage paragraph; Datasets; Error analysis and explainability; Limitations, ethics, future work; References.
- **Demo:** 4-9 OCT dataset; 24-30 confusion matrix, Grad-CAM beside retrieved cases, t-SNE, data-efficiency plot.

## 4. Manoj C: Part B (Batons 3, 6). CPU: code and smoke tests only

**Do now**
1. Answer the three AI-report questions in `docs/log/manoj.md` (they still say NOT CHECKED YET).
2. When `train()` lands: smoke-test the 4 ablation configs (6.1).

| # | Task | Files / functions | Needs first | Day / Gate | Done when | Status | Reviewer |
|---|---|---|---|---|---|---|---|
| 3.1 | Read Baton 2; 3 lines | log | Baton 2 | Day 2 | lines in log | Done (#5) | Nitin |
| 3.2 | Registry; new model = 1 function + 1 line | `src/models.py`: `build_model(name, in_channels, n_classes)` | 3.1 | Day 2 | all six build | Done (#5) | Nitin |
| 3.3 | `cnn_small` (3 x Conv-BN-ReLU-MaxPool, 32/64/128, GAP, Linear), `cnn_deep` (5 blocks), `cnn_residual` (hand-written, 1x1 shortcut); switches `use_batchnorm`, `depth`, `dropout`, `width` | `src/models.py` | 3.2 | Day 2 | forward works | Done (#5) | Nitin |
| 3.4 | resnet18 (3x3 stride-1 stem, no maxpool), mobilenet_v2 and efficientnet_b0 (first conv stride 1), all `weights=None` | `src/models.py` | 3.2 | Day 2 | map size before/after measured; log why valid only from scratch | Done (#5) | Nitin |
| 3.5 | Notebook 02: dummy batch per dataset shape, parameter counts, cnn_small smoke test on BreastMNIST (a few batches, CPU) | `notebooks/02_*.ipynb` | 3.3, 3.4 | Day 2 | Run All; Appendix B filled | Done (#5); Nitin re-runs cells 7 and 15 | Nitin |
| 6.1 | Ablation configs for cnn_small: BN off; depth 2; augment off; dropout on. Smoke-test each; Nitin runs them | `src/run_grid.py` config | Baton 4 | Day 5 | mean ± std table from Nitin's rows; bigger than seed spread? | Configs done (#5); smoke test Blocked on Baton 4 | Nitin |
| 6.2 | Abstention: softmax margin (or entropy) + neighbour vote; risk-coverage; threshold on val; acc at 80/85/90% coverage; every dataset, on Nitin's weights | `src/abstain.py` | Baton 4, 7.1 | Day 4 | curve in `results/figures/` | Code merged (#5), synthetic demo; real runs Blocked | Nitin |
| 6.3 | Triage: max-heap by urgency + ageing; FIFO vs priority (urgent position, max wait) | `src/triage.py` | - | Day 4 | comparison figure | Done (#5, simulation) | Nitin |
| 6.4 | Notebook 05 | `notebooks/05_*.ipynb` | 6.1-6.3 | Gate 2 | Run All | Done (#5, synthetic demo) | Nitin |
| 6.5 | Lap 2: Second Opinion on OCT with Nitin's final weights (CPU, no training) | `results/figures/` | Gate 3 | Days 7-8 | figures saved | Not started | Nitin |

- **Done when (L279):** six models build and forward on every shape; the modification table has measured numbers; the ablation table (Nitin's runs) has 3 seeds; the risk-coverage and triage figures are saved.
- **Viva (L280):** why these layers and filter counts; what a residual connection does and why it is written by hand; what changed in the published models and why it is valid only from scratch; which ablations beat seed spread; the coverage trade-off and the chosen coverage; why triage needs ageing.
- **Log and AI:** log and AI rows are in (#5); the three AI-report answers are still missing (Manoj writes them).
- **Report:** Methodology; Models, modifications, ablations; Second Opinion layer; Introduction; Related work.
- **Demo:** 9-16 models; 16-24 Second Opinion on OCT (headline); 38-45 "neighbours disagree" failure.

## 5. Hand-offs

| From | Gives | To | When |
|---|---|---|---|
| Nitin | utils.py, check_setup.py (done) | all | Day 1 |
| Rohan | datasets.py, notebook 01 (done) | Manoj | Day 1 |
| Manoj | models.py, notebook 02 | Nitin | Day 2 |
| Nitin | timings, epoch budgets | all | Day 2 |
| Nitin | train.py, run_grid.py, first weights (notebook 03), preprocessing, class order | Rohan, Manoj | Day 3 |
| Rohan, Manoj | gradcam, evaluate, abstain, triage shapes; val threshold | Nitin (website) | Day 4 |
| Nitin | retrieval neighbour function | Manoj, website | Day 5 |
| Manoj | 4 ablation configs, smoke-tested | Nitin | Day 5 |
| Nitin | weights of each finished run (GitHub Release) | Rohan, Manoj | Days 6-7 |
| Nitin | final weights, full metrics.csv | Rohan, Manoj, website | Gate 3 |

## 6. Review rota (L341)
Nobody merges their own PR, except Nitin's first one. The reviewer is whoever did not hold the previous baton (see board). For other PRs: anyone who is not the author.
Fact (GitHub, 2026-12-09): Nitin merged PR #1 (allowed as the first PR) and PR #4, which he wrote, and PR #5 (Manoj's). Rohan merged PRs #2, #3 and #6, which he wrote. No PR has a review or comment yet. Nitin pushed this page straight to main (no PR) on 2026-12-08, because it is a team document, not code. For code and batons, we follow the rota from now on.

## 7. Gates

| Gate | When | Pass when | Status |
|---|---|---|---|
| 0 | Day 0 night | proposal deck sent | not checked |
| 1 | Day 1 night | setup reports merged; every laptop's line posted | not checked |
| 2 | Day 5 night | pipeline end to end on the small grid | not reached |
| 3 | Day 8 21:00 | results frozen; weights shared; figures saved; metrics.csv complete | not reached |
| 4 | Day 9 17:00 | offline dry run (Wi-Fi off); mock viva; feature freeze 18:00 | not reached |

## 8. Day by day (Lap 1 = Days 1-5, Lap 2 = Days 6-9)

| Day | Nitin | Rohan | Manoj |
|---|---|---|---|
| 0 | Deck 1 (all read it) | Deck 1 | Deck 1 |
| 1 | Baton 1 | Baton 2; setup check | setup check |
| 2 | timing job | - | Baton 3 |
| 3 | Baton 4 | - | - |
| 4 | website skeleton; agree shapes | Baton 5 | Baton 6 |
| 5 | Baton 7 | Baton 5 | Baton 6 |
| 6 | full grid on RTX 3050* | notebook 04 on Nitin's weights | abstention, triage on Nitin's weights |
| 7 | grid ends; ablation runs; data efficiency; wire website | - | ablation table; Second Opinion on OCT |
| 8 | statistics, figures; weights into website | Lap 2 redo (CPU) | Part B figures |
| 9 | review, README, final deck, rehearsal | report | report |
| 10 | demo + viva | demo + viva | demo + viva |

\* Nitin may also use Kaggle/Colab, only if the teacher allows it (Q9). "-" = the plan gives no task: read, log and draft. A baton takes about 3 hours. If someone is more than 1 hour late, the next person starts from stubs; the late person still finishes and keeps the credit. This covers code only: nobody else picks up training runs.

## 9. Compute and grid
- Nitin has the only GPU and runs every training run: grid, ablations, data efficiency, 64x64 repeat. OCTMNIST, PathMNIST and OrganAMNIST run only on the RTX 3050. Device labels: `RTX3050-laptop`, `Kaggle-T4`, `Colab-T4`.
- Rohan and Manoj: CPU only. Write code and run smoke tests (a few batches on a small slice). No full training. Smoke-test numbers are not results. Never paste a token into a notebook.
- Grid: 6 models x 6 datasets x 3 seeds = 108 runs. If it does not fit, cut in this order: (1) 2 seeds on large datasets; (2) drop the sixth model on large datasets; (3) subsample the largest train split to 50,000. Never cut the epoch budget for only one model.
- Settings: Adam lr 0.001, batch 128, lr x0.1 at 50% and 75%, patience 10 counted after the first lr drop (earliest stop epoch 60 of 100), best-val epoch, seeds 0/1/2, test scored once, 4 metrics, 28x28, no pretrained weights.

## 10. Rules
- Relay: pull, read, write 3 lines, then add your part.
- Git: `git checkout main`, `git pull`, `git checkout -b b-<what>-<yourname>`, `git add` your files only, `git commit -m "<Part letter>: <what you did>"`, `git push -u origin b-<what>-<yourname>`, open a PR.
- PR text: 3 lines (what I did / what the next person must read first / what they do) + 3 lines on what you understood, + the plan.md checklist (L346-359), ticked honestly.
- Never commit data or weights. Run "Restart kernel and Run All" before pushing notebooks.
- Log `Backend/docs/log/<yourname>.md` in six parts: daily row; code notes; concepts; what I understood; sources; 6 viva questions (copy them to `docs/viva.md` at the end). "I do not understand this yet" is fine.
- AI use must be disclosed. Give the AI `plan.md` first, ask for the AI SESSION REPORT, put part 1 unedited in `docs/ai_usage.md` and part 2 in your log, and tick the box in the PR. No report? Tell Nitin before the PR.
- Anyone can be asked about any line. Read each other's logs.

## 11. Open questions and plan issues
1. plan.md still has `<Name 1/2/3>` (1 = Nitin, 2 = Rohan, 3 = Manoj). Calendar dates (L6) are blank.
2. Settled 2026-12-09: README team table filled (Rohan `rohans-oss`, Manoj `MANOFHATERS`).
3. Settled 2026-12-08: the grid runs only on Nitin's laptop (plan L210 "three laptops" is out of date).
4. Who assembles the report: Nitin (L210) or Rohan (L462)?
5. The Day 2 timing job needs models; train() only arrives on Day 3.
6. Baton 6 (Day 4) needs retrieval from Baton 7 (Day 5).
7. No owner for: the decks, `docs/viva.md`. (Data-efficiency runs and the 64x64 repeat: Nitin. Abstention on every dataset: Manoj, on Nitin's weights.)
8. Not defined: which 6 grid datasets (the plan says 4, 5, 6 or 8 in different places); the ablation dataset; triage urgency, ageing rule and stream; the verdict threshold; the dataset for Grad-CAM and t-SNE; alpha for the CD diagram; the "sixth model". Settled 2026-12-10: the epoch budget is a maximum (early stopping can end a run sooner). Proposed 2026-12-10, for Rohan and Manoj to agree in the PR: early stopping counts only the epochs after the first lr drop, so with 100 epochs no run stops before epoch 60.
9. L224 uses `check_setup.py --name`, but the script has no such option.
10. Teacher questions Q1-Q9 are unanswered (Q9 now only decides whether Nitin may also use Kaggle/Colab).

## 12. What was checked
Verified on GitHub on 2026-12-08: the file list, function names, PR authors and mergers, reviews.
Not checked: whether code and notebooks are correct, unpushed laptop work, local branches, `.gitignore`, issues, releases, branch protection, Gate 0 and Gate 1 messages.
