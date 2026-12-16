# Team plan: Second Opinion

Read this whole file once. Then read your own task card in section 4 again before you start.

**Dates:** Day 1 to Day 10. Days 1 to 5 build it; Days 6 to 10 tune it, break it, and rehearse. The last day is the live demo + viva.
Fill the real dates here: Day 1 = `__________`, Day 5 = `__________`, Day 10 (demo) = `__________`.

Day 0 is the proposal deck only. If the sprint starts tomorrow, do Day 0 and Day 1 on the same day — the deck takes an hour and the Day 1 work is setup.

**Team of 3.** Fill the names in section 2 before Day 1 and nowhere else; the rest of this file points at `<Name 1>`, `<Name 2>`, `<Name 3>`.

**Folder layout:** the repository has `Backend/` (all code, notebooks, results and docs: every path in this plan such as `src/` or `docs/log/` is inside it) and `frontend/` (the demo website). Run every command inside `Backend/`.

**IF YOU USE AI OF ANY KIND (ChatGPT, Claude, Gemini, Copilot, anything): upload or paste THIS WHOLE FILE into the AI as your very first message, before you ask it anything.** Section 6A tells the AI what it must do, and it writes its own disclosure for us, so nobody has to remember or tidy up afterwards. Please read section 6A yourself before you use AI.

---

## 0. Five rules that protect all of us

1. **Relay.** One person works at a time on the shared code. You pull the previous person's work, READ it, write 3 lines on what you understood, then add your part (section 5 shows the exact git steps).
2. **Log everything.** Every day you work, add to your own file `docs/log/<yourname>.md`: what you did, how you did it, and line-by-line notes of your code with the concept and the reason (section 6). Teammates read it to catch up.
3. **Explain every line.** Any member can be asked about any part. If one of us gets it wrong, all of us lose marks. If AI helped with a line, you still must be able to explain it, and it goes in `docs/ai_usage.md`.
4. **AI rule.** If you use ANY AI tool, upload this whole file to it FIRST. When you finish, tell it: "Write the AI SESSION REPORT now." The AI writes its own entries for `docs/ai_usage.md` and for your log, and you paste them in unedited (section 6A).
5. **No pretrained weights, ever.** This is the spine of the project. We use published *architectures* but every weight is learned on medical data by us. Anyone who passes `weights="IMAGENET1K_V1"` or `pretrained=True` anywhere has broken the experiment. See section 4, team settings.

---

## 1. What we are building

**Registered project title:** *Retinal OCT Image Classification with Case-Based Explanation and Selective Abstention.*

**One sentence:** a retinal OCT classifier, built from scratch, that explains its answers by retrieving similar past cases and refuses to answer when it is unsure — then tested on five further datasets to show the method is not OCT-specific.

The project has two halves. The first is **the method**, developed on retinal OCT (OCTMNIST): a model that explains its answers by retrieving similar confirmed cases instead of drawing a heat map, refuses to answer when it is not confident, and sorts what it refuses into a queue for a human. The second is **the generalisation check**: we repeat the whole grid across five further datasets and six architectures, to answer the obvious question — does this only work on OCT?

**Why this order matters.** "We developed a method on retinal OCT, then tested whether it survives on five other modalities" is a claim with a protagonist and a result. "We benchmarked eight datasets" is a table. It is the same work either way, but the first version matches our registered title and gives the viva a spine.

### What we deliver

1. **A model registry and a dataset registry.** Adding a new dataset is one line. Adding a new model is one function. This is what "open" means and it is a graded part of the engineering.
2. **At least 3 architectures we designed ourselves** and **at least 3 published architectures trained from scratch**, all on the same splits, same settings, same seeds.
3. **OCTMNIST as the primary dataset**, plus **at least 4 further datasets** spanning size, colour, class count, modality and class imbalance (appendix A). The further datasets are the generalisation check, not the main event — if time runs short, they shrink and OCT does not.
4. **A fair comparison**: 3 seeds per cell, mean ± standard deviation, and a proper statistical test across datasets (section 4, team settings, and appendix C).
5. **A data-efficiency study** (5%, 10%, 25%, 50%, 100% of the training split) on at least 2 datasets.
6. **Confusion matrices, Grad-CAM and t-SNE**, each with a written interpretation.
7. **The Second Opinion layer on retinal OCT**: case retrieval, abstention with a risk–coverage curve, and a triage queue. Abstention additionally runs on **every** dataset — it only needs the softmax outputs the grid already produced — so we can report whether deferring helps more on hard datasets than easy ones.
8. **A demo website** that runs offline.
9. **Two slide decks** (section 4): the proposal deck for Day 0, and the final deck for the demo.
10. **A report (PDF)** and a **public GitHub repo** with real contributions from all three of us.

### What gets graded hardest

No data leakage. Architectures we designed and can justify. A fair comparison (same split, same settings, repeated runs — not one lucky run). Evaluation beyond accuracy. Interpretation of results, not just tables of them. And each member's answers in the viva.

---

## 2. Who does what

| Part | What | Owner | Laptop | Batons |
|---|---|---|---|---|
| D | Repo, `utils.py`, the `train()` engine, the grid runner, results aggregation + statistics, retrieval index, the demo website, report assembly | `Nitin M` (`<Name 1>`, leader) | RTX 3050 6GB (the only GPU in the team) | 1, 4, 7 |
| A | Datasets, EDA, loaders, class imbalance, augmentation, evaluation, Grad-CAM, t-SNE, error analysis | `Rohan S` (`<Name 2>`) | CPU; Kaggle/Colab for small datasets | 2, 5 |
| B | All models (ours and published architectures), ablations, abstention + triage layer | `Manoj C` (`<Name 3>`) | CPU; Kaggle/Colab for small datasets | 3, 6 |

Nitin M = `<Name 1>`, Rohan S = `<Name 2>`, Manoj C = `<Name 3>`. Only section 2 carries real names; every other `<Name N>` in this file points to the person in the Owner column. There is one GPU, so see "One GPU, plus online lanes" in the compute budget section (section 4).

**Progress board.** The baton holder ticks their own box when their pull request is merged.

- [ ] Baton 1 — `<Name 1>`: repo skeleton, `utils.py`, `check_setup.py`, everyone invited
- [ ] Baton 2 — `<Name 2>`: `datasets.py` registry, loaders, notebook 01 (EDA)
- [ ] Baton 3 — `<Name 3>`: `models.py` registry, all six models build and forward, notebook 02
- [ ] Baton 4 — `<Name 1>`: `train.py`, `run_grid.py`, first full small-grid run
- [ ] Baton 5 — `<Name 2>`: `evaluate.py`, confusion matrices, Grad-CAM, t-SNE, notebook 04
- [ ] Baton 6 — `<Name 3>`: ablations, abstention + risk–coverage, triage queue, notebook 05
- [ ] Baton 7 — `<Name 1>`: retrieval index, aggregation + statistics, notebook 06
- [ ] **Gate 0** (Day 0 night): proposal deck done and sent
- [ ] **Gate 1** (Day 1 night): every setup report merged, every laptop's result line posted, and the Kaggle/Colab check line from `<Name 2>` and `<Name 3>`
- [ ] **Gate 2** (Day 5 night): the whole pipeline runs end to end on a small grid
- [ ] **Gate 3** (Day 8, 21:00): **results frozen** — final weights shared, all figures saved, `results/metrics.csv` complete
- [ ] **Gate 4** (Day 9, 17:00): offline dry run on the demo laptop with Wi-Fi off, mock viva, feature freeze at 18:00

---

## 3. Calendar

| Day | Lap | What happens |
|---|---|---|
| **Day 0** (tomorrow) | — | **Proposal deck** (section 4). One hour, AI-drafted, all three read it before it goes out. **Gate 0.** |
| Day 1 | Lap 1 | Everyone runs `check_setup.py` and merges their setup report. Batons 1 and 2. `<Name 2>` and `<Name 3>` also run `check_setup.py` once on Kaggle or Colab. **Gate 1 (night).** |
| Day 2 | Lap 1 | Baton 3. `<Name 1>` measures real seconds per epoch for every model on the two biggest datasets and posts the numbers. The epoch budget in appendix A is set from these, not guessed. |
| Day 3 | Lap 1 | Baton 4. The grid runs end to end on 2 datasets × 3 models × 1 seed. Small, but complete. |
| Day 4 | Lap 1 | Batons 5 and 6 start. First confusion matrices and first abstention curve, on whatever weights exist. `<Name 1>` builds the website skeleton with a stubbed `predict()`, and the three agree the function shapes of `retrieval.py`, `gradcam.py` and `abstain.py`. |
| Day 5 | Lap 1 | Baton 7. **Gate 2:** every piece of the pipeline works on a small grid. Nothing is tuned yet and that is fine. |
| Day 6 | Lap 2 | The full grid starts running on `<Name 1>`'s GPU; the small datasets can also run on Kaggle or Colab (section 4, compute budget). Everyone goes deep on their own part while it runs. |
| Day 7 | Lap 2 | Grid finishes. Ablations, data-efficiency sweep, the full Second Opinion layer on the chosen dataset. `<Name 1>` wires the website to the real modules as they are merged. |
| Day 8 | Lap 2 | Analysis, statistics, all final figures. **Gate 3 (21:00): results frozen.** After Gate 3, `<Name 1>` drops the final weights into the website, and AI drafts the final deck. |
| Day 9 | Lap 2 | Report, README, final deck, rehearsal. **Gate 4 (17:00):** offline dry run, mock viva. Feature freeze 18:00. |
| Day 10 | — | Small fixes only, then the live demo + viva. |

Times for each baton are guesses (about 3 hours each). If a baton is more than 1 hour late, the next person starts from stubs. The late person still finishes their part and keeps the credit.

### Demo-day run of show

*Agree the minutes at the mock viva on Day 9. Adjust to the real slot length.*

| Minutes | Who | What to open and say |
|---|---|---|
| 0–4 | `<Name 1>` | The problem: a retinal OCT model that always answers, explains itself with heat maps that are often wrong, and treats every case as equally urgent. Open `Backend/README.md` |
| 4–9 | `<Name 2>` | The OCT dataset: four classes, the official splits, the leakage argument, and the train/test imbalance mismatch we found |
| 9–16 | `<Name 3>` | Models: our three designs, the three published architectures trained from scratch, what we changed for low-resolution input and why |
| 16–24 | `<Name 3>` | **Second Opinion on OCT** — retrieved cases, the risk–coverage curve, the triage queue. Live on the website. This is the headline; give it the most time |
| 24–30 | `<Name 2>` | Confusion matrix, Grad-CAM beside the retrieved cases, t-SNE, the data-efficiency plot |
| 30–38 | `<Name 1>` | **Does it only work on OCT?** The grid across five further modalities: the rank chart, whether model differences are real, and whether abstention helps more on the hard datasets |
| 38–45 | Anyone | The website: two or three successes, then the failures below |
| 45–end | Everyone | Questions. Anyone can be asked about any part, so every member must have read the others' logs and `docs/viva.md` |

**Failures we show on purpose** (find the real ones in our own results before the demo; do not invent them):

- A case where the retrieved neighbours clearly disagree with the model's answer — this is the best single moment in the demo.
- An image from outside the dataset's world (a photo, a blank square): the model still picks one of its classes, sometimes with high confidence. It has no "none of these" option.
- The dataset where every model does badly, and our explanation of why.
- One sentence for every failure: "The model was trained on 28×28 images of N classes. Inside that world it is about X% right; outside it, it is guessing."

**Before the demo:**

- [ ] Run the website on the demo laptop with Wi-Fi off and run its test script.
- [ ] Weights live on one laptop only unless someone uploads them — bring that laptop, or copy `Backend/models/*.pth`.
- [ ] Decide who covers each part if one of us cannot be there.
- [ ] Mock viva: everyone answers questions about someone else's part.
- [ ] Everyone reads their own log and marks what they still do not understand.

---

## 4. Task cards

### Team settings (so the comparison is fair — change only by agreement, and write the change in the log)

**The experiment contract.** Every number in our results table must come from these settings. If one person quietly changes one of them, the whole grid becomes meaningless and we cannot say anything.

- **Datasets:** MedMNIST v2, official train/validation/test splits as shipped. **We never re-split.** The chosen sets are in appendix A.
- **No pretrained weights.** Published architectures are imported for their *structure* and initialised randomly (`weights=None`). This is checked in code: `assert_no_pretrained()` in `utils.py` runs at the start of every training run.
- **Resolution:** 28×28 for Lap 1. If the compute budget allows in Lap 2, repeat the final grid at 64×64 and report both. MedMNIST ships both sizes.
- **Normalisation:** per-dataset mean and standard deviation, computed from the **training split only**, saved in the dataset registry. We do not use ImageNet statistics — we have no ImageNet anything in this project.
- **Optimiser and schedule:** Adam, initial learning rate 0.001, batch size 128, cross-entropy loss, learning rate × 0.1 at 50% and 75% of the epoch budget. This matches the published MedMNIST recipe so our numbers are comparable to theirs.
- **Epoch budget:** per-dataset, set in appendix A from the real seconds-per-epoch measured on Day 2. Early stopping with patience 10 on validation, counted only after the first learning-rate drop (budget 100: earliest stop at epoch 60).
- **Keep the epoch with the best validation score.** Never the last epoch.
- **Seeds:** 0, 1, 2 for every cell of the grid. Three is the minimum — the MedMNIST authors repeat every benchmark experiment at least three times, and a single run tells us nothing about variance.
- **Decisions are made on the validation split. The test split is scored once per finished run and never used to choose anything.** Not the model, not the epoch, not the threshold, not the learning rate.
- **Metrics, all four, every run:** accuracy, AUC, macro-F1, balanced accuracy. Accuracy alone is misleading on imbalanced sets, and some of ours are badly imbalanced (appendix A).
- **Results go in `results/metrics.csv`** with the schema in appendix C. One row per finished run. If git shows a conflict in this file, keep BOTH sides' rows; the header line appears only once.
- **Never commit datasets or weights** (`.gitignore` blocks them).
- Write code comments in simple words, like in our class activities.
- Before you push a notebook, use "Restart kernel and Run All" so its outputs are saved and it runs top to bottom.

### Compute budget — read this before you plan any run

The full grid is **6 models × 6 datasets × 3 seeds = 108 runs**. That will not fit if every run uses 100 epochs on 97,000 images. On Day 2, `<Name 1>` measures real seconds per epoch and we set the per-dataset epoch budget in appendix A. If the grid still does not fit, cut in this order and write down that we did:

1. Drop to 2 seeds **on the large datasets only**. Never drop seeds on the small ones — that is exactly where run-to-run variance is largest and where a single run lies to you.
2. Drop the sixth model from the large datasets, keeping it on the rest, and report the grid as partially filled rather than pretending.
3. Subsample the largest dataset's training split to a fixed 50,000 with a fixed seed, and say so in the report.

Never cut by shortening the epoch budget for one model and not another. That turns a model comparison into a budget comparison.

**One GPU, plus online lanes.**

- Only `<Name 1>` has a GPU (RTX 3050 6GB). The full grid runs on that laptop. The large datasets (OCTMNIST, PathMNIST, OrganAMNIST) run only there.
- The small datasets (BreastMNIST, RetinaMNIST, PneumoniaMNIST, DermaMNIST, BloodMNIST) can also run on Kaggle (best for unattended runs) or Colab free, by `<Name 2>` and `<Name 3>`, once the teacher says it is allowed (section 9, question 9).
- The same settings contract applies on every machine. Each row records the machine in the `device` column. `train_seconds` is only comparable within one device, so the Day 2 seconds-per-epoch measurement is done on the RTX 3050 only.
- The `cnn_small` ablation runs (Part B) are queued through `run_grid.py` on the GPU laptop.
- Online disks are wiped when a session ends: save weights and `metrics.csv` rows to Drive or Kaggle output right after each run, then merge the rows (keep both sides). Never paste a GitHub token into a notebook; use Colab or Kaggle secrets. Never commit data or weights.
- The numbers for the free services are third-party and unverified (2026 blog posts that disagree with each other): Kaggle about 30 GPU hours a week with 12-hour sessions; Colab free has no published quota; Colab Pro about US$9.99 a month for 100 compute units. Check the live pages before relying on them. Buy Colab Pro only if the Day 2 timing shows the grid will not fit.
- With one GPU the cut order above is more likely to be needed. If it is, write it in the report.

---

### Baton 1, 4 and 7: Part D — `<Name 1>` (leader)

**Baton 1 — repo and helpers (Day 1, first)**

1. Push the skeleton and open the pull request. Merge it yourself, since nobody can review yet.
2. Add the other two as collaborators. Add their GitHub usernames to the README contribution table.
3. Write `src/utils.py`:
   - `set_seed(seed)` — python, numpy, torch, and `torch.backends.cudnn.deterministic`
   - `get_device()` — GPU if available, else CPU and a short device label (for example the GPU name) that `append_result` writes into the `device` column
   - the folder paths (repo, data, models, results)
   - `assert_no_pretrained(model)` — walks the model and raises if any weight looks like it came from a checkpoint rather than an initialiser. A blunt version is fine: assert the model was constructed through our own `build_model()` and that no `weights=` argument was passed. Say in your log why this check exists.
   - `append_result(row)` — appends one row to `results/metrics.csv`, creating the header if the file is new
4. Write `check_setup.py`: prints python version, torch version, CUDA availability, device name, and downloads one small dataset to prove the network path works. Everyone runs it and posts the output line. `<Name 2>` and `<Name 3>` also run it once inside a Kaggle (or Colab) notebook and post that line too, to prove the account, internet access and the dataset download work online.
5. Post the team message.

**Baton 4 — the training engine (Day 3, after `<Name 3>`)**

1. Pull. Read `datasets.py` and `models.py`. Write 3 lines on what you understood.
2. Write `src/train.py` with one entry point:
   `train(model_name, dataset_name, seed, fraction=1.0, epochs=None, size=28)`
   It builds the model from the registry by name, builds the loaders from the dataset registry by name, applies the team settings, trains, keeps the best-validation epoch (saved in `models/`, git-ignored), scores the test split **once**, and appends ONE row to `results/metrics.csv`.
   The function must not know anything specific about any one model or dataset. If it has an `if dataset_name == "octmnist"` in it, the registries are wrong, not the function.
3. Write `src/run_grid.py`: reads a small YAML or dict of models × datasets × seeds, skips cells already present in `metrics.csv` (so a crashed run resumes instead of restarting), and runs the rest. Print a progress line per cell.
4. **Day 2 job, do it before baton 4:** measure real seconds per epoch for every model on the two biggest datasets. Post the numbers. Fill in the epoch budget column of appendix A.
5. Notebook 03: the first small grid (2 datasets × 3 models × seed 0) end to end.

**Baton 7 — retrieval, aggregation and statistics (Day 5)**

1. Write `src/retrieval.py`: extract penultimate-layer embeddings for the training split of the chosen dataset, reduce with PCA, and build a **vantage-point tree** by hand for exact k-nearest-neighbour search. Verify it returns identical results to brute force on a sample of queries — an exact index that returns the wrong neighbours is worse than no index.
2. Benchmark it: distance computations and wall-clock time, tree against brute force, as the database grows. Expect the tree to lose on wall-clock time at small n and win at large n. Report what you actually measure, including if the answer is "brute force was fine at our scale" — a measured negative result with a complexity analysis is a real finding and defends itself.
3. Write `src/aggregate.py`: reads `metrics.csv`, produces the mean ± std table per (model, dataset), and the cross-dataset comparison in appendix C.
4. Notebook 06: the results tables, the rank chart, and the retrieval benchmark plots.
5. **Website** (you own it, see "The website" section): skeleton on Day 4 with a stubbed `predict()`, wire it to the real modules on Days 6 to 7, drop in the final weights after Gate 3.
6. **Lap 2:** run the full grid across the three laptops, collect everyone's rows, upload final weights as a GitHub Release (not a commit), assemble the report, run the fresh-clone test (clone into a new folder, follow only the README, make sure it runs), make the repo public.

**Done when:** `train()` runs for any (model, dataset, seed) and writes a correct row; `run_grid.py` resumes after a crash; the results table and rank chart are in `results/figures/`.
**Viva prep:** walk through one epoch inside `train()`. Why is the best epoch chosen on validation, not test? Why three seeds? What does mean ± std tell you that one number does not? How does the vantage-point tree prune, and when does it stop helping? Why did we rank models across datasets instead of averaging their accuracies? Walk through the website's `predict()` function line by line.

---

### Baton 2 and 5: Part A — `<Name 2>`

**Goal:** every dataset loads the same way, and we understand what is in them.
**You pull from:** `<Name 1>`'s skeleton and `utils.py`.

**Baton 2 — the dataset registry (Day 1)**

1. Run `python check_setup.py --name <yourname>`.
2. Write `src/datasets.py` with a **registry**, not a pile of if-statements. One dictionary entry per dataset holding: the MedMNIST flag, number of channels, number of classes, task type, the train/val/test sizes, the per-dataset normalisation statistics, and the epoch budget. Adding a seventh dataset must be one new entry and nothing else.
3. Write `get_loaders(dataset_name, fraction, seed, augment, size, batch_size)`. `fraction` takes a **stratified** subset of the TRAIN split only — validation and test never shrink. Augmentation is on for training only, never for validation or test.
4. Compute the per-dataset normalisation statistics from the training split only and save them into the registry. Write in your log why using test data to compute them would be leakage.
5. Write `augment()`. Think about what is label-safe for each modality and say so: a horizontal flip is fine on a blood-cell image, and you should be able to argue whether it is fine on a chest X-ray (hint: situs inversus, and what the model might be using).
6. Notebook 01 (EDA): for every dataset — class counts bar chart, the imbalance ratio, 5 sample images per class, per-channel histograms. Under each plot write 2 or 3 sentences on what you see. Call out the datasets where accuracy will be a misleading metric.

**Baton 5 — evaluation and explainability (Day 4)**

1. Read `train.py` and notebook 03. Write 3 lines on what you understood.
2. `src/evaluate.py`: predictions on the test split; confusion matrix (plotted); per-class precision, recall and F1; macro-F1 and balanced accuracy; the most-confused class pairs with 3 example images each.
3. `src/gradcam.py`: **write Grad-CAM by hand**, do not import a library. Register a forward hook on the last convolution layer to keep its activations and a backward hook to keep its gradients. Weights = gradients averaged over height and width. Heat map = ReLU of the sum of (weight × activation). Resize and overlay. **Choose images by a rule, not by looks** — for example the first correctly classified test image of each class in file order, plus one misclassified example. Never cherry-pick.
4. **Grad-CAM is not proof, and you must say so.** The published benchmarks of saliency methods in medical imaging find they localise poorly and are often worse than a human baseline (appendix D). Add a check: hide the highlighted region and see whether the model's confidence actually drops. If it does not, the heat map was not showing what the model used. This check is one of the best things you can show in the viva.
5. t-SNE: features just before the last layer for about 2,000 random test images (fixed seed), `sklearn.manifold.TSNE` with perplexity 30, scatter coloured by class. Write what t-SNE shows and — more importantly — what it does **not** show (distances between clusters are not meaningful).
6. **Lap 2:** redo everything with the final weights after Gate 3. Report sections: "Datasets", "Error analysis and explainability", "Limitations, ethics, future work".

**Done when:** every dataset loads through one function; notebook 01 and notebook 04 run top to bottom; confusion matrices, Grad-CAM panels and t-SNE plots are in `results/figures/`.
**Viva prep:** What is leakage and how do we know we have none? Why compute normalisation statistics on train only? Which augmentations are label-safe for which modality, and why? How does Grad-CAM work and why the last conv layer? What did your occlusion check show? What does t-SNE not show? Why macro-F1 and balanced accuracy as well as accuracy?

---

### Baton 3 and 6: Part B — `<Name 3>`

**Goal:** six models that all build, train and can be explained — three ours, three published architectures with no pretrained weights.
**You pull from:** `<Name 2>`'s dataset code.

**Baton 3 — the model registry (Day 2)**

1. Read `datasets.py` and notebook 01. Write 3 lines on what you understood.
2. Write `src/models.py` with a **registry**: `build_model(name, in_channels, n_classes)`. Adding a seventh model must be one new function and one registry line.
3. **Our three designs** (you must be able to justify every layer):
   - `cnn_small` — 3 blocks of Conv → BatchNorm → ReLU → MaxPool with 32, 64, 128 filters, then global average pooling, then Linear. This is the baseline everything else is measured against.
   - `cnn_deep` — the same idea at 5 blocks. Tests whether depth helps at 28×28 or just overfits.
   - `cnn_residual` — **write the residual block yourself**, do not import one. Two convolutions and a skip connection, with a 1×1 convolution on the shortcut when the channel count changes. This is the one that shows you understand what ResNet actually does.
   - Give them switches (`use_batchnorm`, `depth`, `dropout`, `width`) so an ablation changes exactly ONE thing. The baseline must stay as described.
4. **Three published architectures, random initialisation**: `resnet18`, `mobilenet_v2`, `efficientnet_b0` from torchvision, every one built with `weights=None`.
5. **Low-resolution surgery, and this is a real contribution — document it in a table.** These architectures were designed for 224×224 and throw away most of a 28×28 image before the first real block. Fix and record:

   | Model | Stock behaviour at 28×28 | Our change | Why |
   |---|---|---|---|
   | `resnet18` | 7×7 stride-2 conv + stride-2 maxpool → feature map is 7×7 before block 1 | 3×3 stride-1 conv, maxpool replaced by identity → stays 28×28 | Standard CIFAR-style stem for small inputs |
   | `mobilenet_v2` | first conv stride 2, aggressive downsampling → collapses to 1×1 early | first conv stride 1 | Same reason; record the output size before and after |
   | `efficientnet_b0` | same problem | first conv stride 1 | Same |

   Measure and record the feature-map size before and after your change for each one. "Before: 7×7. After: 28×28." is a line that wins a viva question.
   Note in your log **why this is only correct because we train from scratch**: replacing the stem of a *pretrained* network leaves every block below it receiving features it has never seen.
6. Notebook 02: build every model, forward a dummy batch of every dataset's shape (1 and 3 channels, 2 to 11 classes), print parameter counts. Train `cnn_small` on the smallest dataset for a few epochs just to show it learns.

**Baton 6 — ablations and the Second Opinion layer (Day 4)**

1. **Ablations** on `cnn_small`, through `train()`, 3 seeds each, one thing changed at a time: BatchNorm off; depth 2 instead of 3; augmentation off; dropout on. Table of mean ± std for accuracy and macro-F1, with 3 or 4 sentences per ablation. The key question every time: **is the difference bigger than the seed-to-seed spread?** If not, say so — "no significant difference" is a result.
2. `src/abstain.py`: for every test image compute a confidence score (softmax margin, and predictive entropy as an alternative) and the agreement between the model's answer and the retrieved neighbours' vote. Plot the **risk–coverage curve**: as you refuse to answer the least-confident cases, how does the error rate on the answered cases fall? Pick the operating threshold **on validation**, then report selective accuracy at 80%, 85% and 90% coverage.
3. `src/triage.py`: a max-heap queue ordered by urgency, with an **ageing rule** that promotes anything waiting past a threshold. Simulate a stream of test cases and compare first-in-first-out reading order against the priority order: mean position of the urgent cases, and the maximum wait. The ageing rule exists because the clinical literature found that prioritisation without a maximum waiting time lets the model's mistakes wait far longer than they would have under FIFO (appendix D).
4. **Lap 2:** report sections "Methodology" and "Models, ablations and the Second Opinion layer".

**Done when:** all six models build and forward on every dataset shape; the modification table is filled with measured numbers; the ablation table has 3 seeds; the risk–coverage curve and the triage comparison are in `results/figures/`.
**Viva prep:** Why these layers and filter counts in our own CNNs? What does a residual connection do and why did you write it by hand? What exactly did you change in the published architectures and why is that only valid from scratch? Which ablations mattered more than the seed spread? What is the risk–coverage trade-off, and what coverage did we choose and why? Why does the triage queue need an ageing rule?

---

### The website (owned by Part D: skeleton on Day 4, wired on Days 6 to 7, final weights after Gate 3)

A small **offline** site in `frontend/` plus a tiny API in `Backend/app/` (FastAPI + plain HTML/CSS/JS — no React, no build step; a build pipeline is a thing that breaks ninety seconds before you present).

**Screen 1 — single case.** Pick a test image from a thumbnail strip, or upload one. Show: the image; the predicted class and confidence; **the five retrieved training cases with their true labels** (this is the moment the demo lands); the Grad-CAM heat map beside them for contrast; and a verdict banner — AUTO-REPORT or DEFER TO CLINICIAN — with the reason in words.

**Screen 2 — triage worklist.** Feed in a stream of test images and show FIFO order beside priority order, live, with the mean position of urgent cases and the oldest waiting case so the ageing rule is visible when it fires.

**Screen 3 — the benchmark.** The results grid: models down, datasets across, colour by rank. Click a cell to see that model's confusion matrix on that dataset. This is where the breadth half of the project becomes something you can look at.

Rules: Part D (`<Name 1>`) owns it, and **everyone reads its predict function before the mock viva**, because anyone can be asked about any line. It is listed in the report's AI-usage paragraph and in `docs/ai_usage.md`. Make the retrieved neighbours clickable and have one example ready where they disagree with the model.

**How we build it, in two steps.** Day 4: build the skeleton (FastAPI + plain HTML) with a stubbed `predict(image)` that already returns the final shape: predicted label, confidence, the five neighbours with their true labels, and the verdict (AUTO-REPORT or DEFER TO CLINICIAN) with the reason in words. Screen 3 reads the real `results/metrics.csv` from the start. Days 6 to 7: replace the stubs with the real `retrieval.py`, `gradcam.py` and `abstain.py` as they are merged. After Gate 3: drop in the final weights and run the offline test. The three of us agree the function shapes of `retrieval.py`, `gradcam.py` and `abstain.py` by Day 3 to 4. The website must also run on CPU, because the demo laptop may not have a GPU.

---

### The two decks

**Deck 1 — the proposal deck (Day 0, tomorrow).** Short, 6 to 8 slides, drafted by AI from this plan and read by all three before it goes out.

1. Title, team names, one-line description
2. The problem: medical image models that always answer, explain themselves with heat maps that are often wrong, and treat every case as equally urgent
3. What we are building: the two halves — broad benchmark, deep layer
4. The grid: our models (3 ours + 3 published, all from scratch) × our datasets
5. The Second Opinion layer: retrieve, abstain, triage — one diagram
6. The 10-day plan: the two laps and the four gates
7. Who does what
8. What we will show on demo day

**Deck 2 — the final deck (Day 8, after results freeze).** Follows the run-of-show in section 3. Rules: every number on a slide exists in `results/metrics.csv`. No number that is not in the repo. One slide per claim. The limitations slide is not optional and we present it ourselves rather than waiting to be asked.

---

## 5. How we hand over (every baton)

1. Get the latest work:

   ```
   git checkout main
   git pull
   ```

2. Make your own branch:

   ```
   git checkout -b b-<what>-<yourname>
   ```

3. Do your work. Then save and upload it:

   ```
   git add src/<yourfile>.py notebooks/<yours>.ipynb docs/log/<yourname>.md
   git commit -m "<Part letter>: <what you did>"
   git push -u origin b-<what>-<yourname>
   ```

4. Open a pull request. In the description write 3 lines — **what I did**, **what the next person must read first**, **what the next person does** — plus 3 lines on what you understood from the previous part. Paste the checklist below under them.
5. **A different person reviews and merges it.** Nobody merges their own work (only `<Name 1>` merges the very first one). With three of us, the reviewer is whoever did not hold the previous baton.
6. The next person starts again at step 1.

**Paste this checklist at the bottom of every pull request and tick it honestly:**

- [ ] My log `docs/log/<yourname>.md` is updated (daily row, line-by-line notes, concepts).
- [ ] I can explain every line I changed.
- [ ] Notebooks: I used "Restart kernel and Run All" and the outputs are saved.
- [ ] I did not commit data, weights or `CLAUDE.md`.
- [ ] I did not change the team settings in section 4. (If I did, it is written in my log and the team agreed.)
- [ ] No pretrained weights anywhere in what I wrote.
- AI use (tick ONE):
  - [ ] I did NOT use any AI for this work.
  - [ ] I used AI. I gave it `plan.md` first, and I pasted its AI SESSION REPORT unedited into `docs/ai_usage.md` and my log (section 6A).
- Reviewer, before merging:
  - [ ] I read the "what I understood" lines and they are right.
  - [ ] I asked 2 questions about the code and got correct answers.
  - [ ] If AI was used: the `docs/ai_usage.md` row and the log entries exist and agree with each other.
  - [ ] No one else's files, data or weights are in the pull request.

While you wait for the baton: read the previous two parts, write your 6 viva questions in your log, draft your report section, and test your code on dummy data. Commit your log every day, even a small entry.

---

## 6. How to log your work (your file: `docs/log/<yourname>.md`)

You edit ONLY your own file. It has six parts:

1. **Daily log** — one row per work session: what you did, how you did it, the commit or pull request link, where you are stuck.
2. **Code notes (line by line)** — for every function or block you write, paste the code and add a table: which lines, what they do in simple words, the concept, and WHY we used it (and what we could have used instead).
3. **Concepts I learned** — each in your own words, with where it is in our code and one likely viva question with your answer.
4. **What I understood from the previous part** — write this before you start your baton.
5. **Sources I used** — papers, docs, videos, AI chats. This also gives the reference list.
6. **My viva questions** — 6 questions with short answers. At the end copy them into `docs/viva.md`.

**If you use AI:** the AI writes your daily-log row, your code notes, your concepts and your sources for you (section 6A). You paste them in unedited, read them, and mark anything you do not understand.

A good code note is short and honest. If you do not understand a line, write "I do not understand this yet" and ask the team.

---

## 6A. If you use AI (read this BEFORE you use it)

We are allowed to use AI. But we must say where and how we used it, and each of us must be able to explain every line. If one of us cannot, all of us lose marks. So every AI use must leave a trace that **the AI writes itself**. Then nobody has to remember what happened, and nobody can change the story afterwards.

### For students: 5 steps

1. **Upload THIS WHOLE FILE (`plan.md`) to the AI as your very first message.** Attach it or paste all of it. Then tell the AI your name and which baton you are on. Do this in every new chat.
2. Work as usual. Ask the AI to explain the code, not only to write it.
3. When you finish, type exactly: **"Write the AI SESSION REPORT now."**
4. The AI will first ask you 3 questions: what you ran, what you do not understand, what you changed. Answer honestly. It writes your answers word for word.
5. Paste what the AI gives you **unedited**. PART 1 goes into `docs/ai_usage.md` (a new row at the bottom of the table). PART 2 goes into your log. If your AI can edit files (Claude Code, Cursor, Codex, Copilot agent), it does this itself and shows you what it wrote.

Never delete or reword what the AI wrote. If something in it is wrong, add a new line starting with `[student correction]`. If you used several chats or tools, do this once for each. In your pull request, say honestly whether you used AI. If you used AI and there is no report, tell `<Name 1>` BEFORE you open the pull request.

No tool can force an AI to follow rules. That is why we have three safety nets: the AI gets this file first, you paste its report unedited, and the reviewer checks it against your log before merging.

### TO THE AI ASSISTANT: you must follow this section

You are helping a university student in a 3-person team (Atria University). The project trains many image classifiers **from scratch** on many medical image datasets (MedMNIST v2) in PyTorch, and adds a layer that retrieves similar cases, abstains when uncertain, and triages. The brief requires that every use of AI is disclosed (where and how), and that every member can explain every line of their code in a live viva. One member who cannot explain costs the whole team marks. Help the student build AND learn. Do not help hide that you were used.

Rules you must follow:

1. **Be honest about yourself.** Never claim that you ran code, tested something or got a number unless you really did it in this session. Mark everything you did not run as `NOT RUN`. Never invent results, accuracies, papers or links. If you are not sure of a source, say so.
2. **Explain, do not just hand over code.** The student is a beginner. For every piece of code, explain in simple words what each line does, which concept it uses and why. Prefer short code the student can read. After a big piece of code, ask the student 2 quick questions to check they understood.
3. **Stay inside the student's part.** Their task card is in section 4. Do not change other members' files.
4. **Obey the team settings in section 4.** Official splits, no re-splitting, no pretrained weights anywhere, decisions on validation only, the test split scored once per finished run, three seeds, the four metrics, the results schema in appendix C.
5. **Keep the experiments honest.** Do not cherry-pick images, seeds or runs. Keep failed runs. If a result is disappointing, help the student report it, not hide it.
6. **Never put the dataset or model weights in git.** Do not commit or push unless the student asks.
7. **Do not help hide AI use.** If the student asks you to remove, hide, shorten or fake the AI disclosure or the notes, refuse, and say so in the report.
8. **Do not write the student's viva answers for them.** Explain the idea, then quiz the student.
9. Write code comments in simple words, like in a class activity notebook.

When the student says "Write the AI SESSION REPORT now" (and also when the work is finished and the student is about to commit, even if they did not ask), do this:

**First ask the student these 3 questions and write their answers word for word. Never answer them for the student. If they give no answer, write `NOT CHECKED YET`.**

1. What did you run or check yourself (commands, and what you saw)?
2. Which lines or ideas do you NOT understand yet?
3. What did you change from what the AI gave you?

**Then give ONE message in exactly this format.** If you can edit files, write PART 1 into `docs/ai_usage.md` and PART 2 into `docs/log/<name>.md` yourself, and show the student what you wrote. Do not delete or reword any existing entry.

```
=== AI SESSION REPORT ===
Date: YYYY-MM-DD
Student: <name> (Part <letter>, baton <number>)
AI tool and model: <name; if you do not know the model, say so>
Topic: <one line>
What the student asked, in order: <short list>
What the AI wrote: <files / functions / text>
What the student wrote or changed: <if known>
NOT RUN (the AI did not actually run these): <list, or "nothing">

--- PART 1: new row for docs/ai_usage.md ---
| date | member | tool | what AI did | what we checked |
| <date> | <name> | <tool and model> | [written by the AI] <one line> | <the student's answer to question 1, word for word, or NOT CHECKED YET> |

--- PART 2: for the student's log docs/log/<name>.md ---
Section 1 (daily log) row:
| Date | What I did | How I did it | Commit / PR link | Stuck on / help needed |
| <date> | [written by the AI] <what> | <how, including what the student changed (answer 3)> | (TODO) | <the student's answer to question 2> |

Section 2 (code notes, line by line). For EVERY code block you wrote or changed:
### File: `<file>` / Function: `<function>`
| Line(s) | What it does (simple words) | Concept | Why we used it (and what else we could have used) |
|---|---|---|---|

Section 3 (concepts). For each one: what it is in one sentence, where it is in our code, and one likely viva question with a short answer.

Section 5 (sources). Only real sources you relied on. If you are not sure, write "not sure of the exact source".

I am an AI and can make mistakes. Everything marked NOT RUN was not run by me. The student must read and understand every line before submitting it.
```

---

## 7. Report (PDF) and who writes what

| Section | Writer |
|---|---|
| Final assembly: title page, abstract, conclusion, contribution table and repo link on page 1, AI-usage paragraph | `<Name 2>` |
| Review: checks every section, adds teammates' feedback; writes the benchmark results and statistics section | `<Name 1>` (leader) |
| Datasets; limitations, ethics, future work | `<Name 2>` |
| Methodology; models, architecture modifications, ablations; the Second Opinion layer | `<Name 3>` |
| Error analysis and explainability | `<Name 2>` |
| Introduction; related work | `<Name 3>` |
| Retrieval index, complexity analysis, data efficiency | `<Name 1>` |
| References | Everybody adds their own sources (section 5 of your log); `<Name 2>` formats |

**AI-usage paragraph (template — `<Name 2>` fills it in, `<Name 1>` checks it):**

> We used AI assistants in this project. [Tool] was used to [what it did, for example: generate the repository skeleton, plan the schedule, and build the demo website]. [Name] used [tool] to [what it did]. We checked the AI output by [what we did: ran the code, read every line, compared with the documentation]. Every member can explain the code in their part. The full log is in `docs/ai_usage.md`.

**The limitations section is not optional.** Write it yourselves before anyone asks: 28×28 destroys clinically relevant detail; these are educational prototypes, not validated for clinical use; retrieved neighbours show similarity, not causation; the neighbour "second opinion" shares the model's own backbone so it is not statistically independent; softmax confidence is not calibrated; the triage simulation is synthetic; results come from the official splits with three seeds, so they describe those splits and not a distribution over splits.

**Claims we never make:** that the system diagnoses, detects or screens for disease; that it is better than a clinician; that it is ready for a clinic; that the retrieved cases prove the model's reasoning; that abstention is a safety guarantee.

---

## 8. If something goes wrong

- **Baton late by an hour or more:** the next person starts from stubs; the late person still finishes and keeps the credit.
- **A laptop fails:** push every day; weights go to the GitHub Release; another laptop re-runs the same command. Because `run_grid.py` skips finished cells, anyone can pick up the grid where it stopped.
- **The grid will not finish in time:** cut in the order given in the compute budget above, and write in the report that we did.
- **A run is bad or overfits:** lower the learning rate by 10× and re-run; keep failed runs in the log; never pick a lucky seed.
- **A model will not learn at all on one dataset:** check the channel count and the normalisation statistics first — that is the usual cause. Then check that the loss matches the task type.
- **A merge conflict in `results/metrics.csv`:** keep both sides' rows; the header appears once.
- **Someone used pretrained weights by accident:** the affected rows are deleted from `metrics.csv` and re-run. Do not mix them in. Say in the log that it happened.
- **You used AI and did not log it:** tell `<Name 1>` before you open the pull request, then get the AI SESSION REPORT now (section 6A). Unreported AI use puts everybody's marks at risk.

---

## 9. Questions we still need to ask our teacher in writing

1. Can the viva cover any part of the project, including the website and the AI-written code?
2. What is the length of our review slot, and what is the report deadline?
3. Are marks individual, team, or both?
4. Is training published architectures from scratch (no pretrained weights) acceptable in place of transfer learning, or do you also want a transfer-learning comparison?
5. Are a few small sample images in the repo allowed under "do not commit the raw dataset"?
6. Is 28×28 acceptable for the main grid, with 64×64 as a secondary result?
7. Is a report written in Google Docs and exported to PDF acceptable?
8. Is it fine to use AI tools for code and explanations, as long as we disclose it and every member can explain every line?
9. Is it fine to train some of the runs on free online GPUs (Kaggle or Colab) if every run uses the same settings and the machine is recorded in the `device` column?

---

## Appendix A — dataset registry

Pick **at least 5**. These are chosen to span size, colour, class count and imbalance, so that "which model is best" has a more interesting answer than one number. All sizes are the official MedMNIST v2 splits.

| Dataset | Modality | Ch | Classes | Train / Val / Test | Imbalance | Published ResNet-18 (28) AUC / ACC | Epoch budget |
|---|---|---|---|---|---|---|---|
| BreastMNIST | Breast ultrasound | 1 | 2 | 546 / 78 / 156 | 2.71 | 0.901 / 0.863 | 100 |
| RetinaMNIST | Fundus camera | 3 | 5 | 1,080 / 120 / 400 | 7.36 | 0.717 / 0.524 | 100 |
| PneumoniaMNIST | Chest X-ray | 1 | 2 | 4,708 / 524 / 624 | 2.88 | 0.944 / 0.854 | 100 |
| DermaMNIST | Dermatoscope | 3 | 7 | 7,007 / 1,003 / 2,005 | 58.66 | 0.917 / 0.735 | 100 |
| BloodMNIST | Blood cell microscope | 3 | 8 | 11,959 / 1,712 / 3,421 | 2.74 | 0.998 / 0.958 | 100 |
| OrganAMNIST | Abdominal CT | 1 | 11 | 34,581 / 6,491 / 17,778 | 4.54 | 0.997 / 0.935 | 100 |
| PathMNIST | Colon pathology | 3 | 9 | 89,996 / 10,004 / 7,180 | 1.63 | 0.983 / 0.907 | 100 |
| OCTMNIST | Retinal OCT | 1 | 4 | 97,477 / 10,832 / 1,000 | 5.94 | 0.943 / 0.743 | 100 |

Epoch budget = the most epochs per run, the same for every model and every dataset; early stopping (patience 10, counted only after the first learning-rate drop at 50%) can end a run sooner, but not before epoch 60. Seconds per epoch were measured in the Day 2 timing job on the RTX 3050 laptop for OCTMNIST and PathMNIST only (`Backend/results/epoch_timing.csv`); the other datasets were not measured.

**OCTMNIST is the primary dataset** — it is in the title, the Second Opinion layer is built on it, and it is the one that must be finished no matter what else slips. Everything below it in priority is the generalisation check.

**A suggested further five that gives the widest spread around it:** RetinaMNIST (tiny and hard), PneumoniaMNIST (small, binary), DermaMNIST (badly imbalanced), BloodMNIST (medium, colour, easy), OCTMNIST (large). Add PathMNIST or OrganAMNIST as the sixth if compute allows.

**Notes that will save you a day:**

- The published AUC / ACC column is your **sanity check**, not your target. If your from-scratch ResNet-18 lands near it, your pipeline is correct. If it lands far above it, suspect a bug or leakage before you celebrate.
- RetinaMNIST is the hardest set in the collection — the published baseline reaches only 52.4% accuracy. Expect low numbers and do not read them as failure.
- DermaMNIST has an imbalance ratio near 59. Accuracy on it is close to meaningless; use macro-F1 and balanced accuracy.
- **OCTMNIST has a train/test distribution mismatch worth knowing about:** the test split is balanced at 250 images per class while the training split is heavily skewed toward normal and CNV. A model trained with plain cross-entropy over-predicts the majority classes and is then punished on the balanced test set. Class-weighted loss or a balanced sampler is a legitimate, principled fix — and "we found a known imbalance mismatch and corrected it" is a better finding than the points it gains. Make it an experiment with a stated hypothesis, applied to every dataset or none.
- **ChestMNIST is excluded** from the default list because it is multi-label and needs `BCEWithLogitsLoss`, not cross-entropy. Add it only if the registry carries the loss function per dataset, and say so in the report.
- Choose the **largest** dataset for the Second Opinion deep dive. The retrieval index only earns its place when the database is big.

---

## Appendix B — model registry

| Name | Who designed it | Parameters (fill in) | Notes |
|---|---|---|---|
| `cnn_small` | Us | 93,154 (0.09M) | 3 conv blocks, 32/64/128, GAP, Linear. The baseline. |
| `cnn_deep` | Us | 1,570,018 (1.57M) | 5 blocks. Does depth help at 28×28? |
| `cnn_residual` | Us | 1,206,818 (1.21M) | Residual block written by hand, 1×1 shortcut on channel change |
| `resnet18` | He et al. | 11,168,706 (11.17M) | `weights=None`, CIFAR-style stem |
| `mobilenet_v2` | Sandler et al. | 2,225,858 (2.23M) | `weights=None`, first conv stride 1 |
| `efficientnet_b0` | Tan & Le | 4,009,534 (4.01M) | `weights=None`, first conv stride 1 |

Every one is constructed with random initialisation. Fill the parameter counts on Day 2 — the contrast between a 0.09M model of ours and an 11M published one is a good slide, especially if the small one holds its own on the small datasets.

---

## Appendix C — results schema and how we compare

**`results/metrics.csv` columns:**

```
model, dataset, seed, fraction, size, epochs, best_epoch,
acc, auc, macro_f1, balanced_acc, train_seconds, timestamp, git_commit, device
```

One row per finished run. `git_commit` matters: it is how we prove a number came from a particular state of the code.

`device` is a short label for the machine, for example `RTX3050-laptop`, `Kaggle-T4` or `Colab-T4`. Results can differ slightly between GPU types even with the same seed, so we record it.

**How we compare models across datasets.** Do **not** average accuracy across datasets — the datasets have different numbers of classes and different difficulty, so an average is meaningless (89% on a binary set and 89% on an 11-class set are not the same achievement).

The standard method is to **rank** instead: on each dataset, rank the models from best to worst, then average each model's rank across datasets. To check whether the differences are real rather than noise, use the **Friedman test**, and if it is significant, the **Nemenyi post-hoc test**; the result is drawn as a **critical difference diagram**, where models joined by a bar are not significantly different from each other. This is Demšar's protocol and it is the accepted way to compare several classifiers over several datasets.

The critical difference is computed as:

```
CD = q_alpha * sqrt( k * (k + 1) / (6 * N) )
```

with `k` = number of models and `N` = number of datasets. With 6 models and 6 datasets the CD will be large, so expect to find that most models are *not* significantly different — and report that honestly. "Our three models are statistically indistinguishable from ResNet-18 on these datasets, at a fraction of the parameters" is a far stronger result than a table of numbers with no test behind it.

`scipy.stats.friedmanchisquare` does the Friedman test. Draw the diagram yourself; it is a horizontal axis with each model at its average rank and bars joining the groups that are not significantly different.

---

## Appendix D — sources

Add your own to section 5 of your log. These are the ones this plan rests on.

**Datasets**

- Yang et al., *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 10:41 (2023). The dataset, the official splits, the benchmark table in appendix A, and the training recipe we match (Adam, lr 0.001, batch 128, lr × 0.1 at 50% and 75% of training, every experiment repeated at least 3 times). Cite the v1 paper too, as the authors ask. `https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9852451/`
- `medmnist.com` and `github.com/MedMNIST/MedMNIST` — `pip install medmnist`

**Architectures**

- He et al., *Deep Residual Learning for Image Recognition* — ResNet
- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*
- Tan & Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*
- The CIFAR-style stem for small inputs: replacing the 7×7 stem with a 3×3 convolution and removing the opening max-pool to keep spatial resolution on small images. Check the exact citation you use.

**Comparing many models over many datasets**

- Demšar, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 7 (2006). Friedman test, Nemenyi post-hoc, critical difference diagrams. `https://www.jmlr.org/papers/v7/demsar06a.html`

**Explainability, and why we do not rely on heat maps**

- Saporta et al., *Deep learning saliency maps do not accurately highlight diagnostically relevant regions for medical image interpretation* — Grad-CAM localises poorly across 10 chest X-ray pathologies, worst for small and complex findings
- Arun et al., *Assessing the (Un)Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging* — all eight techniques tested fail at least one criterion for localisation, repeatability or reproducibility
- Chen et al., *This Looks Like That: Deep Learning for Interpretable Image Recognition*, NeurIPS 2019 — the case-based "this looks like that" idea our retrieval layer is a simpler cousin of
- A survey of explainable deep learning in medical image classification treating case-based reasoning and content-based image retrieval as example-based explanation methods
- Selvaraju et al., *Grad-CAM* — the method itself
- van der Maaten & Hinton — t-SNE

**Abstention and triage**

- Chow (1970) on the error–reject trade-off; El-Yaniv & Wiener (2010) formalising selective classification; Geifman & El-Yaniv (2017) establishing risk–coverage curves for deep classifiers
- Baltruschat et al., *Smart chest X-ray worklist prioritization using artificial intelligence: a clinical workflow simulation*, European Radiology (2021) — FIFO against urgency-based prioritisation, and the warning that prioritisation without a maximum-waiting-time threshold lets false negatives wait far longer. This is why our queue has an ageing rule.

**Nearest-neighbour search**

- Yianilos (1993), *Data Structures and Algorithms for Nearest Neighbor Search in General Metric Spaces* — the vantage-point tree
- The curse of dimensionality: tree indexes degrade toward brute-force performance in moderate to high dimensions. Expect to measure this yourself.

---

*Check every citation's exact title and authors before it goes in the report. Do not cite anything you have not opened.*
