# Log: Nitin M (Part D, Baton 1)

## 1. Daily log

> DRAFT written by the AI on 2026-12-08 for Nitin to read, understand and fix. Corrections go on new lines starting with [student correction].

| Date | Part | What was done | Stuck on / help needed |
|---|---|---|---|
| 2026-12-07 | D (Baton 1) | Repo skeleton on branch `b-skeleton-nitin`: `.gitignore`, `src/utils.py`, `check_setup.py`, `requirements.txt`, `README.md`, this log, `ai_usage.md`. The AI wrote the files and ran `python -m src.utils` and `python check_setup.py`. | NOT CHECKED YET |
| 2026-12-08 | D (website) | [written by the AI] Website skeleton with 3 screens (single case, triage, benchmark) on branch `b-website-nitin`, not committed yet. New files: `app/predict.py`, `app/triage_stub.py`, `app/main.py`, `app/test_website.py`, `frontend/index.html`, `frontend/style.css`, `frontend/app.js`. Edited: `requirements.txt` (fastapi, uvicorn) and `README.md` (Run the website). The model, neighbours, Grad-CAM and triage are STUBS: the numbers are fake and the pages say so. How: the AI followed an approved plan written by a planner agent, then ran `python -m app.test_website` (prints `website self-check OK`), `python -m src.utils`, the server on port 8000 with API calls, and clicked through all three screens in the built-in browser. The Screen 3 grid was checked with a temporary CSV made by `append_result`, never with `results/metrics.csv`. What the student changed: NOT CHECKED YET. Commit / PR link: (TODO). NOT RUN: loading the real OCTMNIST npz (`data_source` was `synthetic` on this machine); a Wi-Fi-off run on a real offline laptop (the test blocks sockets itself); a fresh-clone README check; a Task Manager GPU check (only `torch.cuda.is_initialized()` was False); `check_setup.py`; a full `pip install -r requirements.txt` (only `pip install fastapi uvicorn` was run); HTTP 413 over a real request (the test calls the route function); a real file over 5 MB in the browser; the Reset and Replay buttons and the Close button of the neighbour view (it was closed from a script); other browsers and keyboard-only use. | NOT CHECKED YET |

## 2. Code notes, line by line

### src/utils.py

| Line(s) | What it does | Concept | Why |
|---|---|---|---|
| 5-14 | Imports (csv, os, random, subprocess, tempfile, datetime, Path, numpy, torch) | imports | Each one is used further down |
| 19-23 | Builds folder paths from `__file__` (REPO_DIR = Backend/, DATA_DIR, MODELS_DIR, RESULTS_DIR, METRICS_CSV) | paths | Works from any current folder, same on every laptop |
| 26-31 | `METRICS_HEADER`: the 15 column names in a fixed order | fixed schema | Every result row has the same shape (plan Appendix C) |
| 33-41 | `set_seed`: seeds python, numpy, torch (CPU and GPU), and sets cudnn deterministic | seeding, determinism | Same seed gives the same run, so results can be repeated |
| 44-58 | `get_device`: picks cuda or cpu and builds a label (DEVICE_LABEL, Kaggle-T4, Colab-T4, GPU name, cpu) | device label | The label goes into metrics.csv so we know where a result came from |
| 61-67 | `_on_colab`: True only if `google.colab` can be imported | feature detection | Tells Colab apart from other machines |
| 70-84 | `assert_no_pretrained`: raises unless the model has `built_by_build_model=True` and `pretrained_weights=None` | guard check | The project must train from scratch; this blocks accidental pretrained weights |
| 87-96 | `_git_commit`: runs `git rev-parse --short HEAD`, returns `unknown` on failure | reproducibility | Links each result to the code that made it |
| 99-124 | `append_result`: checks keys, fills timestamp and git_commit, writes one row; header only when the file is new | append-only CSV | Old rows are never rewritten, no repeated header |
| 127-133 | `_raises`: True if a call raises the given error | helper | Used only by the self-check |
| 136-166 | Self-check: seed repeat, guard refuses and accepts, two rows give one header, bad rows refused, prints `utils self-check OK` | self-test | Quick proof that the file works |

### check_setup.py

| Line(s) | What it does | Concept | Why |
|---|---|---|---|
| 5-11 | Imports platform, sys, torch, BreastMNIST, and `DATA_DIR`, `get_device` from `src.utils` | imports | Reuses the shared helpers |
| 13-14 | Starts a `try` and creates the data folder | error handling | medmnist needs the folder to exist |
| 15-16 | Downloads BreastMNIST (size 28, test split only) into `data/` | dataset download | Smallest download that proves the pipeline works |
| 17-21 | Gets the device label and prints one `SETUP OK` line (python, torch, cuda, device, data) | status line | One line is easy to paste into a PR or team message |
| 22-24 | On any error prints a `SETUP FAIL` line with the reason and exits with code 1 | exit code | Failure is visible to people and to scripts |

### app/predict.py

Everyone must be able to explain `predict()` line by line. Lines marked STUB make fake numbers.

| Line(s) | What it does | Concept | Why |
|---|---|---|---|
| 12-18 | Imports base64, binascii, hashlib, io, numpy and Pillow's `Image` | imports | Each one is used below |
| 21-29 | Constants: `CLASSES` (same order as `src/evaluate.py`), the two verdict strings, `K=5`, `MIN_AGREE=3`, `MARGIN_THRESHOLD=0.20`, `MAX_BYTES` (5 MB) | named constants | One place to change them. `MARGIN_THRESHOLD` is a STUB value until `abstain.py` picks one on validation |
| 32-33 | `ImageTooBig`: an error type that is a kind of `ValueError` | custom error | Lets the web layer answer 413 for too big and 400 for any other bad input |
| 43-44 | `decode_image`: refuses anything that is not a string starting with `data:image/` | input validation | Uploads come from outside, so they are checked first |
| 45-47 | Splits off the text after `;base64,`; no marker means an error | data URL | A data URL is the picture as text: a header, then base64 |
| 48-49 | Refuses very long text before decoding (base64 text is about 4/3 the size of the bytes) | cheap guard first | A huge upload is never decoded |
| 50-55 | Decodes the base64 (strict); if the real bytes are over 5 MB raises `ImageTooBig` | base64, size limit | Second check, on the true size |
| 56-60 | Opens the bytes with Pillow and loads them; any failure becomes `ValueError("could not read the image")` | error handling | Pillow can raise many kinds of error; the caller only needs one |
| 61-62 | Makes the picture grey, shrinks it to 28x28 (bilinear), returns a `uint8` numpy array | preprocessing | OCTMNIST pictures are 28x28 grey. Not yet normalised with the train mean and std; that comes when a real model exists |
| 65-69 | `array_to_data_url`: array to PNG bytes to a base64 data URL | base64 data URL | The browser can show a picture with no file saved |
| 72-100 | `_pool`, `synthetic_pool`, `set_pool`, `_get_pool`: the train pictures used for neighbours. `main.py` hands over the real ones; if nobody does, 40 fake grey pictures are used | module-level cache | The site and the test run with no dataset file. The comment on lines 73-74 still says 8 fake pictures but the code makes 40 (stale comment, to fix) |
| 111-115 | `decide_verdict`: sorts classes by probability; margin = top probability minus second (rounded to 4 places); counts neighbours that share the top label | margin | Rounding avoids float surprises such as 0.1999999 |
| 117-126 | Each rule that fires adds one sentence: margin below 0.20, or fewer than 3 of 5 neighbours agree | rule-based abstention | The reason is always said in words. A learned threshold is the alternative (later) |
| 127-132 | Any sentence means `DEFER TO CLINICIAN` with those sentences; otherwise `AUTO-REPORT` with a reason | verdict | Exactly two verdict strings, always with a reason |
| 136-140 | `predict`: refuses anything that is not a `uint8` array of shape (28, 28); gets the picture pool | input check | The shape is fixed, so a wrong input fails early |
| 142-145 | STUB: seeds a random generator from the SHA-256 of the picture bytes | seeded stub | The same picture gives the same fake answer. Python's `hash()` changes on every run, so `hashlib` is used |
| 147-153 | STUB: 4 random numbers become probabilities with softmax; the label is the biggest | softmax | Subtracting the max before `exp` avoids overflow and does not change the result |
| 155-166 | STUB: picks 5 neighbours, about 70% from the predicted class, shuffles them, makes sorted fake distances | fake retrieval | So both verdicts show up. Real version (later): PCA then VP-tree, k=5 |
| 167-175 | Builds the 5 neighbour dicts: `train_index`, `true_label`, `distance`, `image` (data URL) | response shape | The page needs each picture together with its true label |
| 177-189 | Calls `decide_verdict`, then returns the contract dict: `stub`, `data_source`, `label`, `label_index`, `confidence` (top probability), `probs`, `neighbours`, `gradcam` (None), `verdict`, `reason` | contract (fixed response shape) | The page and the test depend on this shape; the real code must keep it |

### app/triage_stub.py (simulate)

| Line(s) | What it does | Concept | Why |
|---|---|---|---|
| 11-15 | `import heapq`; `URGENCY` table (CNV 3, DME 3, DRUSEN 2, NORMAL 1); `URGENT = 3` | lookup table | "Urgent" means 3. These are stub values taken from the plan |
| 24-28 | `simulate` refuses an empty list, bad limits and unknown labels | input validation | Fails early with a clear message |
| 30-32 | `priority(i, t)`: base urgency plus one level for every `age_limit` ticks the case has waited | ageing | Case i arrives at tick i, so it has waited `t - i`. Stops low-urgency cases waiting for ever |
| 34-37 | `mean_pos`: average place (1 = read next) of the urgent cases, or `None` | queue position | One live number to compare the two queues |
| 46-52 | Loops until every case has arrived and both queues are empty; one case arrives per tick into both queues | simulation by ticks | Both queues get the same stream, so they can be compared |
| 54-58 | Every `serve_every` ticks the FIFO queue reads the oldest case (`pop(0)`) | FIFO queue | The simple baseline |
| 59-66 | Priority queue reads: builds `(-priority, case number)` for each waiting case, `heapify`, `heappop` | heap, priority queue | `heapq` gives the smallest first, so priority is negated; ties go to the earlier case. Rebuilt every tick because priorities change (fine for 60 items) |
| 68-79 | Sorts the waiting cases for display; a case is `promoted` when its priority is above its base urgency; remembers which cases were ever promoted | ageing, promotion | The page highlights these |
| 81-96 | Records one step per tick: both queues, who was read, and the stats | step log | The page only replays this list |
| 98-120 | `average` and the returned dict: `stub`, `params`, `steps`, `summary` (averages, worst waits, promotions, read order) | summary | The test checks the read orders |

### app/main.py (read_metrics)

| Line(s) | What it does | Concept | Why |
|---|---|---|---|
| 74-86 | `_number` (text to float, or `None`) and `_shown_path` (short path for display) | helpers | A blank cell must not crash the page; the whole folder path of this computer is not shown |
| 95-98 | `read_metrics`: if the file is missing returns `exists: False` | empty state | Screen 3 says "No results yet" and nothing is invented |
| 100-109 | Reads the CSV; refuses a file missing any `METRICS_HEADER` column; keeps only rows with size 28 and fraction 1.0; stores them by (model, dataset, seed) | filtering, dictionary key | A rerun of the same seed replaces the older row, so a seed counts once |
| 111-113 | Groups the kept rows by (model, dataset) | grouping | One grid cell per model and dataset |
| 115-121 | For each cell averages acc, auc, macro_f1 and balanced_acc over seeds (blank values skipped) and records `n_seeds` | mean over seeds | Shows how many seeds each cell rests on |
| 123-124 | Datasets sorted with octmnist first; returns models, datasets and cells | ordering | Rows and columns come from the file; nothing is hard-coded |

Not yet noted: `app/main.py` lines 28-70 (`load_data`, `make_thumbnails`, `make_triage`) and lines 127-183 (startup and all routes), `app/test_website.py`, `frontend/index.html`, `frontend/style.css`, `frontend/app.js`. The AI has not written line-by-line notes for these. Nitin to read them; until then they count as not understood yet.

## 3. Concepts

| Concept | Where in the code | Viva question |
|---|---|---|
| Seeding and determinism | `utils.py` lines 33-41 | Why do we seed python, numpy and torch separately, and what does `cudnn.deterministic=True` cost? |
| Why `assert_no_pretrained` exists | `utils.py` lines 70-84 | How does this project prove that a model was trained from scratch? |
| Append-only CSV and its header rule | `utils.py` lines 99-124 | Why write the header only when the file is new, and why never rewrite old rows? |
| Recording `git_commit` for reproducibility | `utils.py` lines 87-96 and 111 | If a result looks wrong a month later, how does the commit hash help? |
| Softmax and the margin (top probability minus second) | `app/predict.py` lines 147-151 and 111-115 | Why look at the gap between the top two probabilities, not only the top one? Answer: 0.55 against 0.45 is a close call even though 0.55 is the biggest. |
| Rule-based abstention (DEFER TO CLINICIAN) | `app/predict.py` lines 104-132 | When does the page defer? Answer: when the margin is below 0.20 or fewer than 3 of 5 similar training cases share the label; both numbers are stub values for now. |
| Seeded stub (same input, same fake answer) | `app/predict.py` lines 142-145 | Why hash the picture with `hashlib` and not `hash()`? Answer: `hash()` changes between runs, so the fake answer would change. |
| Base64 data URL | `app/predict.py` lines 37-69 | Why is the data-URL text about 4/3 as big as the file? Answer: base64 uses 4 characters for every 3 bytes, so JSON can carry a picture as text. |
| Priority queue (heap) with ageing | `app/triage_stub.py` lines 30-32 and 59-66 | Why `(-priority, case number)` in `heapq`, and what does ageing prevent? Answer: `heapq` is a min-heap so priority is negated and ties go to the earlier case; ageing stops a low-urgency case waiting for ever. |
| Tie rank = average rank | `frontend/app.js` lines 275-286 (`averageRanks`) | Two models tie for first on a dataset; what rank does each get? Answer: 1.5 each, the average of places 1 and 2. |
| Mean over seeds, with size and fraction filters | `app/main.py` lines 100-124 | Why keep only size 28 and fraction 1.0 in the grid? Answer: every cell must compare like with like. |
| Static files mounted last | `app/main.py` lines 182-183 | Why is the `/` mount the last line? Answer: routes are matched in order, so a `/` mount placed first would hide the `/api` routes. |
| Offline test that blocks sockets | `app/test_website.py` lines 18-19 | How does the test show the site needs no internet? Answer: it replaces `socket.connect` with a function that raises, so any network call fails the test. |

Rule for the next baton: `build_model()` must set `model.built_by_build_model = True` and `model.pretrained_weights = None`, otherwise `assert_no_pretrained` refuses the model.

## 4. Previous part

Baton 1: no previous part. Read plan.md sections 2, 5 and Part D before starting.

## 5. Sources

- plan.md (sections 2 and 5, Part D, Appendix C), as given in the approved plan.
- MedMNIST: constructor arguments of `BreastMNIST` checked locally with `inspect` (medmnist 3.0.2).
- PyTorch docs (reproducibility notes): listed as the source for the seeding settings. Not opened in this session; the student should confirm.
- The approved website plan, written by the AI planner agent and pasted into the 2026-12-08 session. `plan.md` itself was not opened by the AI that wrote the code.
- `src/utils.py` (`METRICS_HEADER`, `append_result`): read locally to write `read_metrics` and the test.
- `medmnist.INFO["octmnist"]["label"]`: printed locally (medmnist 3.0.2) to write the class-order test.
- FastAPI, uvicorn, Pillow, numpy, `heapq` and `hashlib` docs: not opened in this session; the code came from the AI's own knowledge. Not sure of the exact source; the student should check the official docs.
- Layout of the OCTMNIST npz file (`train_images`, `train_labels`, `test_images`, `test_labels`): from the AI's memory. Not checked against a real file in this session, because none exists on this machine.

## 6. Viva questions

1. Why is the seed set in four places (random, numpy, torch, torch.cuda)? Each library keeps its own random generator, so one seed does not cover the others.
2. What does `cudnn.benchmark = False` do? It stops the GPU library from trying different algorithms and picking the fastest one, which can change results between runs.
3. Why does `assert_no_pretrained` raise on a plain `torch.nn.Linear`? A plain layer is not marked as built by `build_model()` with no pretrained weights, so it is not trusted.
4. Why does `append_result` raise on unknown keys and missing columns? Every row must match `METRICS_HEADER`, otherwise the CSV columns would drift.
5. Why record `git_commit` and `device` in every row? To know which code and which machine produced the number, so the result can be reproduced.
6. Why do `data/` and `models/` stay out of git? They are large and can be downloaded or recreated, so `.gitignore` keeps the repo small.
