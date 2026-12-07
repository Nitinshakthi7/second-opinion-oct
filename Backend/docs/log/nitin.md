# Log: Nitin M (Part D, Baton 1)

## 1. Daily log

| Date | Part | What was done | Stuck on / help needed |
|---|---|---|---|
| 2026-12-07 | D (Baton 1) | Repo skeleton on branch `b-skeleton-nitin`: `.gitignore`, `src/utils.py`, `check_setup.py`, `requirements.txt`, `README.md`, this log, `ai_usage.md`. The AI wrote the files and ran `python -m src.utils` and `python check_setup.py`. | NOT CHECKED YET |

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

## 3. Concepts

| Concept | Where in the code | Viva question |
|---|---|---|
| Seeding and determinism | `utils.py` lines 33-41 | Why do we seed python, numpy and torch separately, and what does `cudnn.deterministic=True` cost? |
| Why `assert_no_pretrained` exists | `utils.py` lines 70-84 | How does this project prove that a model was trained from scratch? |
| Append-only CSV and its header rule | `utils.py` lines 99-124 | Why write the header only when the file is new, and why never rewrite old rows? |
| Recording `git_commit` for reproducibility | `utils.py` lines 87-96 and 111 | If a result looks wrong a month later, how does the commit hash help? |

Rule for the next baton: `build_model()` must set `model.built_by_build_model = True` and `model.pretrained_weights = None`, otherwise `assert_no_pretrained` refuses the model.

## 4. Previous part

Baton 1: no previous part. Read plan.md sections 2, 5 and Part D before starting.

## 5. Sources

- plan.md (sections 2 and 5, Part D, Appendix C), as given in the approved plan.
- MedMNIST: constructor arguments of `BreastMNIST` checked locally with `inspect` (medmnist 3.0.2).
- PyTorch docs (reproducibility notes): listed as the source for the seeding settings. Not opened in this session; the student should confirm.

## 6. Viva questions

1. Why is the seed set in four places (random, numpy, torch, torch.cuda)? Each library keeps its own random generator, so one seed does not cover the others.
2. What does `cudnn.benchmark = False` do? It stops the GPU library from trying different algorithms and picking the fastest one, which can change results between runs.
3. Why does `assert_no_pretrained` raise on a plain `torch.nn.Linear`? A plain layer is not marked as built by `build_model()` with no pretrained weights, so it is not trusted.
4. Why does `append_result` raise on unknown keys and missing columns? Every row must match `METRICS_HEADER`, otherwise the CSV columns would drift.
5. Why record `git_commit` and `device` in every row? To know which code and which machine produced the number, so the result can be reproduced.
6. Why do `data/` and `models/` stay out of git? They are large and can be downloaded or recreated, so `.gitignore` keeps the repo small.
