"""Small helpers that every part of the project uses.

Run the self-check from the Backend/ folder:  python -m src.utils
"""
import csv
import os
import random
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# ---- Folder paths ----------------------------------------------------------
# __file__ is this file (Backend/src/utils.py). Going up two levels gives
# Backend/, so the paths work from any current folder.
REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"        # downloaded datasets (git-ignored)
MODELS_DIR = REPO_DIR / "models"    # saved weights (git-ignored)
RESULTS_DIR = REPO_DIR / "results"  # result files we do commit
METRICS_CSV = RESULTS_DIR / "metrics.csv"

# The columns of metrics.csv, in this exact order (plan Appendix C).
METRICS_HEADER = [
    "model", "dataset", "seed", "fraction", "size", "epochs", "best_epoch",
    "acc", "auc", "macro_f1", "balanced_acc", "train_seconds",
    "timestamp", "git_commit", "device",
]


def set_seed(seed):
    """Make random numbers repeatable, so the same seed gives the same run."""
    random.seed(seed)                 # python's own random
    np.random.seed(seed)              # numpy
    torch.manual_seed(seed)           # torch on the CPU
    torch.cuda.manual_seed_all(seed)  # torch on every GPU (safe without a GPU)
    # Ask the GPU library for the same answer every time, even if slower.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Return (torch.device, label). The label is written into metrics.csv."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if os.environ.get("DEVICE_LABEL"):         # we set this by hand, it wins
        label = os.environ["DEVICE_LABEL"]
    elif os.path.exists("/kaggle"):            # this folder only exists on Kaggle
        label = "Kaggle-T4"
    elif _on_colab():
        label = "Colab-T4"
    elif device.type == "cuda":                # our own GPU: use its name
        label = torch.cuda.get_device_name(0).replace(" ", "")
    else:
        label = "cpu"
    return device, label


def _on_colab():
    # google.colab can only be imported inside Google Colab.
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def assert_no_pretrained(model):
    """Stop the program if the model might carry pretrained weights.

    Rule: build_model() (a later baton) MUST set two attributes on every model:
        model.built_by_build_model = True
        model.pretrained_weights = None
    A model without both is not trusted, so training on it is refused.
    """
    built_ok = getattr(model, "built_by_build_model", False) is True
    no_weights = getattr(model, "pretrained_weights", "x") is None
    if not (built_ok and no_weights):
        raise RuntimeError(
            "Model is not marked as trained-from-scratch. build_model() must set "
            "built_by_build_model=True and pretrained_weights=None."
        )


def _git_commit():
    # Short id of the current commit, so each result can be traced to its code.
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=REPO_DIR,
        )
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def append_result(row, path=METRICS_CSV):
    """Add ONE result row (a dict) to metrics.csv. Never rewrites old rows.

    timestamp and git_commit are filled in here if the row does not have them.
    """
    row = dict(row)  # copy, so the caller's dict is not changed

    unknown = set(row) - set(METRICS_HEADER)
    if unknown:
        raise ValueError(f"Unknown column(s): {sorted(unknown)}")

    row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
    row.setdefault("git_commit", _git_commit())

    missing = [c for c in METRICS_HEADER if c not in row]
    if missing:
        raise ValueError(f"Missing column(s): {missing}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0  # header only once
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def _raises(error_type, func, *args):
    # True if func(*args) raises error_type. Used only by the self-check.
    try:
        func(*args)
    except error_type:
        return True
    return False


if __name__ == "__main__":
    # 1. Same seed -> same random numbers.
    set_seed(0)
    first = torch.rand(3)
    set_seed(0)
    assert torch.equal(first, torch.rand(3)), "set_seed is not repeatable"

    # 2. assert_no_pretrained refuses a plain layer, accepts a marked one.
    layer = torch.nn.Linear(1, 1)
    assert _raises(RuntimeError, assert_no_pretrained, layer), "should refuse"
    layer.built_by_build_model = True
    layer.pretrained_weights = None
    assert_no_pretrained(layer)

    # 3. append_result: one header, then one line per row (temp file).
    base = dict(model="m", dataset="d", seed=0, fraction=1.0, size=28, epochs=1,
                best_epoch=1, acc=0.5, auc=0.5, macro_f1=0.5, balanced_acc=0.5,
                train_seconds=1.0, device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_csv = Path(tmp) / "metrics.csv"
        append_result(base, tmp_csv)
        append_result(base, tmp_csv)
        with open(tmp_csv, newline="", encoding="utf-8") as f:
            lines = list(csv.reader(f))
    assert lines[0] == METRICS_HEADER and len(lines) == 3, "header/rows wrong"

    # 4. Bad rows are refused.
    assert _raises(ValueError, append_result, {**base, "oops": 1}, "unused.csv")
    assert _raises(ValueError, append_result, {"model": "m"}, "unused.csv")

    print("utils self-check OK")
