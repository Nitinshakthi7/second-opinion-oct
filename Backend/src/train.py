"""Training engine (Part D, Baton 4): train ONE model on ONE dataset, ONE seed.

train() is the single door every run goes through: the 108-run grid, the
ablations, the data-efficiency runs and the timing job. It never looks at a
dataset or model name. Channels, classes and the epoch budget come from
DATASETS, and the model comes from build_model().

The team settings (plan, Baton 4):
- Adam, learning rate 0.001, batch size 128, cross-entropy, no class weights
  (class_weighted=True is an ablation: it needs a variant name).
- The learning rate is multiplied by 0.1 at 50% and at 75% of the epoch budget.
- Early stopping: stop after 10 epochs in a row without a better validation
  accuracy, counting only the epochs after the first learning-rate drop
  (budget 100: no run stops before epoch 60). The epoch budget is a MAXIMUM.
- The weights of the best validation epoch are kept (never the last epoch).
- The test split is scored ONCE, at the end, with those best weights.
- Every run adds one row to results/metrics.csv. Ablation runs (a variant name
  is given) add their row to results/ablations.csv instead (open item D-01).

Files written next to the row (both are git-ignored):
- models/<stem>.pth       best weights + what is needed to rebuild the model
- models/<stem>_probs.npz validation and test probabilities (for abstain.py)
- models/<stem>.resume.pt only while a run is unfinished: the full state after
  its last finished epoch. The next train() call for the same run continues
  from it exactly; it is deleted once the row is written. Only the row marks a
  run as done. If models/pause.flag exists after an epoch, train() deletes the
  flag and raises Paused (the Pause button of src/control.py).
"""
import copy
import csv
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from torch import nn
from torch.utils.data import Subset

from src.datasets import DATASETS, get_loaders
from src.models import build_model
from src.utils import (METRICS_CSV, METRICS_HEADER, MODELS_DIR, RESULTS_DIR,
                       _git_commit, append_result, assert_no_pretrained,
                       get_device, set_seed)

# The team settings (plan, Baton 4). Nothing else is tuned.
LR = 0.001
BATCH_SIZE = 128
PATIENCE = 10
LR_DROP_AT = (0.5, 0.75)   # fractions of the epoch budget

# Ablation rows have their own file: the same 15 columns, with `variant` first.
ABLATIONS_CSV = RESULTS_DIR / "ablations.csv"
ABLATIONS_HEADER = ["variant", *METRICS_HEADER]

# Pause and resume (see the module docstring and src/control.py).
PAUSE_FILE_NAME = "pause.flag"


class Paused(BaseException):
    """Raised after an epoch when models/pause.flag exists. A BaseException,
    like Ctrl+C, so run_grid stops and does not count it as a failed run."""


def _save_resume(path, state):
    """Write the resume file safely: temp file, flush to disk, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def checkpoint_stem(model_name, dataset_name, seed, fraction, size, variant=None):
    """File name (without extension) for one run, e.g.
    cnn_small_octmnist_seed0_frac1_size28 (+ _<variant> for ablations)."""
    stem = f"{model_name}_{dataset_name}_seed{seed}_frac{fraction:g}_size{size}"
    return f"{stem}_{variant}" if variant else stem


def _train_one_epoch(model, loader, optimizer, loss_fn, device):
    """One pass over the training data. Returns the mean loss."""
    model.train()
    total, count = 0.0, 0
    for images, labels in loader:
        images = images.to(device)
        # MedMNIST labels come as a (N, 1) column (int64 or uint8):
        # flatten to (N,) and make them long for the loss.
        labels = labels.reshape(-1).long().to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


def _predict(model, loader, device):
    """Softmax probabilities and labels for a whole loader (no training).

    Returns (probs float64 of shape (N, C), labels int64 of shape (N,)).
    """
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            # softmax in float64, so every row sums to 1 for the AUC check
            all_probs.append(torch.softmax(logits.double(), dim=1).cpu().numpy())
            all_labels.append(labels.reshape(-1).long().cpu().numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def _metrics(labels, probs, n_classes):
    """The 4 metrics of metrics.csv: acc, auc, macro_f1, balanced_acc.

    AUC: binary uses the probability of class 1; more classes use the macro
    average of one-vs-rest AUC. If a class is missing from the split, AUC is
    not defined: we write nan and say so (the run is not lost).
    """
    labels = np.asarray(labels).reshape(-1)
    probs = np.asarray(probs, dtype=float)
    predicted = probs.argmax(axis=1)
    classes = list(range(n_classes))
    try:
        if n_classes == 2:
            auc = roc_auc_score(labels, probs[:, 1])
        else:
            auc = roc_auc_score(labels, probs, multi_class="ovr",
                                average="macro", labels=classes)
    except ValueError as error:
        print(f"warning: AUC is not defined here ({error}); writing nan")
        auc = float("nan")
    return {
        "acc": float(accuracy_score(labels, predicted)),
        "auc": float(auc),
        "macro_f1": float(f1_score(labels, predicted, average="macro",
                                   labels=classes, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(labels, predicted)),
    }


def _append_ablation_row(row, variant, path):
    """Add ONE row to ablations.csv: `variant` first, then the 15 columns.

    Same behaviour as utils.append_result: header only once, never rewrites
    old rows.
    """
    full = {"variant": variant, **row}
    unknown = set(full) - set(ABLATIONS_HEADER)
    if unknown:
        raise ValueError(f"Unknown column(s): {sorted(unknown)}")
    missing = [c for c in ABLATIONS_HEADER if c not in full]
    if missing:
        raise ValueError(f"Missing column(s): {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATIONS_HEADER)
        if is_new:
            writer.writeheader()
        writer.writerow(full)


def train(model_name, dataset_name, seed, fraction=1.0, epochs=None, size=28,
          *, model_kwargs=None, augment=True, variant=None, class_weighted=False):
    """Train one model on one dataset and add one row to the results file.

    model_kwargs, augment and variant are ONLY for ablations: they change one
    setting of the baseline, and the row then goes to ablations.csv. Without a
    variant name they are refused, so an ablation row can never land in
    metrics.csv by mistake.

    epochs is the MAXIMUM number of epochs. None means the budget stored in
    DATASETS (set after the Day 2 timing job); if there is none, we stop.

    Returns (row, history). row has exactly the columns of metrics.csv.
    history has one dict per epoch: epoch, lr, train_loss, val_acc.
    """
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    info = DATASETS[dataset_name]

    if variant is None and (model_kwargs or not augment or class_weighted):
        raise ValueError(
            "model_kwargs, augment=False and class_weighted are ablation settings: pass "
            "variant=<name> so the row goes to ablations.csv, not metrics.csv")
    if epochs is None:
        epochs = info["epoch_budget"]
        if epochs is None:
            raise ValueError(
                f"No epoch budget for {dataset_name}: pass epochs=... or set "
                "epoch_budget in datasets.py after the Day 2 timing job")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    set_seed(seed)
    device, device_label = get_device()

    # One entry point for every model; the guard refuses pretrained weights.
    model = build_model(model_name, in_channels=info["channels"],
                        n_classes=info["classes"], **(model_kwargs or {}))
    assert_no_pretrained(model)
    model.to(device)

    train_loader, val_loader, test_loader = get_loaders(
        dataset_name, fraction=fraction, seed=seed, augment=augment,
        size=size, batch_size=BATCH_SIZE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    weight = None
    if class_weighted:
        # Counted from the TRAIN labels only (never val or test), without
        # touching the loader, so the image order is the same as the plain run.
        ds = train_loader.dataset
        labels = (np.asarray(ds.dataset.labels)[ds.indices] if isinstance(ds, Subset)
                  else np.asarray(ds.labels)).reshape(-1)
        counts = np.bincount(labels, minlength=info["classes"])
        # w_k = N / (K * n_k): a class seen half as often weighs twice as much
        weight = torch.tensor(len(labels) / (info["classes"] * counts),
                              dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)   # weight None = the team setting
    # lr x0.1 at 50% and 75% of the budget. max(1, ...) only matters for a
    # budget of 1 epoch: a milestone at 0 would cut the lr before the first step.
    milestones = [max(1, int(epochs * part)) for part in LR_DROP_AT]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.1)

    tag = f"[{model_name} {dataset_name} s{seed}]"
    history = []
    best_score, best_epoch = -1.0, 0
    best_state, best_val = None, None
    epochs_without_gain = 0
    first_epoch, seconds_before = 1, 0.0

    # Resume a paused or cut-off run. Restored last, after set_seed, build_model
    # and get_loaders, so every state below replaces what they set up.
    stem = checkpoint_stem(model_name, dataset_name, seed, fraction, size, variant)
    resume_path = MODELS_DIR / f"{stem}.resume.pt"
    if resume_path.exists():
        # weights_only=False: our own file; it holds numpy arrays and RNG states
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["epochs"] != epochs:
            raise ValueError(
                f"{resume_path.name} was made with a budget of {saved['epochs']} "
                f"epochs, not {epochs}: delete it to start this run again")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        best_score, best_epoch = saved["best_score"], saved["best_epoch"]
        best_state, best_val = saved["best_state"], saved["best_val"]
        epochs_without_gain = saved["epochs_without_gain"]
        first_epoch, seconds_before = saved["epoch"] + 1, saved["train_seconds"]
        torch.set_rng_state(saved["rng_torch"])
        if torch.cuda.is_available() and saved["rng_cuda"]:
            torch.cuda.set_rng_state_all(saved["rng_cuda"])
        if train_loader.generator is not None:
            train_loader.generator.set_state(saved["rng_loader"])
        np.random.set_state(saved["rng_numpy"])
        random.setstate(saved["rng_python"])
        print(f"{tag} resuming after epoch {saved['epoch']} (best epoch {best_epoch})")

    start = time.perf_counter() - seconds_before
    for epoch in range(first_epoch, epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        loss = _train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_probs, val_labels = _predict(model, val_loader, device)
        val_acc = float(accuracy_score(val_labels, val_probs.argmax(axis=1)))
        history.append({"epoch": epoch, "lr": lr_now,
                        "train_loss": loss, "val_acc": val_acc})

        better = val_acc > best_score        # only a strict gain counts
        if better:
            best_score, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val = (val_probs, val_labels)
            epochs_without_gain = 0
        elif epoch > milestones[0]:   # count only after the first lr drop
            epochs_without_gain += 1
        print(f"{tag} epoch {epoch}/{epochs} lr {lr_now:.0e} loss {loss:.4f} "
              f"val_acc {val_acc:.4f}{' *' if better else ''}")

        scheduler.step()
        if epochs_without_gain >= PATIENCE:
            print(f"{tag} early stop at epoch {epoch} (no val gain for "
                  f"{PATIENCE} epochs after the first lr drop)")
            break
        _save_resume(resume_path, {
            "epochs": epochs, "epoch": epoch,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "history": history,
            "best_score": best_score, "best_epoch": best_epoch,
            "best_state": best_state, "best_val": best_val,
            "epochs_without_gain": epochs_without_gain,
            "train_seconds": time.perf_counter() - start,
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": (torch.cuda.get_rng_state_all()
                         if torch.cuda.is_available() else []),
            "rng_loader": (train_loader.generator.get_state()
                           if train_loader.generator is not None else None),
            "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
        })
        pause_file = MODELS_DIR / PAUSE_FILE_NAME
        if pause_file.exists():
            pause_file.unlink()
            print(f"{tag} paused after epoch {epoch}: start again to continue")
            raise Paused(epoch)
    train_seconds = time.perf_counter() - start

    # Back to the best epoch, and save it right away.
    model.load_state_dict(best_state)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in best_state.items()},
        "model_name": model_name, "dataset": dataset_name, "seed": seed,
        "fraction": fraction, "size": size,
        "model_kwargs": dict(model_kwargs or {}), "variant": variant,
        "best_epoch": best_epoch,
        "in_channels": info["channels"], "n_classes": info["classes"],
        # normalisation used in training (needed to run the model later)
        "mean": info["mean"], "std": info["std"],
    }, MODELS_DIR / f"{stem}.pth")

    # The test split is scored exactly once, with the best weights.
    test_probs, test_labels = _predict(model, test_loader, device)
    scores = _metrics(test_labels, test_probs, info["classes"])
    np.savez(MODELS_DIR / f"{stem}_probs.npz",
             val_probs=best_val[0], val_labels=best_val[1],
             test_probs=test_probs, test_labels=test_labels)

    row = {
        "model": model_name, "dataset": dataset_name, "seed": seed,
        "fraction": float(fraction), "size": int(size),
        "epochs": epochs, "best_epoch": best_epoch,
        **scores,
        "train_seconds": round(train_seconds, 2),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "device": device_label,
    }
    # The path is passed on purpose: tests change METRICS_CSV on this module.
    if variant is None:
        append_result(row, METRICS_CSV)
        results_file = METRICS_CSV
    else:
        _append_ablation_row(row, variant, ABLATIONS_CSV)
        results_file = ABLATIONS_CSV
    resume_path.unlink(missing_ok=True)   # the row is written: the run is done

    print(f"{tag} best epoch {best_epoch} | test acc {scores['acc']:.4f} "
          f"auc {scores['auc']:.4f} macro_f1 {scores['macro_f1']:.4f} "
          f"bal_acc {scores['balanced_acc']:.4f} | {train_seconds:.1f}s "
          f"-> results/{Path(results_file).name}")
    return row, history
