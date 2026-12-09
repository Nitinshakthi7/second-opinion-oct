"""Day 2 timing job (Part D, Baton 4): how long does one epoch take?

For every model on the chosen datasets this trains for a few epochs with the
real data and reports the seconds the LAST epoch took (the first epoch carries
start-up cost). The numbers decide the epoch budgets (plan, Appendix A).

This file only MEASURES. It prints a table and writes results/epoch_timing.csv.
It does not write any epoch budget: Nitin picks the budgets from this table
and records them in datasets.py.

Run on the RTX 3050 laptop, from Backend/:
    set DEVICE_LABEL=RTX3050-laptop      (Windows)   or   export DEVICE_LABEL=...
    python -m src.time_epochs
"""
import csv
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from src.datasets import DATASETS, get_loaders
from src.models import REGISTRY, build_model
from src.train import BATCH_SIZE, LR, _predict, _train_one_epoch
from src.utils import RESULTS_DIR, assert_no_pretrained, get_device, set_seed

TIMING_HEADER = ["model", "dataset", "seconds_per_epoch", "n_train", "device"]


def time_epochs(models=None, datasets=("octmnist", "pathmnist"), n_epochs=2,
                size=28, out_path=RESULTS_DIR / "epoch_timing.csv"):
    """Time one epoch (training + validation) for each model x dataset.

    models=None means every model in the registry. Returns a list of rows:
    {model, dataset, seconds_per_epoch, n_train, device}.
    """
    models = list(REGISTRY) if models is None else list(models)
    device, device_label = get_device()
    print(f"device label: {device_label} "
          "(set DEVICE_LABEL=RTX3050-laptop when you run this on the laptop)")

    rows = []
    for dataset in datasets:
        info = DATASETS[dataset]
        train_loader, val_loader, _ = get_loaders(
            dataset, fraction=1.0, seed=0, augment=True, size=size,
            batch_size=BATCH_SIZE)
        for name in models:
            set_seed(0)
            model = build_model(name, in_channels=info["channels"],
                                n_classes=info["classes"])
            assert_no_pretrained(model)
            model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            loss_fn = nn.CrossEntropyLoss()
            seconds = 0.0
            for _ in range(n_epochs):
                start = perf_counter()
                _train_one_epoch(model, train_loader, optimizer, loss_fn, device)
                _predict(model, val_loader, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()    # wait for the GPU to finish
                seconds = perf_counter() - start    # the last epoch is kept
            rows.append({"model": name, "dataset": dataset,
                         "seconds_per_epoch": round(seconds, 3),
                         "n_train": len(train_loader.dataset),
                         "device": device_label})
            print(f"{name:<16}{dataset:<16}{seconds:>9.1f} s/epoch "
                  f"({len(train_loader.dataset)} train images)")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    print(f"timing table written to {out_path}")
    return rows


if __name__ == "__main__":
    time_epochs()
