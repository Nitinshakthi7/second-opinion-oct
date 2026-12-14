"""Class imbalance report: plain, logit-adjusted and class-weighted test results.

Reads the probabilities saved by finished runs (models/*_probs.npz), so nothing
is trained. Writes results/imbalance.csv and
results/figures/imbalance_before_after.png.

Run from Backend/:  python -m src.imbalance_report
"""
import re

import matplotlib
matplotlib.use("Agg")                 # no window: the chart goes to a file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from src import train as engine
from src.datasets import DATASETS, _raw_dataset
from src.utils import RESULTS_DIR

# The reverse of train.checkpoint_stem, for full-data 28 x 28 runs only.
STEM = re.compile(r"^(?P<model>.+?)_(?P<dataset>[a-z]+mnist)_seed(?P<seed>\d+)"
                  r"_frac1_size28(?:_(?P<variant>.+))?_probs$")
COLOURS = {"plain": "#257de0", "logit_adjust": "#f47230", "class_weighted": "#00b894"}


def logit_adjust(probs, prior):
    """Divide by the train class prior and renormalise (tau = 1, not tuned)."""
    adjusted = probs / prior
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def train_prior(dataset):
    """Share of each class in the TRAIN split."""
    labels = np.asarray(_raw_dataset(dataset, "train", 28).labels).reshape(-1)
    counts = np.bincount(labels, minlength=DATASETS[dataset]["classes"])
    return counts / counts.sum()


def report_rows():
    """One row per (finished run, method), scored on the test split."""
    priors, rows = {}, []
    for path in sorted(engine.MODELS_DIR.glob("*_probs.npz")):
        match = STEM.match(path.stem)
        if not match or match["variant"] not in (None, "class_weighted"):
            continue                  # the other ablations are not part of this
        dataset = match["dataset"]
        with np.load(path) as saved:
            probs, labels = saved["test_probs"], saved["test_labels"]
        if match["variant"]:
            methods = {"class_weighted": probs}
        else:
            if dataset not in priors:
                priors[dataset] = train_prior(dataset)
            methods = {"plain": probs,
                       "logit_adjust": logit_adjust(probs, priors[dataset])}
        classes = DATASETS[dataset]["classes"]
        for method, p in methods.items():
            recall = recall_score(labels, p.argmax(axis=1), average=None,
                                  labels=range(classes), zero_division=0)
            rows.append({
                "model": match["model"], "dataset": dataset,
                "seed": int(match["seed"]), "method": method,
                **engine._metrics(labels, p, classes),
                "per_class_recall": ";".join(f"{r:.6f}" for r in recall)})
    return pd.DataFrame(rows)


def _bars(axis, table):
    """Grouped bars: one group per table row, one bar per method (mean, std)."""
    mean, std = table["mean"], table["std"]
    methods = [m for m in COLOURS if m in mean.columns]
    x, width = np.arange(len(mean)), 0.8 / len(methods)
    for i, method in enumerate(methods):
        axis.bar(x + (i - (len(methods) - 1) / 2) * width, mean[method], width,
                 yerr=std[method], label=method, color=COLOURS[method],
                 edgecolor="white", linewidth=1, error_kw={"elinewidth": 1})
    axis.set_xticks(x, mean.index)
    axis.set_ylim(0, 1.08)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)


def draw_chart(rows, path):
    """(a) balanced accuracy per dataset, (b) OCTMNIST recall per class."""
    cnn = rows[rows["model"] == "cnn_residual"]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(11, 8))
    stats = cnn.groupby(["dataset", "method"])["balanced_acc"].agg(["mean", "std"])
    order = [d for d in DATASETS if d in set(cnn["dataset"])]
    _bars(top, stats.unstack().reindex(order))
    top.set_title("cnn_residual: test balanced accuracy (mean and std over seeds)",
                  loc="left")
    top.legend(frameon=False, ncols=3, loc="lower right", bbox_to_anchor=(1, 1))

    oct_rows = cnn[cnn["dataset"] == "octmnist"]
    recall = oct_rows["per_class_recall"].str.split(";", expand=True).astype(float)
    recall.columns = ["CNV", "DME", "DRUSEN", "NORMAL"]     # label order 0 to 3
    stats = recall.groupby(oct_rows["method"]).agg(["mean", "std"])
    _bars(bottom, stats.stack(level=0, future_stack=True).unstack("method"))
    for bars in bottom.containers:
        if hasattr(bars, "patches"):
            bottom.bar_label(bars, fmt="{:.0%}", padding=3, fontsize=8)
    bottom.set_title("cnn_residual on OCTMNIST: test recall per class", loc="left")

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    rows = report_rows()
    out = RESULTS_DIR / "imbalance.csv"
    rows.to_csv(out, index=False)
    table = rows.groupby(["model", "dataset", "method"])[
        ["acc", "auc", "macro_f1", "balanced_acc"]].agg(["mean", "std"])
    for (model, dataset, method), values in table.iterrows():
        cells = "  ".join(f"{m} {values[(m, 'mean')]:.3f} +/-{values[(m, 'std')]:.3f}"
                          for m in ("acc", "auc", "macro_f1", "balanced_acc"))
        print(f"{model:15} {dataset:15} {method:15} {cells}")
    chart = RESULTS_DIR / "figures" / "imbalance_before_after.png"
    draw_chart(rows, chart)
    print(f"wrote {out}\nwrote {chart}")


if __name__ == "__main__":
    main()
