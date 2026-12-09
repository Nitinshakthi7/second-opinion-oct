"""Ablation experiments (Part B, Baton 6.1): change ONE thing at a time.

The plan: ablations on cnn_small, 3 seeds each, one switch flipped at a time
- BatchNorm off, depth 2 instead of 3, augmentation off, dropout on. The runs
themselves go through train() and run_grid.py once Baton 4 (Nitin) lands;
this file only DEFINES the experiments and SUMMARISES the results afterwards,
so nothing here needs the training engine.

The key question for every ablation (plan): is the difference bigger than the
seed-to-seed spread? A difference smaller than the spread is not a finding;
"no significant difference" is still a result and we report it as one.
"""
import numpy as np
import pandas as pd

ABLATION_MODEL = "cnn_small"
ABLATION_SEEDS = (0, 1, 2)

# One entry per ablation. `model_kwargs` goes to build_model();
# `augment` goes to get_loaders(). Baseline changes NOTHING, so every other
# row differs from it in exactly one thing - check_one_change() enforces it.
ABLATIONS = {
    "baseline":     {"model_kwargs": {},                        "augment": True},
    "no_batchnorm": {"model_kwargs": {"use_batchnorm": False},  "augment": True},
    "depth_2":      {"model_kwargs": {"depth": 2},              "augment": True},
    "augment_off":  {"model_kwargs": {},                        "augment": False},
    "dropout_on":   {"model_kwargs": {"dropout": 0.3},          "augment": True},
}


def _flatten(spec):
    """One level of nesting -> dotted keys, so each switch inside
    model_kwargs counts as its own setting."""
    flat = {}
    for key, value in spec.items():
        if isinstance(value, dict):
            for inner, inner_value in value.items():
                flat[f"{key}.{inner}"] = inner_value
        else:
            flat[key] = value
    return flat


def check_one_change(base, variant):
    """True if `variant` differs from `base` in exactly one setting.

    Used as a guard: an ablation that quietly flips two switches proves
    nothing, because we could not say which one caused the change.
    """
    base, variant = _flatten(base), _flatten(variant)
    diffs = 0
    for key in set(base) | set(variant):
        if base.get(key) != variant.get(key):
            diffs += 1
    return diffs == 1


def ablation_runs(dataset, model=ABLATION_MODEL, seeds=ABLATION_SEEDS):
    """The full run list: one dict per (ablation, seed), ready for run_grid.py.

    Each dict carries everything a training run needs: model name, dataset,
    seed, the model_kwargs for build_model(), and the augment flag for
    get_loaders(). `variant` names the ablation, so results can be grouped.
    """
    if model != ABLATION_MODEL:
        raise ValueError(
            f"The plan runs ablations on {ABLATION_MODEL}, not on {model!r}")
    runs = []
    for variant, spec in ABLATIONS.items():
        for seed in seeds:
            runs.append({
                "model": model,
                "variant": variant,
                "dataset": dataset,
                "seed": seed,
                "model_kwargs": dict(spec["model_kwargs"]),
                "augment": spec["augment"],
            })
    return runs


def summarize_ablations(rows, baseline="baseline", metrics=("acc", "macro_f1")):
    """Mean +- std per ablation, and 'bigger than the seed spread?' per metric.

    rows: dicts (or a DataFrame) like results/metrics.csv rows; needs at
        least a `variant` column plus the metric columns.
    Returns a DataFrame sorted with the baseline first, where for each metric:
        <metric>_mean / <metric>_std   - the 3-seed summary the plan wants;
        <metric>_effect                - mean minus the baseline's mean;
        <metric>_beats_spread          - |effect| > max(std of the two groups).
    The spread test is the plan's honest question: if False, the honest
    sentence is "no difference beyond seed noise", not a claimed win.
    """
    df = pd.DataFrame(rows)
    if "variant" not in df.columns:
        raise ValueError("rows need a 'variant' column")
    missing = [m for m in metrics if m not in df.columns]
    if missing:
        raise ValueError(f"rows are missing metric column(s): {missing}")

    base = df[df["variant"] == baseline]
    if base.empty:
        raise ValueError(f"no rows for the baseline {baseline!r}")

    out = []
    for variant, group in df.groupby("variant"):
        row = {"variant": variant, "n_seeds": len(group)}
        for m in metrics:
            values = group[m].astype(float)
            row[f"{m}_mean"] = float(values.mean())
            row[f"{m}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            if variant != baseline:
                base_values = base[m].astype(float)
                base_mean = float(base_values.mean())
                base_std = (float(base_values.std(ddof=1))
                            if len(base_values) > 1 else 0.0)
                effect = row[f"{m}_mean"] - base_mean
                spread = max(row[f"{m}_std"], base_std)
                row[f"{m}_effect"] = effect
                row[f"{m}_beats_spread"] = bool(abs(effect) > spread)
        out.append(row)

    table = pd.DataFrame(out)
    # Baseline first, then the ablations in ABLATIONS order.
    order = [v for v in [baseline, *ABLATIONS] if v in set(table["variant"])]
    table["_order"] = table["variant"].map({v: i for i, v in enumerate(order)})
    table = table.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return table


def to_run_grid_cells(runs):
    """Map the run list onto run_grid.py cells (models x datasets x seeds).

    run_grid.py skips cells already present in metrics.csv, so a crashed
    ablation sweep resumes where it stopped (plan, Baton 4). Each cell has
    model, dataset and seed (metrics.csv keys) plus variant, model_kwargs and
    augment; metrics.csv has no column for these yet (open item D-01 in
    docs/log/manoj.md).
    """
    cells = []
    for run in runs:
        cells.append({
            "model": run["model"],
            "dataset": run["dataset"],
            "seed": run["seed"],
            "variant": run["variant"],
            "model_kwargs": run["model_kwargs"],
            "augment": run["augment"],
        })
    return cells
