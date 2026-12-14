"""Grid runner (Part D, Baton 4): run many train() calls and survive a crash.

A "cell" is one run: (model, dataset, seed, fraction, size) and, for an
ablation, a variant. Before a cell runs we look in the results file. If the
cell is already there it is skipped, so after a crash (or Ctrl+C) you simply
start the same command again and it continues where it stopped; the cut-off
run itself continues from its last finished epoch (train.py). A Pause from
the control window (src/control.py) raises train.Paused, which, like Ctrl+C,
ends the grid and is not counted as a failed run.

Where a cell is looked up:
- a normal cell        -> results/metrics.csv
- an ablation cell     -> results/ablations.csv  (it has a `variant` name)
`epochs` is not part of the key: a finished run is not repeated just because
the budget changed. Delete its row if you really want to re-run it.

From the command line:  python -m src.run_grid grid.json
grid.json keys: models, datasets, seeds, and optionally class_weighted (true:
every grid cell runs as variant class_weighted), fraction, size,
epochs, ablation_datasets (each one adds the 5 ablations x 3 seeds).
"""
import csv
import json
import sys
import traceback
from pathlib import Path

from src import train as engine
from src.ablations import ablation_runs, to_run_grid_cells


def grid_cells(models, datasets, seeds=(0, 1, 2), fraction=1.0, size=28):
    """One cell per (dataset, model, seed), in that loop order."""
    return [
        {"model": model, "dataset": dataset, "seed": seed,
         "fraction": fraction, "size": size}
        for dataset in datasets for model in models for seed in seeds
    ]


def cell_key(cell):
    """What identifies a run: (model, dataset, seed, fraction, size, variant)."""
    return (cell["model"], cell["dataset"], int(cell["seed"]),
            float(cell.get("fraction", 1.0)), int(cell.get("size", 28)),
            cell.get("variant") or "")


def done_keys(path):
    """Keys of the runs already in a results file (empty if there is no file)."""
    path = Path(path)
    if not path.exists():
        return set()
    keys = set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            keys.add((row["model"], row["dataset"], int(row["seed"]),
                      float(row["fraction"]), int(row["size"]),
                      row.get("variant") or ""))
    return keys


def _describe(cell):
    text = (f"{cell['model']} {cell['dataset']} seed {cell['seed']} "
            f"frac {cell.get('fraction', 1.0)} size {cell.get('size', 28)}")
    if cell.get("variant"):
        text += f" variant {cell['variant']}"
    return text


def run_grid(cells, epochs=None):
    """Run every cell that is not done yet.

    A cell that raises an error is reported and the grid goes on (one bad
    cell must not waste an overnight run). Ctrl+C still stops everything.
    Returns {"ran": [keys], "skipped": [keys], "failed": [(key, error text)]}.
    """
    ran, skipped, failed = [], [], []
    total = len(cells)
    for number, cell in enumerate(cells, start=1):
        key = cell_key(cell)
        target = engine.ABLATIONS_CSV if cell.get("variant") else engine.METRICS_CSV
        label = _describe(cell)
        if key in done_keys(target):
            print(f"[{number}/{total}] skip {label} (already in {Path(target).name})")
            skipped.append(key)
            continue
        print(f"[{number}/{total}] run  {label}")
        try:
            engine.train(
                cell["model"], cell["dataset"], cell["seed"],
                fraction=cell.get("fraction", 1.0), epochs=epochs,
                size=cell.get("size", 28),
                model_kwargs=cell.get("model_kwargs") or None,
                augment=cell.get("augment", True),
                variant=cell.get("variant"),
                class_weighted=cell.get("class_weighted", False))
        except Exception as error:      # noqa: BLE001 - keep the grid going
            traceback.print_exc()
            print(f"[{number}/{total}] FAILED {label}: {error}")
            failed.append((key, str(error)))
            continue
        ran.append(key)
    print(f"grid done: ran {len(ran)}, skipped {len(skipped)}, failed {len(failed)}")
    return {"ran": ran, "skipped": skipped, "failed": failed}


def load_config(config_path):
    """Read a JSON config. Returns (cells, epochs)."""
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    cells = grid_cells(
        config["models"], config["datasets"],
        seeds=config.get("seeds", (0, 1, 2)),
        fraction=config.get("fraction", 1.0), size=config.get("size", 28))
    if config.get("class_weighted"):    # the whole grid as the class_weighted ablation
        cells = [{**cell, "variant": "class_weighted", "class_weighted": True}
                 for cell in cells]
    for dataset in config.get("ablation_datasets", []):
        cells += to_run_grid_cells(ablation_runs(dataset))
    return cells, config.get("epochs")


def main(config_path):
    """Read a JSON config, build the cells, run the grid."""
    cells, epochs = load_config(config_path)
    return run_grid(cells, epochs=epochs)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.run_grid grid.json")
    main(sys.argv[1])
