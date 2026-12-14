"""The website server (FastAPI). Serves the pages in frontend/ and the /api routes.

Start it from the Backend/ folder:
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
then open http://127.0.0.1:8000

It works offline and on the CPU. It loads no model and never downloads anything.
"""
import csv
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from app.predict import (CLASSES, MARGIN_THRESHOLD, MIN_AGREE, ImageTooBig, array_to_data_url, decode_image,
                         predict, set_pool, synthetic_pool)
from app.triage_stub import simulate
from src.utils import METRICS_CSV, METRICS_HEADER, REPO_DIR, RESULTS_DIR

# frontend/ sits next to Backend/. This file is Backend/app/main.py.
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
METRIC_NAMES = ["acc", "auc", "macro_f1", "balanced_acc"]


# ---- Pictures --------------------------------------------------------------
def load_data():
    """Read the OCTMNIST file from disk. Never downloads. Falls back to fake pictures."""
    for path in (REPO_DIR / "data" / "octmnist.npz", Path.home() / ".medmnist" / "octmnist.npz"):
        if not path.is_file():
            continue
        try:
            with np.load(path) as z:
                data = {
                    "train_images": z["train_images"],
                    "train_labels": z["train_labels"].reshape(-1),
                    "test_images": z["test_images"],
                    "test_labels": z["test_labels"].reshape(-1),
                    "source": "octmnist.npz",
                }
        except (OSError, ValueError, KeyError):
            continue  # a broken file: try the next place
        if data["train_images"].ndim == 3 and data["train_images"].shape[1:] == (28, 28):
            return data
    images, labels, _ = synthetic_pool()
    return {"train_images": images, "train_labels": labels,
            "test_images": images, "test_labels": labels, "source": "synthetic"}


def make_thumbnails(data):
    """First 2 test images of each class (file order), plus a blank and a noise picture."""
    thumbs = []
    for c, name in enumerate(CLASSES):
        for i in np.flatnonzero(data["test_labels"] == c)[:2]:
            thumbs.append({"id": f"test-{int(i)}", "true_label": name,
                           "image": array_to_data_url(data["test_images"][i])})
    blank = np.full((28, 28), 128, dtype=np.uint8)
    noise = np.random.default_rng(0).integers(0, 256, size=(28, 28), dtype=np.uint8)
    thumbs.append({"id": "blank", "true_label": None, "image": array_to_data_url(blank)})
    thumbs.append({"id": "noise", "true_label": None, "image": array_to_data_url(noise)})
    return thumbs


def make_triage(data):
    """60 test cases in a shuffled order (seed 0), run through the fake triage queue."""
    order = np.random.default_rng(0).permutation(len(data["test_labels"]))
    order = np.resize(order, 60)  # repeats the order if there are fewer than 60 pictures
    return simulate([CLASSES[int(data["test_labels"][i])] for i in order])


# ---- Results table (Screen 3) ---------------------------------------------
def _number(text):
    try:
        value = float(text)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _shown_path(path):
    # Show a short path (not the whole folder on this computer).
    try:
        return path.relative_to(REPO_DIR.parent).as_posix()
    except ValueError:
        return str(path)


def read_metrics(path=METRICS_CSV):
    """Read metrics.csv into a grid: models x datasets, averaged over seeds.

    Only rows with size 28 and fraction 1.0 are used. If a seed was run twice,
    the later row wins. Returns exists=False if the file is missing.
    """
    path = Path(path)
    empty = {"exists": True, "path": _shown_path(path), "models": [], "datasets": [], "cells": {}}
    if not path.exists():
        return {**empty, "exists": False}

    latest = {}  # (model, dataset, seed) -> row
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in METRICS_HEADER if c not in (reader.fieldnames or [])]
        if missing:
            return {**empty, "error": f"metrics.csv is missing column(s): {missing}"}
        for row in reader:
            size, fraction = _number(row["size"]), _number(row["fraction"])
            if size == 28 and fraction == 1.0:
                latest[(row["model"], row["dataset"], row["seed"])] = row

    groups = {}  # (model, dataset) -> rows, one per seed
    for (model, dataset, _seed), row in latest.items():
        groups.setdefault((model, dataset), []).append(row)

    cells = {}
    for (model, dataset), rows in groups.items():
        cell = {"n_seeds": len(rows), "spread": {}, "scores": {}}
        for name in METRIC_NAMES:
            scores = {r["seed"]: v for r in rows if (v := _number(r[name])) is not None}
            cell["scores"][name] = scores
            vals = list(scores.values())
            cell["spread"][name] = round(statistics.stdev(vals), 5) if len(vals) > 1 else None
            cell[name] = round(sum(vals) / len(vals), 4) if vals else None
        cells.setdefault(model, {})[dataset] = cell

    datasets = sorted({d for (_m, d) in groups}, key=lambda d: (d != "octmnist", d))
    return {**empty, "models": sorted(cells), "datasets": datasets, "cells": cells}


# ---- The app ---------------------------------------------------------------
DATA = load_data()
set_pool(DATA["train_images"], DATA["train_labels"], DATA["source"])
THUMBNAILS = make_thumbnails(DATA)
TRIAGE = make_triage(DATA)

# No /docs or /redoc pages: they load files from the internet.
app = FastAPI(title="Second Opinion", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/api/health")
def health():
    return {"ok": True, "stub": True, "data_source": DATA["source"]}


@app.get("/api/thumbnails")
def thumbnails():
    return THUMBNAILS


@app.post("/api/predict")
def predict_route(payload: dict = Body(...)):
    try:
        image = decode_image(payload.get("image"))
    except ImageTooBig as e:
        raise HTTPException(status_code=413, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result = predict(image)
    if result["stub"]:
        result["thresholds"] = {"margin": MARGIN_THRESHOLD, "agreement": MIN_AGREE}
    result["input_image"] = array_to_data_url(image)  # the 28x28 picture the model saw
    return result


@app.get("/api/triage")
def triage():
    return TRIAGE


@app.get("/api/metrics")
def metrics():
    return read_metrics(METRICS_CSV)  # looks up METRICS_CSV when called, so a test can swap it


@app.get("/api/confusion")
def confusion(model: str, dataset: str):
    # Only plain names are allowed, so the query cannot point at other folders.
    if not (re.fullmatch(r"[A-Za-z0-9_-]+", model) and re.fullmatch(r"[A-Za-z0-9_-]+", dataset)):
        raise HTTPException(status_code=404, detail="not saved yet")
    path = RESULTS_DIR / "confusion" / f"{model}__{dataset}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="not saved yet")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Last, so the /api routes above are matched first.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
