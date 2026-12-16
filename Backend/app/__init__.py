"""The demo website (Part D): web routes here, logic in app/core.py, pages in ../frontend/.

The routes answer in the shapes the pages ask for.
Start it from Backend/:  python -m app   (see app/__main__.py)
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only: the GPU belongs to training (set before torch loads)

import base64                                                        # noqa: E402
import csv                                                           # noqa: E402
import functools                                                     # noqa: E402
import math                                                          # noqa: E402
import statistics                                                    # noqa: E402
from pathlib import Path                                             # noqa: E402

import numpy as np                                                   # noqa: E402
from fastapi import Body, FastAPI, HTTPException                     # noqa: E402
from fastapi.staticfiles import StaticFiles                          # noqa: E402

from app import core                                                 # noqa: E402
from src.triage import URGENT_THRESHOLD, Case, simulate, urgency_from_confidence                                # noqa: E402
from src.abstain import confidence_margin, risk_coverage_curve       # noqa: E402
from src.utils import METRICS_HEADER                                 # noqa: E402

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
STEM = "cnn_residual_octmnist_seed0_frac1_size28"   # Screen 1 model; seed 0 = lowest seed, not picked by score.
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]        # same order as core.class_names("octmnist")
NOT_OCT = "Not a retina OCT scan"
MAX_IMAGE = 5 * 1024 * 1024                         # bytes of one uploaded picture
METRIC_NAMES = ["acc", "auc", "macro_f1", "balanced_acc"]


def answer(function, *args):
    """Run one core function and turn its errors into clear HTTP errors."""
    try:
        return core.clean(function(*args))
    except KeyError as error:
        raise HTTPException(404, str(error.args[0])) from error
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(400, str(error)) from error


# ---- Screen 1 ----------------------------------------------------------------

def make_thumbnails():
    """First 2 test images of each class (file order), plus a blank and a noise picture."""
    data = core.images("octmnist")
    truth = data["test_labels"].reshape(-1)
    thumbs = [{"id": f"test-{i}", "true_label": name, "image": core.data_url(data["test_images"][i])}
              for c, name in enumerate(CLASSES) for i in np.flatnonzero(truth == c)[:2]]
    blank = np.full((28, 28), 128, dtype=np.uint8)
    noise = np.random.default_rng(0).integers(0, 256, size=(28, 28), dtype=np.uint8)
    return thumbs + [{"id": key, "true_label": None, "image": core.data_url(image)}
                     for key, image in (("blank", blank), ("noise", noise))]


def not_oct(img, kind):
    """A refused upload: no eye result, but the same keys, so the page draws it as usual."""
    with core.LOCK:
        model, info = core.model_for(STEM)
        probs = core.embed_and_probs(model, img[None], info)[1][0]
    best = int(probs.argmax())
    why = ("the picture is one flat colour" if kind["flat"] else
           f"it looks most like {kind['kind']} ({kind['votes']} of the {core.K} most similar reference pictures)")
    return {"stub": False, "data_source": "octmnist.npz", "label": NOT_OCT, "confidence": None,
            "probs": dict.fromkeys(CLASSES, 0.0), "neighbours": kind["neighbours"], "gradcam": None,
            "input_image": core.data_url(img), "verdict": "DEFER TO CLINICIAN",
            "reason": f"Not a retina OCT scan: {why}. So the site gives no eye result. The eye model "
                      f"has no \"none of these\" answer; on its own it would have guessed "
                      f"{CLASSES[best]} ({probs[best]:.0%}).",
            "thresholds": None}


def predict_data_url(url):
    """{"image": data URL} from the page -> the model's answer for that picture."""
    if not isinstance(url, str) or ";base64," not in url:
        raise HTTPException(400, "send the picture as a base64 data URL")
    text = url.split(";base64,", 1)[1]
    if len(text) > MAX_IMAGE * 4 / 3:
        raise HTTPException(413, "the picture is larger than 5 MB")

    def run():
        img = core.read_upload(base64.b64decode(text, validate=True), 1)
        kind = core.picture_kind(img)
        if not kind["oct"]:
            return not_oct(img, kind)
        r = core.predict(STEM, img)
        with core.LOCK:     # one more pass: core.predict returns the margin, the page needs all classes
            model, info = core.model_for(STEM)
            probs = core.embed_and_probs(model, img[None], info)[1][0]
        names = core.class_names("octmnist")
        best = int(probs.argmax())
        neighbours = [{"train_index": n["index"], "true_label": CLASSES[names.index(n["label"])],
                       "distance": n["distance"], "image": n["image"]} for n in r["neighbours"]]
        return {"stub": False, "data_source": "octmnist.npz", "label": CLASSES[best],
                "confidence": float(probs[best]), "probs": dict(zip(CLASSES, map(float, probs))),
                "neighbours": neighbours, "gradcam": r["gradcam"], "input_image": r["image"],
                "verdict": r["verdict"], "reason": r["reason"],
                "thresholds": {"margin": r["threshold"], "agreement": core.MIN_AGREE}}

    return answer(run)


# ---- Screen 2 ----------------------------------------------------------------

TRIAGE_CASES = 60   # deferred test cases in the stream, seed-0 order
MAX_WAIT = 15       # ageing rule in queue steps (1 step = 2 page ticks); a value from results/triage_simulated.csv

def make_triage():
    """Screen 2: the real queue (src/triage.py) on the test cases Screen 1's margin rule defers
    (margin below the validation threshold). Urgency = 1 - margin. The arrivals are SYNTHETIC:
    case i arrives at tick i, one case is read every 2 ticks. The 3-of-5 neighbour vote is not used."""
    probs = core.saved_probs(STEM)["test_probs"]
    margins, threshold = confidence_margin(probs), core.margin_threshold(STEM)
    order = [i for i in np.random.default_rng(0).permutation(len(probs)) if margins[i] < threshold]
    order = order[:TRIAGE_CASES]
    if not order:
        raise ValueError("no test case is deferred, so the queue is empty")
    urgency = [urgency_from_confidence(margins[i]) for i in order]
    cases = [Case(str(i), u, arrival=i / 2) for i, u in enumerate(urgency)]
    runs = {lane: {int(s.case.case_id): s.served_at for s in simulate(cases, mode=lane, max_wait=MAX_WAIT)}
            for lane in ("fifo", "priority")}
    urgent = [u >= URGENT_THRESHOLD for u in urgency]
    age = 2 * MAX_WAIT

    def aged(i, t):     # simulate() promotes only on serving ticks (even t)
        return t - t % 2 - i >= age

    def rank(ids, t):   # the queue's rule at tick t: aged first (oldest first), then most urgent, then arrival
        return sorted(ids, key=lambda i: (0, i) if aged(i, t) else (1, -urgency[i], i))

    def mean_pos(ids):
        pos = [k + 1 for k, i in enumerate(ids) if urgent[i]]
        return round(sum(pos) / len(pos), 2) if pos else None

    steps, promoted = [], set()
    for t in range(2 * max(max(r.values()) for r in runs.values()) + 1):
        served = {lane: next((i for i, at in r.items() if 2 * at == t), None) for lane, r in runs.items()}
        fifo, prio = ([i for i in range(min(t + 1, len(cases))) if 2 * r[i] > t] for r in runs.values())
        prio = rank(prio, t)
        promoted.update(i for i in prio if aged(i, t))
        steps.append({"t": t, "arrived": t if t < len(cases) else None, "fifo": fifo,
                      "priority": [{"id": i, "label": "Urgent" if urgent[i] else "Routine",
                                    "priority": round(urgency[i], 2), "promoted": aged(i, t)} for i in prio],
                      "served_fifo": served["fifo"], "served_priority": served["priority"],
                      "stats": {"urgent_mean_pos_fifo": mean_pos(fifo), "urgent_mean_pos_priority": mean_pos(prio),
                                "oldest_wait_fifo": t - fifo[0] if fifo else 0,
                                "oldest_wait_priority": t - min(prio) if prio else 0,
                                "promotions": len(promoted)}})
    return {"stub": False, "steps": steps,
            "params": {"age_limit": age, "serve_every": 2, "urgency": {"Urgent": 1, "Routine": 0},
                       "labels": ["Urgent" if u else "Routine" for u in urgent], "urgency_values": urgency,
                       "threshold": threshold, "max_wait_steps": MAX_WAIT,
                       "urgent_threshold": URGENT_THRESHOLD, "model": STEM}}


# ---- Screen 3 ----------------------------------------------------------------

def _number(text):
    try:
        value = float(text)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def read_metrics(path):
    """Read metrics.csv into a grid: models x datasets, averaged over seeds.

    Only rows with size 28 and fraction 1.0 are used. If a seed was run twice,
    the later row wins. Returns exists=False if the file is missing.
    """
    path = Path(path)
    empty = {"exists": True, "path": str(path), "models": [], "datasets": [], "cells": {}}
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


def make_confusion(model, dataset):
    """core.confusion (an unknown name is a KeyError, so it never opens a file) plus the
    risk-coverage points of the same run. For display only: nothing is chosen from them."""
    m = core.confusion(model, dataset)
    p = core.saved_probs(f"{model}_{dataset}_seed{m['seed']}_frac1_size28")
    scores = confidence_margin(p["test_probs"])
    _, risks = risk_coverage_curve(p["test_labels"], p["test_probs"].argmax(axis=1), scores)
    best_first = np.sort(scores)[::-1]
    m["risk_coverage"] = []
    for k in range(1, 21):
        last = max(1, round(len(scores) * k / 20)) - 1      # the last case still answered
        m["risk_coverage"].append({"coverage": k / 20, "risk": float(risks[last]),
                                   "threshold": round(float(best_first[last]), 6)})
    return m


# ---- The app -----------------------------------------------------------------

def create_app():
    """JSON under /api, the files of frontend/ at /. No /docs, /redoc or
    /openapi.json: the docs page loads its files from the internet."""
    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @web.get("/api/health")
    def health():
        return {"ok": True, "stub": False, "data_source": "octmnist.npz", "model": STEM}

    @web.get("/api/thumbnails")
    @functools.lru_cache
    def thumbnails():
        return answer(make_thumbnails)

    @web.post("/api/predict")
    def predict(payload: dict = Body(...)):
        return predict_data_url(payload.get("image"))

    @web.get("/api/triage")
    @functools.lru_cache
    def triage():
        return answer(make_triage)

    @web.get("/api/metrics")
    def metrics():
        return read_metrics(core.DATA_DIR / "results" / "metrics.csv")

    @web.get("/api/confusion")
    def confusion(model: str, dataset: str):
        return answer(make_confusion, model, dataset)

    # Last, so it never hides /api: every other path is a file of frontend/.
    web.mount("/", StaticFiles(directory=FRONTEND, html=True), name="site")
    return web
