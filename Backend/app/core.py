"""Logic of the demo website, with no web code (the web part is app/__init__.py).

CPU only, and nothing is ever downloaded:
- weights (<run>.pth), saved probabilities (<run>_probs.npz) and
  results/metrics.csv are only READ, from DATA_DIR (default: this Backend/
  folder; `python -m app --data FOLDER` reads another checkout);
- images come from the MedMNIST files already on this laptop,
  ~/.medmnist/<dataset>.npz;
- the one thing written is a cache of training-split embeddings in THIS
  checkout's models/web_cache/ (git-ignored), never in DATA_DIR.

predict() is the function every member should be able to explain line by line.
"""
import base64
import functools
import io
import math
import os
import re
import threading
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from medmnist import INFO
from PIL import Image

from src.abstain import confidence_margin, validation_threshold
from src.aggregate import load_metrics, summary_table
from src.gradcam import GradCAM
from src.retrieval import _head_linear, build_index, embed, find_neighbours, load_checkpoint
from src.triage import (DEFAULT_MAX_WAIT, URGENT_THRESHOLD, Case, simulate,
                        triage_metrics, urgency_from_confidence)
from src.utils import assert_no_pretrained

BACKEND = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND                          # set by --data; only read, never written
MEDMNIST_DIR = Path.home() / ".medmnist"    # where medmnist keeps its files
CACHE_DIR = BACKEND / "models" / "web_cache"

K = 5                   # neighbours shown (plan: the five retrieved training cases)
TARGET_COVERAGE = 0.85  # PROVISIONAL: answer 85% of validation cases (team not decided)
MIN_AGREE = 3           # PROVISIONAL: at least 3 of the 5 neighbours share the answer
STRIP = 12              # thumbnails: the first 12 test images, in file order
SEARCH = 2000           # the disagreement example is searched in the first 2000 test images
TRIAGE_CASES = 30       # cases in the simulated worklist
RANK_METRIC = "balanced_acc"    # the same default as src/aggregate.py
MAX_UPLOAD = 10 * 1024 * 1024   # bytes
CHUNK = 4096                    # images per embedding pass (keeps memory small)
STEM = re.compile(r"^(?P<model>.+)_(?P<dataset>[a-z]+mnist)_seed(?P<seed>\d+)_frac1_size28$")
# ponytail: one lock for every model use (Grad-CAM hooks are not thread-safe);
# per-model locks if several people ever use the site at once.
LOCK = threading.Lock()


# ---- What is available -------------------------------------------------------

def list_models():
    """Finished main-grid runs in DATA_DIR/models: <stem>.pth AND <stem>_probs.npz.

    train.py writes the .npz after the .pth, so a .pth still being written by
    the running grid is never listed. Ablations (a _<variant> suffix) are skipped.
    """
    found = []
    for npz in sorted((DATA_DIR / "models").glob("*_probs.npz")):
        stem = npz.name[:-len("_probs.npz")]
        match = STEM.match(stem)
        if match and match["dataset"] in INFO and (npz.parent / f"{stem}.pth").exists():
            found.append({"stem": stem, "model": match["model"], "dataset": match["dataset"],
                          "seed": int(match["seed"]),
                          "images_here": (MEDMNIST_DIR / f"{match['dataset']}.npz").exists()})
    # OCTMNIST (the primary dataset) first, then runs whose images are here
    found.sort(key=lambda m: (m["dataset"] != "octmnist", not m["images_here"], m["stem"]))
    return found


def find_model(stem):
    """The listed run called stem, or KeyError (so no other file can ever be opened)."""
    for meta in list_models():
        if meta["stem"] == stem:
            return meta
    raise KeyError(f"no finished run called {stem!r} in {DATA_DIR / 'models'}")


def class_names(dataset):
    labels = INFO[dataset]["label"]           # {"0": name, "1": name, ...}, stored locally
    return [labels[str(i)] for i in range(len(labels))]


@functools.lru_cache(maxsize=2)
def images(dataset):
    """Train and test images of one dataset, from the local .npz only."""
    path = MEDMNIST_DIR / f"{dataset}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is not on this laptop; the website never downloads")
    with np.load(path) as f:
        return {k: f[k] for k in ("train_images", "train_labels", "test_images", "test_labels")}


@functools.lru_cache(maxsize=4)
def model_for(stem):
    """The trained model on the CPU, checked to be built by build_model (no pretrained weights)."""
    model, info = load_checkpoint(DATA_DIR / "models" / f"{stem}.pth", device="cpu")
    assert_no_pretrained(model)
    return model, info


@functools.lru_cache(maxsize=64)
def saved_probs(stem):
    """val/test softmax outputs saved by train.py when the run finished."""
    with np.load(DATA_DIR / "models" / f"{stem}_probs.npz") as f:
        return {k: f[k] for k in f.files}


def margin_threshold(stem):
    """PROVISIONAL threshold: the softmax margin at which TARGET_COVERAGE of the
    VALIDATION cases would be answered (src/abstain.py; never picked on test)."""
    return validation_threshold(confidence_margin(saved_probs(stem)["val_probs"]), TARGET_COVERAGE)


# ---- Model helpers -------------------------------------------------------------

def to_tensor(imgs, info):
    """uint8 images (n, 28, 28) or (n, 28, 28, 3) -> float tensor (n, c, 28, 28),
    the same as ToTensor + Normalize(mean, std) in src/datasets.py, with the
    mean and std saved in the checkpoint."""
    x = torch.from_numpy(np.asarray(imgs, dtype=np.float32) / 255.0)
    x = x[:, None] if x.ndim == 3 else x.permute(0, 3, 1, 2)
    mean = torch.tensor(info["mean"]).view(1, -1, 1, 1)
    std = torch.tensor(info["std"]).view(1, -1, 1, 1)
    return (x - mean) / std


def embed_and_probs(model, imgs, info):
    """One pass: penultimate-layer embeddings (src/retrieval.embed) and softmax.
    The head (last Linear) turns the embedding into the logits, so we apply it
    to the embedding instead of running the model twice."""
    emb = np.concatenate([embed(model, to_tensor(imgs[i:i + CHUNK], info))[0]
                          for i in range(0, len(imgs), CHUNK)])
    with torch.no_grad():
        logits = _head_linear(model)(torch.from_numpy(emb))
    return emb, torch.softmax(logits, dim=1).numpy().astype(np.float64)


@functools.lru_cache(maxsize=2)
def index_for(stem):
    """Retrieval index over the TRAIN split (PCA + VP-tree, src/retrieval.py).
    The embeddings are cached on disk; the tree is rebuilt in memory (seed 0)."""
    model, info = model_for(stem)
    pth = DATA_DIR / "models" / f"{stem}.pth"
    cache = CACHE_DIR / f"{stem}_{pth.stat().st_mtime_ns}_train_emb.npy"
    data = images(info["dataset"])
    if cache.exists():
        emb = np.load(cache)
    else:
        emb, _ = embed_and_probs(model, data["train_images"], info)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.npy")
        np.save(tmp, emb)
        os.replace(tmp, cache)               # never a half-written cache file
    return build_index(emb, data["train_labels"], n_components=32)


def cam_layer(model):
    """Last convolutional stage of each registry model: the Grad-CAM target."""
    if hasattr(model, "blocks"):
        return model.blocks[-1]          # cnn_small, cnn_deep: last ConvBlock
    if hasattr(model, "layer4"):
        return model.layer4              # resnet18
    return model.features[-1]            # cnn_residual (last stage's pool), mobilenet_v2, efficientnet_b0


def data_url(array):
    """A small image as a PNG 'data:' URL, so the page needs no image files."""
    buf = io.BytesIO()
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def heat_url(image, cam):
    """Grad-CAM heat map (jet colours) laid half over the image."""
    rgb = image if image.ndim == 3 else np.repeat(image[..., None], 3, axis=2)
    heat = colormaps["jet"](cam)[..., :3] * 255
    return data_url(0.5 * rgb + 0.5 * heat)


def shown(margin, threshold):
    """Both numbers as text: two decimals, and more only while two different
    numbers would look the same (never "1.00 is below 1.00")."""
    digits = 2
    while (margin < threshold or margin > threshold) and f"{margin:.{digits}f}" == f"{threshold:.{digits}f}":
        digits += 1
    return f"{margin:.{digits}f}", f"{threshold:.{digits}f}"


def decide(margin, agree, threshold):
    """Verdict rule (PROVISIONAL until the team sets it): AUTO-REPORT only when the
    softmax margin reaches the validation threshold AND at least MIN_AGREE of the
    K neighbours have the predicted label. Otherwise DEFER TO CLINICIAN."""
    m, t = shown(margin, threshold)
    reasons = []
    if margin < threshold:
        reasons.append(f"the model's margin {m} is below the threshold {t} "
                       f"(picked on validation so that {TARGET_COVERAGE:.0%} of cases are answered)")
    if agree < MIN_AGREE:
        reasons.append(f"only {agree} of the {K} most similar training cases have the predicted label")
    if reasons:
        return "DEFER TO CLINICIAN", "Deferred because " + " and ".join(reasons) + "."
    return "AUTO-REPORT", (f"The margin {m} reaches the threshold {t} and {agree} "
                           f"of {K} similar training cases share the label. This is the model's own "
                           "rule, not a check that the answer is right.")


def world_sentence(meta):
    """The plan's sentence for every failure (out-of-world images)."""
    p = saved_probs(meta["stem"])
    acc = float((p["test_probs"].argmax(axis=1) == p["test_labels"].reshape(-1)).mean())
    return (f"The model was trained on 28×28 images of {p['test_probs'].shape[1]} classes "
            f"({meta['dataset']}). Inside that world it is about {acc:.0%} right on the test split; "
            "outside it (a photo, a blank square) it is guessing, because it has no "
            "\"none of these\" answer.")


# ---- Screen 1 ------------------------------------------------------------------

def predict(stem, image):
    """The website's predict(image), in the shape agreed for W.1: predicted label,
    confidence, the 5 retrieved training cases with their true labels, Grad-CAM,
    and the verdict (AUTO-REPORT or DEFER TO CLINICIAN) with the reason in words.
    image: uint8, 28x28 (gray) or 28x28x3 (colour)."""
    meta = find_model(stem)
    names = class_names(meta["dataset"])
    with LOCK:
        model, info = model_for(stem)                              # 1. trained model, CPU
        emb, probs = embed_and_probs(model, image[None], info)     # 2. embedding + softmax
        found = find_neighbours(index_for(stem), emb[0], k=K)      # 3. 5 nearest TRAINING cases
        cam = GradCAM(model, cam_layer(model))                     # 4. Grad-CAM, predicted class
        try:
            heat = cam.generate(to_tensor(image[None], info))
        finally:
            cam.close()
    pred = int(probs[0].argmax())
    margin = float(confidence_margin(probs)[0])                    # 5. confidence = softmax margin
    train = images(meta["dataset"])["train_images"]
    neighbours = [{"index": int(i), "label": names[int(label)], "agrees": int(label) == pred,
                   "distance": round(float(d), 3), "image": data_url(train[i])}
                  for i, label, d in zip(found["indices"][0], found["labels"][0],
                                         found["distances"][0])]
    agree = sum(n["agrees"] for n in neighbours)
    threshold = margin_threshold(stem)
    verdict, reason = decide(margin, agree, threshold)             # 6. verdict in words
    return {"label": names[pred], "confidence": round(margin, 3), "neighbours": neighbours,
            "agree": agree, "threshold": round(threshold, 3), "verdict": verdict,
            "reason": reason, "image": data_url(image), "gradcam": heat_url(image, heat),
            "world": world_sentence(meta)}


def predict_test(stem, i):
    """predict() on test image i, plus its true label."""
    meta = find_model(stem)
    data = images(meta["dataset"])
    if not 0 <= i < len(data["test_images"]):
        raise KeyError(f"test image {i} does not exist")
    answer = predict(stem, data["test_images"][i])
    answer["true_label"] = class_names(meta["dataset"])[int(data["test_labels"].reshape(-1)[i])]
    return answer


def read_upload(body, channels):
    """Any image file -> uint8 28x28 (gray for 1 channel, RGB for 3), like the
    MedMNIST images. A photo or a blank square is accepted on purpose."""
    if not body:
        raise ValueError("the upload is empty")
    if len(body) > MAX_UPLOAD:
        raise ValueError("the upload is larger than 10 MB")
    try:
        picture = Image.open(io.BytesIO(body)).convert("L" if channels == 1 else "RGB")
    except Exception as error:   # any broken or unknown file: one clear message
        raise ValueError(f"this file is not an image the site can read ({error})") from error
    return np.asarray(picture.resize((28, 28), Image.Resampling.BICUBIC), dtype=np.uint8)


# Picture kinds for the "is this a retina OCT scan?" check. OCT must stay FIRST:
# a tied vote goes to OCT (the rule measured on validation).
KINDS = {"octmnist": "Retina OCT", "pneumoniamnist": "Chest X-ray", "dermamnist": "Skin photo",
         "bloodmnist": "Blood cells", "pathmnist": "Colon tissue", "organamnist": "Abdomen CT",
         "breastmnist": "Breast ultrasound", "retinamnist": "Retina photo"}
PER_KIND = 2000   # reference pictures per kind: the first 2000 TRAINING images, file order


@functools.lru_cache(maxsize=1)
def kind_reference():
    """Grey 28x28 training pictures of every kind whose .npz is on this laptop.
    A missing file is skipped (the check gets weaker; gate4_check reports it).
    Not images(): its cache holds only 2 datasets and would drop octmnist."""
    pics, kinds, index = [], [], []
    for k, name in enumerate(KINDS):
        path = MEDMNIST_DIR / f"{name}.npz"
        if not path.exists():
            continue
        with np.load(path) as f:
            train = f["train_images"][:PER_KIND]
        grey = [np.asarray(Image.fromarray(p).convert("L")) for p in train]   # as read_upload(..., 1)
        pics += grey
        kinds += [k] * len(grey)
        index += range(len(grey))
    return np.stack(pics).reshape(len(pics), -1).astype(np.float32), np.array(kinds), np.array(index)


def picture_kind(image):
    """Is this upload a retina OCT scan? The K most similar reference pictures (raw grey
    pixels) vote on the kind. No training, no threshold. A one-colour picture is never OCT."""
    ref, kinds, index = kind_reference()
    d = np.sqrt(((ref - image.reshape(-1).astype(np.float32)) ** 2).sum(1)) / 255
    near = np.argsort(d)[:K]
    votes = np.bincount(kinds[near], minlength=len(KINDS))
    best, names = int(votes.argmax()), list(KINDS)
    flat = bool(image.min() == image.max())
    return {"oct": best == 0 and not flat, "flat": flat, "kind": KINDS[names[best]],
            "votes": int(votes[best]),
            "neighbours": [{"train_index": int(index[i]), "true_label": KINDS[names[kinds[i]]],
                            "distance": round(float(d[i]), 3),
                            "image": data_url(ref[i].reshape(28, 28))} for i in near]}


def predict_upload(stem, body):
    meta = find_model(stem)
    return predict(stem, read_upload(body, INFO[meta["dataset"]]["n_channels"]))


@functools.lru_cache(maxsize=4)
def cases(stem):
    """Thumbnail strip: the first STRIP test images in file order, plus the first
    test image (file order, never picked by hand) where at most 1 of the K
    neighbours shares the model's answer."""
    meta = find_model(stem)
    names = class_names(meta["dataset"])
    data = images(meta["dataset"])
    test, truth = data["test_images"], data["test_labels"].reshape(-1)
    with LOCK:
        model, info = model_for(stem)
        index = index_for(stem)
        emb, probs = embed_and_probs(model, test[:SEARCH], info)
        labels = find_neighbours(index, emb, k=K)["labels"]
    pred = probs.argmax(axis=1)
    agree = (labels == pred[:, None]).sum(axis=1)
    hits = np.flatnonzero(agree <= 1)
    strip = [{"index": i, "image": data_url(test[i]), "true": names[int(truth[i])]}
             for i in range(min(STRIP, len(test)))]
    disagree = None
    if len(hits):
        i = int(hits[0])
        disagree = {"index": i, "image": data_url(test[i]),
                    "note": f"test #{i}: the model says {names[int(pred[i])]}, but only "
                            f"{int(agree[i])} of the {K} most similar training cases agree "
                            "(the first such case in file order, not picked by hand)"}
    return {"strip": strip, "disagree": disagree,
            "no_disagree_note": f"No case among the first {len(emb)} test images where at most "
                                f"1 of the {K} neighbours agrees."}


# ---- Screen 2 ------------------------------------------------------------------

def triage(stem, n=TRIAGE_CASES, max_wait=DEFAULT_MAX_WAIT):
    """SYNTHETIC worklist simulation (src/triage.py). Real part: the model's softmax
    margins on the first n test images (file order). Simulated part: two cases
    arrive per step, one is read per step. Urgency = 1 - margin (unsure first)."""
    find_model(stem)
    margins = confidence_margin(saved_probs(stem)["test_probs"][:n])
    worklist = [Case(f"test #{i}", urgency_from_confidence(m), arrival=float(i // 2))
                for i, m in enumerate(margins)]
    out = {"n": len(worklist), "max_wait": max_wait, "urgent_threshold": URGENT_THRESHOLD}
    for name, served in (("fifo", simulate(worklist, mode="fifo")),
                         ("priority", simulate(worklist, mode="priority", ageing=True,
                                               max_wait=max_wait))):
        # In priority mode a case served after waiting >= max_wait was promoted
        # by the ageing rule (simulate() promotes before it serves each step).
        out[name] = {"order": [{"case": s.case.case_id, "position": s.position,
                                "urgency": round(s.case.urgency, 3),
                                "urgent": s.case.urgency >= URGENT_THRESHOLD,
                                "arrival": int(s.case.arrival), "served_at": int(s.served_at),
                                "wait": int(s.wait),
                                "aged": name == "priority" and s.wait >= max_wait}
                               for s in served],
                     "metrics": triage_metrics(served)}
    return out


# ---- Screen 3 ------------------------------------------------------------------

def benchmark():
    """Models down, datasets across, from DATA_DIR/results/metrics.csv (main grid:
    fraction 1, size 28). Rank 1 = best mean balanced accuracy inside a dataset;
    tied models share the average rank; a missing cell has no rank."""
    path = DATA_DIR / "results" / "metrics.csv"
    empty = {"metric": RANK_METRIC, "source": str(path), "models": [], "datasets": [], "cells": []}
    try:
        summary = summary_table(load_metrics(path))
    except (FileNotFoundError, ValueError) as error:
        return {**empty, "note": f"No results to show yet: {error}"}
    means = summary.pivot(index="model", columns="dataset", values=f"{RANK_METRIC}_mean")
    ranks = means.rank(axis=0, ascending=False, method="average")
    cells = [{"model": row["model"], "dataset": row["dataset"], "n_seeds": int(row["n_seeds"]),
              "mean": float(row[f"{RANK_METRIC}_mean"]), "std": float(row[f"{RANK_METRIC}_std"]),
              "rank": float(ranks.loc[row["model"], row["dataset"]])}
             for row in summary.to_dict("records")]
    return {**empty, "models": [str(m) for m in means.index],
            "datasets": [str(d) for d in means.columns], "cells": cells, "note": ""}


def confusion(model, dataset):
    """Confusion matrix of one grid cell from its saved test probabilities
    (<stem>_probs.npz, written by train.py), using the lowest seed available."""
    runs = [m for m in list_models() if m["model"] == model and m["dataset"] == dataset]
    if not runs:
        raise KeyError(f"no saved probabilities for {model} on {dataset}")
    meta = min(runs, key=lambda m: m["seed"])
    p = saved_probs(meta["stem"])
    n = p["test_probs"].shape[1]
    pred = p["test_probs"].argmax(axis=1)
    true = p["test_labels"].reshape(-1).astype(np.int64)
    matrix = np.bincount(true * n + pred, minlength=n * n).reshape(n, n)  # rows true, cols predicted
    return {"model": model, "dataset": dataset, "seed": meta["seed"],
            "classes": class_names(dataset), "matrix": matrix.tolist(),
            "accuracy": float((pred == true).mean())}


# ---- Small helpers ---------------------------------------------------------------

def clean(value):
    """JSON cannot hold NaN: turn every NaN into None (null), all the way down."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def clear_caches():
    for function in (images, model_for, saved_probs, index_for, cases, kind_reference):
        function.cache_clear()
