"""The one function the website calls: predict(image).

Everyone reads this before the mock viva.
STUB parts are marked  # STUB  and are replaced on Days 6-7 by the real model,
neighbour search, Grad-CAM and abstention code. Until then every number made
here is fake, and the answer carries  "stub": true.

The shape of the answer (the "contract") stays the same after the stub goes.

Run the self-check from the Backend/ folder:  python -m app.test_website
"""
import base64
import binascii
import hashlib
import io

import numpy as np
from PIL import Image

# Same names and same order as src/evaluate.py (index 0 to 3).
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]

AUTO_REPORT = "AUTO-REPORT"
DEFER = "DEFER TO CLINICIAN"

K = 5                      # how many similar training cases we show
MIN_AGREE = 3              # at least this many of the K must share the label
MARGIN_THRESHOLD = 0.20    # STUB: Days 6-7 use the value abstain.py picks on validation
MAX_BYTES = 5 * 1024 * 1024  # biggest upload we accept (5 MB)


class ImageTooBig(ValueError):
    """The upload is larger than MAX_BYTES (the web layer turns this into HTTP 413)."""


# ---- Image helpers ---------------------------------------------------------
def decode_image(data_url):
    """Turn a data URL ("data:image/png;base64,...") into a uint8 (28, 28) array.

    Steps: check the size, decode the picture, make it grey, shrink to 28x28.
    Anything that is not a picture raises ValueError.
    """
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ValueError("not an image data URL")
    head, sep, payload = data_url.partition(";base64,")
    if not sep:
        raise ValueError("data URL is not base64")
    if len(payload) > MAX_BYTES * 4 // 3 + 8:   # base64 is about 4/3 bigger
        raise ImageTooBig("image is larger than 5 MB")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("bad base64 data")
    if len(raw) > MAX_BYTES:
        raise ImageTooBig("image is larger than 5 MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:  # PIL raises several kinds of error for a bad file
        raise ValueError("could not read the image")
    img = img.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def array_to_data_url(arr):
    """Turn a uint8 2-D array into a PNG data URL (for the browser)."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---- Picture pool for the neighbours --------------------------------------
# main.py loads the OCTMNIST train split and hands it over with set_pool().
# If nobody does, we use 40 fake grey pictures so everything still runs offline.
_pool = None


def synthetic_pool():
    """40 fake grey images, labels 0,1,2,3,0,1,2,3,... (always the same).

    The first 8 are the fallback thumbnails. 10 per class is enough for
    3 of 5 neighbours to agree, so both verdicts can show up.
    """
    rng = np.random.default_rng(0)
    images = rng.integers(60, 200, size=(40, 28, 28), dtype=np.uint8)
    labels = np.arange(40) % 4
    return images, labels, "synthetic"


def set_pool(images, labels, source):
    """Give predict() the train images (N,28,28 uint8), labels (N,) and a source name."""
    global _pool
    _pool = (images, np.asarray(labels).reshape(-1), source)


def _get_pool():
    global _pool
    if _pool is None:
        _pool = synthetic_pool()
    return _pool


# ---- The verdict rule ------------------------------------------------------
def decide_verdict(probs, neighbour_labels):
    """Return (verdict, reason).

    DEFER TO CLINICIAN if the gap between the top two classes is below
    MARGIN_THRESHOLD, or if fewer than MIN_AGREE neighbours share the top label.
    Every rule that fires adds one sentence to the reason.
    """
    ranked = sorted(probs, key=probs.get, reverse=True)
    top = ranked[0]
    margin = round(probs[top] - probs[ranked[1]], 4)
    agree = sum(1 for lab in neighbour_labels if lab == top)
    total = len(neighbour_labels)

    reasons = []
    if margin < MARGIN_THRESHOLD:
        reasons.append(
            f"The margin {margin:.2f} between the top two classes is below {MARGIN_THRESHOLD:.2f}."
        )
    if agree < MIN_AGREE:
        reasons.append(
            f"Only {agree} of {total} similar training cases are also {top}; "
            f"at least {MIN_AGREE} are needed."
        )
    if reasons:
        return DEFER, " ".join(reasons)
    return AUTO_REPORT, (
        f"The margin {margin:.2f} is at least {MARGIN_THRESHOLD:.2f} and "
        f"{agree} of {total} similar training cases are also {top}."
    )


# ---- predict() -------------------------------------------------------------
def predict(image):
    """image: uint8 array of shape (28, 28). Returns the dict described in the plan."""
    if not (isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.shape == (28, 28)):
        raise ValueError("image must be a uint8 array of shape (28, 28)")
    pool_images, pool_labels, source = _get_pool()

    # STUB: seed a random generator from the picture itself, so the same
    # picture always gets the same fake answer.
    seed = int.from_bytes(hashlib.sha256(image.tobytes()).digest()[:8], "big")
    rng = np.random.default_rng(seed)

    # STUB: fake class probabilities (a softmax over 4 random numbers).
    logits = rng.normal(0.0, 1.5, len(CLASSES))
    p = np.exp(logits - logits.max())
    p = p / p.sum()
    probs = {c: round(float(v), 4) for c, v in zip(CLASSES, p)}
    label = max(probs, key=probs.get)
    label_index = CLASSES.index(label)

    # STUB: fake neighbours. About 70% come from the predicted class, so both
    # verdicts show up. Days 6-7: real retrieval (PCA, then VP-tree, k=5).
    same = np.flatnonzero(pool_labels == label_index)
    other = np.flatnonzero(pool_labels != label_index)
    n_same = min(int(rng.binomial(K, 0.7)), len(same))
    n_same = min(max(n_same, K - len(other)), K)   # top up if too few "other"
    picks = np.concatenate([
        rng.choice(same, n_same, replace=False),
        rng.choice(other, K - n_same, replace=False),
    ])
    rng.shuffle(picks)
    distances = np.sort(rng.uniform(1.0, 6.0, K)).round(2)
    neighbours = [
        {
            "train_index": int(i),
            "true_label": CLASSES[int(pool_labels[i])],
            "distance": float(d),
            "image": array_to_data_url(pool_images[i]),
        }
        for i, d in zip(picks, distances)
    ]

    verdict, reason = decide_verdict(probs, [n["true_label"] for n in neighbours])
    return {
        "stub": True,
        "data_source": source,
        "label": label,
        "label_index": label_index,
        "confidence": probs[label],
        "probs": probs,
        "neighbours": neighbours,
        "gradcam": None,   # STUB: Days 6-7 put a PNG data URL here
        "verdict": verdict,
        "reason": reason,
    }
