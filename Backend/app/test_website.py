"""Offline self-check for the website. Plain asserts, no test framework.

Run it from the Backend/ folder:  python -m app.test_website
It prints "website self-check OK" or stops with an error. It needs no server and
no internet: any network call makes it fail.
"""
import base64
import io
import json
import socket
import tempfile
from pathlib import Path
from unittest.mock import patch

# 0. Block the network before anything else. Any connect() now raises an error.
def _no_network(*args, **kwargs):
    raise RuntimeError("network call attempted: the website must work offline")


socket.socket.connect = _no_network
socket.socket.connect_ex = _no_network

import numpy as np  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from PIL import Image  # noqa: E402

import app.main as main  # noqa: E402
from app.predict import (AUTO_REPORT, CLASSES, DEFER, MAX_BYTES, ImageTooBig,  # noqa: E402
                         decide_verdict, decode_image, predict)
from app.triage_stub import simulate  # noqa: E402
from src.utils import append_result  # noqa: E402

THIS_FILE = Path(__file__).resolve()
FRONTEND_DIR = THIS_FILE.parents[2] / "frontend"


def raises(error_type, func, *args):
    # Returns the error if func(*args) raises error_type, else None.
    try:
        func(*args)
    except error_type as e:
        return e
    return None


def png_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def b64_url(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


# ---- 0b. The network block really works ------------------------------------
s = socket.socket()
assert raises(RuntimeError, s.connect, ("127.0.0.1", 9)) is not None, "network block is not active"
s.close()

# ---- 1. predict() returns the whole contract --------------------------------
CONTRACT_KEYS = {"stub", "data_source", "label", "label_index", "confidence", "probs",
                 "neighbours", "gradcam", "verdict", "reason"}
verdicts_seen = set()
for seed in range(100):
    img = np.random.default_rng(seed).integers(0, 256, size=(28, 28), dtype=np.uint8)
    r = predict(img)
    assert set(r) == CONTRACT_KEYS, f"keys differ: {set(r) ^ CONTRACT_KEYS}"
    assert r["stub"] is True and r["data_source"] in ("octmnist.npz", "synthetic")
    assert len(r["neighbours"]) == 5, "need exactly 5 neighbours"
    for n in r["neighbours"]:
        assert set(n) == {"train_index", "true_label", "distance", "image"}
        assert n["true_label"] in CLASSES and n["image"].startswith("data:image/png;base64,")
    assert r["verdict"] in (AUTO_REPORT, DEFER) and r["reason"].strip()
    assert list(r["probs"]) == CLASSES and abs(sum(r["probs"].values()) - 1.0) < 1e-3
    assert r["label"] == max(r["probs"], key=r["probs"].get)
    assert r["label_index"] == CLASSES.index(r["label"]) and r["confidence"] == r["probs"][r["label"]]
    assert r["gradcam"] is None
    assert predict(img) == r, "same picture must give the same answer"
    verdicts_seen.add(r["verdict"])
assert verdicts_seen == {AUTO_REPORT, DEFER}, "the stub should show both verdicts"
assert raises(ValueError, predict, np.zeros((10, 10), np.uint8)) is not None

# ---- 2. decide_verdict: all three paths -------------------------------------
sure = {"CNV": 0.70, "DME": 0.15, "DRUSEN": 0.10, "NORMAL": 0.05}
unsure = {"CNV": 0.40, "DME": 0.35, "DRUSEN": 0.15, "NORMAL": 0.10}
v, why = decide_verdict(unsure, ["CNV"] * 5)
assert v == DEFER and "margin" in why, "low margin must defer"
v, why = decide_verdict(sure, ["CNV", "CNV", "DME", "DME", "NORMAL"])
assert v == DEFER and "2 of 5" in why, "disagreeing neighbours must defer"
v, why = decide_verdict(unsure, ["DME"] * 5)
assert v == DEFER and "margin" in why and "0 of 5" in why, "both rules fire: two sentences"
v, why = decide_verdict(sure, ["CNV"] * 4 + ["DME"])
assert v == AUTO_REPORT and "4 of 5" in why, "sure and agreeing must auto-report"
edge = {"CNV": 0.5, "DME": 0.3, "DRUSEN": 0.2, "NORMAL": 0.0}   # margin exactly 0.20
v, _ = decide_verdict(edge, ["CNV"] * 3 + ["DME"] * 2)          # exactly 3 of 5 agree
assert v == AUTO_REPORT, "exactly at both limits is allowed"

# ---- 3. decode_image --------------------------------------------------------
a = decode_image(png_url(Image.new("RGB", (300, 200), (200, 30, 30))))
assert a.shape == (28, 28) and a.dtype == np.uint8
b = decode_image(png_url(Image.new("L", (50, 50), 0)))
assert b.shape == (28, 28) and b.dtype == np.uint8 and b.max() == 0
for bad in (b64_url(b"garbage"), "hello", "data:image/png;base64,!!!!", None,
            "data:text/plain;base64,aGVsbG8=", "data:image/png,not-base64"):
    assert raises(ValueError, decode_image, bad) is not None, f"should reject {bad!r}"
assert raises(ImageTooBig, decode_image, "data:image/png;base64," + "A" * (MAX_BYTES * 2)) is not None
assert raises(ImageTooBig, decode_image, b64_url(b"\0" * (MAX_BYTES + 1))) is not None

# the web route turns those errors into HTTP 400 and 413
ok = main.predict_route({"image": png_url(Image.new("RGB", (64, 64), (10, 10, 10)))})
assert ok["input_image"].startswith("data:image/png;base64,") and ok["verdict"] in (AUTO_REPORT, DEFER)
assert ok["thresholds"] == {"margin": 0.2, "agreement": 3}
for payload, code in (({"image": "hello"}, 400), ({}, 400), ({"image": b64_url(b"\0" * (MAX_BYTES + 1))}, 413)):
    err = raises(HTTPException, main.predict_route, payload)
    assert err is not None and err.status_code == code, f"{payload!r} should give HTTP {code}"

# ---- 4. class names and order match the dataset package ---------------------
import medmnist  # noqa: E402

FULL_NAMES = {"CNV": "choroidal neovascularization", "DME": "diabetic macular edema",
              "DRUSEN": "drusen", "NORMAL": "normal"}
package_labels = medmnist.INFO["octmnist"]["label"]
assert len(package_labels) == len(CLASSES) == 4
assert [FULL_NAMES[c] for c in CLASSES] == [package_labels[str(i)] for i in range(4)], "class order differs"

# ---- 5. triage --------------------------------------------------------------
stream = ["NORMAL"] + ["CNV"] * 40            # one calm case, then a flood of urgent ones
aged = simulate(stream, age_limit=5)["summary"]
assert aged["promotions"] > 0, "with ageing, someone must be promoted"
assert aged["served_order_priority"].index(0) < aged["served_order_priority"].index(40), \
    "ageing must let the NORMAL case overtake the last CNV case"
frozen = simulate(stream, age_limit=10 ** 6)["summary"]
assert frozen["promotions"] == 0 and frozen["served_order_priority"][-1] == 0, "no ageing: NORMAL is last"
assert frozen["urgent_mean_pos_priority"] <= frozen["urgent_mean_pos_fifo"], "priority must help urgent cases"
for summary in (aged, frozen):
    assert summary["served_order_fifo"] == list(range(41)), "FIFO must serve in arrival order"
    assert sorted(summary["served_order_priority"]) == list(range(41)), "every case is read exactly once"
assert raises(ValueError, simulate, []) is not None
assert main.TRIAGE["stub"] is True and len(main.TRIAGE["params"]["labels"]) == 60

# ---- 6. metrics.csv reader --------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    missing = main.read_metrics(Path(tmp) / "nope.csv")
    assert missing["exists"] is False and missing["models"] == [] and missing["cells"] == {}

    csv_path = Path(tmp) / "metrics.csv"
    base = dict(fraction=1.0, size=28, epochs=1, best_epoch=1, acc=0.5, auc=0.5, macro_f1=0.5,
                balanced_acc=0.5, train_seconds=1.0, device="cpu")
    rows = [  # model, dataset, seed, macro_f1, acc
        ("a", "octmnist", 0, 0.8, 0.9), ("a", "octmnist", 1, 0.6, 0.7),
        ("a", "bloodmnist", 0, 0.5, 0.5), ("a", "bloodmnist", 1, 0.5, 0.5),
        ("b", "octmnist", 0, 0.4, 0.4), ("b", "octmnist", 1, 0.2, 0.2),
        ("b", "bloodmnist", 0, 0.9, 0.9), ("b", "bloodmnist", 1, 0.7, 0.7),
    ]
    for model, dataset, seed, f1, acc in rows:
        append_result({**base, "model": model, "dataset": dataset, "seed": seed, "macro_f1": f1, "acc": acc}, csv_path)
    # These must be left out: another fraction, another image size.
    append_result({**base, "model": "a", "dataset": "octmnist", "seed": 2, "fraction": 0.5, "macro_f1": 0.0}, csv_path)
    append_result({**base, "model": "a", "dataset": "octmnist", "seed": 3, "size": 64, "macro_f1": 0.0}, csv_path)

    got = main.read_metrics(csv_path)
    assert got["exists"] is True and got["models"] == ["a", "b"]
    assert got["datasets"] == ["octmnist", "bloodmnist"], "octmnist must come first"
    cell = got["cells"]["a"]["octmnist"]
    assert cell["n_seeds"] == 2 and abs(cell["macro_f1"] - 0.7) < 1e-9 and abs(cell["acc"] - 0.8) < 1e-9
    assert cell["scores"]["macro_f1"] == {"0": 0.8, "1": 0.6}
    assert cell["spread"]["macro_f1"] == 0.14142
    assert abs(got["cells"]["b"]["octmnist"]["macro_f1"] - 0.3) < 1e-9
    assert abs(got["cells"]["b"]["bloodmnist"]["macro_f1"] - 0.8) < 1e-9
    assert all(c["n_seeds"] == 2 for per_model in got["cells"].values() for c in per_model.values())

    # A seed that was run twice counts once; the later row wins.
    append_result({**base, "model": "a", "dataset": "octmnist", "seed": 0, "macro_f1": 1.0}, csv_path)
    again = main.read_metrics(csv_path)["cells"]["a"]["octmnist"]
    assert again["n_seeds"] == 2 and abs(again["macro_f1"] - 0.8) < 1e-9
    assert again["scores"]["macro_f1"] == {"0": 1.0, "1": 0.6}

    # Exercise both saved-data routes without writing to the study results folder.
    matrix = {"seed": 1, "classes": ["A", "B"], "matrix": [[3, 2], [2, 3]],
              "risk_coverage": [{"threshold": 0.2, "coverage": 0.8, "risk": 0.25}]}
    folder = Path(tmp) / "confusion"
    folder.mkdir()
    (folder / "a__octmnist.json").write_text(json.dumps(matrix), encoding="utf-8")
    with patch.object(main, "RESULTS_DIR", Path(tmp)), patch.object(main, "METRICS_CSV", csv_path):
        assert main.metrics()["cells"]["a"]["octmnist"] == again
        assert main.confusion("a", "octmnist") == matrix
        assert raises(HTTPException, main.confusion, "b", "octmnist").status_code == 404

    # A file with the wrong columns gives an error message, not a crash.
    bad_path = Path(tmp) / "bad.csv"
    bad_path.write_text("model,dataset\nx,y\n", encoding="utf-8")
    assert "error" in main.read_metrics(bad_path)

# ---- 7. routes, thumbnails, confusion safety, front-end files ---------------
paths = {r.path for r in main.app.routes}
for p in ("/api/health", "/api/thumbnails", "/api/predict", "/api/triage", "/api/metrics", "/api/confusion"):
    assert p in paths, f"missing route {p}"
assert main.health()["stub"] is True
thumbs = main.thumbnails()
assert len(thumbs) == 10 and [t["id"] for t in thumbs[-2:]] == ["blank", "noise"]
assert [t["true_label"] for t in thumbs[:8]] == [c for c in CLASSES for _ in range(2)]
assert all(t["image"].startswith("data:image/png;base64,") for t in thumbs)
for name in ("../secret", "a/b", "..", ""):
    err = raises(HTTPException, main.confusion, name, "octmnist")
    assert err is not None and err.status_code == 404, f"{name!r} must be refused"
assert raises(HTTPException, main.confusion, "nope", "nope").status_code == 404

index = FRONTEND_DIR / "index.html"
assert index.is_file(), "frontend/index.html is missing"
page = index.read_text(encoding="utf-8")
script = (FRONTEND_DIR / "app.js").read_text(encoding="utf-8")
assert "Research and teaching prototype. Not a diagnostic tool." in page
assert "STUB DATA: not a model output." in page
assert "Grad-CAM shows where the model's gradients are large. It is not proof of the model's reasoning." in script
assert ("The most similar training cases by the model's own features, with their true labels. "
        "They do not prove why the model answered.") in script
assert "http://" not in page + script and "https://" not in page + script, "no web addresses in the pages"
landing = FRONTEND_DIR / "landing.html"
assert landing.is_file(), "frontend/landing.html is missing"
lp = landing.read_text(encoding="utf-8")
assert "Research and teaching prototype. Not a diagnostic tool." in lp
assert "Claims we never make" in lp and "Limitations" in lp
assert "prefers-reduced-motion" in (FRONTEND_DIR / "style.css").read_text(encoding="utf-8")
for p in FRONTEND_DIR.glob("*"):
    if p.is_file():
        t = p.read_text(encoding="utf-8")
        assert "http://" not in t and "https://" not in t, f"web address in {p.name}"

# ---- 8. no overclaiming words anywhere in the website files -----------------
BANNED = ["diagnoses", "detects disease", "screens for", "better than a clinician",
          "ready for a clinic", "proves", "safety guarantee"]
files = [p for p in FRONTEND_DIR.glob("*") if p.is_file()]
files += [p for p in THIS_FILE.parent.glob("*.py") if p.resolve() != THIS_FILE]
assert len(files) >= 6, "scan found too few files (3 front-end + 3 python expected)"
for path in files:
    text = path.read_text(encoding="utf-8").lower()
    for phrase in BANNED:
        assert phrase not in text, f"banned phrase {phrase!r} in {path.name}"

print("website self-check OK")
