"""Gate 4 check: run the website offline on this laptop and call every screen once.

Run from Backend/ with Wi-Fi off:
    python -m app.gate4_check [--data FOLDER]
It blocks every network connection that leaves this computer, starts the site
on 127.0.0.1, calls each API once (with the Screen 1 model, app.STEM), stops
the site, and ends with GATE 4 CHECK PASSED, or a FAILED line and exit code 1.
The first call with a model also builds its retrieval cache, so running this
once before the demo warms the site up.
"""
import argparse
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import uvicorn

from app import FRONTEND, NOT_OCT, STEM, core, create_app

LOCAL = ("127.0.0.1", "::1", "localhost")
_connect = socket.socket.connect
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never a proxy


def local_only(sock, address):
    """Refuse any connection that leaves this computer: this proves 'offline'."""
    if isinstance(address, tuple) and address[0] not in LOCAL:
        raise OSError(f"blocked: network access to {address[0]}")
    return _connect(sock, address)


def call(base, path, data=None):
    headers = {"Content-Type": "application/json"} if data is not None else {}
    try:
        with OPENER.open(urllib.request.Request(base + path, data=data, headers=headers),
                         timeout=1800) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gate 4 offline check of the website")
    parser.add_argument("--data", default=str(core.BACKEND))
    args = parser.parse_args(argv)
    core.DATA_DIR = Path(args.data).resolve()
    socket.socket.connect = local_only
    failures = []

    def check(ok, text):
        print(("ok    " if ok else "FAIL  ") + text, flush=True)
        if not ok:
            failures.append(text)

    pages = " ".join(p.read_text(encoding="utf-8") for p in FRONTEND.glob("*.*"))
    check(not re.search(r"https?://", pages), "frontend/ loads nothing from the internet")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started and thread.is_alive():
        time.sleep(0.1)
    base = f"http://127.0.0.1:{port}"

    def predict(image_url):
        return call(base, "/api/predict", json.dumps({"image": image_url}).encode())

    try:
        status, body = call(base, "/")
        check(status == 200 and b"Second Opinion" in body, "home page")
        check(call(base, "/docs")[0] == 404, "API docs page is off (it would need the internet)")
        try:
            core.find_model(STEM)
            ready = (core.MEDMNIST_DIR / "octmnist.npz").exists()
        except KeyError:
            ready = False
        check(ready, f"the run {STEM} in {core.DATA_DIR / 'models'} and octmnist.npz")
        if ready:
            status, body = call(base, "/api/health")
            check(status == 200 and json.loads(body)["stub"] is False, "Screen 1 is not a stub")
            status, body = call(base, "/api/thumbnails")
            thumbs = json.loads(body) if status == 200 else []
            check(len(thumbs) == 10, "Screen 1 thumbnails")
            if thumbs:
                print("model:", STEM, "(the first use builds its retrieval cache; can take minutes)",
                      flush=True)
                status, body = predict(thumbs[0]["image"])
                result = json.loads(body) if status == 200 else {}
                check(len(result.get("neighbours", [])) == 5
                      and result.get("verdict") in ("AUTO-REPORT", "DEFER TO CLINICIAN")
                      and result.get("gradcam", "").startswith("data:image/")
                      and abs(sum(result.get("probs", {}).values()) - 1) <= 1e-3,
                      "Screen 1 predict: label, probabilities, 5 neighbours, Grad-CAM, verdict")
            missing = [k for k in core.KINDS if not (core.MEDMNIST_DIR / f"{k}.npz").exists()]
            check(not missing, f"reference pictures for the not-OCT check (missing: {missing})")
            status, body = predict(core.data_url(np.full((64, 64), 255, np.uint8)))
            check(status == 200 and json.loads(body)["label"] == NOT_OCT,
                  "Screen 1 upload (a blank square) is refused as not an OCT scan")
            check(predict("hello")[0] == 400, "Screen 1 refuses a file that is not a picture")
            check(call(base, "/api/triage")[0] == 200, "Screen 2 triage")
        status, body = call(base, "/api/metrics")
        check(status == 200 and bool(json.loads(body)["models"]), "Screen 3 grid")
        status, body = call(base, "/api/confusion?model=cnn_residual&dataset=octmnist")
        check(status == 200 and bool(json.loads(body).get("risk_coverage")),
              "Screen 3 confusion matrix and risk-coverage points")
        check(not torch.cuda.is_initialized(), "the GPU was not used")
    finally:
        server.should_exit = True
        thread.join(30)
    print("GATE 4 CHECK PASSED" if not failures else f"FAILED: {len(failures)} check(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
