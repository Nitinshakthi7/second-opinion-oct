"""Gate 4 check: run the website offline on this laptop and call every screen once.

Run from Backend/ with Wi-Fi off:
    python -m app.gate4_check [--data FOLDER] [--stem RUN]
It blocks every network connection that leaves this computer, starts the site
on 127.0.0.1, calls each API once (with --stem, or the first usable run), stops
the site, and ends with GATE 4 CHECK PASSED, or a FAILED line and exit code 1.
The first call with a model also builds its retrieval cache, so running this
once before the demo warms the site up.
"""
import argparse
import io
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
from PIL import Image

from app import FRONTEND, core, create_app

LOCAL = ("127.0.0.1", "::1", "localhost")
_connect = socket.socket.connect
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never a proxy


def local_only(sock, address):
    """Refuse any connection that leaves this computer: this proves 'offline'."""
    if isinstance(address, tuple) and address[0] not in LOCAL:
        raise OSError(f"blocked: network access to {address[0]}")
    return _connect(sock, address)


def call(base, path, data=None):
    try:
        with OPENER.open(urllib.request.Request(base + path, data=data), timeout=1800) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gate 4 offline check of the website")
    parser.add_argument("--data", default=str(core.BACKEND))
    parser.add_argument("--stem", default=None, help="run to test (default: the first usable one)")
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
    try:
        status, body = call(base, "/")
        check(status == 200 and b"Second Opinion" in body, "home page")
        check(call(base, "/docs")[0] == 404, "API docs page is off (it would need the internet)")
        status, body = call(base, "/api/models")
        models = json.loads(body)["models"] if status == 200 else []
        usable = [m for m in models if m["images_here"] and args.stem in (None, m["stem"])]
        check(bool(usable), f"a finished run with local images in {core.DATA_DIR / 'models'}")
        if usable:
            stem = usable[0]["stem"]
            print("model:", stem, "(the first use builds its retrieval cache; can take minutes)",
                  flush=True)
            check(call(base, f"/api/cases?stem={stem}")[0] == 200,
                  "Screen 1 thumbnails and the disagreement example")
            status, body = call(base, f"/api/predict?stem={stem}&test=0")
            result = json.loads(body) if status == 200 else {}
            check(len(result.get("neighbours", [])) == 5
                  and result.get("verdict") in ("AUTO-REPORT", "DEFER TO CLINICIAN"),
                  "Screen 1 predict: label, 5 neighbours, Grad-CAM, verdict")
            blank = io.BytesIO()
            Image.fromarray(np.full((64, 64), 255, np.uint8)).save(blank, format="PNG")
            check(call(base, f"/api/predict?stem={stem}", blank.getvalue())[0] == 200,
                  "Screen 1 upload (a blank square)")
            check(call(base, f"/api/triage?stem={stem}")[0] == 200, "Screen 2 triage")
        status, body = call(base, "/api/benchmark")
        check(status == 200, "Screen 3 grid")
        cells = json.loads(body)["cells"] if status == 200 else []
        listed = {(m["model"], m["dataset"]) for m in models}
        with_matrix = [c for c in cells if (c["model"], c["dataset"]) in listed]
        if with_matrix:
            c = with_matrix[0]
            check(call(base, f"/api/confusion?model={c['model']}&dataset={c['dataset']}")[0] == 200,
                  "Screen 3 confusion matrix")
        check(not torch.cuda.is_initialized(), "the GPU was not used")
    finally:
        server.should_exit = True
        thread.join(30)
    print("GATE 4 CHECK PASSED" if not failures else f"FAILED: {len(failures)} check(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
