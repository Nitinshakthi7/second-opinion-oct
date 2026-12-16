"""Tests for the demo website (app/). CPU only, nothing downloaded, no GPU.

Run from Backend/:  python -m unittest discover -s tests -v
A fake data folder (one tiny random model, fake images, a small metrics.csv)
is built in a temp folder, so no real weights or datasets are needed.
"""
import io
import json
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import app                                                           # noqa: E402  (sets CPU only)
import torch                                                         # noqa: E402
import uvicorn                                                       # noqa: E402
from PIL import Image                                                # noqa: E402

from app import core                                                 # noqa: E402
from src.abstain import confidence_margin, validation_threshold      # noqa: E402
from src.gradcam import GradCAM                                      # noqa: E402
from src.models import REGISTRY, build_model                         # noqa: E402
from src.retrieval import find_neighbours                            # noqa: E402
from src.utils import append_result                                  # noqa: E402

STEM = "cnn_small_breastmnist_seed0_frac1_size28"
OCT_STEM = "cnn_small_octmnist_seed0_frac1_size28"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def png_bytes(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


def make_data(root):
    """A fake DATA_DIR and MedMNIST folder under root. Returns (data_dir, medmnist_dir)."""
    rng = np.random.default_rng(0)
    models = root / "data" / "models"
    models.mkdir(parents=True)
    torch.manual_seed(0)
    model = build_model("cnn_small", 1, 2)
    ckpt = {"state_dict": model.state_dict(), "model_name": "cnn_small", "dataset": "breastmnist",
            "seed": 0, "fraction": 1.0, "size": 28, "model_kwargs": {}, "variant": None,
            "best_epoch": 1, "in_channels": 1, "n_classes": 2, "mean": [0.33], "std": [0.2]}
    for stem in (STEM, STEM + "_dropout_on"):               # the ablation must not be listed
        torch.save(ckpt, models / f"{stem}.pth")
        np.savez(models / f"{stem}_probs.npz",
                 val_probs=rng.dirichlet([1, 1], 20), val_labels=rng.integers(0, 2, 20),
                 test_probs=rng.dirichlet([1, 1], 40), test_labels=rng.integers(0, 2, 40))
    torch.save(ckpt, models / "cnn_deep_breastmnist_seed0_frac1_size28.pth")  # no npz: unfinished
    medmnist = root / "medmnist"
    medmnist.mkdir()
    np.savez(medmnist / "breastmnist.npz",
             train_images=rng.integers(0, 256, (64, 28, 28), dtype=np.uint8),
             train_labels=rng.integers(0, 2, (64, 1)),
             test_images=rng.integers(0, 256, (40, 28, 28), dtype=np.uint8),
             test_labels=rng.integers(0, 2, (40, 1)))
    row = dict(dataset="breastmnist", seed=0, fraction=1.0, size=28, epochs=1, best_epoch=1,
               acc=0.5, auc=0.5, macro_f1=0.5, train_seconds=1.0, device="test", git_commit="test")
    metrics = root / "data" / "results" / "metrics.csv"
    append_result({**row, "model": "cnn_small", "balanced_acc": 0.8}, metrics)
    append_result({**row, "model": "cnn_deep", "balanced_acc": 0.6}, metrics)
    return root / "data", medmnist


def make_oct(root):
    """Add a fake 4-class OCTMNIST run and its images (the routes of Screens 1 and 2)."""
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    ckpt = {"state_dict": build_model("cnn_small", 1, 4).state_dict(), "model_name": "cnn_small",
            "dataset": "octmnist", "seed": 0, "fraction": 1.0, "size": 28, "model_kwargs": {},
            "variant": None, "best_epoch": 1, "in_channels": 1, "n_classes": 4,
            "mean": [0.19], "std": [0.2]}
    torch.save(ckpt, root / "data" / "models" / f"{OCT_STEM}.pth")
    np.savez(root / "data" / "models" / f"{OCT_STEM}_probs.npz",
             val_probs=rng.dirichlet([1] * 4, 20), val_labels=rng.integers(0, 4, 20),
             test_probs=rng.dirichlet([1] * 4, 40), test_labels=np.arange(40) % 4)
    np.savez(root / "medmnist" / "octmnist.npz",
             train_images=rng.integers(0, 256, (64, 28, 28), dtype=np.uint8),
             train_labels=rng.integers(0, 4, (64, 1)),
             test_images=rng.integers(0, 256, (40, 28, 28), dtype=np.uint8),
             test_labels=(np.arange(40) % 4).reshape(-1, 1))


class WebCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data, medmnist = make_data(self.root)
        self.cache = self.root / "cache"
        for name, value in (("DATA_DIR", self.data), ("MEDMNIST_DIR", medmnist),
                            ("CACHE_DIR", self.cache)):
            patcher = mock.patch.object(core, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        core.clear_caches()
        self.addCleanup(core.clear_caches)


class TestData(WebCase):
    def test_lists_only_finished_main_grid_runs(self):
        models = core.list_models()
        self.assertEqual([m["stem"] for m in models], [STEM])
        self.assertTrue(models[0]["images_here"])
        with self.assertRaises(KeyError):
            core.find_model("../secret")

    def test_empty_data_folder(self):
        with mock.patch.object(core, "DATA_DIR", self.root / "nothing"):
            self.assertEqual(core.list_models(), [])
            b = core.benchmark()
            self.assertEqual(b["cells"], [])
            self.assertIn("No results", b["note"])


class TestPredict(WebCase):
    def test_predict_has_the_final_shape(self):
        p = core.predict_test(STEM, 0)
        for key in ("label", "confidence", "neighbours", "verdict", "reason", "gradcam",
                    "image", "true_label", "world"):
            self.assertIn(key, p)
        self.assertEqual(len(p["neighbours"]), 5)
        self.assertIn(p["label"], core.class_names("breastmnist"))
        self.assertIn(p["verdict"], ("AUTO-REPORT", "DEFER TO CLINICIAN"))
        self.assertTrue(0.0 <= p["confidence"] <= 1.0)
        self.assertTrue(p["gradcam"].startswith("data:image/png;base64,"))
        self.assertEqual(p["agree"], sum(n["agrees"] for n in p["neighbours"]))
        with self.assertRaises(KeyError):
            core.predict_test(STEM, 40)

    def test_probabilities_match_a_plain_forward_pass(self):
        model, info = core.model_for(STEM)
        imgs = core.images("breastmnist")["test_images"][:5]
        _, probs = core.embed_and_probs(model, imgs, info)
        with torch.no_grad():
            direct = torch.softmax(model(core.to_tensor(imgs, info)), dim=1).numpy()
        np.testing.assert_allclose(probs, direct, atol=1e-5)

    def test_a_training_image_finds_itself_first(self):
        train = core.images("breastmnist")["train_images"]
        first = core.predict(STEM, train[7])["neighbours"][0]
        self.assertEqual(first["index"], 7)
        self.assertAlmostEqual(first["distance"], 0.0, places=3)

    def test_cache_is_written_only_in_the_cache_folder(self):
        def snapshot():
            return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns)
                          for p in self.data.rglob("*"))
        before = snapshot()
        core.predict_test(STEM, 0)
        core.clear_caches()
        core.predict_test(STEM, 1)            # the second time reads the cache
        self.assertEqual(snapshot(), before)  # the data folder is only read
        self.assertEqual(len(list(self.cache.glob("*.npy"))), 1)

    def test_verdict_rule_and_validation_threshold(self):
        self.assertEqual(core.decide(0.9, 5, 0.5)[0], "AUTO-REPORT")
        verdict, reason = core.decide(0.1, 5, 0.5)
        self.assertEqual(verdict, "DEFER TO CLINICIAN")
        self.assertIn("below the threshold", reason)
        verdict, reason = core.decide(0.9, 1, 0.5)
        self.assertEqual(verdict, "DEFER TO CLINICIAN")
        self.assertIn("only 1 of the 5", reason)
        with np.load(self.data / "models" / f"{STEM}_probs.npz") as f:
            expected = validation_threshold(confidence_margin(f["val_probs"]),
                                            core.TARGET_COVERAGE)
        self.assertEqual(core.margin_threshold(STEM), expected)

    def test_reason_never_shows_two_equal_numbers(self):
        for margin, threshold in ((0.9977, 0.99973), (0.996, 0.999), (0.9999999, 1.0),
                                  (float(np.nextafter(0.5, 0)), 0.5)):
            reason = core.decide(margin, 5, threshold)[1]
            left, right = re.search(r"margin ([\d.]+) is below the threshold ([\d.]+)", reason).groups()
            self.assertNotEqual(left, right, reason)
        self.assertIn("margin 0.10 is below the threshold 0.50", core.decide(0.1, 5, 0.5)[1])
        self.assertIn("margin 1.00 reaches the threshold 1.00", core.decide(1.0, 5, 1.0)[1])

    def test_upload_accepts_any_image(self):
        photo = np.random.default_rng(1).integers(0, 256, (200, 300, 3), dtype=np.uint8)
        self.assertEqual(core.read_upload(png_bytes(photo), 1).shape, (28, 28))
        self.assertEqual(core.read_upload(png_bytes(photo), 3).shape, (28, 28, 3))
        p = core.predict_upload(STEM, png_bytes(np.full((50, 50), 255, np.uint8)))  # blank square
        self.assertIn(p["verdict"], ("AUTO-REPORT", "DEFER TO CLINICIAN"))
        self.assertNotIn("true_label", p)
        for bad in (b"", b"not an image"):
            with self.assertRaises(ValueError):
                core.read_upload(bad, 1)

    def test_picture_kind_vote_and_missing_files(self):
        ref, kinds, _ = core.kind_reference()              # only breastmnist.npz is here
        self.assertEqual((len(ref), set(kinds.tolist())), (64, {list(core.KINDS).index("breastmnist")}))
        hand = (np.repeat(np.array([10, 240], np.float32), 5)[:, None] * np.ones(784, np.float32),
                np.repeat([1, 0], 5), np.arange(10))       # 5 dark chest X-rays, 5 bright OCT scans
        ramp = (np.arange(784) % 16).reshape(28, 28)       # makes a picture not flat
        with mock.patch.object(core, "kind_reference", lambda: hand):
            dark = core.picture_kind(ramp.astype(np.uint8))
            self.assertEqual((dark["oct"], dark["kind"], dark["votes"]), (False, "Chest X-ray", 5))
            self.assertTrue(core.picture_kind((232 + ramp).astype(np.uint8))["oct"])
            flat = core.picture_kind(np.full((28, 28), 240, np.uint8))
            self.assertEqual((flat["oct"], flat["flat"]), (False, True))

    def test_disagreement_example_comes_from_the_data(self):
        c = core.cases(STEM)
        self.assertEqual(len(c["strip"]), core.STRIP)
        model, info = core.model_for(STEM)
        emb, probs = core.embed_and_probs(model, core.images("breastmnist")["test_images"], info)
        labels = find_neighbours(core.index_for(STEM), emb, k=5)["labels"]
        hits = np.flatnonzero((labels == probs.argmax(axis=1)[:, None]).sum(axis=1) <= 1)
        expected = int(hits[0]) if len(hits) else None       # the FIRST one in file order
        self.assertEqual(c["disagree"]["index"] if c["disagree"] else None, expected)


class TestGradCAMLayer(unittest.TestCase):
    def test_every_registry_model(self):
        for name in REGISTRY:
            with self.subTest(model=name):
                model = build_model(name, 1, 3).eval()
                cam = GradCAM(model, core.cam_layer(model))
                try:
                    heat = cam.generate(torch.randn(1, 1, 28, 28))
                finally:
                    cam.close()
                self.assertEqual(heat.shape, (28, 28))
                self.assertTrue(np.isfinite(heat).all())


class TestScreens(WebCase):
    def test_triage_shows_the_ageing_rule(self):
        t = core.triage(STEM)
        fifo, prio = t["fifo"]["order"], t["priority"]["order"]
        self.assertEqual([s["case"] for s in fifo], [f"test #{i}" for i in range(30)])
        self.assertFalse(any(s["aged"] for s in fifo))
        self.assertTrue(any(s["aged"] for s in prio))      # two arrive per step: a backlog builds
        for s in prio:
            self.assertEqual(s["aged"], s["wait"] >= t["max_wait"])
        self.assertIn("mean_position_of_urgent", t["priority"]["metrics"])

    def test_benchmark_ranks_and_confusion(self):
        b = core.clean(core.benchmark())
        self.assertEqual({c["model"]: c["rank"] for c in b["cells"]},
                         {"cnn_small": 1.0, "cnn_deep": 2.0})
        self.assertIsNone(b["cells"][0]["std"])             # one seed: no std (NaN -> null)
        m = core.confusion("cnn_small", "breastmnist")
        self.assertEqual(np.array(m["matrix"]).shape, (2, 2))
        self.assertEqual(np.array(m["matrix"]).sum(), 40)
        self.assertEqual(m["seed"], 0)
        with self.assertRaises(KeyError):
            core.confusion("cnn_deep", "breastmnist")       # its run has no saved probabilities

    def test_clean_turns_nan_into_null(self):
        cleaned = core.clean({"a": [float("nan"), 1.0], "b": {"c": np.float64("nan")}})
        self.assertEqual(cleaned, {"a": [None, 1.0], "b": {"c": None}})
        json.dumps(cleaned, allow_nan=False)


class TestServer(WebCase):
    def setUp(self):
        super().setUp()
        make_oct(self.root)
        patcher = mock.patch.object(app, "STEM", OCT_STEM)
        patcher.start()
        self.addCleanup(patcher.stop)
        kinds = mock.patch.object(core, "KINDS", {"octmnist": "Retina OCT"})   # fake pictures are noise
        kinds.start()
        self.addCleanup(kinds.stop)

    def test_endpoints_over_http(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app.create_app(), host="127.0.0.1", port=port,
                                               log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(setattr, server, "should_exit", True)
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        base = f"http://127.0.0.1:{port}"

        def call(path, data=None):
            headers = {"Content-Type": "application/json"} if data is not None else {}
            try:
                with OPENER.open(urllib.request.Request(base + path, data=data, headers=headers),
                                 timeout=60) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as error:
                return error.code, error.read()

        def get(path):
            status, body = call(path)
            self.assertEqual(status, 200, path)
            return json.loads(body)

        def predict(image):
            return call("/api/predict", json.dumps({"image": image}).encode())

        status, body = call("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Second Opinion", body)
        for path in ("/app.js", "/landing.html"):
            self.assertEqual(call(path)[0], 200, path)
        for path in ("/docs", "/redoc", "/openapi.json"):
            self.assertEqual(call(path)[0], 404, path)

        self.assertIs(get("/api/health")["stub"], False)
        thumbs = get("/api/thumbnails")
        self.assertEqual(len(thumbs), 10)
        status, body = predict(thumbs[0]["image"])
        self.assertEqual(status, 200)
        p = json.loads(body)
        self.assertEqual(set(p), {"stub", "data_source", "label", "confidence", "probs", "neighbours",
                                  "gradcam", "input_image", "verdict", "reason", "thresholds"})
        self.assertEqual(p["label"], max(p["probs"], key=p["probs"].get))
        self.assertEqual(p["confidence"], max(p["probs"].values()))
        self.assertEqual(len(p["neighbours"]), 5)
        for n in p["neighbours"]:
            self.assertEqual(set(n), {"train_index", "true_label", "distance", "image"})
        for bad in ("hello", "data:image/png;base64,not base64!", "data:image/png;base64,aGVsbG8="):
            self.assertEqual(predict(bad)[0], 400, bad)

        status, body = predict(core.data_url(np.full((64, 64), 255, np.uint8)))
        p = json.loads(body)
        self.assertEqual((status, p["label"], p["verdict"]), (200, app.NOT_OCT, "DEFER TO CLINICIAN"))
        self.assertEqual(set(p), {"stub", "data_source", "label", "confidence", "probs", "neighbours",
                                  "gradcam", "input_image", "verdict", "reason", "thresholds"})
        self.assertEqual(set(p["probs"].values()), {0.0})
        self.assertIsNone(p["gradcam"]); self.assertIsNone(p["thresholds"]); self.assertIsNone(p["confidence"])
        self.assertEqual(len(p["neighbours"]), 5)
        self.assertIn("one flat colour", p["reason"])

        tri = get("/api/triage")
        p, n = tri["params"], len(tri["params"]["labels"])
        self.assertIs(tri["stub"], False)
        self.assertTrue(n)

        def rank(ids, t):   # aged first (oldest first), then most urgent, then arrival
            return sorted(ids, key=lambda i: (0, i) if t - t % 2 - i >= p["age_limit"]
                          else (1, -p["urgency_values"][i], i))
        for lane in ("served_fifo", "served_priority"):   # every case is read exactly once per queue
            self.assertEqual(sorted(s[lane] for s in tri["steps"] if s[lane] is not None), list(range(n)))
        for s in tri["steps"]:
            ids = [q["id"] for q in s["priority"]]
            self.assertEqual(ids, rank(ids, s["t"]))
            if s["served_priority"] is not None:   # src/triage.py served the top of the shown order
                self.assertEqual(rank(ids + [s["served_priority"]], s["t"])[0], s["served_priority"])
        self.assertTrue(get("/api/metrics")["cells"])
        m = get("/api/confusion?model=cnn_small&dataset=breastmnist")
        self.assertEqual(len(m["risk_coverage"]), 20)
        self.assertEqual(call("/api/confusion?model=nope&dataset=breastmnist")[0], 404)


if __name__ == "__main__":
    unittest.main()
