"""Tests for the control window (src/control.py). CPU only, no training.

Run from Backend/:  python -m unittest discover -s tests -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import tkinter as tk                                                   # noqa: E402

import torch                                                           # noqa: E402

import src.control as control                                          # noqa: E402
import src.train as engine                                             # noqa: E402
from src.run_grid import grid_cells                                    # noqa: E402
from src.utils import append_result                                    # noqa: E402

ROW = dict(model="cnn_small", dataset="breastmnist", seed=0, fraction=1.0, size=28,
           epochs=1, best_epoch=1, acc=0.5, auc=0.5, macro_f1=0.5, balanced_acc=0.5,
           train_seconds=1.0, timestamp="2026-01-01T00:00:00", git_commit="test",
           device="test")


def quiet(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args, **kwargs)
    return result, out.getvalue()


class TestStatus(unittest.TestCase):
    def test_status_follows_worker_lines(self):
        s = control.new_status()
        control.update_status(s, "device: NVIDIA GeForce RTX 3050 (rows say RTX3050-laptop)", 0)
        control.update_status(s, "[2/108] run  resnet18 octmnist seed 1 frac 1.0 size 28", 0)
        control.update_status(s, "[resnet18 octmnist s1] epoch 19/100 lr 1e-03 "
                                 "loss 0.5000 val_acc 0.7000 *", 90)
        control.update_status(s, "[resnet18 octmnist s1] epoch 20/100 lr 1e-03 "
                                 "loss 0.4000 val_acc 0.6500", 180)
        self.assertEqual(s["device"], "NVIDIA GeForce RTX 3050 (rows say RTX3050-laptop)")
        self.assertEqual(s["run"], "resnet18 octmnist seed 1")
        self.assertEqual((s["epoch"], s["max_epoch"], s["best_epoch"]), (20, 100, 19))
        self.assertEqual((s["lr"], s["val_acc"], s["sec_per_epoch"]), ("1e-03", "0.6500", 90))
        self.assertEqual(s["no_gain"], 0)          # not counted before the first lr drop
        eta = control.eta_text(s, 3)
        self.assertIn("this run at most 2.0 h", eta)     # 80 epochs x 90 s
        self.assertIn("grid about 7 h", eta)             # + 2 runs x 100 x 90 s
        # a resumed run after the first lr drop
        control.update_status(s, "[1/108] run  cnn_small octmnist seed 0 frac 1.0 size 28", 1000)
        control.update_status(s, "[cnn_small octmnist s0] resuming after epoch 57 "
                                 "(best epoch 52)", 1001)
        control.update_status(s, "[cnn_small octmnist s0] epoch 58/100 lr 1e-04 "
                                 "loss 0.1000 val_acc 0.9000", 1016)
        self.assertEqual((s["run"], s["epoch"], s["best_epoch"], s["no_gain"]),
                         ("cnn_small octmnist seed 0", 58, 52, 6))
        control.update_status(s, "[cnn_small octmnist s0] paused after epoch 58: "
                                 "start again to continue", 1017)
        self.assertTrue(s["state"].startswith("paused"))

    def test_count_done_reads_the_results_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics = Path(tmp) / "metrics.csv"
            with mock.patch.object(engine, "METRICS_CSV", metrics), \
                    mock.patch.object(engine, "ABLATIONS_CSV", Path(tmp) / "ablations.csv"):
                cells = grid_cells(["cnn_small"], ["breastmnist"], seeds=[0, 1])
                self.assertEqual(control.count_done(cells), 0)
                append_result(ROW, metrics)
                self.assertEqual(control.count_done(cells), 1)


class TestWorker(unittest.TestCase):
    def test_refuses_cpu_unless_allowed(self):
        cpu = (torch.device("cpu"), "RTX3050-laptop")
        with mock.patch.object(control, "get_device", return_value=cpu), \
                mock.patch.object(control, "load_config", return_value=([], None)), \
                mock.patch.object(control, "run_grid") as grid, \
                mock.patch.dict(os.environ, {"DEVICE_LABEL": "RTX3050-laptop"}):
            code, text = quiet(control.worker, "grid.json")
            self.assertEqual(code, 3)
            self.assertIn("device: CPU", text)
            self.assertIn("refused: no GPU visible", text)
            grid.assert_not_called()
            grid.side_effect = engine.Paused(1)        # a pause ends the worker cleanly
            code, _ = quiet(control.worker, "grid.json", allow_cpu=True)
            self.assertEqual(code, 0)
            grid.assert_called_once()
            self.assertNotIn("DEVICE_LABEL", os.environ)   # a CPU row says cpu


class TestWindow(unittest.TestCase):
    def test_window_builds_without_mainloop(self):
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("no display")
        try:
            window = control.Window(root, Path(tempfile.gettempdir()) / "no_such_grid.json")
            root.update()
            self.assertIn("cannot read grid file", window.status["state"])
            self.assertEqual(str(window.start_button["state"]), "normal")
            self.assertEqual(str(window.pause_button["state"]), "disabled")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
