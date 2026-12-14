"""Tests for Baton 4: train(), the grid runner and the timing job.

Everything here is offline and fast: the data loaders are replaced by tiny
loaders of random tensors (16 images, labels as a (16, 1) uint8 column, like
MedMNIST), every output file goes to a temp folder, and any attempt to
download a dataset fails the test.

Run from Backend/:  python -m unittest discover -s tests -v
"""
import contextlib
import csv
import io
import json
import math
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
from sklearn.metrics import roc_auc_score                             # noqa: E402
from torch import nn                                                  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset                # noqa: E402

import src.run_grid as grid_module                                    # noqa: E402
import src.time_epochs as timing_module                               # noqa: E402
import src.train as engine                                            # noqa: E402
from src.ablations import ablation_runs, to_run_grid_cells            # noqa: E402
from src.datasets import DATASETS                                     # noqa: E402
from src.models import build_model                                    # noqa: E402
from src.utils import METRICS_HEADER, append_result                   # noqa: E402


def tiny_loader(seed, shuffle=False):
    """16 random 1x28x28 images; labels alternate 0/1 as a (16, 1) uint8 column."""
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(16, 1, 28, 28, generator=generator)
    labels = (torch.arange(16) % 2).to(torch.uint8).reshape(16, 1)
    return DataLoader(TensorDataset(images, labels), batch_size=8, shuffle=shuffle)


def make_row(model, dataset, seed, fraction=1.0, size=28):
    """A complete metrics row (used by tests that fake train())."""
    return dict(model=model, dataset=dataset, seed=seed, fraction=fraction,
                size=size, epochs=1, best_epoch=1, acc=0.5, auc=0.5,
                macro_f1=0.5, balanced_acc=0.5, train_seconds=1.0,
                timestamp="2026-01-01T00:00:00", git_commit="test", device="test")


def quiet(function, *args, **kwargs):
    """Call function with stdout and stderr hidden. Returns (result, stdout text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        result = function(*args, **kwargs)
    return result, out.getvalue()


class TestMetrics(unittest.TestCase):
    def test_metrics_binary_known_values(self):
        # class-1 scores .1 .8 .4 .9 -> predictions 0 1 0 1 -> 2 of 4 right.
        # AUC = 3 of 4 (positive, negative) pairs ordered correctly = 0.75.
        labels = np.array([0, 0, 1, 1])
        class1 = np.array([0.1, 0.8, 0.4, 0.9])
        probs = np.stack([1 - class1, class1], axis=1)
        m = engine._metrics(labels, probs, 2)
        self.assertAlmostEqual(m["acc"], 0.5)
        self.assertAlmostEqual(m["auc"], 0.75)
        self.assertAlmostEqual(m["macro_f1"], 0.5)
        self.assertAlmostEqual(m["balanced_acc"], 0.5)

    def test_metrics_multiclass_auc_is_macro_ovr(self):
        rng = np.random.default_rng(0)
        labels = np.array([0, 1, 2, 3] * 10)
        raw = rng.random((40, 4))
        probs = raw / raw.sum(axis=1, keepdims=True)
        expected = roc_auc_score(labels, probs, multi_class="ovr",
                                 average="macro", labels=[0, 1, 2, 3])
        self.assertAlmostEqual(engine._metrics(labels, probs, 4)["auc"], expected)

    def test_metrics_absent_class_gives_nan_auc(self):
        # Class 3 never appears in the labels: AUC is undefined -> nan, no crash.
        rng = np.random.default_rng(1)
        labels = np.array([0, 1, 2] * 13 + [0])
        raw = rng.random((40, 4))
        probs = raw / raw.sum(axis=1, keepdims=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m, _ = quiet(engine._metrics, labels, probs, 4)
        self.assertTrue(math.isnan(m["auc"]))
        self.assertFalse(math.isnan(m["acc"]))
        # the binary case with one class only behaves the same way
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m2, _ = quiet(engine._metrics, np.zeros(4, dtype=int),
                          np.full((4, 2), 0.5), 2)
        self.assertTrue(math.isnan(m2["auc"]))


class TrainCase(unittest.TestCase):
    """Base class: all output in a temp folder, tiny loaders, no network."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.metrics_csv = self.tmp / "metrics.csv"
        self.ablations_csv = self.tmp / "ablations.csv"
        self.models_dir = self.tmp / "models"
        self.train_loader = tiny_loader(1, shuffle=True)
        self.val_loader = tiny_loader(2)
        self.test_loader = tiny_loader(3)

        self.start_patch(mock.patch.object(engine, "METRICS_CSV", self.metrics_csv))
        self.start_patch(mock.patch.object(engine, "ABLATIONS_CSV", self.ablations_csv))
        self.start_patch(mock.patch.object(engine, "MODELS_DIR", self.models_dir))
        self.get_loaders = self.start_patch(mock.patch.object(
            engine, "get_loaders",
            return_value=(self.train_loader, self.val_loader, self.test_loader)))
        # Any real download fails the test.
        self.start_patch(mock.patch("src.datasets._raw_dataset",
                                    side_effect=AssertionError("network")))
        # The device label must not depend on the machine running the tests.
        self.start_patch(mock.patch.dict(os.environ, {"DEVICE_LABEL": "test-device"}))

    def start_patch(self, patcher):
        started = patcher.start()
        self.addCleanup(patcher.stop)
        return started

    def run_train(self, epochs=2, **kwargs):
        """train() on cnn_small x breastmnist with the output hidden."""
        (row, history), text = quiet(engine.train, "cnn_small", "breastmnist", 0,
                                     epochs=epochs, **kwargs)
        self.output = text
        return row, history

    def script_predict(self, val_scores):
        """Replace _predict: the k-th validation call gets accuracy val_scores[k].

        The test split always gets a perfect score. Every call is recorded in
        self.calls ("val" or "test") together with a copy of the weights.
        """
        self.calls = []
        self.snapshots = []

        def fake(model, loader, device):
            self.snapshots.append({k: v.detach().cpu().clone()
                                   for k, v in model.state_dict().items()})
            labels = loader.dataset.tensors[1].reshape(-1).long().numpy()
            if loader is self.val_loader:
                score = val_scores[self.calls.count("val")]
                self.calls.append("val")
            else:
                score = 1.0
                self.calls.append("test")
            n_right = int(round(score * len(labels)))
            predicted = labels.copy()
            predicted[n_right:] = 1 - predicted[n_right:]
            return np.eye(2)[predicted], labels

        self.start_patch(mock.patch.object(engine, "_predict", side_effect=fake))

    def read_csv(self, path):
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.reader(f))


class TestTrain(TrainCase):
    def test_row_has_exactly_metrics_header_keys(self):
        row, _ = self.run_train()
        self.assertEqual(set(row), set(METRICS_HEADER))
        lines = self.read_csv(self.metrics_csv)
        self.assertEqual(lines[0], METRICS_HEADER)
        self.assertEqual(len(lines), 2)                  # header + 1 data row
        self.assertEqual(row["device"], "test-device")
        self.assertEqual(row["fraction"], 1.0)
        self.assertEqual(row["size"], 28)

    def test_test_split_scored_once_and_last(self):
        self.script_predict([0.5, 0.9])
        self.run_train(epochs=2)
        self.assertEqual(self.calls, ["val", "val", "test"])

    def test_best_val_epoch_kept(self):
        self.script_predict([0.5, 0.9, 0.6, 0.7])
        row, history = self.run_train(epochs=4)
        self.assertEqual(row["best_epoch"], 2)
        ckpt = torch.load(self.models_dir /
                          f"{engine.checkpoint_stem('cnn_small', 'breastmnist', 0, 1.0, 28)}.pth")
        self.assertEqual(ckpt["best_epoch"], 2)
        epoch2, later, at_test = (self.snapshots[1], self.snapshots[3],
                                  self.snapshots[4])
        # the weights used for the test are the weights of epoch 2 ...
        for key in epoch2:
            self.assertTrue(torch.equal(epoch2[key], at_test[key]), key)
            self.assertTrue(torch.equal(epoch2[key], ckpt["state_dict"][key]), key)
        # ... and the model had really moved on by epoch 4
        self.assertTrue(any(not torch.equal(epoch2[k], later[k]) for k in epoch2))
        self.assertEqual([h["epoch"] for h in history], [1, 2, 3, 4])

    def test_lr_drops_at_50_and_75_percent(self):
        _, history = self.run_train(epochs=8)
        lrs = [h["lr"] for h in history]
        expected = [1e-3] * 4 + [1e-4] * 2 + [1e-5] * 2
        self.assertEqual(len(lrs), 8)
        for got, want in zip(lrs, expected):
            self.assertTrue(math.isclose(got, want, rel_tol=1e-6), (lrs, expected))

    def test_early_stopping_waits_for_first_lr_drop(self):
        # best at epoch 1, never beaten. Budget 30: first lr drop after epoch 15,
        # so only epochs 16-25 count -> stop at 25 (the old rule stopped at 11)
        self.script_predict([0.9] + [0.5] * 29)
        row, history = self.run_train(epochs=30)
        self.assertEqual(self.calls.count("val"), 25)
        self.assertEqual(len(history), 25)
        self.assertEqual(row["best_epoch"], 1)
        self.assertEqual(row["epochs"], 30)              # the budget, not the epochs run
        self.assertIn("early stop at epoch 25 (no val gain for 10 epochs after "
                      "the first lr drop)", self.output)

    def test_gain_after_lr_drop_restarts_the_count(self):
        # new best at epoch 18 (after the drop at 15): 10 more epochs -> stop at 28
        self.script_predict([0.5] * 17 + [0.9] + [0.5] * 12)
        row, history = self.run_train(epochs=30)
        self.assertEqual(len(history), 28)
        self.assertEqual(row["best_epoch"], 18)
        self.assertIn("early stop at epoch 28", self.output)

    def test_assert_no_pretrained_called(self):
        spy = self.start_patch(mock.patch.object(
            engine, "assert_no_pretrained", wraps=engine.assert_no_pretrained))
        self.run_train(epochs=1)
        spy.assert_called_once()

    def test_unmarked_model_refused_and_no_row_written(self):
        plain = nn.Sequential(nn.Flatten(), nn.Linear(784, 2))   # not marked
        self.start_patch(mock.patch.object(engine, "build_model", return_value=plain))
        with self.assertRaises(RuntimeError):
            self.run_train(epochs=1)
        self.assertFalse(self.metrics_csv.exists())
        self.assertFalse(self.models_dir.exists())

    def test_epochs_none_needs_budget(self):
        # With no budget in datasets.py and no epochs given, we refuse to guess.
        with mock.patch.dict(DATASETS["breastmnist"], {"epoch_budget": None}):
            with self.assertRaises(ValueError):
                quiet(engine.train, "cnn_small", "breastmnist", 0)
        self.assertFalse(self.metrics_csv.exists())
        with mock.patch.dict(DATASETS["breastmnist"], {"epoch_budget": 3}):
            (row, history), _ = quiet(engine.train, "cnn_small", "breastmnist", 0)
        self.assertEqual(row["epochs"], 3)
        self.assertLessEqual(len(history), 3)

    def test_variant_row_goes_to_ablations_csv(self):
        spy = self.start_patch(mock.patch.object(
            engine, "build_model", wraps=engine.build_model))
        self.run_train(epochs=1, variant="dropout_on", model_kwargs={"dropout": 0.3})
        self.assertEqual(spy.call_args.kwargs["dropout"], 0.3)
        self.run_train(epochs=1, variant="augment_off", augment=False)
        self.assertIs(self.get_loaders.call_args.kwargs["augment"], False)
        lines = self.read_csv(self.ablations_csv)
        self.assertEqual(lines[0], engine.ABLATIONS_HEADER)
        self.assertEqual([line[0] for line in lines[1:]], ["dropout_on", "augment_off"])
        self.assertFalse(self.metrics_csv.exists())

    def test_changed_settings_without_variant_refused(self):
        with self.assertRaises(ValueError):
            self.run_train(epochs=1, model_kwargs={"depth": 2})
        with self.assertRaises(ValueError):
            self.run_train(epochs=1, augment=False)
        self.get_loaders.assert_not_called()
        self.assertFalse(self.metrics_csv.exists())
        self.assertFalse(self.ablations_csv.exists())

    def test_class_weighted_uses_train_label_counts(self):
        with self.assertRaises(ValueError):                  # needs a variant
            self.run_train(epochs=1, class_weighted=True)
        self.train_loader.dataset.labels = np.array([0] * 12 + [1] * 4).reshape(-1, 1)
        spy = self.start_patch(mock.patch.object(
            engine.nn, "CrossEntropyLoss", wraps=nn.CrossEntropyLoss))
        self.run_train(epochs=1, variant="class_weighted", class_weighted=True)
        weight = spy.call_args.kwargs["weight"].cpu()
        self.assertTrue(torch.allclose(weight, torch.tensor([16 / 24, 16 / 8])))
        self.assertEqual(self.read_csv(self.ablations_csv)[1][0], "class_weighted")
        self.assertFalse(self.metrics_csv.exists())

    def test_checkpoint_and_probs_files_written(self):
        self.run_train(epochs=2)
        stem = engine.checkpoint_stem("cnn_small", "breastmnist", 0, 1.0, 28)
        self.assertEqual(stem, "cnn_small_breastmnist_seed0_frac1_size28")
        ckpt = torch.load(self.models_dir / f"{stem}.pth")
        self.assertEqual(
            set(ckpt),
            {"state_dict", "model_name", "dataset", "seed", "fraction", "size",
             "model_kwargs", "variant", "best_epoch", "in_channels", "n_classes",
             "mean", "std"})
        self.assertEqual((ckpt["in_channels"], ckpt["n_classes"]), (1, 2))
        # the saved weights fit a freshly built model of the same design
        build_model("cnn_small", 1, 2).load_state_dict(ckpt["state_dict"])
        probs = np.load(self.models_dir / f"{stem}_probs.npz")
        self.assertEqual(probs["val_probs"].shape, (16, 2))
        self.assertEqual(probs["val_labels"].shape, (16,))
        self.assertEqual(probs["test_probs"].shape, (16, 2))
        self.assertEqual(probs["test_labels"].shape, (16,))
        self.assertTrue(np.allclose(probs["test_probs"].sum(axis=1), 1.0))

    def test_pause_and_resume_gives_the_same_run(self):
        # Dropout (global torch RNG) and a seeded shuffle generator (as in
        # get_loaders): both random streams must be restored for a match.
        def fresh_loaders(*args, **kwargs):
            train = DataLoader(self.train_loader.dataset, batch_size=8, shuffle=True,
                               generator=torch.Generator().manual_seed(0))
            return train, self.val_loader, self.test_loader
        self.get_loaders.side_effect = fresh_loaders
        settings = dict(epochs=4, variant="dropout_on", model_kwargs={"dropout": 0.3})
        stem = engine.checkpoint_stem("cnn_small", "breastmnist", 0, 1.0, 28, "dropout_on")
        row_a, history_a = self.run_train(**settings)          # never paused
        weights_a = torch.load(self.models_dir / f"{stem}.pth")["state_dict"]
        with np.load(self.models_dir / f"{stem}_probs.npz") as f:
            probs_a = {k: f[k] for k in f.files}

        flag = self.models_dir / engine.PAUSE_FILE_NAME
        resume = self.models_dir / f"{stem}.resume.pt"
        for paused_after in (1, 2):                            # pause twice, then finish
            flag.touch()
            with self.assertRaises(engine.Paused):
                self.run_train(**settings)
            self.assertFalse(flag.exists())                    # the flag is used up
            self.assertEqual(torch.load(resume, weights_only=False)["epoch"], paused_after)
            self.assertEqual(len(self.read_csv(self.ablations_csv)), 2)   # no new row
        row_b, history_b = self.run_train(**settings)
        self.assertFalse(resume.exists())                      # deleted after the row

        self.assertEqual(history_b, history_a)
        for row in (row_a, row_b):
            del row["train_seconds"], row["timestamp"]
        self.assertEqual(row_b, row_a)
        weights_b = torch.load(self.models_dir / f"{stem}.pth")["state_dict"]
        for key in weights_a:
            self.assertTrue(torch.equal(weights_a[key], weights_b[key]), key)
        with np.load(self.models_dir / f"{stem}_probs.npz") as f:
            for key in probs_a:
                np.testing.assert_array_equal(probs_a[key], f[key])

    def test_resume_file_with_other_budget_refused(self):
        self.models_dir.mkdir(parents=True)
        (self.models_dir / engine.PAUSE_FILE_NAME).touch()
        with self.assertRaises(engine.Paused):
            self.run_train(epochs=4)
        with self.assertRaises(ValueError):
            self.run_train(epochs=5)
        self.assertFalse(self.metrics_csv.exists())


class TestRunGrid(TrainCase):
    def fake_train(self, fail_seeds=()):
        """A train() stand-in that only writes a row (or fails for some seeds)."""
        def fake(model, dataset, seed, fraction=1.0, epochs=None, size=28, *,
                 model_kwargs=None, augment=True, variant=None, class_weighted=False):
            if seed in fail_seeds:
                raise RuntimeError("boom")
            row = make_row(model, dataset, seed, fraction, size)
            if variant is None:
                append_result(row, engine.METRICS_CSV)
            else:
                engine._append_ablation_row(row, variant, engine.ABLATIONS_CSV)
            return row, []
        return fake

    def patch_train(self, **kwargs):
        return self.start_patch(mock.patch.object(
            engine, "train", side_effect=self.fake_train(**kwargs)))

    def test_grid_cells_expand_models_x_datasets_x_seeds(self):
        cells = grid_module.grid_cells(["a", "b"], ["d1", "d2"], seeds=[0, 1])
        self.assertEqual(len(cells), 8)
        order = [(c["dataset"], c["model"], c["seed"]) for c in cells]
        self.assertEqual(order[:4], [("d1", "a", 0), ("d1", "a", 1),
                                     ("d1", "b", 0), ("d1", "b", 1)])
        self.assertEqual(order[4][0], "d2")
        self.assertEqual(grid_module.cell_key(cells[0]), ("a", "d1", 0, 1.0, 28, ""))
        self.assertEqual(len(grid_module.grid_cells(["a"], ["d"])), 3)   # seeds 0, 1, 2

    def test_run_grid_skips_cells_in_metrics_csv(self):
        cells = grid_module.grid_cells(["cnn_small"], ["breastmnist"], seeds=[0, 1])
        append_result(make_row("cnn_small", "breastmnist", 0), self.metrics_csv)
        mocked = self.patch_train()
        summary, text = quiet(grid_module.run_grid, cells, epochs=1)
        self.assertEqual(summary["ran"], [grid_module.cell_key(cells[1])])
        self.assertEqual(summary["skipped"], [grid_module.cell_key(cells[0])])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(mocked.call_args.args[2], 1)            # the seed
        self.assertIn("[1/2] skip", text)
        self.assertIn("(already in metrics.csv)", text)
        self.assertIn("grid done: ran 1, skipped 1, failed 0", text)

    def test_run_grid_resumes_after_crash(self):
        cells = grid_module.grid_cells(["cnn_small"], ["breastmnist"], seeds=[0, 1, 2])
        keys = [grid_module.cell_key(c) for c in cells]
        self.patch_train(fail_seeds=(1,))
        first, text = quiet(grid_module.run_grid, cells)
        self.assertEqual(first["ran"], [keys[0], keys[2]])
        self.assertEqual([k for k, _ in first["failed"]], [keys[1]])
        self.assertIn("FAILED", text)
        self.assertEqual(len(self.read_csv(self.metrics_csv)), 3)    # header + 2 rows
        # start again, now without the failure: only the missing cell runs
        engine.train.side_effect = self.fake_train()
        second, _ = quiet(grid_module.run_grid, cells)
        self.assertEqual(second["ran"], [keys[1]])
        self.assertEqual(second["skipped"], [keys[0], keys[2]])
        self.assertEqual(second["failed"], [])

    def test_variant_cell_checked_against_ablations_csv(self):
        # The same (model, dataset, seed) is already in metrics.csv ...
        append_result(make_row("cnn_small", "breastmnist", 0), self.metrics_csv)
        cells = to_run_grid_cells(ablation_runs("breastmnist", seeds=(0,)))[:2]
        self.patch_train()
        first, _ = quiet(grid_module.run_grid, cells, epochs=1)
        # ... but that does not skip an ablation cell
        self.assertEqual(len(first["ran"]), 2)
        self.assertEqual(first["skipped"], [])
        self.assertEqual(len(self.read_csv(self.ablations_csv)), 3)
        # once the rows are in ablations.csv, the cells are skipped
        second, _ = quiet(grid_module.run_grid, cells, epochs=1)
        self.assertEqual(second["ran"], [])
        self.assertEqual(len(second["skipped"]), 2)
        self.assertEqual(grid_module.cell_key(cells[0])[5], "baseline")

    def test_main_reads_json_config(self):
        config = {"models": ["cnn_small", "cnn_deep"], "datasets": ["breastmnist"],
                  "seeds": [0, 1], "fraction": 0.5, "size": 28, "epochs": 7,
                  "ablation_datasets": ["breastmnist"]}
        path = self.tmp / "grid.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        mocked = self.start_patch(mock.patch.object(
            grid_module, "run_grid",
            return_value={"ran": [], "skipped": [], "failed": []}))
        grid_module.main(path)
        cells = mocked.call_args.args[0]
        self.assertEqual(len(cells), 2 * 1 * 2 + 5 * 3)   # grid + 5 variants x 3 seeds
        self.assertEqual(mocked.call_args.kwargs["epochs"], 7)
        self.assertEqual(cells[0]["fraction"], 0.5)
        self.assertEqual({c["variant"] for c in cells[4:]},
                         {"baseline", "no_batchnorm", "depth_2",
                          "augment_off", "dropout_on"})

    def test_pause_ends_the_grid_and_is_not_a_failure(self):
        cells = grid_module.grid_cells(["cnn_small"], ["breastmnist"], seeds=[0, 1])
        mocked = self.start_patch(mock.patch.object(
            engine, "train", side_effect=engine.Paused(1)))
        with self.assertRaises(engine.Paused):
            quiet(grid_module.run_grid, cells)
        self.assertEqual(mocked.call_count, 1)        # the grid did not go on
        self.assertFalse(self.metrics_csv.exists())

    def test_class_weighted_config_runs_as_variant_in_the_window(self):
        from src.control import count_done, grid_left
        config = {"models": ["cnn_residual"], "datasets": ["octmnist", "breastmnist"],
                  "seeds": [0, 1, 2], "class_weighted": True}
        path = self.tmp / "grid_cw.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        cells, _ = grid_module.load_config(path)
        self.assertEqual(len(cells), 6)
        self.assertEqual(cells[0]["dataset"], "octmnist")
        append_result(make_row("cnn_residual", "octmnist", 0), self.metrics_csv)  # old plain row
        mocked = self.patch_train()
        first, _ = quiet(grid_module.run_grid, cells[:1], epochs=1)
        self.assertEqual(len(first["ran"]), 1)               # plain row does not skip it
        self.assertIs(mocked.call_args.kwargs["class_weighted"], True)
        self.assertEqual(self.read_csv(self.ablations_csv)[1][0], "class_weighted")
        again, _ = quiet(grid_module.run_grid, cells[:1], epochs=1)
        self.assertEqual(len(again["skipped"]), 1)           # restart skips it
        self.assertEqual(count_done(cells), 1)               # window: 1 of 6
        self.assertEqual(grid_left(cells)[1], 0)             # all 5 left are timed


class TestTimeEpochs(TrainCase):
    def test_time_epochs_writes_table(self):
        self.start_patch(mock.patch.object(
            timing_module, "get_loaders",
            return_value=(self.train_loader, self.val_loader, self.test_loader)))
        out_path = self.tmp / "epoch_timing.csv"
        rows, _ = quiet(timing_module.time_epochs, models=["cnn_small"],
                        datasets=["breastmnist"], n_epochs=1, out_path=out_path)
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]["seconds_per_epoch"], 0)
        self.assertEqual(rows[0]["n_train"], 16)
        lines = self.read_csv(out_path)
        self.assertEqual(lines[0], timing_module.TIMING_HEADER)
        self.assertEqual(len(lines), 2)
        self.assertFalse(self.metrics_csv.exists())    # timing never writes results


if __name__ == "__main__":
    unittest.main()
