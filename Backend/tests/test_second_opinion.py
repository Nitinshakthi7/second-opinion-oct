"""Tests for src/second_opinion.py: tiny synthetic probabilities and a tiny index, no real data.

Run from the Backend/ folder:  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.abstain import confidence_scores, validation_threshold          # noqa: E402
from src.retrieval import build_index                                    # noqa: E402
from src.second_opinion import (ABSTENTION_COLUMNS, SCORES, TARGETS,    # noqa: E402
                                abstention_rows, identity_check, list_runs,
                                summarise_abstention, triage_one, write_csv)
from src.triage import Case, simulate, triage_metrics                    # noqa: E402

STEMS = ["cnn_residual_octmnist_seed0_frac1_size28",
         "cnn_residual_octmnist_seed0_frac1_size28_class_weighted",
         "resnet18_dermamnist_seed1_frac1_size28"]


def softmax_block(rng, n, n_classes=4):
    p = np.exp(rng.normal(size=(n, n_classes)) * 2.0)
    return p / p.sum(axis=1, keepdims=True), rng.integers(0, n_classes, n)


def write_run(folder, stem, rng, test=None):
    val_probs, val_labels = softmax_block(rng, 200)
    test_probs, test_labels = test if test is not None else softmax_block(rng, 100)
    np.savez(Path(folder) / "models" / f"{stem}_probs.npz", val_probs=val_probs,
             val_labels=val_labels, test_probs=test_probs, test_labels=test_labels)


class AbstentionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)
        (self.folder / "models" / "patience_from_epoch1").mkdir(parents=True)
        rng = np.random.default_rng(0)
        for stem in STEMS:
            write_run(self.folder, stem, rng)
        # a file in the sub-folder must be skipped (the glob is not recursive)
        write_run(self.folder, "patience_from_epoch1/cnn_small_octmnist_seed0_frac1_size28", rng)

    def test_rows_have_all_keys_and_validation_source(self):
        runs = list_runs(self.folder)
        self.assertEqual(len(runs), 3)
        df = abstention_rows(runs)
        self.assertEqual(list(df.columns), ABSTENTION_COLUMNS)
        self.assertEqual(len(df), 3 * len(SCORES) * len(TARGETS))
        self.assertTrue((df["threshold_source"] == "validation").all())
        self.assertEqual(set(df["loss"]), {"plain", "class_weighted"})
        self.assertFalse(df["selective_acc"].isna().any())

    def test_every_threshold_comes_from_the_validation_scores(self):
        df = abstention_rows(list_runs(self.folder))
        for meta in list_runs(self.folder):
            with np.load(meta["path"]) as f:
                val_probs = f["val_probs"]
            for score in SCORES:
                for target in TARGETS:
                    row = df[(df["model"] == meta["model"]) & (df["dataset"] == meta["dataset"])
                             & (df["loss"] == meta["loss"]) & (df["score"] == score)
                             & (df["target_coverage"] == target)].iloc[0]
                    self.assertEqual(row["threshold"], validation_threshold(
                        confidence_scores(val_probs, score), target))

    def test_replacing_the_test_split_leaves_every_threshold_unchanged(self):
        before = abstention_rows(list_runs(self.folder))
        rng = np.random.default_rng(99)
        for meta in list_runs(self.folder):
            with np.load(meta["path"]) as f:
                saved = {k: f[k] for k in f.files}
            saved["test_probs"], saved["test_labels"] = softmax_block(rng, 100)   # new random test arrays
            np.savez(meta["path"], **saved)                                       # val arrays untouched
        after = abstention_rows(list_runs(self.folder))
        self.assertTrue((before["threshold"].to_numpy() == after["threshold"].to_numpy()).all())
        self.assertFalse((before["selective_acc"].to_numpy() == after["selective_acc"].to_numpy()).all())

    def test_summary_puts_hard_datasets_first_and_csv_has_lf_endings(self):
        summary = summarise_abstention(abstention_rows(list_runs(self.folder)))
        self.assertTrue(summary["overall_acc_mean"].is_monotonic_increasing)
        path = write_csv(summary, self.folder / "out" / "summary.csv")
        self.assertNotIn(b"\r", path.read_bytes())


class TriageTests(unittest.TestCase):
    def test_triage_one_matches_a_direct_simulate_call(self):
        urgencies = [0.9, 0.1, 0.8, 0.2, 0.75, 0.3]
        arrivals = [0, 0, 1, 1, 2, 2]
        wrong = np.array([True, False, True, False, False, True])
        cases = [Case(str(i), u, arrival=float(a)) for i, (u, a) in enumerate(zip(urgencies, arrivals))]
        got = triage_one(cases, wrong, max_wait=3)
        direct = {"fifo": simulate(cases, mode="fifo"),
                  "priority_ageing": simulate(cases, mode="priority", ageing=True, max_wait=3),
                  "priority_no_ageing": simulate(cases, mode="priority", ageing=False)}
        for order, served in direct.items():
            for key, value in triage_metrics(served).items():
                self.assertEqual(got[order][key], value, (order, key))
            positions = [s.position for s in served if wrong[int(s.case.case_id)]]
            self.assertAlmostEqual(got[order]["mean_position_of_errors"], float(np.mean(positions)))
        np.testing.assert_equal(got["fifo"], triage_one(cases, wrong, max_wait=15)["fifo"])   # nan == nan here


class RetrievalTests(unittest.TestCase):
    def test_tree_and_brute_force_agree_on_a_tiny_random_database(self):
        rng = np.random.default_rng(3)
        index = build_index(rng.normal(size=(120, 8)), rng.integers(0, 4, 120),
                            n_components=4, leaf_size=4)
        queries = rng.normal(size=(25, 8))
        result = identity_check(index, queries, k=5)
        self.assertEqual(result["n_queries"], 25)
        self.assertEqual(result["n_identical"], result["n_queries"])
        self.assertEqual(result["brute_indices"].shape, (25, 5))
        self.assertEqual(result["tree_labels"].shape, (25, 5))
        self.assertLessEqual(result["tree_distances_mean"], 120 * 2)


if __name__ == "__main__":
    unittest.main()
