"""Tests for src/aggregate.py (Part D, Baton 7.3). Offline, files only in temp folders.

Run from the Backend/ folder:  python -m unittest discover -s tests -v
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no window during the tests

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.aggregate import (chi2_sf, cliques, critical_difference, friedman_test,  # noqa: E402
                           load_metrics, nemenyi_q, rank_table, run_statistics,
                           summary_table)
from src.utils import append_result                                               # noqa: E402


def _row(model, dataset, seed, value, fraction=1.0, size=28):
    """One metrics.csv row; timestamp and git_commit are given so no git call is made."""
    return {"model": model, "dataset": dataset, "seed": seed, "fraction": fraction,
            "size": size, "epochs": 1, "best_epoch": 1, "acc": value, "auc": value,
            "macro_f1": value, "balanced_acc": value, "train_seconds": 1.0,
            "timestamp": "synthetic", "git_commit": "synthetic", "device": "synthetic"}


def _write(path, rows):
    for row in rows:
        append_result(row, path)
    return path


def _summary(values, models=("A", "B", "C"), dataset="d1"):
    """A tiny summary table with one balanced_acc_mean per model on one dataset."""
    return pd.DataFrame({"model": list(models), "dataset": dataset,
                         "balanced_acc_mean": values})


class TestLoadMetrics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = Path(self.tmp.name) / "metrics.csv"

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_keeps_only_fraction_1_size_28(self):
        _write(self.csv, [_row("A", "d1", 0, 0.9),
                          _row("A", "d1", 0, 0.5, fraction=0.25),   # data-efficiency run
                          _row("A", "d1", 0, 0.6, size=64),         # 64x64 repeat
                          _row("A", "d1", 1, 0.8)])
        df = load_metrics(self.csv)
        self.assertEqual(len(df), 2)
        self.assertEqual(sorted(df["balanced_acc"]), [0.8, 0.9])

    def test_load_keeps_last_duplicate(self):
        _write(self.csv, [_row("A", "d1", 0, 0.5), _row("A", "d1", 0, 0.7)])
        df = load_metrics(self.csv)
        self.assertEqual(len(df), 1)
        self.assertEqual(df["balanced_acc"].iloc[0], 0.7)

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_metrics(Path(self.tmp.name) / "nothing_here.csv")

    def test_load_missing_column_raises(self):
        pd.DataFrame([_row("A", "d1", 0, 0.9)]).drop(columns=["balanced_acc"]).to_csv(
            self.csv, index=False)
        with self.assertRaises(ValueError):
            load_metrics(self.csv)

    def test_load_nothing_left_raises(self):
        _write(self.csv, [_row("A", "d1", 0, 0.9, fraction=0.5)])
        with self.assertRaises(ValueError):
            load_metrics(self.csv)


class TestSummaryAndRanks(unittest.TestCase):
    def test_mean_and_sample_std(self):
        df = pd.DataFrame([_row("A", "d1", s, v) for s, v in enumerate([0.7, 0.8, 0.9])])
        summary = summary_table(df)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary["n_seeds"].iloc[0], 3)
        self.assertAlmostEqual(summary["balanced_acc_mean"].iloc[0], 0.8)
        self.assertAlmostEqual(summary["balanced_acc_std"].iloc[0], 0.1)   # sample std (n - 1)

    def test_ranks_average_ties(self):
        ranks = rank_table(_summary([0.9, 0.8, 0.8]))
        np.testing.assert_array_equal(ranks["d1"].values, [1.0, 2.5, 2.5])

    def test_ranks_lower_is_better(self):
        ranks = rank_table(_summary([0.9, 0.8, 0.7]), higher_is_better=False)
        np.testing.assert_array_equal(ranks["d1"].values, [3.0, 2.0, 1.0])

    def test_ranks_missing_cell_raises(self):
        summary = pd.concat([_summary([0.9, 0.8, 0.7], dataset="d1"),
                             _summary([0.9, 0.8], models=("A", "B"), dataset="d2")])
        with self.assertRaises(ValueError) as caught:
            rank_table(summary)
        self.assertIn("'C', 'd2'", str(caught.exception))


class TestFriedman(unittest.TestCase):
    def test_friedman_hand_example(self):
        # Average ranks 1, 2.25, 2.75. chi2 = 12*4/(3*4) * (1 + 0.0625 + 0.5625) = 6.5.
        ranks = pd.DataFrame([[1, 1, 1, 1], [2, 2, 3, 2], [3, 3, 2, 3]], index=["A", "B", "C"])
        result = friedman_test(ranks)
        self.assertAlmostEqual(result["statistic"], 6.5, places=12)
        self.assertEqual(result["df"], 2)
        self.assertAlmostEqual(result["p_value"], math.exp(-3.25), places=12)   # 0.038774
        self.assertEqual((result["n_models"], result["n_datasets"]), (3, 4))
        self.assertEqual(list(result["average_ranks"].index), ["A", "B", "C"])

    def test_friedman_tie_correction(self):
        # Uncorrected 3.25; one tie of 2 -> C = 1 - 6 / (2 * 24) = 0.875; 3.25 / 0.875.
        ranks = pd.DataFrame([[1, 1], [2, 2.5], [3, 2.5]], index=["A", "B", "C"])
        result = friedman_test(ranks)
        self.assertAlmostEqual(result["statistic"], 3.25 / 0.875, places=12)
        self.assertAlmostEqual(result["statistic"], 3.7142857, places=6)

    def test_friedman_all_tied(self):
        ranks = pd.DataFrame(np.full((3, 4), 2.0), index=["A", "B", "C"])
        result = friedman_test(ranks)
        self.assertEqual(result["statistic"], 0.0)
        self.assertEqual(result["p_value"], 1.0)

    def test_friedman_too_few_datasets_raises(self):
        with self.assertRaises(ValueError):
            friedman_test(pd.DataFrame([[1], [2], [3]], index=["A", "B", "C"]))

    def test_chi2_sf_reference_value(self):
        self.assertAlmostEqual(chi2_sf(7.3, 5), 0.19926778992124214, places=12)   # scipy value

    def test_chi2_sf_df2_closed_form(self):
        # With 2 degrees of freedom the answer is exp(-x / 2). x = 0.5 and 3 use the
        # series, x = 10 the continued fraction.
        for x in (0.5, 3.0, 10.0):
            self.assertAlmostEqual(chi2_sf(x, 2), math.exp(-x / 2), places=12)
        self.assertEqual(chi2_sf(0, 3), 1.0)


class TestNemenyi(unittest.TestCase):
    def test_q_table_values_and_bad_inputs(self):
        self.assertEqual(nemenyi_q(6, 0.05), 2.850)
        self.assertEqual(nemenyi_q(6, 0.10), 2.589)
        self.assertEqual(nemenyi_q(2, 0.05), 1.960)
        with self.assertRaises(ValueError):
            nemenyi_q(11, 0.05)
        with self.assertRaises(ValueError):
            nemenyi_q(6, 0.01)

    def test_critical_difference_k6_n6(self):
        self.assertAlmostEqual(critical_difference(6, 6, 0.05), 3.0783518, places=6)
        self.assertAlmostEqual(critical_difference(6, 6, 0.10), 2.7964396, places=6)

    def test_cliques_hand_example(self):
        avg = pd.Series({"A": 1.0, "B": 1.5, "C": 3.0, "D": 3.2})
        self.assertEqual(cliques(avg, 1.6), [["A", "B"], ["B", "C"], ["C", "D"]])
        self.assertEqual(cliques(avg, 0.1), [])


class TestRunStatistics(unittest.TestCase):
    def test_run_statistics_writes_files_to_temp_dir(self):
        rng = np.random.default_rng(0)
        models = ["m0", "m1", "m2", "m3", "m4", "m5"]
        with tempfile.TemporaryDirectory() as tmp:
            rows = [_row(m, f"d{d}", s, 0.5 + 0.08 * i + rng.normal(0, 0.005))
                    for i, m in enumerate(models) for d in range(6) for s in range(3)]
            csv_path = _write(Path(tmp) / "metrics.csv", rows)
            out = run_statistics(csv_path, out_dir=Path(tmp) / "figures")
            names = sorted(f.name for f in out["files"])
            self.assertEqual(names, ["cd_diagram_balanced_acc.png", "rank_chart_balanced_acc.png",
                                     "results_table.csv", "results_table_balanced_acc.md"])
            self.assertTrue(all(f.exists() for f in out["files"]))
            md = (Path(tmp) / "figures" / "results_table_balanced_acc.md").read_text(encoding="utf-8")
            self.assertIn("±", md)
        self.assertTrue(out["significant"])
        self.assertEqual(out["friedman"]["average_ranks"].index[0], "m5")   # best model first

    def test_not_significant_gives_one_group(self):
        # Latin square: model i has rank (i + j) mod k + 1 on dataset j, so every
        # model has the same average rank and the Friedman statistic is 0.
        k = 4
        models = [f"m{i}" for i in range(k)]
        with tempfile.TemporaryDirectory() as tmp:
            rows = [_row(models[i], f"d{j}", s, 1.0 - 0.1 * ((i + j) % k))
                    for i in range(k) for j in range(k) for s in range(2)]
            csv_path = _write(Path(tmp) / "metrics.csv", rows)
            out = run_statistics(csv_path, out_dir=Path(tmp) / "figures")
        np.testing.assert_array_equal(out["friedman"]["average_ranks"].values, [2.5] * k)
        self.assertEqual(out["friedman"]["p_value"], 1.0)
        self.assertFalse(out["significant"])
        self.assertEqual(len(out["groups"]), 1)
        self.assertEqual(sorted(out["groups"][0]), models)


if __name__ == "__main__":
    unittest.main()
