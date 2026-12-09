"""Tests for src/ablations.py (Part B, Baton 6.1).

Run from the Backend/ folder:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import numpy as np                                                     # noqa: E402
import torch                                                           # noqa: E402
from src.ablations import (ABLATIONS, ABLATION_MODEL, ablation_runs,   # noqa: E402
                           check_one_change, summarize_ablations,
                           to_run_grid_cells)
from src.models import build_model                                     # noqa: E402


class TestAblationDefinitions(unittest.TestCase):
    def test_exactly_the_four_planned_ablations_plus_baseline(self):
        self.assertEqual(set(ABLATIONS),
                         {"baseline", "no_batchnorm", "depth_2",
                          "augment_off", "dropout_on"})

    def test_baseline_changes_nothing(self):
        spec = ABLATIONS["baseline"]
        self.assertEqual(spec["model_kwargs"], {})
        self.assertTrue(spec["augment"])

    def test_every_ablation_differs_from_baseline_in_exactly_one_thing(self):
        base = ABLATIONS["baseline"]
        for variant, spec in ABLATIONS.items():
            if variant == "baseline":
                continue
            with self.subTest(variant=variant):
                # compare the FULL spec (model_kwargs flattened + augment)
                flat_base = {"augment": base["augment"], **base["model_kwargs"]}
                flat = {"augment": spec["augment"], **spec["model_kwargs"]}
                self.assertTrue(check_one_change(flat_base, flat),
                                f"{variant} changes more than one thing")

    def test_check_one_change_itself(self):
        self.assertTrue(check_one_change({"a": 1, "b": 2}, {"a": 1, "b": 3}))
        self.assertFalse(check_one_change({"a": 1}, {"a": 2, "b": 7}))
        self.assertFalse(check_one_change({"a": 1}, {"a": 1}))  # no change

    def test_check_one_change_looks_inside_model_kwargs(self):
        base = ABLATIONS["baseline"]
        two_switches = {"model_kwargs": {"depth": 2, "dropout": 0.3},
                        "augment": True}
        self.assertFalse(check_one_change(base, two_switches))
        self.assertTrue(check_one_change(base, ABLATIONS["depth_2"]))

    def test_ablation_kwargs_actually_change_the_model(self):
        # The switch names must be real build_model() switches - a typo here
        # would silently train the baseline five times.
        for variant, spec in ABLATIONS.items():
            with self.subTest(variant=variant):
                model = build_model(ABLATION_MODEL, 1, 2, **spec["model_kwargs"])
                self.assertTrue(hasattr(model, "classifier"))

        no_bn = build_model(ABLATION_MODEL, 1, 2, use_batchnorm=False)
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d)
                             for m in no_bn.modules()))
        shallow = build_model(ABLATION_MODEL, 1, 2, depth=2)
        baseline = build_model(ABLATION_MODEL, 1, 2)
        self.assertLess(len(shallow.blocks), len(baseline.blocks))
        dropped = build_model(ABLATION_MODEL, 1, 2, dropout=0.3)
        self.assertTrue(any(isinstance(m, torch.nn.Dropout)
                            for m in dropped.modules()))


class TestAblationRuns(unittest.TestCase):
    def test_run_list_is_variants_x_seeds(self):
        runs = ablation_runs("breastmnist", seeds=(0, 1, 2))
        self.assertEqual(len(runs), len(ABLATIONS) * 3)
        self.assertEqual({r["seed"] for r in runs}, {0, 1, 2})
        self.assertEqual({r["variant"] for r in runs}, set(ABLATIONS))
        self.assertTrue(all(r["model"] == "cnn_small" for r in runs))
        self.assertTrue(all(r["dataset"] == "breastmnist" for r in runs))

    def test_augment_flag_is_off_only_for_augment_off(self):
        runs = ablation_runs("breastmnist", seeds=(0,))
        for run in runs:
            self.assertEqual(run["augment"], run["variant"] != "augment_off")

    def test_kwargs_copied_not_shared(self):
        # Mutating one run's kwargs must not touch the ABLATIONS registry.
        runs = ablation_runs("breastmnist", seeds=(0, 1))
        runs[0]["model_kwargs"]["depth"] = 99
        self.assertEqual(ABLATIONS["no_batchnorm"]["model_kwargs"],
                         {"use_batchnorm": False})

    def test_other_models_are_refused(self):
        with self.assertRaises(ValueError):
            ablation_runs("breastmnist", model="resnet18")

    def test_grid_cells_match_run_list(self):
        runs = ablation_runs("retinamnist", seeds=(0, 1))
        cells = to_run_grid_cells(runs)
        self.assertEqual(len(cells), len(runs))
        for run, cell in zip(runs, cells):
            self.assertEqual((cell["model"], cell["dataset"], cell["seed"],
                              cell["variant"]),
                             (run["model"], run["dataset"], run["seed"],
                              run["variant"]))


class TestSummarize(unittest.TestCase):
    def _rows(self):
        """Three seeds where the ablation is clearly better than baseline."""
        rng = np.random.default_rng(0)
        rows = []
        for seed, base_acc in zip((0, 1, 2), (0.70, 0.72, 0.71)):
            rows.append({"variant": "baseline", "seed": seed,
                         "acc": base_acc, "macro_f1": base_acc - 0.02})
        # +0.20 accuracy, tiny spread -> clearly beats the seed spread.
        for seed, abl_acc in zip((0, 1, 2), (0.90, 0.91, 0.92)):
            rows.append({"variant": "depth_2", "seed": seed,
                         "acc": abl_acc, "macro_f1": abl_acc - 0.02})
        return rows

    def test_summary_columns_and_values(self):
        table = summarize_ablations(self._rows())
        self.assertEqual(list(table["variant"]), ["baseline", "depth_2"])
        base = table.iloc[0]
        abl = table.iloc[1]
        self.assertEqual(int(base["n_seeds"]), 3)
        np.testing.assert_allclose(base["acc_mean"], (0.70 + 0.72 + 0.71) / 3)
        self.assertAlmostEqual(abl["acc_effect"], 0.20, places=6)
        self.assertTrue(abl["acc_beats_spread"])
        self.assertTrue(abl["macro_f1_beats_spread"])

    def test_noise_level_difference_is_flagged_as_not_a_finding(self):
        # Baseline spread across seeds is 0.05; the ablation's mean is only
        # 0.0067 higher. That is seed noise, not a finding - the plan's key
        # question ("is the difference bigger than the seed spread?") must
        # answer NO.
        rows = []
        for variant, accs in (("baseline", (0.70, 0.80, 0.75)),
                              ("no_batchnorm", (0.75, 0.78, 0.74))):
            for seed, acc in zip((0, 1, 2), accs):
                rows.append({"variant": variant, "seed": seed,
                             "acc": acc, "macro_f1": acc})
        table = summarize_ablations(rows)
        abl = table[table["variant"] == "no_batchnorm"].iloc[0]
        self.assertLess(abs(abl["acc_effect"]), 0.05)
        self.assertFalse(abl["acc_beats_spread"])

    def test_missing_baseline_raises(self):
        with self.assertRaises(ValueError):
            summarize_ablations([{"variant": "depth_2", "acc": 0.5,
                                  "macro_f1": 0.5}])

    def test_missing_metric_column_raises(self):
        with self.assertRaises(ValueError):
            summarize_ablations([{"variant": "baseline", "acc": 0.5}])

    def test_single_seed_row_gets_zero_std_not_a_crash(self):
        table = summarize_ablations(
            [{"variant": "baseline", "acc": 0.7, "macro_f1": 0.6},
             {"variant": "depth_2", "acc": 0.9, "macro_f1": 0.8}])
        self.assertEqual(float(table.iloc[0]["acc_std"]), 0.0)


if __name__ == "__main__":
    unittest.main()
