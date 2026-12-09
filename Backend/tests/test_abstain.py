"""Tests for src/abstain.py (Part B, Baton 6.2). Pure numpy, no model needed.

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

from src.abstain import (abstain_report, apply_threshold, combined_confidence,
                         confidence_margin, confidence_scores,
                         neighbour_vote_agreement, predictive_entropy,
                         risk_coverage_curve, selective_accuracy,
                         validation_threshold)


def _synthetic(n=500, seed=7):
    """A synthetic val/test pair: errors happen mostly on LOW confidence, and
    every error score (<= 0.4) sits below every correct score (>= 0.6)."""
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 4, n)
    correct = rng.random(n) < (0.5 + 0.45 * (rng.random(n)))
    y_pred = np.where(correct, y_true, (y_true + 1) % 4)
    scores = np.where(correct, rng.uniform(0.6, 1.0, n),
                      rng.uniform(0.0, 0.4, n))
    # Split: validation picks the threshold, test is scored.
    return (y_true[:250], y_pred[:250], scores[:250]), \
           (y_true[250:], y_pred[250:], scores[250:])


class TestConfidenceScores(unittest.TestCase):
    def test_margin_values(self):
        probs = np.array([[0.7, 0.2, 0.1],
                          [0.34, 0.33, 0.33],
                          [0.9, 0.05, 0.05]])
        margins = confidence_margin(probs)
        np.testing.assert_allclose(margins, [0.5, 0.01, 0.85], atol=1e-9)

    def test_margin_is_zero_for_uniform_and_one_for_one_hot(self):
        probs = np.array([[0.25, 0.25, 0.25, 0.25], [1.0, 0.0, 0.0, 0.0]])
        margins = confidence_margin(probs)
        np.testing.assert_allclose(margins, [0.0, 1.0])

    def test_margin_rejects_single_class(self):
        with self.assertRaises(ValueError):
            confidence_margin(np.array([[1.0]]))

    def test_entropy_ordering(self):
        # Most uncertain = nearly uniform, most certain = nearly one-hot.
        probs = np.array([[0.34, 0.33, 0.33], [0.98, 0.01, 0.01]])
        ent = predictive_entropy(probs)
        self.assertGreater(ent[0], 0.99)
        self.assertLess(ent[1], 0.2)

    def test_entropy_normalised_to_unit_interval(self):
        rng = np.random.default_rng(0)
        probs = rng.dirichlet(np.ones(7), size=50)
        ent = predictive_entropy(probs)
        self.assertTrue(np.all(ent >= 0.0) and np.all(ent <= 1.0))

    def test_confidence_scores_direction_is_higher_more_confident(self):
        probs = np.array([[0.34, 0.33, 0.33], [0.9, 0.05, 0.05]])
        self.assertLess(confidence_scores(probs, "margin")[0],
                        confidence_scores(probs, "margin")[1])
        self.assertLess(confidence_scores(probs, "entropy")[0],
                        confidence_scores(probs, "entropy")[1])

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            confidence_scores(np.array([[0.5, 0.5]]), method="vibes")


class TestNeighbourVoteAgreement(unittest.TestCase):
    def test_hand_computed_agreement(self):
        predicted = np.array([1, 0])
        neighbours = np.array([[1, 1, 1], [0, 0, 1]])
        agree = neighbour_vote_agreement(predicted, neighbours)
        np.testing.assert_allclose(agree, [1.0, 2 / 3])

    def test_none_neighbours_means_neutral_one(self):
        agree = neighbour_vote_agreement([0, 1, 2], None)
        np.testing.assert_allclose(agree, [1.0, 1.0, 1.0])

    def test_flat_list_is_treated_as_one_row_per_case(self):
        # case 1: prediction 1, neighbours [1, 1] -> full agreement.
        # case 2: prediction 0, neighbours [0, 1] -> half agreement.
        agree = neighbour_vote_agreement([1, 0], [1, 1, 0, 1])
        np.testing.assert_allclose(agree, [1.0, 0.5])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            neighbour_vote_agreement([0, 1], [[1, 1]])


class TestCombinedConfidence(unittest.TestCase):
    def test_weighting(self):
        scores = np.array([0.8, 0.4])
        agree = np.array([1.0, 0.0])
        np.testing.assert_allclose(
            combined_confidence(scores, agree, weight=0.25),
            [0.25 * 0.8 + 0.75 * 1.0, 0.25 * 0.4])

    def test_weight_bounds_enforced(self):
        with self.assertRaises(ValueError):
            combined_confidence([0.5], [0.5], weight=1.5)


class TestRiskCoverage(unittest.TestCase):
    def test_hand_computed_curve(self):
        # Sorted by confidence: first three correct, last one wrong.
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 0]
        scores = [0.9, 0.8, 0.7, 0.1]
        coverages, risks = risk_coverage_curve(y_true, y_pred, scores)
        np.testing.assert_allclose(coverages, [0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(risks, [0.0, 0.0, 0.0, 0.25])

    def test_risk_at_full_coverage_is_the_overall_error_rate(self):
        rng = np.random.default_rng(1)
        n = 200
        y_true = rng.integers(0, 2, n)
        y_pred = rng.integers(0, 2, n)
        scores = rng.random(n)
        _, risks = risk_coverage_curve(y_true, y_pred, scores)
        self.assertAlmostEqual(risks[-1],
                               float((y_true != y_pred).mean()))

    def test_good_abstainer_has_monotone_prefix_risk(self):
        # Deterministic construction: every case with score > 0.5 is correct,
        # every case below is wrong, and scores are sorted descending. So the
        # prefix risk is 0 while we are inside the correct block and then
        # rises toward the overall error rate: a good abstainer's risk is
        # NON-DECREASING in coverage (low risk when we answer few cases).
        rng = np.random.default_rng(2)
        scores = np.sort(rng.random(300))[::-1]
        y_true = np.arange(300) % 4
        y_pred = np.where(scores > 0.5, y_true, (y_true + 1) % 4)
        coverages, risks = risk_coverage_curve(y_true, y_pred, scores)
        self.assertTrue(np.all(np.diff(risks) >= -1e-12))
        self.assertAlmostEqual(risks[0], 0.0)
        self.assertAlmostEqual(risks[-1], float((y_true != y_pred).mean()))

    def test_ties_are_deterministic(self):
        y = [0, 1, 0, 1]
        p = [0, 0, 1, 1]
        s = [0.5, 0.5, 0.5, 0.5]
        c1, r1 = risk_coverage_curve(y, p, s)
        c2, r2 = risk_coverage_curve(y, p, s)
        np.testing.assert_array_equal(r1, r2)


class TestSelectiveAccuracyAndThresholds(unittest.TestCase):
    def test_selective_accuracy_hand_computed(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 0]
        scores = [0.9, 0.8, 0.7, 0.1]
        acc, k = selective_accuracy(y_true, y_pred, scores, coverage=0.75)
        self.assertEqual(acc, 1.0)
        self.assertEqual(k, 3)
        acc_full, k_full = selective_accuracy(y_true, y_pred, scores,
                                              coverage=1.0)
        self.assertAlmostEqual(acc_full, 0.75)
        self.assertEqual(k_full, 4)

    def test_validation_threshold_hits_target_coverage(self):
        scores = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 0.2, 0.4, 0.6, 0.8]
        t = validation_threshold(scores, target_coverage=0.8)
        answered = np.asarray(scores) >= t
        self.assertEqual(answered.mean(), 0.8)
        self.assertAlmostEqual(t, 0.3)

    def test_threshold_on_validation_differs_from_applying_on_test(self):
        # The threshold picked on validation may cover a different fraction
        # on test; apply_threshold must report the ACHIEVED coverage.
        val_scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
        t = validation_threshold(val_scores, target_coverage=0.8)  # = 0.2
        y_true = [0] * 5 + [1] * 5
        y_pred = y_true[:]
        test_scores = [0.9, 0.85, 0.8, 0.75, 0.7, 0.5, 0.3, 0.25, 0.22, 0.1]
        out = apply_threshold(y_true, y_pred, test_scores, t)
        self.assertEqual(out["threshold"], t)
        self.assertEqual(out["coverage"], 0.9)   # achieved, not 0.8
        self.assertEqual(out["selective_accuracy"], 1.0)

    def test_apply_threshold_reports_deferred_accuracy(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 0]
        out = apply_threshold(y_true, y_pred, [0.9, 0.8, 0.7, 0.1], 0.5)
        self.assertEqual(out["n_deferred"], 1)
        self.assertAlmostEqual(out["accuracy_on_deferred"], 0.0)

    def test_empty_answer_set_is_reported_honestly(self):
        out = apply_threshold([0, 1], [0, 1], [0.1, 0.2], threshold=0.5)
        self.assertEqual(out["n_answered"], 0)
        self.assertTrue(np.isnan(out["selective_accuracy"]))
        self.assertAlmostEqual(out["accuracy_on_deferred"], 1.0)

    def test_invalid_coverage_raises(self):
        with self.assertRaises(ValueError):
            validation_threshold([0.5], target_coverage=0.0)

    def test_coverage_halves_round_up_not_to_even(self):
        # 0.85 of 10 = 8.5 -> answer 9 (round() would give 8, i.e. 80%).
        # 0.45 of 10 = 4.5 -> answer 5 (round() would give 4).
        scores = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        y = [0] * 10
        self.assertEqual(selective_accuracy(y, y, scores, coverage=0.85)[1], 9)
        self.assertEqual(selective_accuracy(y, y, scores, coverage=0.45)[1], 5)
        self.assertAlmostEqual(
            validation_threshold(scores, target_coverage=0.85), 0.2)

    def test_empty_input_is_refused(self):
        with self.assertRaises(ValueError):
            validation_threshold([], target_coverage=0.8)
        with self.assertRaises(ValueError):
            apply_threshold([], [], [], threshold=0.5)


class TestAbstainReport(unittest.TestCase):
    def test_report_structure_and_operating_points(self):
        val, test = _synthetic()
        report = abstain_report(*test, y_true_val=val[0],
                                y_pred_val=val[1], scores_val=val[2])
        self.assertIn("overall_accuracy", report)
        self.assertEqual(report["threshold_source"], "validation")
        self.assertEqual(set(report["operating_points"]),
                         {"0.80", "0.85", "0.90"})
        self.assertEqual(len(report["curve"]["coverage"]),
                         len(report["curve"]["risk"]))
        self.assertEqual(report["n_test"], 250)

    def test_selective_accuracy_grows_as_coverage_shrinks(self):
        # In this synthetic set every error is ranked below every correct
        # case (error scores <= 0.4, correct scores >= 0.6), so answering
        # LESS strictly increases the accuracy on the answered prefix.
        val, test = _synthetic()
        report = abstain_report(*test, y_true_val=val[0],
                                y_pred_val=val[1], scores_val=val[2])
        acc_90 = report["operating_points"]["0.90"]["selective_accuracy"]
        acc_85 = report["operating_points"]["0.85"]["selective_accuracy"]
        acc_80 = report["operating_points"]["0.80"]["selective_accuracy"]
        self.assertLess(acc_90, acc_85)
        self.assertLess(acc_85, acc_80)
        # And abstaining helps: every selective accuracy beats the plain
        # accuracy of answering everything.
        self.assertGreater(acc_90, report["overall_accuracy"])

    def test_thresholds_descend_with_coverage(self):
        val, test = _synthetic()
        report = abstain_report(*test, y_true_val=val[0],
                                y_pred_val=val[1], scores_val=val[2])
        ts = [report["operating_points"][c]["threshold"]
              for c in ("0.80", "0.85", "0.90")]
        self.assertTrue(ts[0] >= ts[1] >= ts[2])

    def test_report_without_validation_says_so(self):
        _, test = _synthetic()
        report = abstain_report(*test)
        self.assertIn("demo only", report["threshold_source"])


class TestPlot(unittest.TestCase):
    def test_plot_writes_a_real_file(self):
        import matplotlib
        matplotlib.use("Agg")
        from src.abstain import plot_risk_coverage
        val, test = _synthetic()
        report = abstain_report(*test, y_true_val=val[0],
                                y_pred_val=val[1], scores_val=val[2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fig.png"
            plot_risk_coverage(report, save_path=path)
            self.assertTrue(path.exists() and path.stat().st_size > 0)


class TestAuditFixGuards(unittest.TestCase):
    """Guards added by the 2026-12-08 code audit (D-06, D-07): edge cases
    that were silently tolerated before must now fail loudly."""

    def test_selective_accuracy_refuses_nonpositive_coverage(self):
        val, _test = _synthetic()
        with self.assertRaises(ValueError):
            selective_accuracy(*val, coverage=0.0)
        with self.assertRaises(ValueError):
            selective_accuracy(*val, coverage=-0.5)

    def test_selective_accuracy_refuses_coverage_above_one(self):
        val, _test = _synthetic()
        with self.assertRaises(ValueError):
            selective_accuracy(*val, coverage=1.5)

    def test_report_rejects_partial_validation_arguments(self):
        # Labels without scores (or scores without labels) used to fall back
        # to a test-split threshold silently - now it must raise.
        val, test = _synthetic()
        with self.assertRaises(ValueError):
            abstain_report(*test, y_true_val=val[0], y_pred_val=val[1],
                           scores_val=None)
        with self.assertRaises(ValueError):
            abstain_report(*test, y_true_val=None, y_pred_val=None,
                           scores_val=val[2])
        with self.assertRaises(ValueError):
            abstain_report(*test, y_true_val=val[0], y_pred_val=None,
                           scores_val=val[2])

    def test_report_still_accepts_all_or_none_validation(self):
        val, test = _synthetic()
        r_all = abstain_report(*test, y_true_val=val[0], y_pred_val=val[1],
                               scores_val=val[2])
        r_none = abstain_report(*test)
        self.assertEqual(r_all["threshold_source"], "validation")
        self.assertEqual(r_none["threshold_source"], "test (demo only)")


class TestAllAnsweredEdgeAuditFix(unittest.TestCase):
    """Audit fix F-01: when EVERY case is answered, the deferred set is empty.
    Its accuracy is undefined, so the contract is an explicit NaN - and no
    numpy RuntimeWarning about the mean of an empty slice may escape."""

    def test_all_answered_reports_nan_deferred_without_warning(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # any warning fails the test
            out = apply_threshold([0, 1, 0], [0, 1, 1],
                                  [0.9, 0.8, 0.7], threshold=0.5)
        self.assertEqual(out["n_answered"], 3)
        self.assertEqual(out["n_deferred"], 0)
        self.assertEqual(out["coverage"], 1.0)
        self.assertAlmostEqual(out["selective_accuracy"], 2 / 3)
        self.assertTrue(np.isnan(out["accuracy_on_deferred"]))

    def test_report_at_full_coverage_stays_quiet(self):
        # The 1.0 operating point in an abstain_report hits the same edge
        # through abstain_report -> validation_threshold -> apply_threshold.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            report = abstain_report([0, 1, 0, 1], [0, 1, 0, 1],
                                    [0.9, 0.8, 0.7, 0.6],
                                    coverages=(1.0,))
        point = report["operating_points"]["1.00"]
        self.assertEqual(point["n_answered"], 4)
        self.assertTrue(np.isnan(point["accuracy_on_deferred"]))


if __name__ == "__main__":
    unittest.main()
