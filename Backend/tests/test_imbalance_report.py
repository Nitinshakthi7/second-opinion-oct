"""Test for the logit adjustment of src/imbalance_report.py.

Run from Backend/:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import numpy as np                                                    # noqa: E402

from src.imbalance_report import logit_adjust                         # noqa: E402


class TestLogitAdjust(unittest.TestCase):
    def test_uniform_prior_keeps_argmax_and_skewed_prior_flips_it(self):
        probs = np.array([[0.6, 0.4], [0.2, 0.8]])
        same = logit_adjust(probs, np.array([0.5, 0.5]))
        np.testing.assert_array_equal(same.argmax(axis=1), [0, 1])
        flipped = logit_adjust(probs, np.array([0.9, 0.1]))
        self.assertEqual(flipped[0].argmax(), 1)     # the rare class now wins
        np.testing.assert_allclose(flipped.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
