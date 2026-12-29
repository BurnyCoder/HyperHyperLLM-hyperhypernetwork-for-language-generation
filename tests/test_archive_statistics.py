"""Synthetic controls for the standalone NumPy archive verifier. No project imports."""

import runpy
import unittest
from pathlib import Path

import numpy as np

# A console-script pytest invocation need not put the project root on sys.path.
verifier = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify_archive_statistics.py"))
choose, estimate, score = (verifier[name] for name in ("choose", "estimate", "score"))


class ArchiveTests(unittest.TestCase):
    def test_denominator_and_accuracy(self):
        # A story mean would be 2, whereas six tokens contribute 16 nats.
        n = np.array([1, 5])
        a = {"loss": np.array([1.0, 15.0]), "count": n, "correct": np.array([1.0, 2.0])}
        result = score(a, n)
        self.assertAlmostEqual(result["nll"], 16 / 6)
        self.assertEqual(result["accuracy"], 0.5)
        for invalid in ([0.0, 2.2], [2, 1], [-1, 0]):
            with self.assertRaises(ValueError):
                score(dict(a, correct=np.array(invalid)), n)
        with self.assertRaises(ValueError):
            score(a, n[::-1])

    def test_bootstrap_whole_pairs_and_transform(self):
        # Both adjacent pairs have a fixed log ratio, individual stories do not.
        n = np.array([1, 1, 5, 5])
        difference = np.array([0.0, 2.0, 2.0, 8.0])
        result = estimate(difference, n, pairs=True, relative=True)
        for name in ("delta", "low", "high"):
            self.assertAlmostEqual(result[name], np.expm1(1.0))
        self.assertLess(estimate(difference, n)["low"], 1.0)

    def test_choose_lower_rate_within_tolerance_of_global_minimum(self):
        self.assertEqual(choose({0.002: 1.00009, 0.001: 1.00018, 0.004: 1.0}), 0.002)
        self.assertEqual(choose({0.002: 1.0, 0.001: float("inf")}), 0.002)
