"""Tiny hand-checkable examples for the independent score reconstruction."""

import runpy
from pathlib import Path

import numpy as np
import pytest

_script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_study_scores.py"))
choose, interval, summarize, swap_counts = (_script[k] for k in ("choose", "interval", "summarize", "swap_counts"))


def test_weighted_scores_and_padding():
    # Equal weight for each token, even when the stories differ in length.
    n = np.array([3, 1])
    total = summarize(np.array([3., 2.]), np.array([1., 1.]), n)
    assert total["nll"] == 1.25
    assert total["accuracy"] == .5
    assert total["ppl"] == pytest.approx(np.exp(1.25))
    with pytest.raises(ValueError):
        summarize(np.array([3., 2.]), np.array([1., 2.]), n)
    assert swap_counts(np.array([3, 1, 5, 6])).tolist() == [1, 1, 5, 5]


def test_resample_complete_donor_pairs():
    # Every pair has the same loss change per token, despite within-pair differences.
    change = np.array([7., -3., -2., 4.])
    n = np.array([2, 2, 1, 1])
    assert interval(change, n, pairs=True) == {"low": 1., "high": 1., "delta": 1.}
    assert interval(change, n, relative=True)["delta"] == pytest.approx(np.expm1(1.))
    assert interval(change, n)["low"] < 0


def test_lower_rate_wins_a_near_tie():
    assert choose({.001: [2., 3.], .002: [2.49998, 2.49997]})["lr"] == .001
    assert choose({.001: [2., 3.], .002: [2.4, 2.4001]})["lr"] == .002
