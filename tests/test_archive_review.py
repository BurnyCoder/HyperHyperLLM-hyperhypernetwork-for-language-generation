"""Use small fixtures to check that publication drift cannot pass silently."""
import runpy
from pathlib import Path

import pytest

review = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/archive_review.py"))


def test_preserve_examples_and_repeated_figures():
    original = "![a](docs/plot.png)\n<p><em>Prompt</em> output</p>\n![b](docs/plot.png)"
    assert review["retention"](original, original + "\nNew text") == {"images": 2, "examples": 1}
    for changed in (original.splitlines()[0], original.replace(" output", ""), original[:-1]):
        with pytest.raises(ValueError):
            review["retention"](original, changed)


def test_exact_configurations_even_when_amended():
    first = [{"id": "01", "seed": 0}]
    review["preserved"](first, first + [{"id": "02"}])
    for changed in ([], first * 2, [{"id": "01", "seed": 1}]):
        with pytest.raises(ValueError):
            review["preserved"](first, changed)
