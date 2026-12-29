"""Use tiny, artificial score arrays to test selection. No model or runtime imports."""

import numpy as np
import pytest

from hyperhyperllm import analysis
from hyperhyperllm.study import RUNS, digest, save


@pytest.mark.parametrize(
    "change",
    [
        "nll",
        "accuracy",
        "model",
        "stories_sha256",
        "windows",
        "label",
        "tokens",
        "scores",
        "array",
        "missing",
        "none",
    ],
)
def test_selection_rejects_stale_development_scores(tmp_path, monkeypatch, change):
    """The test archive must not vouch for a different development panel."""
    monkeypatch.setattr(analysis, "RESULTS", tmp_path)
    path = tmp_path / "01" / "dev" / "E09.0.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, loss=[2.0, 4.0], count=[1, 3], correct=[1.0, 1.0])
    split = {"sha256": "dev", "story_ids_sha256": "ordered", "targets": 4, "stories": 2}
    dev = {
        "id": "01",
        "label": "E09.0",
        "model": "checkpoint",
        "windows": "dev",
        "stories_sha256": "ordered",
        "tokens": 4,
        "stories": 2,
        "nll": 1.5,
        "accuracy": 0.5,
        "scores": {path.name: digest(path)},
    }
    save(tmp_path / "01" / "train.json", {"sha256": "checkpoint"})
    if change == "missing":
        path.unlink()
    elif change == "array":
        np.savez(path, loss=[4.0, 2.0], count=[1, 3], correct=[1.0, 1.0])
    elif change != "none":
        dev[change] = 0
    if change == "none":
        analysis.verify_development(RUNS["01"], dev, split)
    else:
        with pytest.raises(ValueError, match="development"):
            analysis.verify_development(RUNS["01"], dev, split)
