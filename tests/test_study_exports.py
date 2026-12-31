"""Fixture checks for the retrospective export comparison. Never load a model."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from scripts.check_study_exports import compare, group_key


def test_distinguish_small_numeric_changes_from_serialization(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    data = np.ones(10, dtype=np.float32)
    save_file({"weight": data}, a)
    save_file({"weight": data}, b, metadata={"note": "different file"})
    assert a.read_bytes() != b.read_bytes()
    assert not compare(a, b)
    data[2] = np.nextafter(data[2], np.float32(0))
    save_file({"weight": data}, b)
    assert compare(a, b)["weight"]["changed"] == 1
    save_file({"weight": data.reshape(2, 5)}, b)
    with pytest.raises(ValueError):
        compare(a, b)


def test_pair_only_comparable_arms():
    base = {"mode": "direct", "seed": 1, "levels": 0, "id": "06", "lr": .001}
    assert group_key(base) == group_key(dict(base, lr=.004, id="99", tuning="primary"))
    assert group_key(base) != group_key(dict(base, matched=True))
    assert group_key(base) != group_key(dict(base, seed=2))
