"""Exercise the public CLI and both conclusions on the packaged root data."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from e8_transform import E8Structure


@pytest.fixture(scope="module")
def result():
    cli = Path(__file__).resolve().parents[1] / "audit_symmetry.py"
    return json.loads(subprocess.check_output([sys.executable, "-B", str(cli)]))


def test_partial_score_misses_last_reflection(result):
    subset = result["integer_subset"]
    assert (subset["roots"], subset["sampled_label"], subset["sampled_invariance"]) == (112, "E8", 1)
    assert not subset["closed"]
    assert subset["retained_per_generator"] == [112] * 7 + [56]
    witness = subset["first_failure"]
    assert witness["generator"] == 8
    x = np.array(witness["input"])
    a = E8Structure().simple_roots[7]
    np.testing.assert_array_equal(x - (x @ a) * a, witness["image"])
    assert np.all(x == np.floor(x))
    assert np.all(np.abs(witness["image"]) == 0.5)


def test_all_generators_preserve_catalogue(result):
    full = result["catalogue"]
    assert full["roots"] == 240 and full["closed"]
    assert full["retained_per_generator"] == [240] * 8
    assert full["first_failure"] is None


def test_projections_and_orbits(result):
    p = result["projections"]
    assert (p["complex_positions"], p["complex_origin_count"]) == (13, 60)
    assert p["coxeter_positions"] == 240
    assert p["cycle_lengths"] == p["ring_populations"] == [30] * 8
    assert p["max_rotation_error"] < 1e-12
    assert p["minimum_distance"] == pytest.approx(0.04980476146, abs=1e-10)
