import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from analysis_extra import paired_groups  # noqa: E402
from bootstrap_ci import boot_indices  # noqa: E402


def test_paired_groups_zero_for_identical_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.normal(size=200) + y
    d, lo, hi, p = paired_groups(y, [s, s], [s], boot_indices(200, 100, rng))
    assert d == 0 and lo == 0 and hi == 0 and p == 1


def test_paired_groups_sign():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    good, noise = y + rng.normal(scale=0.5, size=300), rng.normal(size=300)
    d, lo, hi, _ = paired_groups(y, [good], [noise], boot_indices(300, 200, rng))
    assert d > 0.3 and lo > 0
