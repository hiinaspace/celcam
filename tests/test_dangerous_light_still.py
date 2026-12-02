"""Phase 12 integrated still construction and convergence tests."""

from __future__ import annotations

import numpy as np
import pytest

from celcam.benchmark.dangerous_light_still import (
    _convergence,
    build_still_artwork,
    build_still_matte,
)


def test_still_inputs_are_deterministic_bounded_and_aligned() -> None:
    artwork = build_still_artwork(128)
    matte = build_still_matte(128)
    assert artwork.shape == matte.shape == (128, 128, 3)
    assert np.array_equal(artwork, build_still_artwork(128))
    assert np.array_equal(matte, build_still_matte(128))
    assert 0 <= np.min(artwork) <= np.max(artwork) <= 1
    assert 0 <= np.min(matte) <= np.max(matte) <= 1
    assert np.count_nonzero(matte) > 0
    assert set(np.unique(matte)) == {0.0, 1.0}


def test_still_input_rejects_too_small_resolution() -> None:
    with pytest.raises(ValueError, match="at least 64"):
        build_still_artwork(32)


def test_convergence_selects_first_passing_level() -> None:
    base = np.ones((8, 8, 3))
    support = np.ones((8, 8), dtype=bool)
    rows, selected = _convergence({64: [base, base], 256: [base, base]}, support)
    assert selected == 64
    assert rows[0]["passed"] == 1.0
