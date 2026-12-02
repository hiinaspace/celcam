"""Phase 9 temporal matte construction tests."""

from __future__ import annotations

import numpy as np
import pytest

from celcam.benchmark.water_shimmer import (
    FRAME_COUNT,
    SIZE,
    STEP_X_PX,
    base_shimmer_matte,
    shimmer_matte,
    wave_glass_height,
)


def test_shimmer_matte_is_sparse_deterministic_and_bounded() -> None:
    first, second = base_shimmer_matte(), base_shimmer_matte()
    assert first.shape == (SIZE, SIZE, 3)
    assert np.array_equal(first, second)
    assert 0.0 < np.count_nonzero(first) < 0.2 * first.size
    assert np.min(first) >= 0.0 and np.max(first) <= 1.0


def test_shimmer_declares_lateral_motion() -> None:
    base = base_shimmer_matte()
    assert np.array_equal(shimmer_matte(0), base)
    assert np.array_equal(shimmer_matte(3), np.roll(base, (0, 3 * STEP_X_PX), axis=(0, 1)))


def test_shimmer_rejects_frames_outside_sequence() -> None:
    with pytest.raises(ValueError, match="frame"):
        shimmer_matte(FRAME_COUNT)


def test_wave_glass_height_changes_without_changing_range() -> None:
    first, later = wave_glass_height(0), wave_glass_height(1)
    assert first.shape == (SIZE, SIZE, 3)
    assert np.min(first) == 0.0 and np.max(first) == 1.0
    assert np.min(later) == 0.0 and np.max(later) == 1.0
    assert not np.array_equal(first, later)
