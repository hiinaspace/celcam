"""Phase 21 selected shimmer-motion tests."""

import numpy as np
import pytest

from celcam.benchmark.selected_shimmer_motion import (
    DENSITIES,
    FPS,
    FRAME_COUNT,
    build_selected_motion_frames,
)
from celcam.benchmark.temporal_ocean_shimmer import source_temporal_metrics


def test_reference_cadence_is_exact() -> None:
    assert FRAME_COUNT == 11
    assert FPS == 12.5
    assert abs(FRAME_COUNT / FPS - 0.88) < 1e-15


def test_selected_frames_fix_support_energy_and_loop_metrics() -> None:
    base, frames = build_selected_motion_frames(64, 2800, seed=12)
    assert len(frames) == FRAME_COUNT
    energies = [float(np.sum(frame)) for frame in frames]
    assert (max(energies) - min(energies)) / np.mean(energies) < 1e-12
    metrics = source_temporal_metrics(frames, np.any(base > 0.0, axis=-1))
    assert metrics["latent_support_recovered"]
    assert metrics["wink_fraction"] > 0.35
    assert len(metrics["adjacent_correlations_including_loop"]) == FRAME_COUNT


def test_density_brackets_are_nested_but_distinct() -> None:
    low, _ = build_selected_motion_frames(64, DENSITIES[0], seed=13)
    high, _ = build_selected_motion_frames(64, DENSITIES[1], seed=13)
    assert np.all(low[low > 0.0] > 0.0)
    assert np.count_nonzero(high) >= np.count_nonzero(low)
    assert np.sum(high) > np.sum(low)


def test_undeclared_density_is_rejected() -> None:
    with pytest.raises(ValueError, match="declared"):
        build_selected_motion_frames(64, 3000)
