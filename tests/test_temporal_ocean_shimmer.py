"""Phase 20 fixed-support temporal source tests."""

import numpy as np
import pytest

from celcam.benchmark.temporal_ocean_shimmer import (
    build_winking_frames,
    source_temporal_metrics,
)


@pytest.mark.parametrize("kind", ["overhead", "horizon"])
def test_temporal_source_fixes_support_and_energy(kind: str) -> None:
    base, frames = build_winking_frames(64, kind)
    metrics = source_temporal_metrics(frames, np.any(base > 0.0, axis=-1))
    assert metrics["latent_support_recovered"] is True
    assert metrics["wink_fraction"] > 0.35
    assert metrics["active_support_change_fraction"] > 0.35
    assert float(metrics["relative_energy_drift"]) < 1e-12
    assert float(metrics["temporal_cv_active_support"]) > 0.18
    assert not np.array_equal(frames[0], frames[1])


def test_temporal_source_rejects_bad_kind() -> None:
    with pytest.raises(ValueError, match="kind"):
        build_winking_frames(64, "lake")
