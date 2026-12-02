"""Phase 19 synthetic shot-context tests."""

import numpy as np
import pytest

from celcam.benchmark.ocean_shimmer_shot import build_ocean_background


@pytest.mark.parametrize("kind", ["overhead", "horizon"])
def test_ocean_background_is_deterministic_bounded_and_not_flat(kind: str) -> None:
    first = build_ocean_background(128, kind)
    second = build_ocean_background(128, kind)
    assert first.shape == (128, 128, 3)
    assert np.array_equal(first, second)
    assert np.min(first) >= 0 and np.max(first) <= 0.9
    assert float(np.std(first)) > 0.01


def test_ocean_background_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="kind"):
        build_ocean_background(128, "lake")
