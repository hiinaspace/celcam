"""Phase 19 masked ocean-shimmer source tests."""

import numpy as np
import pytest

from celcam.benchmark.masked_ocean_shimmer import (
    DENSITY_COUNTS,
    build_masked_glint_field,
    build_water_mask,
)


@pytest.mark.parametrize("kind", ["overhead", "horizon"])
def test_glint_support_is_deterministic_and_inside_water(kind: str) -> None:
    mask = build_water_mask(64, kind)  # ty: ignore[invalid-argument-type]
    first = build_masked_glint_field(64, kind, "medium")  # ty: ignore[invalid-argument-type]
    second = build_masked_glint_field(64, kind, "medium")  # ty: ignore[invalid-argument-type]
    assert np.array_equal(first, second)
    assert np.all(first[~mask] == 0.0)
    assert np.any(first[mask] > 0.0)


@pytest.mark.parametrize("kind", ["overhead", "horizon"])
def test_high_density_contains_more_source_energy(kind: str) -> None:
    medium = build_masked_glint_field(64, kind, "medium")  # ty: ignore[invalid-argument-type]
    high = build_masked_glint_field(64, kind, "high")  # ty: ignore[invalid-argument-type]
    assert DENSITY_COUNTS[kind]["high"] > DENSITY_COUNTS[kind]["medium"]
    assert np.sum(high) > np.sum(medium)


def test_source_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="kind"):
        build_water_mask(64, "lake")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="density"):
        build_masked_glint_field(64, "overhead", "sparse")  # ty: ignore[invalid-argument-type]
