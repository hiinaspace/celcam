"""Phase 18 deterministic source-field tests."""

import numpy as np
import pytest

from celcam.benchmark.static_shimmer import (
    build_glint_field,
    downsample_energy,
    field_statistics,
)


@pytest.mark.parametrize("kind", ["isolated", "overhead", "horizon"])
def test_glint_fields_are_deterministic_sparse_and_normalized(kind: str) -> None:
    first = build_glint_field(64, kind=kind)  # type: ignore[arg-type]
    second = build_glint_field(64, kind=kind)  # type: ignore[arg-type]
    assert first.shape == (256, 256, 3)
    assert np.array_equal(first, second)
    assert np.allclose(np.sum(first, axis=(0, 1)), 1.0)
    assert 0 < np.count_nonzero(first) < 0.2 * first.size


def test_energy_preserving_downsample_is_not_average_filter() -> None:
    field = build_glint_field(64, kind="overhead")
    reduced = downsample_energy(field)
    assert reduced.shape == (64, 64, 3)
    assert np.allclose(np.sum(reduced, axis=(0, 1)), np.sum(field, axis=(0, 1)))


def test_bounded_and_hdr_tails_have_equal_energy_but_different_statistics() -> None:
    bounded = build_glint_field(64, kind="overhead", tail="bounded")
    hdr = build_glint_field(64, kind="overhead", tail="hdr")
    assert np.allclose(np.sum(bounded, axis=(0, 1)), np.sum(hdr, axis=(0, 1)))
    assert np.max(hdr) > np.max(bounded)
    assert field_statistics(hdr)["radiance_max"] > field_statistics(bounded)["radiance_max"]


def test_invalid_source_resolution_is_rejected() -> None:
    with pytest.raises(ValueError, match="resolution"):
        build_glint_field(16, kind="isolated")
