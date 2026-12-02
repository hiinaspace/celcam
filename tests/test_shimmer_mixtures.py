"""Phase 21 reference-conditioned shimmer-mixture tests."""

import numpy as np
import pytest

from celcam.benchmark.masked_ocean_shimmer import authored_masked_glints
from celcam.benchmark.shimmer_mixtures import (
    MIXTURES,
    SHAPE_ORDER,
    assign_mixture_classes,
    rasterize_mixture,
)


def test_mixture_assignment_is_deterministic_and_exact() -> None:
    first, angles = assign_mixture_classes(1400, "subtle_facets", seed=8)
    second, repeated_angles = assign_mixture_classes(1400, "subtle_facets", seed=8)
    assert first == second
    np.testing.assert_array_equal(angles, repeated_angles)
    assert {shape: first.count(shape) for shape in SHAPE_ORDER} == {
        "circle": 1050,
        "diamond": 280,
        "foil_facet": 70,
        "four_point_star": 0,
    }


def test_every_declared_mixture_preserves_per_point_energy() -> None:
    glints = authored_masked_glints(64, "overhead", "medium")[:20]
    for mixture in MIXTURES:
        classes, angles = assign_mixture_classes(len(glints), mixture)
        source, errors = rasterize_mixture(64, glints, classes, angles)
        assert np.max(errors) < 2e-15
        assert np.sum(source[..., 0]) == pytest.approx(
            sum(glint.radiance for glint in glints), abs=2e-14
        )


def test_size_changes_support_without_changing_energy() -> None:
    glints = authored_masked_glints(64, "overhead", "medium")[:40]
    classes, angles = assign_mixture_classes(len(glints), "mixed_irregular")
    small, _ = rasterize_mixture(64, glints, classes, angles, size_scale=0.8)
    large, _ = rasterize_mixture(64, glints, classes, angles, size_scale=1.25)
    assert np.sum(small) == pytest.approx(np.sum(large), abs=5e-14)
    assert not np.array_equal(small, large)


def test_unknown_mixture_is_rejected() -> None:
    with pytest.raises(ValueError, match="declared"):
        assign_mixture_classes(10, "water")
