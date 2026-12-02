"""Phase 21 physical source geometry tests."""

import numpy as np
import pytest

from celcam.benchmark.shimmer_source_geometry import (
    FAMILIES,
    build_source_family,
)
from celcam.optics.diffraction import bin_psf_to_pitch


def test_non_diffuse_families_match_energy_and_area() -> None:
    sources = [build_source_family(name) for name in FAMILIES if name != "diffuser"]
    assert all(np.sum(source) == pytest.approx(1.0, abs=5e-15) for source in sources)
    assert len({np.count_nonzero(source) for source in sources}) == 1


def test_foil_and_star_are_anisotropic_relative_to_circle() -> None:
    circle = build_source_family("circle")
    star = build_source_family("four_point_star")
    facet = build_source_family("foil_facet")
    assert not np.array_equal(circle, star)
    yy, xx = np.indices(facet.shape)
    covariance = np.cov(np.stack((xx.ravel(), yy.ravel())), aweights=facet.ravel())
    assert np.linalg.eigvalsh(covariance)[1] / np.linalg.eigvalsh(covariance)[0] > 8.0


def test_sampling_conserves_source_energy() -> None:
    source = build_source_family("diamond")
    sampled, captured = bin_psf_to_pitch(source, 2.0, 55.24)
    assert np.sum(sampled) == pytest.approx(captured, abs=5e-15)
    assert captured == pytest.approx(1.0, abs=5e-15)


def test_source_family_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="declared family"):
        build_source_family("water")
