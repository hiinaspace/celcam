"""The spectral diffusion gel. Pure construction and the power law; no rendering.

The claim that needs a renderer -- that the halo goes blue while the core goes
warm -- is a benchmark check, because it depends on transport rather than on the
coefficients.
"""

from __future__ import annotations

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.scene.gel import (
    FORWARD_ANISOTROPY,
    GELS,
    RAYLEIGH_EXPONENT,
    REFERENCE_WAVELENGTH_NM,
    gel_medium,
    gel_object,
    gel_preset,
    rayleigh_sigma,
    scattering_ratio,
)


class TestPowerLaw:
    def test_sigma_equals_its_quote_at_the_reference(self) -> None:
        grid, sigma = rayleigh_sigma(7.0)
        assert np.interp(REFERENCE_WAVELENGTH_NM, grid, sigma) == pytest.approx(7.0, rel=1e-9)

    def test_blue_scatters_more_than_red(self) -> None:
        grid, sigma = rayleigh_sigma(10.0)
        assert np.interp(450.0, grid, sigma) > np.interp(650.0, grid, sigma)

    def test_the_ratio_is_the_rayleigh_one(self) -> None:
        """4.35x at 450 against 650 nm, the number that says 'sub-wavelength'."""
        assert scattering_ratio() == pytest.approx((650 / 450) ** 4, rel=1e-12)
        assert scattering_ratio() == pytest.approx(4.35, abs=0.01)

    def test_a_zero_exponent_is_a_neutral_diffuser(self) -> None:
        """The control arm: same medium, no colour, so colour cannot come from elsewhere."""
        _, sigma = rayleigh_sigma(10.0, exponent=0.0)
        np.testing.assert_allclose(sigma, 10.0, rtol=1e-12)
        assert scattering_ratio(exponent=0.0) == pytest.approx(1.0)

    def test_sigma_is_monotonic_in_wavelength(self) -> None:
        _, sigma = rayleigh_sigma(1.0)
        assert np.all(np.diff(sigma) < 0.0)

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
    def test_a_bad_sigma_is_an_error(self, bad: float) -> None:
        with pytest.raises(ValueError, match="sigma_s"):
            rayleigh_sigma(bad)


class TestMedium:
    def test_a_clear_gel_has_no_medium(self) -> None:
        assert gel_medium(0.0) is None

    def test_the_medium_is_spectral_in_both_sigma_and_albedo(self) -> None:
        """A spectral sigma_t with a scalar albedo would tint the *absorption*."""
        medium = gel_medium(10.0, sigma_a_per_m=2.0)
        assert medium is not None
        assert medium["sigma_t"]["type"] == "irregular"
        assert medium["albedo"]["type"] == "irregular"

    def test_a_purely_scattering_gel_has_unit_albedo_everywhere(self) -> None:
        medium = gel_medium(10.0)
        assert medium is not None
        values = [float(v) for v in medium["albedo"]["values"].split(",")]
        np.testing.assert_allclose(values, 1.0, rtol=1e-12)

    def test_scattering_is_forward_by_default(self) -> None:
        """Isotropic loses half the scattered light out the back of the slab.

        Measured: with g=0 the halo stayed *warmer* than the ungelled source
        (blue ratio 2.83 against 3.02) because the blue that scattered mostly
        left the frame. At g=0.8 the halo goes to 3.92, which is the sunset
        split the gel exists to produce.
        """
        medium = gel_medium(10.0)
        assert medium is not None
        assert medium["phase"] == {"type": "hg", "g": FORWARD_ANISOTROPY}
        assert FORWARD_ANISOTROPY > 0.0

    def test_isotropic_scattering_omits_the_phase_function(self) -> None:
        medium = gel_medium(10.0, anisotropy=0.0)
        assert medium is not None
        assert "phase" not in medium


class TestObject:
    """``gel_object`` builds a Mitsuba transform, so it needs a variant set."""

    @pytest.fixture(autouse=True)
    def _variant(self) -> None:
        configure()

    def test_a_clear_gel_is_a_bare_slab(self) -> None:
        obj = gel_object(z_m=1.0)
        assert obj["type"] == "cube"
        assert "interior" not in obj

    def test_a_loaded_gel_carries_its_medium(self) -> None:
        obj = gel_object(z_m=1.0, sigma_s_per_m=10.0)
        assert obj["interior"]["type"] == "homogeneous"

    def test_smooth_by_default_so_colour_is_not_mixed_with_roughness(self) -> None:
        assert gel_object(z_m=1.0)["bsdf"]["type"] == "dielectric"
        assert gel_object(z_m=1.0, alpha=0.1)["bsdf"]["type"] == "roughdielectric"

    def test_the_exponent_reaches_the_medium(self) -> None:
        neutral = gel_object(z_m=1.0, sigma_s_per_m=10.0, exponent=0.0)
        rayleigh = gel_object(z_m=1.0, sigma_s_per_m=10.0, exponent=RAYLEIGH_EXPONENT)
        assert (
            neutral["interior"]["sigma_t"]["values"]
            != rayleigh["interior"]["sigma_t"]["values"]
        )

    @pytest.mark.parametrize(
        ("kw", "match"),
        [
            ({"thickness_m": 0.0}, "positive"),
            ({"half_extent_m": -1.0}, "positive"),
            ({"alpha": -0.5}, "alpha"),
        ],
    )
    def test_degenerate_geometry_is_an_error(self, kw: dict, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            gel_object(z_m=1.0, **kw)


class TestPresets:
    """Selectivity and forward peaking are set by the same particle size.

    A gel cannot be both strongly wavelength-selective and tightly forward
    scattering: sub-wavelength particles give lambda^-4 with a near-isotropic
    phase function, and particles at or above the wavelength give a tight halo
    with little colour. The presets exist so the two cannot be set into a
    combination that describes no real filter.
    """

    def test_selectivity_and_forward_peaking_trade_off(self) -> None:
        pairs = [gel_preset(name) for name in ("rayleigh", "intermediate", "mie", "neutral")]
        exponents = [p[0] for p in pairs]
        anisotropies = [p[1] for p in pairs]
        assert exponents == sorted(exponents, reverse=True)
        assert anisotropies == sorted(anisotropies)

    def test_rayleigh_is_near_isotropic(self) -> None:
        """The correction that cost two renders: lambda^-4 does not forward-scatter."""
        exponent, anisotropy = gel_preset("rayleigh")
        assert exponent == pytest.approx(4.0)
        assert anisotropy == pytest.approx(0.0)

    def test_the_neutral_gel_still_diffuses(self) -> None:
        exponent, anisotropy = gel_preset("neutral")
        assert exponent == 0.0
        assert anisotropy > 0.5

    def test_an_unknown_gel_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="unknown gel"):
            gel_preset("pro-mist")

    def test_every_preset_builds(self) -> None:
        for name in GELS:
            exponent, anisotropy = gel_preset(name)
            medium = gel_medium(100.0, exponent=exponent, anisotropy=anisotropy)
            assert medium is not None
