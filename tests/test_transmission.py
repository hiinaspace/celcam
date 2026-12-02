"""Fast unit tests for the p1-02 Beer-Lambert transmission module.

No rendering -- these exercise ``celcam.spectral.transmission`` directly, the
way ``f31_transmission`` (``celcam validate``) does at render scale. The
render-grounded physics claims (does Mitsuba's volumetric transport actually
match these closed forms) live in that fixture; this file is the tight loop
guarding the pure-function behaviour underneath it.
"""

from __future__ import annotations

import numpy as np
import pytest

from celcam.optics.fresnel import normal_incidence_reflectance
from celcam.spectral.transmission import (
    CARRIER_SIGMA_A,
    PAINT_SIGMA_A,
    SpectralAbsorption,
    beer_lambert_transmittance,
    slab_round_trip_response,
)

ETA_GLASS = 1.5


class TestSpectralAbsorption:
    def test_interpolates_between_control_points(self) -> None:
        curve = SpectralAbsorption(
            wavelengths_nm=np.array([400.0, 550.0, 700.0]),
            sigma_a_per_m=np.array([70.0, 25.0, 3.0]),
        )
        # Exact at control points.
        assert curve(400.0) == pytest.approx(70.0)
        assert curve(550.0) == pytest.approx(25.0)
        assert curve(700.0) == pytest.approx(3.0)
        # Linear in between: midpoint of [400, 550] is 450 -> (70+25)/2 shifted
        # by the 1/3 fraction, matching plain linear interpolation.
        expected_450 = 70.0 + (450.0 - 400.0) / (550.0 - 400.0) * (25.0 - 70.0)
        assert curve(450.0) == pytest.approx(expected_450)

    def test_out_of_range_raises(self) -> None:
        curve = SpectralAbsorption(
            wavelengths_nm=np.array([400.0, 700.0]), sigma_a_per_m=np.array([10.0, 10.0])
        )
        with pytest.raises(ValueError, match="outside"):
            curve(399.0)
        with pytest.raises(ValueError, match="outside"):
            curve(701.0)

    def test_vectorised(self) -> None:
        curve = CARRIER_SIGMA_A
        wl = np.array([400.0, 500.0, 600.0])
        out = curve(wl)
        assert out.shape == (3,)
        assert np.all(out == pytest.approx(2.0))


class TestBeerLambertTransmittance:
    def test_zero_absorption_is_full_transmission(self) -> None:
        assert beer_lambert_transmittance(0.0, 1.0) == pytest.approx(1.0)

    def test_zero_thickness_is_full_transmission(self) -> None:
        assert beer_lambert_transmittance(50.0, 0.0) == pytest.approx(1.0)

    def test_negative_thickness_raises(self) -> None:
        with pytest.raises(ValueError, match="thickness"):
            beer_lambert_transmittance(1.0, -0.1)

    def test_monotone_decreasing_in_thickness(self) -> None:
        d = np.linspace(0.0, 1.0, 50)
        t = np.array([beer_lambert_transmittance(5.0, di) for di in d])
        assert np.all(np.diff(t) <= 0.0)

    def test_doubling_thickness_squares_transmittance(self) -> None:
        # T(2d) = T(d)^2 is an algebraic identity of exp(-k*d): exp(-k*2d) ==
        # exp(-k*d)**2 for any k, d -- exact to float precision, not just
        # approximately true. This is the property an RGB-derived transmission
        # representation (no thickness parameter at all) cannot have by
        # construction, which is the whole reason this card exists as separate
        # work from p1-01.
        for sigma_a in (0.1, 5.0, 50.0, 500.0):
            for d in (0.001, 0.01, 0.1, 1.0):
                t_d = beer_lambert_transmittance(sigma_a, d)
                t_2d = beer_lambert_transmittance(sigma_a, 2.0 * d)
                assert t_2d == pytest.approx(t_d**2, rel=1e-12)

    def test_spectral_input_requires_wavelengths(self) -> None:
        with pytest.raises(ValueError, match="wavelengths_nm"):
            beer_lambert_transmittance(PAINT_SIGMA_A, 0.01)

    def test_spectral_input_matches_scalar_evaluation(self) -> None:
        wl = 550.0
        sigma = PAINT_SIGMA_A(wl)
        assert beer_lambert_transmittance(PAINT_SIGMA_A, 0.02, wl) == pytest.approx(
            beer_lambert_transmittance(sigma, 0.02)
        )


class TestSlabRoundTripResponse:
    def test_lossless_slab_conserves_energy(self) -> None:
        # sigma_a = 0 (t = 1): two Fresnel interfaces with nothing absorbed
        # between them must pass all the energy they do not reflect.
        r, t = slab_round_trip_response(ETA_GLASS, 0.0, 1.0)
        assert r + t == pytest.approx(1.0, abs=1e-12)

    def test_lossless_slab_matches_textbook_closed_form(self) -> None:
        rho = normal_incidence_reflectance(ETA_GLASS)
        r, t = slab_round_trip_response(ETA_GLASS, 0.0, 1.0)
        assert r == pytest.approx(2.0 * rho / (1.0 + rho))
        assert t == pytest.approx((1.0 - rho) / (1.0 + rho))

    def test_thick_absorbing_slab_approaches_single_interface_reflectance(self) -> None:
        # As d -> infinity (t -> 0), nothing survives a round trip through the
        # medium, so R_total -> rho (only the front-face reflection survives)
        # and T_total -> 0.
        rho = normal_incidence_reflectance(ETA_GLASS)
        r, t = slab_round_trip_response(ETA_GLASS, 1e6, 1.0)
        assert r == pytest.approx(rho, abs=1e-9)
        assert t == pytest.approx(0.0, abs=1e-9)

    def test_transmittance_bounded_and_monotone_in_thickness(self) -> None:
        thicknesses = np.linspace(0.0, 2.0, 40)
        t_values = [slab_round_trip_response(ETA_GLASS, 3.0, d)[1] for d in thicknesses]
        assert np.all(np.diff(t_values) <= 1e-15)
        assert np.all(np.array(t_values) >= 0.0)
        assert np.all(np.array(t_values) <= 1.0)

    def test_energy_conserved_with_absorption(self) -> None:
        # Absorption can only remove energy: R_total + T_total <= 1 always,
        # with equality only in the lossless case.
        for sigma_a in (0.0, 1.0, 10.0, 100.0):
            r, t = slab_round_trip_response(ETA_GLASS, sigma_a, 0.05)
            assert r + t <= 1.0 + 1e-12
            assert r >= 0.0
            assert t >= 0.0
