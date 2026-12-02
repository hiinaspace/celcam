"""Fast unit tests for the p1-01 RGB->spectral lift.

No rendering -- these exercise ``celcam.spectral.lift`` and
``celcam.spectral.cie`` directly, the way ``f30_rgb_spectral_lift``
(``celcam validate``) does at scale. The physics claims themselves (round-trip
tolerances) live in that fixture, with their measurements recorded there; this
file is the tight loop guarding the pure-function behaviour underneath it.
"""

from __future__ import annotations

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.spectral.cie import (
    XYZ_TO_LINEAR_SRGB,
    cie_observer_and_illuminant,
    reflectance_to_linear_srgb,
    wavelength_grid,
)
from celcam.spectral.lift import lift_srgb_reflectance


@pytest.fixture(autouse=True)
def _variant() -> None:
    # Not relying on a render test having set the variant first (see
    # test_units_and_spec.py's precedent): this file runs under
    # `-m "not render"` in pre-commit, where nothing else has.
    configure()


class TestLiftSrgbReflectance:
    def test_bounded_and_finite(self) -> None:
        # Structural guarantee (the sigmoid maps R -> (0, 1)): not a discovery
        # test, a guard that this code is on that path at all.
        wl = wavelength_grid()
        for rgb in [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.3, 0.9, 0.1), (1.0, 0.0, 1.0)]:
            r = lift_srgb_reflectance(rgb)(wl)
            assert np.all(np.isfinite(r))
            assert np.all(r >= 0.0)
            assert np.all(r <= 1.0)

    def test_black_and_white_are_flat(self) -> None:
        wl = wavelength_grid()
        assert lift_srgb_reflectance((0.0, 0.0, 0.0))(wl) == pytest.approx(0.0, abs=1e-6)
        assert lift_srgb_reflectance((1.0, 1.0, 1.0))(wl) == pytest.approx(1.0, abs=2e-4)

    @pytest.mark.parametrize(
        "bad_rgb",
        [(1.5, 0.0, 0.0), (-0.1, 0.5, 0.5), (0.5, 0.5, 1.0001), (2.0, 2.0, 2.0)],
    )
    def test_out_of_range_raises(self, bad_rgb: tuple[float, float, float]) -> None:
        # Mitsuba's own srgb plugin throws for any component outside [0, 1]
        # unless unbounded=True, which lift_srgb_reflectance never passes.
        # Asserting the throw *is* the test that we never pass it: silently
        # setting unbounded=True would make this raise nothing.
        with pytest.raises(RuntimeError, match="range"):
            lift_srgb_reflectance(bad_rgb)

    def test_in_range_boundary_does_not_raise(self) -> None:
        # 0 and 1 themselves are valid, not "out of range by one ULP".
        lift_srgb_reflectance((0.0, 1.0, 0.0))
        lift_srgb_reflectance((1.0, 1.0, 1.0))

    def test_numpy_eval_matches_mitsuba(self) -> None:
        """SpectralReflectance.__call__ is a numpy transcription of
        ``srgb_model_eval``, not a call into it (see the module docstring for
        why -- Dr.Jit call overhead at the point count the round-trip fixture
        needs). This is the regression guard tying that transcription to the
        real function: measured max deviation over 25 random colours is
        2.22e-6, consistent with float32 precision. If this ever drifts further
        than that, suspect the transcription, not Mitsuba.
        """
        import mitsuba as mi

        wl = wavelength_grid()
        wl32 = wl.astype(np.float32)
        rng = np.random.default_rng(3)
        max_diff = 0.0
        for _ in range(25):
            rgb = tuple(rng.random(3))
            reflectance = lift_srgb_reflectance(rgb)
            ours = reflectance(wl)
            coeff3 = mi.ScalarColor3f(*[float(c) for c in reflectance.coeffs])
            theirs = np.asarray(mi.srgb_model_eval(coeff3, mi.Float(wl32)))[0].astype(
                np.float64
            )
            max_diff = max(max_diff, float(np.max(np.abs(ours - theirs))))
        assert max_diff < 1e-5

    def test_repeated_product_bounded_and_monotone(self) -> None:
        wl = wavelength_grid()
        r = lift_srgb_reflectance((0.8, 0.3, 0.6))(wl)
        power = np.ones_like(r)
        for _ in range(1, 5):
            prev = power
            power = power * r
            assert np.all(power >= 0.0)
            assert np.all(power <= 1.0 + 1e-9)
            assert np.all(power <= prev + 1e-9)


class TestCieIntegration:
    def test_perfect_reflector_is_white(self) -> None:
        # reflectance == 1 everywhere must integrate to linear sRGB (1, 1, 1):
        # the normalisation in reflectance_to_linear_srgb exists specifically
        # to make this hold (see its docstring).
        wl = wavelength_grid()
        rgb = reflectance_to_linear_srgb(np.ones_like(wl), wl)
        assert rgb == pytest.approx([1.0, 1.0, 1.0], abs=2e-4)

    def test_zero_reflector_is_black(self) -> None:
        wl = wavelength_grid()
        rgb = reflectance_to_linear_srgb(np.zeros_like(wl), wl)
        assert rgb == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)

    def test_observer_tables_are_nonnegative_over_visible_range(self) -> None:
        # X-bar/Y-bar/Z-bar and D65 are physical spectral quantities; a
        # negative value would mean the table lookup, not just the round-trip,
        # is broken.
        wl = wavelength_grid()
        xbar, ybar, zbar, d65 = cie_observer_and_illuminant(wl)
        for curve in (xbar, ybar, zbar, d65):
            assert np.all(curve >= 0.0)

    def test_matrix_round_trips_its_own_inverse_reasonably(self) -> None:
        # Sanity check on the hardcoded constant, not a physics claim: XYZ ->
        # RGB -> XYZ via the standard sRGB/D65 matrices should be close to the
        # identity for a well-conditioned matrix.
        assert XYZ_TO_LINEAR_SRGB.shape == (3, 3)
        xyz = np.array([0.4, 0.3, 0.5])
        rgb = XYZ_TO_LINEAR_SRGB @ xyz
        xyz_back = np.linalg.inv(XYZ_TO_LINEAR_SRGB) @ rgb
        assert xyz_back == pytest.approx(xyz, abs=1e-9)
