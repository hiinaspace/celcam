"""The density LUT, checked against the exact path it stands in for.

Every test here is cheap: the grids are small and the fields are a few hundred
pixels. The production-size accuracy claim belongs to the benchmark's own
per-run check, which measures the residual on a real frame at the run's own
preview scale and fails the run if it exceeds one 8-bit code value.
"""

from __future__ import annotations

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.film import (
    fit_k75p_neutral_proxy_500t_2383,
    load_kodak_2383,
    load_vision3_500t,
)
from celcam.film.lut import (
    DensityToDisplayLUT,
    build_density_lut,
    density_bounds,
    exact_density_to_display,
    measure_lut_error,
)


@pytest.fixture(scope="module")
def stocks():
    # scan_spectral_density reads the CIE observer out of Mitsuba, which needs a
    # variant set before it will hand over a Float.
    configure()
    negative, print_stock = load_vision3_500t(), load_kodak_2383()
    return negative, print_stock, fit_k75p_neutral_proxy_500t_2383(negative, print_stock).light


@pytest.fixture(scope="module")
def lut(stocks):
    negative, print_stock, light = stocks
    return build_density_lut(
        negative,
        print_stock,
        light,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
        size=24,
    )


def _sample_densities(negative, count=512, seed=0):
    lower, upper = density_bounds(negative)
    rng = np.random.default_rng(seed)
    return lower + rng.random((1, count, 3)) * (upper - lower)


class TestGrid:
    def test_the_grid_reproduces_the_exact_path_at_its_own_nodes(self, lut, stocks):
        """The strongest statement available: at a node there is no interpolation.

        If this fails, the build and the reference have diverged, which is a
        different and worse bug than interpolation error.
        """
        negative, print_stock, light = stocks
        n = lut.size
        idx = np.array([[0, 0, 0], [n - 1, n - 1, n - 1], [5, 11, 19], [n - 1, 0, 7]])
        density = np.stack([lut.lower + (i / (n - 1)) * (lut.upper - lut.lower) for i in idx])[
            None, ...
        ]
        exact = exact_density_to_display(
            density,
            negative,
            print_stock,
            light,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        )
        np.testing.assert_allclose(lut.apply(density), exact, rtol=1e-9, atol=1e-12)

    def test_a_node_query_hits_the_stored_value(self, lut):
        for i, j, k in ((0, 0, 0), (3, 7, 2), (lut.size - 1, lut.size - 1, lut.size - 1)):
            n = lut.size
            density = lut.lower + np.array([i, j, k]) / (n - 1) * (lut.upper - lut.lower)
            np.testing.assert_allclose(lut.apply(density), lut.grid[i, j, k], atol=1e-12)


class TestAccuracy:
    def test_interpolation_error_falls_with_grid_size(self, stocks):
        """Trilinear is O(h^2), so refining must actually help.

        A LUT that stopped improving would mean the residual was coming from
        somewhere other than resolution -- the standing worry being the print
        stock's piecewise-linear H-D curve -- and would invalidate choosing the
        production size by refinement.
        """
        negative, print_stock, light = stocks
        density = _sample_densities(negative)
        errors = []
        for size in (8, 16, 32):
            table = build_density_lut(
                negative,
                print_stock,
                light,
                endpoint="k75p_projector",
                chromatic_adaptation=True,
                size=size,
            )
            exact = exact_density_to_display(
                density,
                negative,
                print_stock,
                light,
                endpoint="k75p_projector",
                chromatic_adaptation=True,
            )
            errors.append(float(np.sqrt(np.mean((table.apply(density) - exact) ** 2))))
        assert errors[1] < errors[0] / 2.0
        assert errors[2] < errors[1] / 2.0

    def test_the_residual_is_reported_in_code_values(self, lut, stocks):
        negative, print_stock, light = stocks
        density = _sample_densities(negative, seed=3)
        report = measure_lut_error(
            lut, density, negative, print_stock, light, display_scale=0.5
        )
        assert report["fraction_outside_grid"] == 0.0
        assert report["rms_code_values"] <= report["max_abs_code_values"]
        assert 0.0 <= report["fraction_of_pixels_differing_8bit"] <= 1.0


class TestDomain:
    def test_bounds_cover_what_development_can_produce(self, stocks):
        """Plus grain headroom: the particle draw overshoots the H-D maximum."""
        negative, _, _ = stocks
        lower, upper = density_bounds(negative)
        span = np.max(negative.density_curves, axis=0) - np.min(negative.density_curves, axis=0)
        np.testing.assert_allclose(lower, 0.0)
        assert np.all(upper > span)

    def test_queries_outside_the_grid_clamp_rather_than_extrapolate(self, lut):
        """Off the sampled box the map is off the H-D curve; do not invent film."""
        far = lut.upper + 10.0
        np.testing.assert_allclose(lut.apply(far), lut.grid[-1, -1, -1], atol=1e-12)
        # One of the two is inside, so the reported fraction is a half, not one.
        assert lut.fraction_outside(np.stack([far, lut.lower])) == 0.5
        assert lut.fraction_outside(np.stack([far, far])) == 1.0
        assert lut.fraction_outside(lut.lower[None, :]) == 0.0

    def test_apply_preserves_leading_shape(self, lut):
        for shape in ((4, 5), (7,), (2, 3, 4)):
            density = np.full((*shape, 3), 0.4)
            assert lut.apply(density).shape == (*shape, 3)


class TestValidation:
    def test_a_non_cubic_grid_is_rejected(self):
        with pytest.raises(ValueError, match="cubic"):
            DensityToDisplayLUT(
                grid=np.zeros((4, 5, 4, 3)),
                lower=np.zeros(3),
                upper=np.ones(3),
                endpoint="d65_scan",
                chromatic_adaptation=False,
            )

    def test_a_degenerate_span_is_rejected(self):
        with pytest.raises(ValueError, match="positive density span"):
            DensityToDisplayLUT(
                grid=np.zeros((4, 4, 4, 3)),
                lower=np.ones(3),
                upper=np.ones(3),
                endpoint="d65_scan",
                chromatic_adaptation=False,
            )

    def test_a_one_sample_axis_is_rejected(self, stocks):
        negative, print_stock, light = stocks
        with pytest.raises(ValueError, match="at least two samples"):
            build_density_lut(
                negative,
                print_stock,
                light,
                endpoint="d65_scan",
                chromatic_adaptation=False,
                size=1,
            )

    def test_wrong_channel_count_is_an_error(self, lut):
        with pytest.raises(ValueError, match="three layer densities"):
            lut.apply(np.zeros((4, 4)))
