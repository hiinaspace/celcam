"""Statistical contract of the fitted grain surrogate, independent of the renderer."""

from dataclasses import replace

import numpy as np
import pytest

from celcam.film import GrainSpec, NegativePipeline, load_vision3_500t
from celcam.film.fast_grain import apply_fast_grain, fit_fast_grain, radial_power
from celcam.film.negative import GrainMode, apply_grain
from celcam.optics.film_format import film_format


@pytest.mark.parametrize("mode", [GrainMode.exact, GrainMode.fast])
def test_pipeline_seed_determinism_and_off(mode):
    stock = load_vision3_500t()
    fmt = film_format("academy_35")
    exposure = np.full((fmt.height_px(96), 96, 3), 0.1)
    pipe = NegativePipeline(stock, fmt, halation=None, grain_mode=mode, seed=7)
    a = pipe.process_exposure(exposure).layer_density
    assert np.array_equal(a, pipe.process_exposure(exposure).layer_density)
    assert not np.array_equal(a, replace(pipe, seed=8).process_exposure(exposure).layer_density)
    off = replace(pipe, grain_mode=GrainMode.off).process_exposure(exposure).layer_density
    disabled = replace(pipe, grain=None).process_exposure(exposure).layer_density
    assert np.array_equal(off, disabled)
    assert np.array_equal(
        off, replace(pipe, grain=None, seed=9).process_exposure(exposure).layer_density
    )


@pytest.mark.parametrize("structure", ["white", "dye_cloud"])
@pytest.mark.parametrize("pitch", [21.43125, 10.715625, 5.0])
def test_fit_matches_held_out_flat_fields(structure, pitch):
    stock = load_vision3_500t()
    spec = GrainSpec(structure=structure)
    maxima = np.ptp(stock.density_curves, axis=0)
    # Held-out seed and levels, not the training fields or interpolation knots.
    for fraction in [0.02, 0.10, 0.37, 0.73, 0.98]:
        density = np.broadcast_to(maxima * fraction, (256, 256, 3))
        exact = apply_grain(density, stock, pitch, spec, seed=37) - density
        fast = apply_fast_grain(density, stock, pitch, spec, seed=37) - density
        assert fast.std((0, 1)) == pytest.approx(exact.std((0, 1)), rel=0.08)
        assert abs(fast.mean((0, 1)) - exact.mean((0, 1))).max() < 0.001
        for c in range(3):
            _, a = radial_power(exact[..., c])
            _, b = radial_power(fast[..., c])
            assert np.sum(abs(a - b)) / np.sum(a) < 0.18


def test_fit_tracks_stock_and_pitch_and_bounds_cache_inputs():
    stock = load_vision3_500t()
    spec = GrainSpec(structure="dye_cloud")
    fit = fit_fast_grain(stock, 21.43125, spec)
    assert fit_fast_grain(stock, 21.43125, spec) is fit
    other = replace(stock, density_curves=stock.density_curves * 0.5)
    assert fit_fast_grain(other, 21.43125, spec).std[16] == pytest.approx(fit.std[16] * 0.5)
    assert fit_fast_grain(stock, 10.715625, spec).std[16].min() > fit.std[16].min()
    with pytest.raises(ValueError, match="positive"):
        fit_fast_grain(stock, 0, spec)
    with pytest.raises(ValueError):
        NegativePipeline(stock, film_format("academy_35"), grain_mode="unknown")
