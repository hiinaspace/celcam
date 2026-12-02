"""Common-random-number grain (p23 R6): the realisation is a function of
(seed, layer, absolute pixel position), not of the density or the stream state."""

from __future__ import annotations

import numpy as np

from celcam.benchmark.format_calibration import d1_exposure
from celcam.film import (
    GrainSpec,
    NegativePipeline,
    halation_spec_for_scatter_profile,
    load_vision3_500t,
)
from celcam.film.negative import apply_grain, develop_layers, position_normal_field
from celcam.film_measure import highpass_correlation, rms_granularity
from celcam.optics.film_format import LEGACY_10UM_PITCH


def test_position_field_is_a_pure_function_of_position() -> None:
    full = position_normal_field(3, 1, 120, 160)
    crop = position_normal_field(3, 1, 30, 40, row0=17, col0=29)
    np.testing.assert_array_equal(full[17:47, 29:69], crop)
    assert not np.array_equal(full, position_normal_field(3, 2, 120, 160))  # layer
    assert not np.array_equal(full, position_normal_field(4, 1, 120, 160))  # seed
    big = position_normal_field(0, 0, 400, 400)
    assert abs(big.mean()) < 0.02 and abs(big.std() - 1.0) < 0.01
    # white at the pixel scale, and no reuse between neighbouring layers or rows
    assert abs(np.corrcoef(big[:, :-1].ravel(), big[:, 1:].ravel())[0, 1]) < 0.01
    assert abs(np.corrcoef(big[:-1].ravel(), big[1:].ravel())[0, 1]) < 0.01
    other = position_normal_field(0, 1, 400, 400)
    assert abs(np.corrcoef(big.ravel(), other.ravel())[0, 1]) < 0.01


def test_grain_responds_to_small_density_changes_only_locally() -> None:
    stock = load_vision3_500t()
    density = np.full((200, 200, 3), 0.8)
    a = apply_grain(density, stock, 5.0, GrainSpec(), seed=5)
    b = apply_grain(density * 1.03, stock, 5.0, GrainSpec(), seed=5)
    c = apply_grain(density, stock, 5.0, GrainSpec(), seed=6)
    for ch in range(3):
        fa, fb, fc = (x[..., ch] - x[..., ch].mean() for x in (a, b, c))
        assert np.corrcoef(fa.ravel(), fb.ravel())[0, 1] > 0.99
        assert abs(np.corrcoef(fa.ravel(), fc.ravel())[0, 1]) < 0.02


def test_crn_mean_and_granularity_match_the_legacy_poisson_model() -> None:
    """Selwyn granularity at D = 1 (R1: 11.7 / 10.7 / 18.3 x 1000) within 2 %."""
    stock = load_vision3_500t()
    r1 = np.array([11.7, 10.7, 18.3])
    for pitch in (5.0, 10.7):
        n = round(4000 / pitch)
        exposure = np.broadcast_to(
            np.array([d1_exposure(stock, c) for c in range(3)]), (n, n, 3)
        ).copy()
        clean = develop_layers(exposure, stock)
        crn = apply_grain(clean, stock, pitch, GrainSpec(), seed=0)
        legacy = apply_grain(clean, stock, pitch, GrainSpec(), np.random.default_rng(0))
        for ch in range(3):
            g = rms_granularity(crn[..., ch], pitch, reference=clean[..., ch])
            gl = rms_granularity(legacy[..., ch], pitch, reference=clean[..., ch])
            assert abs(g.selwyn_x1000 / r1[ch] - 1) < 0.02, (pitch, ch, g.selwyn_x1000)
            assert abs(g.selwyn_x1000 / gl.selwyn_x1000 - 1) < 0.02
            assert abs(crn[..., ch].mean() - clean[..., ch].mean()) < 0.002


def test_two_scatter_profiles_see_the_same_grain() -> None:
    """The R5 A/B confound: same seed, different scatter profile, hp correlation was 0.32."""
    stock = load_vision3_500t()
    rng = np.random.default_rng(1)
    level = np.array([d1_exposure(stock, c) for c in range(3)])
    smooth = 1.0 + 0.1 * np.sin(np.linspace(0, 3, 192))[None, :, None]
    noise = 1.0 + 0.01 * rng.standard_normal((192, 192, 3))  # render Monte Carlo noise
    exposure = level * smooth * noise
    out = {}
    for profile in ("model_default", "kodak_5219_datasheet_fit"):
        pipe = NegativePipeline(
            stock,
            LEGACY_10UM_PITCH,
            halation=halation_spec_for_scatter_profile(profile),
            grain=GrainSpec(),
            seed=11,
        )
        out[profile] = pipe.process_exposure(exposure).layer_density
    a, b = out["model_default"], out["kodak_5219_datasheet_fit"]
    for ch in range(3):
        assert highpass_correlation(a[..., ch], b[..., ch]) > 0.9
