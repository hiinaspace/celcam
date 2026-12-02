"""Declared dye-cloud grain structure (p23 R6)."""

from __future__ import annotations

import numpy as np
import pytest

from celcam.benchmark.format_calibration import d1_exposure
from celcam.film import GrainSpec, load_vision3_500t
from celcam.film.negative import (
    DYE_CLOUD_PRIOR_UM,
    GRAIN_STRUCTURES,
    apply_grain,
    develop_layers,
    dye_cloud_kernel_1d,
)
from celcam.film_measure import lag1_correlation, rms_granularity

CLOUD = GrainSpec(structure="dye_cloud")


def _d1_patch(stock, pitch: float, size_um: float = 6000.0):
    n = round(size_um / pitch)
    exposure = np.broadcast_to(
        np.array([d1_exposure(stock, c) for c in range(3)]), (n, n, 3)
    ).copy()
    return develop_layers(exposure, stock)


def test_structure_is_declared_and_defaults_to_white() -> None:
    assert GRAIN_STRUCTURES == ("white", "dye_cloud")
    assert GrainSpec().structure == "white"
    assert GrainSpec().dye_cloud_um == DYE_CLOUD_PRIOR_UM
    with pytest.raises(ValueError, match="unknown grain structure"):
        GrainSpec(structure="clumpy")
    stock = load_vision3_500t()
    with pytest.raises(ValueError, match="seed"):  # legacy rng stream stays white-only
        apply_grain(np.full((8, 8, 3), 0.5), stock, 5.0, CLOUD, np.random.default_rng(0))


def test_cloud_kernel_is_normalised_and_scales_with_size() -> None:
    k = dye_cloud_kernel_1d(8.0, 5.0)
    assert k.sum() == pytest.approx(1.0)
    assert dye_cloud_kernel_1d(8.0, 5.0).size > dye_cloud_kernel_1d(8.0, 10.7).size
    assert dye_cloud_kernel_1d(0.0, 5.0).size == 1


def test_lag1_correlation_rises_as_the_pitch_falls() -> None:
    stock = load_vision3_500t()
    lag1 = {}
    for pitch in (5.0, 10.7):
        clean = _d1_patch(stock, pitch, 3000.0)
        white = apply_grain(clean, stock, pitch, GrainSpec(), seed=2)
        cloud = apply_grain(clean, stock, pitch, CLOUD, seed=2)
        lag1[pitch] = (
            [lag1_correlation(white[..., c] - clean[..., c]) for c in range(3)],
            [lag1_correlation(cloud[..., c] - clean[..., c]) for c in range(3)],
        )
    for c in range(3):
        assert abs(lag1[5.0][0][c]) < 0.02 and abs(lag1[10.7][0][c]) < 0.02  # white
        assert lag1[5.0][1][c] > lag1[10.7][1][c] + 0.2  # 16 mm above 35 mm
        assert lag1[10.7][1][c] > 0.05  # and 35 mm is no longer white


def test_48um_granularity_is_preserved_and_resolution_independent() -> None:
    stock = load_vision3_500t()
    selwyn: dict[tuple[str, float], np.ndarray] = {}
    for pitch in (5.0, 10.7):
        clean = _d1_patch(stock, pitch)
        for label, spec in (("white", GrainSpec()), ("cloud", CLOUD)):
            vals = np.zeros(3)
            for seed in (1, 2):
                out = apply_grain(clean, stock, pitch, spec, seed=seed)
                vals += [
                    rms_granularity(
                        out[..., c], pitch, reference=clean[..., c]
                    ).selwyn_acf_x1000
                    for c in range(3)
                ] / np.array(2.0)
            selwyn[label, pitch] = vals
    for c in range(3):
        a, b = selwyn["cloud", 5.0][c], selwyn["cloud", 10.7][c]
        assert abs(a / b - 1) < 0.03, (c, a, b)
        for pitch in (5.0, 10.7):
            assert abs(selwyn["cloud", pitch][c] / selwyn["white", pitch][c] - 1) < 0.03


def test_cloud_mean_density_is_unchanged() -> None:
    stock = load_vision3_500t()
    density = np.full((300, 300, 3), 0.8)
    out = apply_grain(density, stock, 5.0, CLOUD, seed=9)
    assert np.abs(out.mean(axis=(0, 1)) - 0.8).max() < 0.005
