"""The 2383 print-stock MTF: digitised datasheet curves, fitted kernel, declared option."""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.film import (
    PRINT_MTF_OPTIONS,
    PRINT_PATHS,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    load_kodak_2383,
    load_vision3_500t,
    print_stage_mtf,
)
from celcam.film.print import apply_print_mtf, print_mtf_spec
from celcam.optics.film_format import LEGACY_10UM_PITCH

DATA = files("celcam").joinpath("data")
RASTER = Path(__file__).resolve().parents[1] / "runs/sprint/k2383p-5.png"


@pytest.fixture(scope="module")
def stocks():
    # the K75P proxy fit reads the CIE observer from Mitsuba, which needs a variant set
    configure()
    negative, print_stock = load_vision3_500t(), load_kodak_2383()
    return negative, print_stock, fit_k75p_neutral_proxy_500t_2383(negative, print_stock).light


def _load(name: str) -> dict:
    return json.loads(DATA.joinpath(name).read_text())


def test_options_are_declared_with_safe_defaults(stocks) -> None:
    assert PRINT_MTF_OPTIONS == ("none", "kodak_2383_datasheet")
    assert PRINT_PATHS == ("contact_1to1",)
    _, print_stock, light = stocks
    pipe = PrintPipeline(print_stock, light)
    assert pipe.print_mtf == "none" and pipe.print_path == "contact_1to1"
    with pytest.raises(ValueError, match="print_mtf"):
        PrintPipeline(print_stock, pipe.light, print_mtf="sharp")
    with pytest.raises(ValueError, match="print_path"):
        PrintPipeline(print_stock, pipe.light, print_path="projection")


def test_digitised_trace_has_provenance_and_the_expected_shape() -> None:
    d = _load("kodak_2383_mtf_digitized.json")
    assert d["source"]["page"] == 5 and "Modulation-Transfer" in d["source"]["document"]
    if RASTER.exists():  # the raster lives under runs/, outside the package
        assert hashlib.sha256(RASTER.read_bytes()).hexdigest() == d["source"]["raster_sha256"]
    assert d["axes"]["calibration_max_residual_px"]["x"] < 0.5
    assert d["axes"]["calibration_max_residual_px"]["y"] < 0.5
    rows = {r["f_cyc_per_mm"]: r for r in d["table"]}
    # B falls fastest, G is the flat curve (about 80 % to 60 cyc/mm), R between them
    for f in (30, 40, 50, 60):
        r, g, b = (rows[f][c]["response_pct"] for c in "RGB")
        assert b < r < g
    assert 75 < rows[60]["G"]["response_pct"] < 85
    assert 30 < rows[60]["B"]["response_pct"] < 40
    assert 55 < rows[60]["R"]["response_pct"] < 68


def test_fit_reproduces_the_digitised_curves() -> None:
    fit = _load("kodak_2383_mtf_fit.json")
    for name in "RGB":
        assert fit["fit"][name]["rms_ln_residual"] < 0.03
        # every fitted point within 1.5 digitisation sigma (a 1 px trace error is 1 sigma)
        assert max(abs(r["residual_over_sigma"]) for r in fit["residuals"][name]) < 1.5
    # analytic model agrees with the stored fit table
    f = np.array([30.0, 60.0])
    for ch, name in enumerate("RGB"):
        stored = {r["f_cyc_per_mm"]: r["fit_pct"] for r in fit["residuals"][name]}
        np.testing.assert_allclose(
            print_stage_mtf("kodak_2383_datasheet", ch, f) * 100.0,
            [stored[30.0], stored[60.0]],
            atol=0.02,
        )


def test_none_is_identity_and_the_kernel_matches_its_analytic_mtf() -> None:
    x = np.random.default_rng(0).uniform(0.1, 1.0, (8, 8, 3))
    assert apply_print_mtf(x, 5.0, "none") is x
    np.testing.assert_array_equal(print_stage_mtf("none", 0, np.array([10.0])), [1.0])
    # 2.5 um/px (200 cyc/mm Nyquist) keeps the pixel-footprint term small; see below
    pitch = 2.5
    n = 1024
    for freq in (20.0, 50.0):
        # grating on an integer number of cycles so the FFT amplitude is exact
        cycles = round(freq * n * pitch / 1000.0)
        f_actual = cycles / (n * pitch / 1000.0)
        grating = 1.0 + 0.4 * np.cos(2 * np.pi * cycles * np.arange(n) / n)
        image = np.broadcast_to(grating[None, :, None], (64, n, 3)).copy()
        out = apply_print_mtf(image, pitch, "kodak_2383_datasheet")
        for ch in range(3):
            amp = (
                np.abs(np.fft.rfft(out[32, :, ch]))[cycles]
                / np.abs(np.fft.rfft(grating))[cycles]
            )
            model = float(print_stage_mtf("kodak_2383_datasheet", ch, f_actual))
            # The discrete taps integrate each Gaussian over the pixel footprint, which adds
            # ~p^2/12 variance to an already box-sampled image (film_stage_mtf documents the
            # same omission). At 0.2 cyc/px that is a ~1 % effect on the narrow component.
            assert abs(amp - model) < 0.02, (freq, ch, amp, model)
        assert out.mean() == pytest.approx(image.mean(), rel=1e-3)  # energy conserving


def test_pipeline_applies_it_before_development_and_needs_a_pitch(stocks) -> None:
    stock, print_stock, light = stocks
    exposure = np.full((48, 48, 3), 0.05)
    exposure[:, 24:] = 0.5  # a hard exposure edge
    neg = NegativePipeline(
        stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(exposure)
    base = PrintPipeline(print_stock, light).process(neg)
    soft = PrintPipeline(print_stock, light, print_mtf="kodak_2383_datasheet")
    with pytest.raises(ValueError, match="pitch_um"):
        soft.process(neg)
    out = soft.process(neg, pitch_um=10.0)
    # the exposure, not just the density, was blurred: the edge column differs, a far
    # flat column does not
    assert not np.allclose(out.layer_exposure[:, 24], base.layer_exposure[:, 24], rtol=1e-3)
    np.testing.assert_allclose(out.layer_exposure[:, 4], base.layer_exposure[:, 4], rtol=2e-3)
    assert print_mtf_spec("kodak_2383_datasheet").halation_strength == (0.0, 0.0, 0.0)
