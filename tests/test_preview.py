"""Quick preview: pure parts (PSF energy, plate shapes, J&H lookup) and a CLI smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from celcam.cli import app
from celcam.determinism import configure
from celcam.scene.cel_import import write_png_rgba
from celcam.shot.preview import (
    PreviewCalibration,
    blur_kernel,
    box_downsample,
    build_plates,
    fft_convolve_same,
    jh_coefficients,
    run_preview,
)
from celcam.shot.preview_metrics import ciede2000, srgb8_to_lab, ssim
from celcam.shot.spec import ShotSpec, TPass
from shot_fixture import AUTH_H, AUTH_W, f_marker, make_loaded

WIDTH = 96


@pytest.fixture(scope="module", autouse=True)
def _variant():
    configure("llvm_ad_spectral")


def test_blur_kernel_is_unit_sum_and_odd():
    for disc, sigma in ((0.0, 0.0), (4.0, 0.0), (0.0, 2.5), (6.5, 1.5)):
        k = blur_kernel(disc, sigma)
        assert k.shape[0] % 2 == 1 and k.shape[0] == k.shape[1]
        assert k.sum() == pytest.approx(1.0, abs=1e-12)
    # A disc of diameter d spreads a point over about pi d^2 / 4 pixels.
    assert (blur_kernel(8.0, 0.0) > 0.5 * blur_kernel(8.0, 0.0).max()).sum() == pytest.approx(
        np.pi * 16, rel=0.15
    )


def test_convolution_conserves_energy_away_from_the_frame_edge():
    img = np.zeros((101, 121))
    img[50, 60] = 1.0
    out = fft_convolve_same(img, blur_kernel(6.0, 2.0))
    assert out.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.unravel_index(out.argmax(), out.shape) == (50, 60)


def test_box_downsample_conserves_the_mean():
    rng = np.random.default_rng(0)
    a = rng.random((120, 160, 3)).astype(np.float32)
    for shape in ((30, 40), (50, 64)):
        b = box_downsample(a, *shape)
        assert b.shape == (*shape, 3)
        assert b.mean() == pytest.approx(a.mean(), rel=1e-4)


def test_jh_lookup_matches_mitsuba():
    import mitsuba as mi

    rng = np.random.default_rng(1)
    rgb = (rng.random((40, 3)) ** 2).astype(np.float32)
    mine = jh_coefficients(rgb)
    for k in range(rgb.shape[0]):
        ref = np.asarray(mi.srgb_model_fetch(mi.ScalarColor3f(*map(float, rgb[k]))))
        assert mine[k] == pytest.approx(ref, rel=1e-4, abs=1e-6)


def test_ciede2000_reference_pairs():
    # Sharma et al. 2005 test data, pairs 1 and 7.
    a = np.array([[50.0, 2.6772, -79.7751], [50.0, 2.5, 0.0]])
    b = np.array([[50.0, 0.0, -82.7485], [73.0, 25.0, -18.0]])
    assert ciede2000(a, b) == pytest.approx([2.0425, 27.1492], abs=1e-3)
    img = np.full((12, 12, 3), 100, np.uint8)
    assert ciede2000(srgb8_to_lab(img), srgb8_to_lab(img)).max() == 0.0
    x = np.random.default_rng(0).random((40, 40))
    assert ssim(x, x) == pytest.approx(1.0)


def _shot(tmp: Path, with_t: bool = True):
    loaded = make_loaded(tmp, {"c": f_marker()})
    if not with_t:
        return loaded
    mask = np.zeros((AUTH_H, AUTH_W, 3), np.uint8)
    mask[400:700, 300:500] = 255
    write_png_rgba(mask, tmp / "t.png")
    data = loaded.spec.model_dump(mode="json")
    data["t_passes"] = [
        TPass(
            name="glow",
            mask="t.png",
            gel={"srgb": "#ff8040"},
            exposure_ratio=20.0,
            defocus_frame=0.004,
            diffusion={"spread_frame": 0.004},
        ).model_dump(mode="json")
    ]
    return loaded.model_copy(update={"spec": ShotSpec.model_validate(data)})


def test_plate_shapes_and_t_flux(tmp_path):
    built = build_plates(_shot(tmp_path), WIDTH, PreviewCalibration())
    h = built.geometry.height
    assert set(built.plates) == {"main", "glow"}
    for plate in built.plates.values():
        assert plate.shape == (h, WIDTH, 3)
        assert np.isfinite(plate).all() and plate.min() >= 0.0
    # The T pass is the unit-flux open mask spread by defocus and sheet: its flux is the
    # open fraction x ratio x ref x sheet transmission, up to vignetting and edge loss.
    info = built.info["passes"][0]
    assert info["kernel_sum"] == pytest.approx(1.0)
    assert built.plates["glow"].sum(axis=(0, 1)).min() > 0


def test_neutral_card_exposure_is_the_metered_target(tmp_path):
    """A flat 18 % grey background composites to the metered card (shade 1 at the centre)."""
    loaded = make_loaded(tmp_path, {}, bg_srgb=(118, 118, 118))  # ~18 % linear
    built = build_plates(loaded, WIDTH, PreviewCalibration(lens_sigma_um=0.0))
    h = built.geometry.height
    centre = built.plates["main"][h // 4 : 3 * h // 4, WIDTH // 4 : 3 * WIDTH // 4].mean(
        axis=(0, 1)
    )
    card = np.array(built.info["card_layers"])
    assert centre == pytest.approx(card, rel=0.06)


@pytest.mark.parametrize("grain", ["exact", "fast", "off"])
def test_cli_smoke_writes_print_plates_and_metrics(tmp_path, grain):
    loaded = _shot(tmp_path)
    spec_path = tmp_path / "shot.toml"
    d = loaded.spec.model_dump(mode="json")
    lines = [
        "[shot]",
        'name = "smoke"',
        "[film]",
        'format = "standard_16"',
        "grain = true",
        "halation = true",
        "[stock]",
        'id = "kodak_vision3_500t"',
        'stand_in_for = "test"',
        "[lens]",
        "f_number = 5.6",
        'focus_layer = "c"',
        "[stand]",
        "field_width_mm = 304.8",
        "[[layers]]",
        'kind = "background"',
        'name = "bg"',
        'image = "bg.png"',
        "[[layers]]",
        'kind = "cel"',
        'name = "c"',
        'ink = "c_ink.png"',
        'paint_id = "c_paint.png"',
        'palette = { "1" = "#0a0a0a" }',
        "[[t_passes]]",
        'name = "glow"',
        'mask = "t.png"',
        'gel = { srgb = "#ff8040" }',
        "exposure_ratio = 20.0",
        "defocus_frame = 0.004",
    ]
    del d
    spec_path.write_text("\n".join(lines) + "\n")
    out = tmp_path / "out"
    res = CliRunner().invoke(
        app,
        ["preview", str(spec_path), "--out", str(out), "--width", str(WIDTH), "--grain", grain],
    )
    assert res.exit_code == 0, res.output
    assert (out / "print_k75p.png").exists()
    assert (out / "negative_exposure_main.exr").exists()
    assert (out / "negative_exposure_glow.exr").exists()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["render"]["width"] == WIDTH and metrics["timings_s"]["total_wall"] > 0
    assert metrics["film_chain"]["grain_mode"] == grain
    assert metrics["film_chain"]["grain_enabled"] == (grain != "off")


def test_run_preview_is_deterministic_for_a_seed(tmp_path):
    loaded = _shot(tmp_path, with_t=False)
    a = run_preview(loaded, tmp_path / "a", width=WIDTH, seed=3, write_plates=False)
    b = run_preview(loaded, tmp_path / "b", width=WIDTH, seed=3, write_plates=False)
    assert np.array_equal(a.linear, b.linear)


def test_film_chain_matches_tracer_development_bit_for_bit(tmp_path):
    """Same plates, stock, format and seed must use the tracer's exact film path."""
    from celcam.film import (
        GrainSpec,
        HalationSpec,
        NegativePipeline,
        PrintPipeline,
        fit_k75p_neutral_proxy_500t_2383,
        load_kodak_2383,
        load_vision3_500t,
        scan_spectral_density,
    )
    from celcam.optics.film_format import film_format
    from celcam.shot.preview import film_chain

    loaded = _shot(tmp_path, with_t=False)
    loaded = loaded.model_copy(
        update={
            "spec": loaded.spec.model_copy(
                update={
                    "film": loaded.spec.film.model_copy(
                        update={"grain": True, "halation": True}
                    )
                }
            )
        }
    )
    built = build_plates(loaded, WIDTH, PreviewCalibration())
    spec = loaded.spec
    actual, total, _, info = film_chain(built.plates, spec, built.geometry, 7)
    stock, print_stock = load_vision3_500t(), load_kodak_2383()
    pipeline = NegativePipeline(
        stock,
        film_format(spec.film.format),
        halation=HalationSpec(),
        grain=GrainSpec(structure=spec.film.grain_structure),
        seed=7,
    )
    negative = pipeline.process_exposure(total)
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    printed = PrintPipeline(print_stock, timing.light, print_mtf=spec.film.print_mtf).process(
        negative, pitch_um=pipeline.pitch_um(total)
    )
    expected = scan_spectral_density(
        printed.spectral_density,
        printed.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb
    assert np.array_equal(actual, expected)
    assert info["print_pitch_um"] == built.geometry.pitch_um
    assert info["grain_seed"] == 7
    assert set(info["timings_s"]) == {
        "combine",
        "negative_without_grain",
        "grain",
        "print",
        "scan",
    }
