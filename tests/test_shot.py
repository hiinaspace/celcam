"""Shot spec, comparator, and the photographed-cel registration contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from celcam.determinism import configure
from celcam.scene.cel_import import import_cel_arrays
from celcam.scene.matte_sequence import area_resample
from celcam.shot import load_shot
from celcam.shot.comparator import LABEL, GlowPass, flat_composite
from celcam.shot.spec import GelDecl
from shot_fixture import AUTH_H, AUTH_W, f_marker, make_loaded, render_raw

REPO = Path(__file__).resolve().parents[1]
HERO = REPO / "shots" / "night_street.toml"

# Carrier: generic CTA, total normal-incidence transmission 0.885 (late_cel_era_carrier_prior).
CARRIER_T = 0.885


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


# -------------------------------------------------------------------------- spec


def test_format_is_required_and_overridable(tmp_path):
    text = HERO.read_text()
    no_format = text.replace('format = "standard_16"', "")
    path = tmp_path / "s.toml"
    path.write_text(no_format.replace("../assets", str(REPO / "assets")))
    with pytest.raises(ValidationError, match="format"):
        load_shot(path)
    assert load_shot(path, format_override="academy_35").spec.film.format == "academy_35"


def test_stock_must_be_declared_as_a_stand_in():
    loaded = load_shot(HERO)
    assert "stand-in for period EI 100T tungsten negative" in loaded.spec.stock.label
    bad = loaded.spec.model_dump(mode="json")
    del bad["stock"]["stand_in_for"]
    with pytest.raises(ValidationError, match="stand_in_for"):
        type(loaded.spec).model_validate(bad)


def test_hero_spec_declares_two_cel_levels_and_three_t_passes():
    spec = load_shot(HERO).spec
    assert [layer.kind for layer in spec.layers] == ["background", "cel", "cel"]
    assert len(spec.t_passes) == 3
    assert spec.stand.lamps.temperature_k == 3200.0
    assert spec.stand.platen is not None
    assert spec.content_hash() == load_shot(HERO).spec.content_hash()


def test_gel_is_a_colour_or_a_spectrum_not_both():
    with pytest.raises(ValidationError):
        GelDecl(srgb="#ff0000", wavelengths_nm=[400, 700], transmission=[0, 1])
    with pytest.raises(ValidationError):
        GelDecl()
    GelDecl(wavelengths_nm=[400, 700], transmission=[0.0, 1.0])


# -------------------------------------------------------------------- comparator


def test_comparator_is_straight_alpha_over_and_labelled():
    h, w = 32, 48
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[...] = (100, 120, 140)
    ink = np.zeros((h, w, 4), dtype=np.uint8)
    ids = np.zeros((h, w), dtype=np.uint8)
    ids[8:24, 8:24] = 1
    cel = import_cel_arrays("c", ink, ids, {1: (200, 40, 40)})
    linear, srgb = flat_composite(bg, [cel], [], width=w, height=h)
    assert np.allclose(srgb[16, 16], np.array([200, 40, 40]) / 255.0, atol=1e-6)
    assert np.allclose(srgb[2, 2], np.array([100, 120, 140]) / 255.0, atol=1e-6)
    assert "DIGITAL COMPARATOR" in LABEL
    # a T-light glow adds energy around the open area, in the gel colour
    open_mask = np.zeros((h, w), dtype=bool)
    open_mask[2:6, 2:6] = True
    glow, _ = flat_composite(
        bg, [cel], [GlowPass(open_mask, GelDecl(srgb="#ff0000"))], width=w, height=h
    )
    assert glow[3, 3, 0] > linear[3, 3, 0] and np.isclose(glow[3, 3, 2], linear[3, 3, 2])


def test_hard_t_light_clears_defocus_and_diffusion_only():
    from celcam.shot.spec import with_hard_t_light

    soft = load_shot(HERO)
    hard = with_hard_t_light(soft)
    assert any(p.defocus_frame or p.defocus_mm > 0 or p.diffusion for p in soft.spec.t_passes)
    for a, b in zip(soft.spec.t_passes, hard.spec.t_passes, strict=True):
        assert b.defocus_mm == 0.0 and b.defocus_frame is None and b.diffusion is None
        assert (a.mask, a.gel, a.exposure_ratio) == (b.mask, b.gel, b.exposure_ratio)
    assert hard.spec.content_hash() != soft.spec.content_hash()


def test_comparator_blurs_a_soft_pass_by_its_measured_sigma():
    """A diffused pass is drawn as the same mask, blurred by the fitted sigma."""
    from celcam.shot.comparator import fit_blur_sigma_px, gaussian_blur

    h, w = 96, 128
    mask = np.zeros((h, w))
    mask[40:56, 50:78] = 1.0
    for true_sigma in (0.0, 3.0, 6.0):
        blurred = gaussian_blur(mask, true_sigma) if true_sigma else mask
        fitted = fit_blur_sigma_px(mask, blurred, 12.0)
        assert fitted == pytest.approx(true_sigma, abs=0.25)

    bg = np.full((h, w, 3), 10, dtype=np.uint8)
    open_mask = mask > 0
    sharp, _ = flat_composite(
        bg, [], [GlowPass(open_mask, GelDecl(srgb="#ff00ff"))], width=w, height=h
    )
    soft, _ = flat_composite(
        bg, [], [GlowPass(open_mask, GelDecl(srgb="#ff00ff"), sigma_px=6.0)], width=w, height=h
    )
    # soft: no sharp edge, energy spread outwards, peak at the gel colour
    assert soft[48, 50, 0] < sharp[48, 50, 0] or soft[48, 50, 0] == pytest.approx(1.0)
    assert soft[48, 40, 0] > sharp[48, 40, 0]


# ------------------------------------------------------------------ render tests


@pytest.fixture(scope="module", autouse=True)
def _variant():
    configure("llvm_ad_spectral")


@pytest.mark.render
@pytest.mark.parametrize("width", [128, 256])
def test_asymmetric_marker_round_trips_with_correct_orientation_and_position(tmp_path, width):
    """An F on a cel lands where the artwork says, unflipped, within 0.5 film px.

    The marker is measured as the darkening ratio against the same stand with an
    empty cel, which cancels lamp falloff and vignetting. Measured at R2:
    centroid error 0.02/0.08 px at 128 px and 0.01/0.08 px at 256 px, correlation
    with the expected coverage 0.995 against <= 0.15 for any mirror or flip.
    """
    marker = f_marker()
    with_f = render_raw(
        make_loaded(tmp_path, {"marker": marker}), tmp_path, width=width, spp=1024, seed=5
    )
    clear = render_raw(
        make_loaded(tmp_path, {"marker": np.zeros_like(marker)}),
        tmp_path,
        width=width,
        spp=1024,
        seed=5,
    )
    height = with_f.shape[0]
    dark = np.clip(1.0 - with_f[..., 1] / clear[..., 1], 0.0, 1.0)
    expected = area_resample(marker.astype(np.float64), height=height, width=width)
    yy, xx = np.indices(dark.shape)
    sig = np.where(dark < 0.1, 0.0, dark)  # drop Monte Carlo noise floor
    cx, cy = (sig * (xx + 0.5)).sum() / sig.sum(), (sig * (yy + 0.5)).sum() / sig.sum()
    ex = (expected * (xx + 0.5)).sum() / expected.sum()
    ey = (expected * (yy + 0.5)).sum() / expected.sum()
    assert abs(cx - ex) < 0.5 and abs(cy - ey) < 0.5, (cx - ex, cy - ey)
    identity = _corr(dark, expected)
    assert identity > 0.95
    for flipped in (expected[:, ::-1], expected[::-1], expected[::-1, ::-1]):
        assert _corr(dark, flipped) < 0.5 * identity


@pytest.mark.render
def test_all_transparent_cel_costs_only_the_carriers_fresnel_loss(tmp_path):
    """A clear cel over the board: light crosses the carrier twice (lamp -> board -> lens).

    Expected ratio (with cel / without) = T^2 = 0.885^2 = 0.783 for the carrier's
    normal-incidence transmission, bounded above by board<->carrier interreflection:
    the carrier returns at most rho_max = 0.12 of the board's diffuse light, which
    adds 1 / (1 - R_board * rho_max) with R_board = 0.305 (sRGB 150). Measured at R2
    over three seeds: 0.805 to 0.817 per channel, mean 0.811 (T^2 x 1.036), inside
    [T^2, T^2 / (1 - 0.305 * 0.12) = 0.813] widened by 1 % Monte Carlo noise at
    1024 spp on the central region.
    """
    clear = np.zeros((AUTH_H, AUTH_W), dtype=bool)
    with_cel = render_raw(
        make_loaded(tmp_path, {"clear": clear}), tmp_path, width=96, spp=1024, seed=3
    )
    without = render_raw(make_loaded(tmp_path, {}), tmp_path, width=96, spp=1024, seed=3)

    def centre(a):
        h, w = a.shape[:2]
        return a[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean(axis=(0, 1))

    ratio = float(np.mean(centre(with_cel) / centre(without)))
    lower = CARRIER_T**2
    upper = CARRIER_T**2 / (1.0 - 0.305 * 0.12)
    assert lower * 0.99 <= ratio <= upper * 1.01, (ratio, lower, upper)


@pytest.mark.render
def test_unpainted_cel_areas_transmit_the_background(tmp_path):
    """Away from the marker, a cel carrier leaves the background's *pattern* intact."""
    marker = f_marker(cx=0.8, cy=0.7, scale=0.5)
    loaded = make_loaded(tmp_path, {"marker": marker})
    painted = render_raw(loaded, tmp_path, width=96, spp=512, seed=2)
    none = render_raw(make_loaded(tmp_path, {}), tmp_path, width=96, spp=512, seed=2)
    h, w = painted.shape[:2]
    far = (slice(h // 8, h // 2), slice(w // 8, w // 2))  # upper left, no marker there
    ratio = painted[far][..., 1].mean() / none[far][..., 1].mean()
    assert 0.75 < ratio < 0.85  # carrier-only transmission, not paint or black
    assert painted[far][..., 1].std() < 0.5 * painted[far][..., 1].mean()


@pytest.mark.render
def test_hero_smoke_runs_end_to_end_at_tiny_size(tmp_path):
    from celcam.shot.run import run_shot

    loaded = load_shot(HERO)
    result = run_shot(loaded, tmp_path, width=96, spp=16, variant="llvm_ad_spectral")
    metrics = json.loads(result.metrics.read_text())
    assert result.checks["finite_and_nonnegative"]
    assert metrics["stock"].endswith("stand-in for period EI 100T tungsten negative")
    assert metrics["render"]["film_pitch_um"] == pytest.approx(10261.6 / 96)
    assert {"main", "headlight", "windows", "neon", "sum"} <= set(
        metrics["outputs"]["negative_exposure_plates"]
    )
    assert "DIGITAL_COMPARATOR" in Path(metrics["outputs"]["digital_comparator"]).name
    for key in ("spec_hash", "source_image_sha256", "git", "timings_s"):
        assert key in metrics


@pytest.mark.render
def test_t_light_mask_registers_with_the_artwork(tmp_path):
    """The T-light inverse mask is unflipped and in register with the cel artwork."""
    from celcam.film import load_vision3_500t
    from celcam.optics.film_format import STANDARD_16
    from celcam.render import render
    from celcam.shot.run import Timings, render_layers
    from celcam.shot.scene import solve_geometry, stack_z, t_scene, write_opacity_png
    from celcam.shot.spec import TPass

    marker = f_marker()
    loaded = make_loaded(tmp_path, {})
    spec = loaded.spec
    width = 128
    height = STANDARD_16.height_px(width)
    geom = solve_geometry(spec, STANDARD_16, width, height, stack_z(spec)["bg"])
    tp = TPass(name="f", mask="-", gel=GelDecl(srgb="#ffffff"), exposure_ratio=1.0)
    opacity = write_opacity_png(marker, tmp_path / "f_opacity.png")
    scene = t_scene(
        spec,
        geom,
        load_vision3_500t().bands(),
        tp,
        opacity_png=opacity,
        spp=256,
        seed=1,
        sheet_hw=(geom.field_w_m / 2, geom.field_w_m / 2 * AUTH_H / AUTH_W),
        name="t_f",
    )
    img = render_layers(scene, 256, 1, render, Timings({}), "t").sum(axis=-1)
    expected = area_resample(marker.astype(np.float64), height=height, width=width)
    yy, xx = np.indices(img.shape)
    sig = np.where(img < 0.1 * img.max(), 0.0, img)
    cx, cy = (sig * (xx + 0.5)).sum() / sig.sum(), (sig * (yy + 0.5)).sum() / sig.sum()
    ex = (expected * (xx + 0.5)).sum() / expected.sum()
    ey = (expected * (yy + 0.5)).sum() / expected.sum()
    assert abs(cx - ex) < 0.5 and abs(cy - ey) < 0.5, (cx - ex, cy - ey)
    assert _corr(img, expected) > 0.9
    assert _corr(img, expected[:, ::-1]) < 0.3


def test_shot_defaults_are_dye_cloud_grain_and_datasheet_print_mtf(tmp_path):
    """R7: the declared film chain of a shot defaults to the owner's packet-v2 pick."""
    film = load_shot(HERO).spec.film
    assert film.grain_structure == "dye_cloud"
    assert film.print_mtf == "kodak_2383_datasheet"
    # A bare [film] table gets the same defaults; the legacy forms stay declarable.
    text = HERO.read_text().replace("../assets", str(REPO / "assets"))
    path = tmp_path / "s.toml"
    path.write_text(text)
    assert load_shot(path).spec.film.grain_structure == "dye_cloud"
    path.write_text(
        text.replace(
            "halation = true", 'halation = true\ngrain_structure = "white"\nprint_mtf = "none"'
        )
    )
    legacy = load_shot(path).spec.film
    assert (legacy.grain_structure, legacy.print_mtf) == ("white", "none")


def test_multiplane_elevation_moves_and_scales_level(tmp_path: Path) -> None:
    from celcam.shot.scene import elevation_scale, stack_z

    cov = np.zeros((AUTH_H, AUTH_W), dtype=bool)
    cov[10:20, 10:20] = True
    spec = make_loaded(tmp_path, {"mid": cov, "top": cov}).spec
    flat = stack_z(spec)
    assert elevation_scale(spec, 0.66) == {"bg": 1.0, "mid": 1.0, "top": 1.0}
    layers = list(spec.layers)
    layers[2] = layers[2].model_copy(update={"elevation_mm": 150.0})
    lens = spec.lens.model_copy(update={"focus_layer": "mid"})
    up = spec.model_copy(update={"layers": layers, "lens": lens})
    z = stack_z(up)
    assert z["mid"] == flat["mid"]
    assert z["top"] == pytest.approx(flat["top"] - 0.150)
    k = elevation_scale(up, 0.66)
    assert k["bg"] == 1.0 and k["mid"] == 1.0
    assert k["top"] == pytest.approx((0.66 - 0.150) / 0.66)


def test_stack_max_depth_reaches_background_through_every_cel_level(tmp_path: Path) -> None:
    """Two cel levels keep the historical depth 8; each extra level adds 2 (down and up)."""
    from celcam.shot.scene import stack_max_depth

    cov = np.zeros((AUTH_H, AUTH_W), dtype=bool)
    cov[10:20, 10:20] = True
    for n_cels, want in ((1, 8), (2, 8), (3, 10), (4, 12)):
        spec = make_loaded(tmp_path / str(n_cels), {f"c{i}": cov for i in range(n_cels)}).spec
        assert stack_max_depth(spec) == want


def test_fit_blur_sigma_parseval_error_matches_the_direct_fft_objective():
    """The frequency-space objective equals the old irfft2 least squares (odd/even sizes)."""
    from celcam.shot.comparator import fit_blur_sigma_px

    rng = np.random.default_rng(3)
    for h, w in ((48, 64), (47, 61)):
        sharp = (rng.random((h, w)) < 0.05).astype(np.float64)
        sigma_true = 2.5
        pad = int(np.ceil(10.0 * 3))
        a = np.pad(sharp / sharp.sum(), pad)
        fy = np.fft.fftfreq(a.shape[0])[:, None]
        fx = np.fft.rfftfreq(a.shape[1])[None, :]
        blurred_p = np.fft.irfft2(
            np.fft.rfft2(a) * np.exp(-2 * np.pi**2 * sigma_true**2 * (fx**2 + fy**2)),
            s=a.shape,
        )[pad:-pad, pad:-pad]
        blurred = blurred_p + 1e-4 * rng.random(blurred_p.shape)
        assert fit_blur_sigma_px(sharp, blurred, 10.0) == pytest.approx(sigma_true, abs=0.1)
