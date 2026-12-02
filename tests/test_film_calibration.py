"""Oracles for a declared film format: pitch, MTF, grain and halation in film units.

The owner-judged property: for one declared format, film-unit measurements agree
across render resolutions, and a wrong pitch makes them disagree loudly. The
film-stage oracles run on synthetic exposures (no rendering); only the ruler
renders, at a small size. The full-lens MTF cross-resolution check needs
2048/4096 px renders and lives in ``celcam calibrate`` + ``calibrate-compare``.

Monte Carlo noise, measured, so the 5% bound is not eaten by it:
- grain: one draw of a 4 mm square at D = 1.0 has a relative standard error of
  ~1/sqrt(2N): 0.38% at Academy 1024 (N ~ 35k), 0.19% at 2048;
- halation and MTF here are deterministic (no sampling).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from celcam.film import HalationSpec, load_vision3_500t
from celcam.film.negative import GrainSpec, apply_grain, apply_halation, develop_layers
from celcam.film_measure import (
    halation_profile,
    point_impulse,
    rms_granularity,
    slanted_edge_mtf,
)
from celcam.optics.film_format import ACADEMY_35, LEGACY_20MM_DIAGONAL, FilmFormat

TOLERANCE = 0.05  # the brief's cross-resolution bound


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b))


def _pitch(fmt: FilmFormat, width: int) -> float:
    height = fmt.height_px(width) if not fmt.is_legacy else width * 3 // 4
    return fmt.pitch_um(width, height)


# --- synthetic edges ------------------------------------------------------------


def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz & Stegun 7.1.26, |error| < 1.5e-7: ample for a 1% oracle."""
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    return sign * (1.0 - poly * np.exp(-x * x))


def gaussian_edge(pitch_um: float, sigma_um: float, *, size_um: float = 1200.0) -> np.ndarray:
    """A 5 degree edge blurred by a Gaussian of ``sigma_um``, pixel-integrated."""
    n = round(size_um / pitch_um)
    ss = 8
    offsets = (np.arange(ss) + 0.5) / ss
    coords = (np.arange(n)[:, None] + offsets[None, :]).ravel() * pitch_um - size_um / 2
    angle = math.radians(5.0)
    distance = (coords[None, :] - math.tan(angle) * coords[:, None]) * math.cos(angle)
    value = 0.5 * (1.0 + _erf(distance / (sigma_um * math.sqrt(2.0))))
    image = value.reshape(n, ss, n, ss).mean(axis=(1, 3))
    return np.repeat(image[..., None], 3, axis=2)


def _gaussian_mtf50_cyc_per_mm(sigma_um: float) -> float:
    return math.sqrt(2.0 * math.log(2.0)) / (2.0 * math.pi * sigma_um * 1e-3)


def _film_mtf50_analytic(lens_sigma_um: float, spec: HalationSpec, channel: int = 1) -> float:
    """MTF50 of the scatter core/tail mixture times a Gaussian lens, continuous."""
    f = np.linspace(0.0, 200.0, 200001)

    def g(sigma_um: float) -> np.ndarray:
        return np.exp(-2.0 * math.pi**2 * (sigma_um * 1e-3) ** 2 * f**2)

    w = spec.scatter_tail_weight[channel]
    mtf = (1 - w) * g(spec.scatter_core_um[channel]) + w * g(spec.scatter_tail_um[channel])
    mtf = mtf * g(lens_sigma_um)
    return float(f[np.argmax(mtf < 0.5)])


LENS_SIGMA_UM = 8.0


class TestSlantedEdge:
    @pytest.mark.parametrize("width", [1024, 2048])
    def test_recovers_analytic_gaussian_mtf50(self, width: int) -> None:
        """The measurement code itself, against a closed form.

        Measured: 23.18 (1024) and 23.48 (2048) against 23.42 cyc/mm.
        """
        pitch = _pitch(ACADEMY_35, width)
        mtf = slanted_edge_mtf(gaussian_edge(pitch, LENS_SIGMA_UM)[..., 1])
        assert mtf.angle_deg == pytest.approx(5.0, abs=0.05)
        assert mtf.mtf50_cyc_per_mm(pitch) == pytest.approx(
            _gaussian_mtf50_cyc_per_mm(LENS_SIGMA_UM), rel=0.02
        )

    def test_film_stage_mtf50_agrees_at_2048_and_4096(self) -> None:
        """Lens x scatter/halation, synthetic. Measured 17.14 / 17.07, analytic 17.04."""
        spec = HalationSpec()
        values = []
        for width in (2048, 4096):
            pitch = _pitch(ACADEMY_35, width)
            film = apply_halation(gaussian_edge(pitch, LENS_SIGMA_UM), pitch, spec)
            values.append(slanted_edge_mtf(film[..., 1]).mtf50_cyc_per_mm(pitch))
        assert _rel(*values) < TOLERANCE
        assert values[1] == pytest.approx(_film_mtf50_analytic(LENS_SIGMA_UM, spec), rel=0.02)

    def test_film_stage_mtf50_agrees_at_1024_and_2048(self) -> None:
        spec = HalationSpec()
        values = []
        for width in (1024, 2048):
            pitch = _pitch(ACADEMY_35, width)
            film = apply_halation(gaussian_edge(pitch, LENS_SIGMA_UM), pitch, spec)
            values.append(slanted_edge_mtf(film[..., 1]).mtf50_cyc_per_mm(pitch))
        assert _rel(*values) < TOLERANCE


# --- granularity ----------------------------------------------------------------


def _d1_flat(stock, pitch_um: float, size_um: float = 4000.0) -> np.ndarray:
    curves = stock.density_curves - stock.density_curves.min(axis=0)
    log_e = [np.interp(1.0, curves[:, c], stock.log_exposure) for c in range(3)]
    n = round(size_um / pitch_um)
    return np.broadcast_to(10.0 ** np.array(log_e), (n, n, 3)).copy()


def _granularity(fmt: FilmFormat, width: int, *, pipeline_pitch_um: float | None = None):
    """Selwyn granularity x1000 per layer at net D = 1.0, reported at the declared pitch."""
    stock = load_vision3_500t()
    pitch = _pitch(fmt, width)
    run_pitch = pitch if pipeline_pitch_um is None else pipeline_pitch_um
    # The patch is a fixed area of *film*, so the bug case (constant pixel
    # count per um at the wrong pitch) still develops the same number of pixels.
    clean = develop_layers(_d1_flat(stock, pitch), stock)
    grainy = apply_grain(clean, stock, run_pitch, GrainSpec(), np.random.default_rng(width))
    return [rms_granularity(grainy[..., c], pitch, reference=clean[..., c]) for c in range(3)]


class TestGranularity:
    def test_agrees_across_resolution(self) -> None:
        """Measured R/G/B x1000: 11.71/10.68/18.33 at 1024, 11.71/10.70/18.33 at 2048."""
        coarse = _granularity(ACADEMY_35, 1024)
        fine = _granularity(ACADEMY_35, 2048)
        for a, b in zip(coarse, fine, strict=True):
            assert a.mean_density == pytest.approx(1.0, abs=0.01)
            assert _rel(a.selwyn_x1000, b.selwyn_x1000) < TOLERANCE
            # Selwyn scaling is exact only for pixel-white grain; check it is.
            assert abs(a.neighbour_correlation) < 0.02
            assert abs(b.neighbour_correlation) < 0.02

    def test_old_bug_fails(self) -> None:
        """10 um injected into the 20 mm format: the same sigma per pixel at both
        widths, so the declared-pitch Selwyn value halves and the check fails."""
        coarse = _granularity(LEGACY_20MM_DIAGONAL, 512, pipeline_pitch_um=10.0)
        fine = _granularity(LEGACY_20MM_DIAGONAL, 1024, pipeline_pitch_um=10.0)
        for a, b in zip(coarse, fine, strict=True):
            assert _rel(a.selwyn_x1000, b.selwyn_x1000) > 0.4

    def test_correct_pitch_passes_on_the_same_format(self) -> None:
        coarse = _granularity(LEGACY_20MM_DIAGONAL, 512)
        fine = _granularity(LEGACY_20MM_DIAGONAL, 1024)
        for a, b in zip(coarse, fine, strict=True):
            assert _rel(a.selwyn_x1000, b.selwyn_x1000) < TOLERANCE


# --- halation -------------------------------------------------------------------


def _halo(fmt: FilmFormat, width: int, *, pipeline_pitch_um: float | None = None):
    pitch = _pitch(fmt, width)
    run_pitch = pitch if pipeline_pitch_um is None else pipeline_pitch_um
    n = math.ceil(1500.0 / min(pitch, run_pitch)) | 1
    image, centre = point_impulse(n, n)
    return halation_profile(image, centre, pitch, HalationSpec(), pipeline_pitch_um=run_pitch)


class TestHalation:
    def test_radii_agree_across_resolution(self) -> None:
        """Measured r50/r90 um: 69.55/137.28 at 1024, 70.09/137.45 at 2048."""
        coarse, fine = _halo(ACADEMY_35, 1024), _halo(ACADEMY_35, 2048)
        assert _rel(coarse.r50_um, fine.r50_um) < TOLERANCE
        assert _rel(coarse.r90_um, fine.r90_um) < TOLERANCE

    def test_old_bug_fails(self) -> None:
        """The p22 defect: 10 um run inside a 31.25 um (and 15.625 um) render."""
        coarse = _halo(LEGACY_20MM_DIAGONAL, 512, pipeline_pitch_um=10.0)
        fine = _halo(LEGACY_20MM_DIAGONAL, 1024, pipeline_pitch_um=10.0)
        assert _rel(coarse.r50_um, fine.r50_um) > 0.4
        assert _rel(coarse.r90_um, fine.r90_um) > 0.4

    def test_correct_pitch_passes_on_the_same_format(self) -> None:
        coarse = _halo(LEGACY_20MM_DIAGONAL, 512)
        fine = _halo(LEGACY_20MM_DIAGONAL, 1024)
        assert _rel(coarse.r50_um, fine.r50_um) < TOLERANCE
        assert _rel(coarse.r90_um, fine.r90_um) < TOLERANCE

    @pytest.mark.parametrize("width", [1024, 2048])
    def test_halo_is_not_sub_pixel_at_academy(self, width: int) -> None:
        """Finding, pinned: at Academy 1024 and 2048 essentially the whole halo
        (1.48% of the energy) leaves the source pixel. Measured 1.45% / 1.47%."""
        profile = _halo(ACADEMY_35, width)
        assert profile.halo_outside_centre_pixel > 0.9 * profile.halo_fraction


# --- ruler (renders) ------------------------------------------------------------


def test_ruler_pitch_and_target_orientation() -> None:
    """A small real render through the double-Gauss: pitch within 1% of declared.

    Also pins the target-placement convention ``Geometry.world_xy`` relies on:
    the slanted square images where it was authored (u right, v down).
    """
    from celcam.benchmark.format_calibration import (
        EDGE_CENTRE,
        geometry,
        layers,
        measure,
        target_scene,
    )
    from celcam.determinism import configure
    from celcam.render import render

    configure()
    geo = geometry(ACADEMY_35, 384)
    exposure = layers(render(target_scene(geo, load_vision3_500t().bands(), spp=64)))
    metrics = measure(exposure, geo, grain_draws=2)
    assert metrics["ruler"]["marks_found"] == 13
    assert abs(metrics["ruler"]["pitch_error"]) < 0.01

    green = exposure[..., 1]
    square = green > 0.5 * float(np.percentile(green, 99))
    # A window holding only the square: the ruler is above v = 0.16, the patches
    # and point source right of u = 0.6.
    r0, c0 = int(0.3 * geo.height), int(0.1 * geo.width)
    rows, cols = np.nonzero(square[r0 : int(0.75 * geo.height), c0 : int(0.55 * geo.width)])
    v = (rows.mean() + r0 + 0.5) / geo.height
    u = (cols.mean() + c0 + 0.5) / geo.width
    assert u == pytest.approx(EDGE_CENTRE[0], abs=0.02)
    assert v == pytest.approx(EDGE_CENTRE[1], abs=0.02)


# --- cross-resolution comparison oracle -----------------------------------------


def _payload(lens_mtf: dict[str, float | None], lens_mtf50: float) -> dict:
    from celcam.benchmark.format_calibration import METER_PATCH

    layers = {c: {"selwyn_48um_x1000": 10.0} for c in ("red", "green", "blue")}
    edge = {
        "pixel_limited": False,
        "mtf50_pixel_corrected_cyc_per_mm": 15.0,
        "mtf_at_cyc_per_mm": lens_mtf,
    }
    return {
        "format": {"name": "f"},
        "ruler": {"pitch_error": 0.0},
        "edge_lens": {**edge, "mtf50_pixel_corrected_cyc_per_mm": lens_mtf50},
        "edge_after_negative": edge,
        "grain": {METER_PATCH: {"layers": layers}},
        "halation_point": {"r50_um": 70.0, "r90_um": 137.0},
    }


class TestCompareCalibrations:
    def test_lens_is_compared_at_fixed_frequencies_not_mtf50(self) -> None:
        from celcam.benchmark.format_calibration import compare_calibrations

        a = _payload({"10": 0.90, "20": 0.60, "30": None}, lens_mtf50=30.0)
        b = _payload({"10": 0.91, "20": 0.59, "30": 0.2}, lens_mtf50=18.0)
        checks = compare_calibrations(a, b)
        assert "edge_lens_mtf50_cyc_per_mm" not in checks
        assert checks["edge_lens_mtf_10_cyc_per_mm"]["pass"]
        assert checks["edge_lens_mtf_20_cyc_per_mm"]["pass"]
        assert checks["edge_lens_mtf_30_cyc_per_mm"]["pass"] is None  # above Nyquist at a

    def test_a_0p03_disagreement_fails(self) -> None:
        from celcam.benchmark.format_calibration import compare_calibrations

        a = _payload({"10": 0.90, "20": 0.60, "30": None}, lens_mtf50=20.0)
        b = _payload({"10": 0.90, "20": 0.63, "30": None}, lens_mtf50=20.0)
        assert not compare_calibrations(a, b)["edge_lens_mtf_20_cyc_per_mm"]["pass"]


def test_calibration_field_width_sets_magnification_and_distance() -> None:
    """--field-width-mm: the film width images exactly that much artwork."""
    from celcam.benchmark.format_calibration import OBJECT_DISTANCE_M, geometry

    legacy = geometry(ACADEMY_35, 512)
    assert legacy.object_distance_m == OBJECT_DISTANCE_M
    geo = geometry(ACADEMY_35, 512, field_width_mm=304.8, f_number=5.6)
    assert geo.object_field_mm[0] == pytest.approx(304.8, rel=1e-6)
    assert geo.object_distance_m < legacy.object_distance_m
    assert geo.f_number == 5.6
