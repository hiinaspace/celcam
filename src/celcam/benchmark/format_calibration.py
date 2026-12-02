"""Format calibration: measure pitch, MTF, grain and halation in film units.

One emissive rostrum target is rendered through the full compound lens and
developed on the bundled 500T, and four things are measured in physical
film-plane units for a *declared* :class:`~celcam.optics.film_format.FilmFormat`:

- **ruler** -- marks at a known artwork spacing, mapped through the paraxial
  transverse magnification to film millimetres; their measured spacing in
  pixels gives the camera's pitch, which must equal the format's.
- **slanted edge** -- an ISO 12233-style ~5 degree edge; MTF50 in cycles/mm,
  on the lens-only exposure and after the negative's scatter + halation stage.
- **grey patches** -- RMS granularity of developed density, Kodak-style
  (sigma_D x 1000 through a 48 um aperture near net density 1.0).
- **point source** -- the halo's encircled-energy radii r50/r90 in um, and the
  fraction of energy that leaves the source's own pixel.

The target is built from emitter rectangles placed in world space, not from a
bitmap, so every edge is analytic and the only Monte Carlo noise is lens and
wavelength sampling. Positions are authored in normalised film coordinates
(``u`` right, ``v`` down) and mapped to the artwork plane through the paraxial
magnification, so the same layout frames identically at every resolution.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from celcam.film import HalationSpec, load_vision3_500t
from celcam.film.negative import GrainSpec, apply_grain, apply_halation, develop_layers
from celcam.film_measure import (
    EdgeMTF,
    halation_profile,
    rms_granularity,
    ruler_mark_centroids,
    ruler_spacing_px,
    slanted_edge_mtf,
)
from celcam.fixtures.lens import DATA
from celcam.optics.film_format import FilmFormat
from celcam.optics.paraxial import cardinal_results, finite_conjugate
from celcam.optics.prescription import parse_pbrt_lens
from celcam.render import RenderResult, render
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

OBJECT_DISTANCE_M = 2.0
DEFAULT_SPP = 256
EDGE_ANGLE_DEG = 5.0
# Ruler: marks every 1/32 of the gate width, 13 of them about the centre (the
# central 38% of the frame, where the double-Gauss's distortion is smallest).
RULER_DIVISIONS = 32
RULER_MARKS = 13
RULER_V = 0.13
RULER_MARK_FILM_FRACTION = 0.2  # mark width as a fraction of the spacing
RULER_MARK_HEIGHT = 0.05  # fraction of the frame height
EDGE_CENTRE = (0.36, 0.52)  # (u, v) of the slanted square's centre
EDGE_SIDE = 0.24  # fraction of frame height
PATCH_LEVELS = (0.25, 0.5, 1.0)
PATCH_U = (0.62, 0.75, 0.88)
PATCH_V = 0.80
PATCH_SIDE = 0.11  # fraction of frame height
POINT_UV = (0.78, 0.45)
POINT_FILM_UM = 10.0  # film-side width of the point emitter: sub-pixel up to Academy 2048
POINT_RADIANCE = 400.0
# The gate's green layer is metered so the 0.5 patch develops to net density 1.0.
METER_PATCH = 1
REFERENCE_CHANNEL = 1  # green


@dataclass(frozen=True)
class Geometry:
    """Paraxial mapping between film millimetres and the artwork plane."""

    film_format: FilmFormat
    width: int
    height: int
    film_width_mm: float
    film_height_mm: float
    pitch_um: float
    magnification: float  # signed transverse magnification (negative: inverted)
    image_distance_m: float
    object_z_m: float
    efl_mm: float
    object_distance_m: float = 2.0
    f_number: float | None = None  # None: lens wide open (the legacy default)

    def world_xy(self, u: float, v: float) -> tuple[float, float]:
        """Artwork-plane (x, y) in metres for normalised film (u right, v down).

        Measured with the probe in ``tests/test_film_calibration.py``: world +x
        images to the right and world +y images *up*, i.e. the rostrum's rotate-180
        transform and the lens inversion cancel, as ``ordinary_rostrum`` found.
        """
        x_film_m = (u - 0.5) * self.film_width_mm * 1e-3
        y_film_m = (0.5 - v) * self.film_height_mm * 1e-3
        scale = 1.0 / abs(self.magnification)
        return x_film_m * scale, y_film_m * scale

    def film_to_world_length(self, film_mm: float) -> float:
        return film_mm * 1e-3 / abs(self.magnification)

    @property
    def horizontal_fov_deg(self) -> float:
        """Object-side horizontal angle subtended at the entrance, paraxially."""
        half_object_m = self.film_width_mm * 1e-3 / abs(self.magnification) / 2.0
        return 2.0 * math.degrees(math.atan(half_object_m / self.object_distance_m))

    @property
    def object_field_mm(self) -> tuple[float, float]:
        return (
            self.film_width_mm / abs(self.magnification),
            self.film_height_mm / abs(self.magnification),
        )


def object_distance_for_field(lens, film_width_mm: float, field_width_mm: float) -> float:
    """Object distance (m) at which the film width images ``field_width_mm`` of artwork.

    |m| falls monotonically with object distance, so bisect on it.
    """
    target = film_width_mm / field_width_mm
    lo, hi = 0.15, 60.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if abs(finite_conjugate(lens, mid).transverse_magnification) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def geometry(
    film_format: FilmFormat,
    width: int,
    height: int | None = None,
    field_width_mm: float | None = None,
    f_number: float | None = None,
) -> Geometry:
    """Paraxial geometry. ``field_width_mm`` (e.g. a shot's stand field) sets the
    object distance so calibration runs at the hero shot's magnification; without it
    the object sits at OBJECT_DISTANCE_M."""
    height = film_format.height_px(width) if height is None else height
    lens = parse_pbrt_lens(DATA)
    film_width_mm, film_height_mm = film_format.extents_mm(width, height)
    distance = (
        OBJECT_DISTANCE_M
        if field_width_mm is None
        else object_distance_for_field(lens, film_width_mm, field_width_mm)
    )
    conjugate = finite_conjugate(lens, distance)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    return Geometry(
        film_format=film_format,
        width=width,
        height=height,
        film_width_mm=film_width_mm,
        film_height_mm=film_height_mm,
        pitch_um=film_format.pitch_um(width, height),
        magnification=conjugate.transverse_magnification,
        image_distance_m=conjugate.image_distance_m,
        object_z_m=conjugate.image_distance_m + lens_length + distance,
        efl_mm=cardinal_results(lens).efl_m * 1e3,
        object_distance_m=distance,
        f_number=f_number,
    )


def _rect(
    geo: Geometry,
    u: float,
    v: float,
    film_w_mm: float,
    film_h_mm: float,
    radiance: float,
    angle_deg: float = 0.0,
) -> dict[str, Any]:
    import mitsuba as mi

    x, y = geo.world_xy(u, v)
    transform = (
        mi.ScalarTransform4f()
        .translate([x, y, geo.object_z_m])
        .rotate(axis=[0.0, 0.0, 1.0], angle=angle_deg)
        .rotate(axis=[1.0, 0.0, 0.0], angle=180.0)
        .scale(
            [
                geo.film_to_world_length(film_w_mm) / 2.0,
                geo.film_to_world_length(film_h_mm) / 2.0,
                1.0,
            ]
        )
    )
    return {
        "type": "rectangle",
        "to_world": transform,
        "emitter": {"type": "area", "radiance": radiance},
    }


def ruler_spacing_mm(geo: Geometry) -> float:
    return geo.film_width_mm / RULER_DIVISIONS


def ruler_artwork_spacing_m(geo: Geometry) -> float:
    """The declared artwork-plane spacing of the ruler marks."""
    return geo.film_to_world_length(ruler_spacing_mm(geo))


def target_scene(geo: Geometry, bands: list, *, spp: int, seed: int = 0) -> SceneSpec:
    objects: dict[str, dict[str, Any]] = {}
    spacing = ruler_spacing_mm(geo)
    half = RULER_MARKS // 2
    for k in range(-half, half + 1):
        u = 0.5 + k * spacing / geo.film_width_mm
        objects[f"ruler_{k + half:02d}"] = _rect(
            geo,
            u,
            RULER_V,
            spacing * RULER_MARK_FILM_FRACTION,
            RULER_MARK_HEIGHT * geo.film_height_mm,
            1.0,
        )
    side = EDGE_SIDE * geo.film_height_mm
    objects["slanted_edge"] = _rect(geo, *EDGE_CENTRE, side, side, 1.0, EDGE_ANGLE_DEG)
    patch = PATCH_SIDE * geo.film_height_mm
    for index, (u, level) in enumerate(zip(PATCH_U, PATCH_LEVELS, strict=True)):
        objects[f"patch_{index}"] = _rect(geo, u, PATCH_V, patch, patch, level)
    point = POINT_FILM_UM * 1e-3
    objects["point"] = _rect(geo, *POINT_UV, point, point, POINT_RADIANCE)
    return SceneSpec(
        name=f"format_calibration_{geo.film_format.name}_{geo.width}",
        description=(
            f"format calibration target on {geo.film_format.name} at {geo.width}x{geo.height} "
            "through the D-Gauss compound lens"
        ),
        film=FilmSpec(width=geo.width, height=geo.height, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 1.0],
            lens_file=str(DATA),
            film_diagonal_mm=geo.film_format.sensor_diagonal_mm(geo.width, geo.height),
            film_distance_mm=geo.image_distance_m * 1000.0,
            aperture_diameter_mm=(None if geo.f_number is None else geo.efl_mm / geo.f_number),
        ),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=2),
        seed=seed,
        objects=objects,
    )


def layers(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{c}") for c in ("red", "green", "blue")], axis=-1
    ).astype(np.float64)


# --- regions -------------------------------------------------------------------


def _box(geo: Geometry, u0: float, v0: float, u1: float, v1: float) -> tuple[slice, slice]:
    return (
        slice(round(v0 * geo.height), round(v1 * geo.height)),
        slice(round(u0 * geo.width), round(u1 * geo.width)),
    )


def ruler_region(geo: Geometry) -> tuple[slice, slice]:
    span = (RULER_MARKS / 2 + 0.5) * ruler_spacing_mm(geo) / geo.film_width_mm
    dv = RULER_MARK_HEIGHT * 0.3
    return _box(geo, 0.5 - span, RULER_V - dv, 0.5 + span, RULER_V + dv)


def edge_region(geo: Geometry) -> tuple[slice, slice]:
    """A window straddling the slanted square's left edge, clear of its corners."""
    u_c, v_c = EDGE_CENTRE
    half_u = EDGE_SIDE / 2.0 * geo.film_height_mm / geo.film_width_mm
    dv = EDGE_SIDE * 0.3
    du = EDGE_SIDE * 0.25 * geo.film_height_mm / geo.film_width_mm
    return _box(geo, u_c - half_u - du, v_c - dv, u_c - half_u + du, v_c + dv)


def patch_region(geo: Geometry, index: int) -> tuple[slice, slice]:
    half_u = PATCH_SIDE * 0.35 * geo.film_height_mm / geo.film_width_mm
    half_v = PATCH_SIDE * 0.35
    u = PATCH_U[index]
    return _box(geo, u - half_u, PATCH_V - half_v, u + half_u, PATCH_V + half_v)


def point_region(geo: Geometry, reach_um: float = 600.0) -> tuple[slice, slice]:
    du = reach_um * 1e-3 / geo.film_width_mm
    dv = reach_um * 1e-3 / geo.film_height_mm
    u, v = POINT_UV
    return _box(geo, u - du, v - dv, u + du, v + dv)


# --- measurement ---------------------------------------------------------------


def d1_exposure(stock: Any, channel: int) -> float:
    """Layer exposure that develops to net density 1.0 in ``channel``."""
    curves = stock.density_curves - np.min(stock.density_curves, axis=0)
    return float(10.0 ** np.interp(1.0, curves[:, channel], stock.log_exposure))


def measure(
    exposure: np.ndarray,
    geo: Geometry,
    *,
    halation: HalationSpec | None = None,
    grain: GrainSpec | None = None,
    grain_seed: int = 0,
    grain_draws: int = 8,
    pipeline_pitch_um: float | None = None,
) -> dict[str, Any]:
    """All four measurements on one rendered (linear, layer) exposure.

    ``pipeline_pitch_um`` runs the film stage at a pitch other than the declared
    one -- for the bug-injection test only. Every reported micrometre uses the
    declared ``geo.pitch_um``.
    """
    stock = load_vision3_500t()
    halation = HalationSpec() if halation is None else halation
    grain = GrainSpec() if grain is None else grain
    run_pitch = geo.pitch_um if pipeline_pitch_um is None else pipeline_pitch_um
    pitch = geo.pitch_um
    luminance = exposure[..., REFERENCE_CHANNEL]

    # Ruler.
    ruler = luminance[ruler_region(geo)]
    centroids = ruler_mark_centroids(ruler.mean(axis=0))
    spacing_px = ruler_spacing_px(centroids)
    measured_pitch = ruler_spacing_mm(geo) * 1000.0 / spacing_px

    # Edge: lens only, and after the negative's spatial stage.
    edge_window = edge_region(geo)
    lens_mtf = slanted_edge_mtf(luminance[edge_window])
    # Film stage on a padded window so the reflect padding never reaches the ROI.
    pad = math.ceil(4.0 * max(halation.halation_sigma_um) * 2.0 / run_pitch) + 4
    rows, cols = edge_window
    padded = (
        slice(max(0, rows.start - pad), rows.stop + pad),
        slice(max(0, cols.start - pad), cols.stop + pad),
    )
    film_stage = apply_halation(exposure[padded], run_pitch, halation)
    inner = (
        slice(rows.start - padded[0].start, rows.stop - padded[0].start),
        slice(cols.start - padded[1].start, cols.stop - padded[1].start),
    )
    film_mtf = slanted_edge_mtf(film_stage[inner][..., REFERENCE_CHANNEL])

    # Grain on the grey patches, metered so the middle patch is net D = 1.0 green.
    meter = float(np.mean(exposure[patch_region(geo, METER_PATCH)][..., REFERENCE_CHANNEL]))
    scale = d1_exposure(stock, REFERENCE_CHANNEL) / meter
    patches = []
    rng = np.random.default_rng(grain_seed)
    for index, level in enumerate(PATCH_LEVELS):
        patch_exposure = exposure[patch_region(geo, index)] * scale
        clean = develop_layers(patch_exposure, stock)
        # Several independent grain draws on the same exposure: granularity is a
        # variance, and one patch of a few thousand pixels has a ~1% standard
        # error per draw. The spread across draws is reported as the noise.
        draws = [
            [
                rms_granularity(
                    apply_grain(clean, stock, run_pitch, grain, rng)[..., channel],
                    pitch,
                    reference=clean[..., channel],
                )
                for channel in range(3)
            ]
            for _ in range(grain_draws)
        ]
        per_layer = {}
        for channel, name in enumerate(("red", "green", "blue")):
            gs = [draw[channel] for draw in draws]
            selwyn = np.array([g.selwyn_x1000 for g in gs])
            per_layer[name] = {
                "net_density": float(np.mean([g.mean_density for g in gs])),
                "sigma_pixel": float(np.mean([g.sigma_pixel for g in gs])),
                "selwyn_48um_x1000": float(selwyn.mean()),
                "selwyn_48um_x1000_sem": float(selwyn.std(ddof=1) / np.sqrt(selwyn.size)),
                "aperture_48um_x1000": float(np.mean([g.aperture_x1000 for g in gs])),
                "aperture_diameter_px": gs[0].aperture_px,
                "neighbour_correlation": float(np.mean([g.neighbour_correlation for g in gs])),
                "n_pixels": gs[0].n_pixels,
                "draws": grain_draws,
            }
        patches.append({"level": level, "layers": per_layer})

    # Point source halo, red layer (the strongest halation).
    window = point_region(geo)
    point = exposure[window]
    peak = np.unravel_index(int(np.argmax(point[..., 0])), point.shape[:2])
    profile = halation_profile(
        point, (int(peak[0]), int(peak[1])), pitch, halation, pipeline_pitch_um=run_pitch
    )
    lens_only_outside = 1.0 - float(point[peak][0]) / float(point[..., 0].sum())

    def mtf_dict(m: EdgeMTF) -> dict[str, Any]:
        corrected = m.mtf50_cyc_per_mm(pitch, corrected=True)
        nyquist = 500.0 / pitch
        return {
            "angle_deg": m.angle_deg,
            "mtf50_cyc_per_px": m.mtf50_cyc_per_px,
            "mtf50_cyc_per_mm": m.mtf50_cyc_per_mm(pitch, corrected=False),
            "mtf50_pixel_corrected_cyc_per_mm": corrected,
            "nyquist_cyc_per_mm": nyquist,
            # Above Nyquist the pixel correction divides by sinc < 0.64 and the
            # ESF is aliased: the number is reported but is not a measurement.
            "pixel_limited": bool(not np.isfinite(corrected) or corrected > nyquist),
            # Pixel-corrected MTF at fixed film-plane frequencies; null above Nyquist.
            "mtf_at_cyc_per_mm": {
                str(f): (
                    float(
                        np.interp(
                            f * pitch / 1000.0, m.frequency_cyc_per_px, m.mtf_pixel_corrected
                        )
                    )
                    if f <= nyquist
                    else None
                )
                for f in FIXED_MTF_FREQUENCIES_CYC_PER_MM
            },
        }

    return {
        "ruler": {
            "declared_spacing_mm": ruler_spacing_mm(geo),
            "artwork_spacing_mm": ruler_artwork_spacing_m(geo) * 1e3,
            "marks_found": int(centroids.size),
            "spacing_px": spacing_px,
            "measured_pitch_um": measured_pitch,
            "declared_pitch_um": pitch,
            "pitch_error": measured_pitch / pitch - 1.0,
        },
        "edge_lens": mtf_dict(lens_mtf),
        "edge_after_negative": mtf_dict(film_mtf),
        "grain": patches,
        "halation_point": {
            "r50_um": profile.r50_um,
            "r90_um": profile.r90_um,
            "outside_centre_pixel_after_negative": profile.outside_centre_pixel,
            "outside_centre_pixel_lens_only": lens_only_outside,
            "halo_outside_centre_pixel": profile.halo_outside_centre_pixel,
            "halo_fraction": profile.halo_fraction,
        },
        "_mtf_curves": {
            "lens": (lens_mtf.frequency_cyc_per_px, lens_mtf.mtf_pixel_corrected),
            "film": (film_mtf.frequency_cyc_per_px, film_mtf.mtf_pixel_corrected),
        },
    }


NOISE_KEYS: dict[str, tuple[str, ...]] = {
    "ruler_measured_pitch_um": ("ruler", "measured_pitch_um"),
    "lens_mtf50_cyc_per_mm": ("edge_lens", "mtf50_pixel_corrected_cyc_per_mm"),
    "after_negative_mtf50_cyc_per_mm": (
        "edge_after_negative",
        "mtf50_pixel_corrected_cyc_per_mm",
    ),
    "halo_r50_um": ("halation_point", "r50_um"),
    "halo_r90_um": ("halation_point", "r90_um"),
}


def _dig(payload: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = payload
    for key in path:
        value = value[key]
    return float(value)


def synthetic_d1_granularity(
    pitch_um: float, *, size_um: float = 4000.0, seed: int = 0
) -> dict[str, dict[str, float]]:
    """Granularity of a flat synthetic patch at exactly net D = 1.0 in every layer.

    The rendered grey patches are neutral, so their three layers sit at different
    densities (green is metered to 1.0). Kodak quotes granularity at D = 1.0, so
    this is the comparable figure; the patches remain the end-to-end check.
    """
    stock = load_vision3_500t()
    n = round(size_um / pitch_um)
    exposure = np.broadcast_to(
        np.array([d1_exposure(stock, c) for c in range(3)]), (n, n, 3)
    ).copy()
    clean = develop_layers(exposure, stock)
    grainy = apply_grain(clean, stock, pitch_um, GrainSpec(), np.random.default_rng(seed))
    out = {}
    for channel, name in enumerate(("red", "green", "blue")):
        g = rms_granularity(grainy[..., channel], pitch_um, reference=clean[..., channel])
        out[name] = {
            "net_density": g.mean_density,
            "selwyn_48um_x1000": g.selwyn_x1000,
            # Relative standard error of a variance-derived sigma: 1/sqrt(2N).
            "selwyn_relative_se": 1.0 / math.sqrt(2.0 * g.n_pixels),
            "aperture_48um_x1000": g.aperture_x1000,
            "neighbour_correlation": g.neighbour_correlation,
            "n_pixels": g.n_pixels,
        }
    return out


@dataclass(frozen=True)
class CalibrationResult:
    directory: Path
    metrics: Path
    contact_sheet: Path
    payload: dict[str, Any]


def run_format_calibration(
    film_format: FilmFormat,
    width: int,
    out_dir: Path,
    *,
    spp: int = DEFAULT_SPP,
    passes: int = 2,
    seed: int = 0,
    field_width_mm: float | None = None,
    f_number: float | None = None,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> CalibrationResult:
    """Render ``passes`` independent seeds of ``spp`` each and measure their mean.

    Each pass is also measured alone; the spread of a metric across passes,
    divided by sqrt(passes), is its reported Monte Carlo standard error.
    """
    from celcam.benchmark.format_calibration_sheet import write_contact_sheet
    from celcam.manifest import environment_provenance, git_provenance

    out_dir.mkdir(parents=True, exist_ok=True)
    geo = geometry(film_format, width, field_width_mm=field_width_mm, f_number=f_number)
    stock = load_vision3_500t()
    if geo.width * geo.height * spp >= 2**32:
        # Mitsuba then splits the render into passes and requires spp to divide
        # evenly, which fails obscurely (seen at 4096 px x 1024 spp). Use more
        # passes of fewer samples instead; the total is what sets the noise.
        raise ValueError(
            f"{geo.width}x{geo.height} x {spp} spp exceeds 2^32 samples per render; "
            "lower --spp and raise --passes"
        )
    do_render = render if render_fn is None else render_fn
    exposures = []
    seconds = 0.0
    for index in range(passes):
        result = do_render(target_scene(geo, stock.bands(), spp=spp, seed=seed + index))
        exposures.append(layers(result))
        seconds += result.seconds
    exposure = np.mean(exposures, axis=0)
    np.save(out_dir / "exposure.npy", exposure.astype(np.float32))
    metrics = measure(exposure, geo)
    curves = metrics.pop("_mtf_curves")
    noise: dict[str, float] = {}
    if passes > 1:
        per_pass = [measure(e, geo, grain_draws=2) for e in exposures]
        for key, path in NOISE_KEYS.items():
            values = np.array([_dig(m, path) for m in per_pass], dtype=np.float64)
            noise[key] = float(np.std(values, ddof=1) / np.sqrt(passes))
    payload = {
        "format": {
            "name": film_format.name,
            "gate_mm": [film_format.gate_width_mm, film_format.gate_height_mm],
            "provenance": film_format.provenance,
            "period": film_format.period,
        },
        "render": {
            "width": geo.width,
            "height": geo.height,
            "spp": spp,
            "passes": passes,
            "seed": seed,
            "seconds": seconds,
            "film_extent_mm": [geo.film_width_mm, geo.film_height_mm],
            "pitch_um": geo.pitch_um,
        },
        "lens": {
            "file": DATA.name,
            "efl_mm": geo.efl_mm,
            "object_distance_m": geo.object_distance_m,
            "f_number": geo.f_number,
            "transverse_magnification": geo.magnification,
            "object_field_mm": list(geo.object_field_mm),
            "horizontal_fov_deg": geo.horizontal_fov_deg,
        },
        **metrics,
        "grain_synthetic_d1": synthetic_d1_granularity(geo.pitch_um),
        "monte_carlo_sem": noise,
        "provenance": {"git": git_provenance(), "environment": environment_provenance()},
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    sheet = write_contact_sheet(out_dir / "contact_sheet.png", exposure, geo, payload, curves)
    return CalibrationResult(out_dir, metrics_path, sheet, payload)


# Cross-resolution agreement: the owner-judged property of p23-04's round 1.
# 5% is the brief's stated bound; the measured Monte Carlo standard errors it
# has to clear are recorded per run in ``monte_carlo_sem`` (ruler ~0.01%, halo
# radii <1%, grain ~0.3-1%, lens MTF50 ~1-2% at 1024 spp x 2 passes).
CROSS_RESOLUTION_TOLERANCE = 0.05
#: Lens-only MTF is compared at fixed frequencies, not at MTF50: MTF50 of this
#: lens sits on a shallow part of the curve (measured 1-2% Monte Carlo scatter in
#: MTF50 but 15-30% between resolutions), so it is ill-conditioned as an oracle.
FIXED_MTF_FREQUENCIES_CYC_PER_MM = (10, 20, 30)
FIXED_MTF_TOLERANCE_ABS = 0.02
RULER_TOLERANCE = 0.01


def compare_calibrations(a: dict[str, Any], b: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Check two ``metrics.json`` payloads of one format at different widths.

    Every quantity is in film units, so they must agree. Lens MTF is compared at fixed
    frequencies (absolute), post-negative MTF50 only when neither side is pixel-limited,
    and a skipped comparison says so rather than passing.
    """
    if a["format"]["name"] != b["format"]["name"]:
        raise ValueError("cross-resolution comparison needs one format")
    checks: dict[str, dict[str, Any]] = {}

    def rel(key: str, x: float, y: float, tol: float = CROSS_RESOLUTION_TOLERANCE) -> None:
        diff = abs(x - y) / max(abs(x), abs(y), 1e-30)
        checks[key] = {"a": x, "b": y, "relative": diff, "tolerance": tol, "pass": diff <= tol}

    for name, payload in (("a", a), ("b", b)):
        error = abs(payload["ruler"]["pitch_error"])
        checks[f"ruler_pitch_{name}"] = {
            "relative": error,
            "tolerance": RULER_TOLERANCE,
            "pass": error <= RULER_TOLERANCE,
        }
    for f in FIXED_MTF_FREQUENCIES_CYC_PER_MM:
        x = a["edge_lens"]["mtf_at_cyc_per_mm"][str(f)]
        y = b["edge_lens"]["mtf_at_cyc_per_mm"][str(f)]
        key = f"edge_lens_mtf_{f}_cyc_per_mm"
        if x is None or y is None:
            checks[key] = {"pass": None, "skipped": "above Nyquist at one width"}
        else:
            diff = abs(x - y)
            checks[key] = {
                "a": x,
                "b": y,
                "absolute": diff,
                "tolerance": FIXED_MTF_TOLERANCE_ABS,
                "pass": diff <= FIXED_MTF_TOLERANCE_ABS,
            }
    for stage in ("edge_after_negative",):
        limited = a[stage]["pixel_limited"] or b[stage]["pixel_limited"]
        key = f"{stage}_mtf50_cyc_per_mm"
        if limited:
            checks[key] = {"pass": None, "skipped": "pixel-limited at one width"}
        else:
            rel(
                key,
                a[stage]["mtf50_pixel_corrected_cyc_per_mm"],
                b[stage]["mtf50_pixel_corrected_cyc_per_mm"],
            )
    for layer in ("red", "green", "blue"):
        rel(
            f"grain_selwyn_{layer}",
            a["grain"][METER_PATCH]["layers"][layer]["selwyn_48um_x1000"],
            b["grain"][METER_PATCH]["layers"][layer]["selwyn_48um_x1000"],
        )
    for radius in ("r50_um", "r90_um"):
        rel(f"halo_{radius}", a["halation_point"][radius], b["halation_point"][radius])
    return checks
