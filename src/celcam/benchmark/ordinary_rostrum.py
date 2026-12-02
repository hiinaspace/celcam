"""Phase 13 ordinary front-lit synthetic-cel rostrum benchmark.

This module deliberately stops at a spatial synthetic cel.  The RGB lift is a
documented D65 metamer, not an animation-paint measurement.  The useful thing
this benchmark establishes is the ordinary camera-stand path: two front lamps,
clear carrier interfaces, painted bitmap regions, a compound lens, and the
existing negative/print endpoint.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from celcam.benchmark.rostrum import _contact_sheet
from celcam.film import (
    GrainSpec,
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    invert_profile_midscale_neutral,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.fixtures.lens import DATA
from celcam.imageio import SpectralImage, write_exr
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.materials import CelCarrier, PaintSurfaceProxy, late_cel_era_carrier_prior
from celcam.optics.film_format import LEGACY_10UM_PITCH, LEGACY_20MM_DIAGONAL
from celcam.optics.paraxial import finite_conjugate
from celcam.optics.prescription import parse_pbrt_lens
from celcam.render import RenderResult, render
from celcam.scene.artwork import write_artwork_png
from celcam.scene.lighting import blackbody_area_light
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

DEFAULT_RESOLUTION = 512
DEFAULT_SPP = 2048
CHART_MIN_SIZE = 128
OBJECT_DISTANCE_M = 2.0
# Declared, not derived: the pre-p23-04 20 mm diagonal, kept so this
# benchmark's historical outputs reproduce exactly (celcam.optics.film_format).
FILM_FORMAT = LEGACY_20MM_DIAGONAL
ROSTRUM_TEMPERATURE_K = 3200.0
LAMP_HEIGHT_M = 1.2
LAMP_ANGLE_DEG = 35.0
FOREGROUND_Z_M = 0.006
SECOND_CEL_Z_M = 0.012
# A structural positive-tone gate, declared independently of the Phase 14.3
# render.  Adjacent gray-card patches must differ by at least 0.10 log10(Y),
# i.e. a 1.26:1 luminance ratio.  This is intentionally far below their
# authored 5:1 and 6:1 reflectance ratios: it detects reversal/collapse without
# asserting an unmeasured photographic contrast aim.
MIN_POSITIVE_TONE_LOG10_Y_SEPARATION = 0.10

# All chart authoring and measurement windows are declared once in the rendered
# source-image convention. ``_image_region`` converts those normalized boxes to
# film-array masks without an implicit flip; this was checked against the
# rendered patch locations before using the windows for metering and gates.
ChartRegion = tuple[float, float, float, float]
# The painted chart occupies the central .8 of the physical cel.  A 512²
# compound-lens fiducial render places that chart at these film bounds; the
# same normalized bounds are used at fixture resolution.  The image is not
# inverted in this convention (the artwork transform and lens inversion
# cancel), so this is an affine source-UV -> film-UV mapping.
PROJECTED_CHART_BOUNDS: ChartRegion = (0.06, 0.05, 0.94, 0.94)
SOURCE_CHART_BOUNDS: ChartRegion = (0.10, 0.06, 0.90, 0.92)
CHART_REGIONS: dict[str, ChartRegion] = {
    "neutral_3": (0.22, 0.40, 0.38, 0.60),
    "neutral_18": (0.42, 0.40, 0.58, 0.60),
    "neutral_90": (0.62, 0.40, 0.78, 0.60),
    "carrier_none": (0.58, 0.13, 0.62, 0.19),
    "carrier_one": (0.54, 0.13, 0.58, 0.19),
    "carrier_two": (0.48, 0.13, 0.52, 0.19),
    # Same-x marker windows, aligned with the narrow partial cel so the two
    # symmetric lamp lobes remain inside the ROI at both fixture resolutions.
    "shadow_6mm": (0.42, 0.82, 0.58, 0.90),
    "shadow_12mm": (0.42, 0.70, 0.58, 0.78),
}
# Receiver-only gate: this film-space strip is outside the foreground cel's
# projected shape. It is intentionally not a bitmap/mask window.
CARRIER_FILM_REGIONS: dict[str, ChartRegion] = {
    "none": (0.90, 0.13, 0.96, 0.19),
}
# Projected sheet extents used by the structural carrier-count proof.  The
# foreground sheet is the .26 m square rectangle; the second sheet is the
# .08 m partial strip centred at the optical axis.  These are normalized film
# bounds measured from the chart border/fiducial render.
FOREGROUND_FILM_BOUNDS: ChartRegion = (0.10, 0.08, 0.90, 0.92)
SECOND_FILM_BOUNDS: ChartRegion = (0.46, 0.08, 0.54, 0.92)
CHART_COLORS: tuple[ChartRegion, ...] = tuple(
    (0.08 + i * 0.145, 0.22, 0.20 + i * 0.145, 0.36) for i in range(6)
)
EDGE_REGIONS = tuple(
    (cx - 0.09, cy - 0.07, cx + 0.09, cy + 0.07)
    for cx, cy in ((0.24, 0.70), (0.50, 0.70), (0.76, 0.70), (0.24, 0.86), (0.76, 0.86))
)
MARKER_SOURCE_U = 0.50
SECOND_CEL_CENTER_X_M = 0.0


def _project_region(
    region: tuple[float, float, float, float], *, inset: float = 0.0
) -> ChartRegion:
    """Map source-chart UV to measured film UV and optionally inset the ROI."""
    sx0, sy0, sx1, sy1 = SOURCE_CHART_BOUNDS
    px0, py0, px1, py1 = PROJECTED_CHART_BOUNDS
    x0, y0, x1, y1 = region
    x0 = px0 + (x0 - sx0) / (sx1 - sx0) * (px1 - px0)
    x1 = px0 + (x1 - sx0) / (sx1 - sx0) * (px1 - px0)
    y0 = py0 + (y0 - sy0) / (sy1 - sy0) * (py1 - py0)
    y1 = py0 + (y1 - sy0) / (sy1 - sy0) * (py1 - py0)
    dx, dy = (x1 - x0) * inset, (y1 - y0) * inset
    return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


def _image_region(
    resolution: int,
    region: tuple[float, float, float, float],
    *,
    inset: float = 0.0,
) -> np.ndarray:
    """Convert a source-chart box to a mapped film-array ROI."""
    x0, y0, x1, y1 = _project_region(region, inset=inset)
    yy, xx = np.indices((resolution, resolution))
    source = (xx >= x0 * resolution) & (xx < x1 * resolution)
    source &= (yy >= y0 * resolution) & (yy < y1 * resolution)
    return source


def _film_region(resolution: int, region: ChartRegion, *, inset: float = 0.0) -> np.ndarray:
    """Convert a declared film-space ROI to a pixel mask."""
    x0, y0, x1, y1 = region
    dx, dy = (x1 - x0) * inset, (y1 - y0) * inset
    x0, x1, y0, y1 = x0 + dx, x1 - dx, y0 + dy, y1 - dy
    yy, xx = np.indices((resolution, resolution))
    return (
        (xx >= x0 * resolution)
        & (xx < x1 * resolution)
        & (yy >= y0 * resolution)
        & (yy < y1 * resolution)
    )


@dataclass(frozen=True)
class SyntheticCel:
    """One bitmap-painted spatial cel on an analytic CTA carrier."""

    name: str
    paint_bitmap: np.ndarray
    paint_mask: np.ndarray
    carrier: CelCarrier
    size_m: tuple[float, float] = (1.6, 1.6)
    center_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        paint = np.asarray(self.paint_bitmap)
        mask = np.asarray(self.paint_mask)
        if paint.ndim != 3 or paint.shape[-1] != 3:
            raise ValueError("paint_bitmap must have shape (height, width, 3)")
        if mask.shape != paint.shape[:2]:
            raise ValueError("paint_mask must match paint_bitmap height and width")
        validate_binary_mask(mask)
        if np.any(~np.isfinite(paint)) or np.any((paint < 0) | (paint > 1)):
            raise ValueError("paint_bitmap must contain finite linear RGB values in [0, 1]")
        if any(not np.isfinite(value) or value <= 0 for value in self.size_m):
            raise ValueError("synthetic cel size must be positive and finite")
        if any(not np.isfinite(value) for value in self.center_m):
            raise ValueError("synthetic cel center must be finite")


def validate_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Validate and return a mask whose only values are exact 0 and 1."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("paint_mask must be a 2-D binary bitmap")
    if np.any(~np.isfinite(array)) or not np.all((array == 0) | (array == 1)):
        raise ValueError("paint_mask must contain only binary values 0 and 1")
    return array.astype(np.float64, copy=False)


def _resolve_bitmap(value: np.ndarray | str | Path, path: Path, *, mask: bool) -> Path:
    """Write an array bitmap, or validate a caller-supplied bitmap path."""
    if isinstance(value, (str, Path)):
        return Path(value)
    array = np.asarray(value)
    if mask:
        array = validate_binary_mask(array)
        rgb = np.repeat(array[..., None], 3, axis=-1)
    else:
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("paint_bitmap must have shape (height, width, 3)")
        rgb = array
    return write_artwork_png(rgb, path)


def build_synthetic_cel(
    name: str,
    paint_bitmap: np.ndarray | str | Path,
    paint_mask: np.ndarray | str | Path,
    carrier: CelCarrier,
    *,
    paint_path: Path | None = None,
    mask_path: Path | None = None,
    size_m: tuple[float, float] = (1.6, 1.6),
    center_m: tuple[float, float] = (0.0, 0.0),
    paint_surface: PaintSurfaceProxy | None = None,
) -> dict[str, Any]:
    """Build one rectangle using ``blendbsdf`` carrier/paint selection.

    Mitsuba's blend convention is ``weight=0 -> bsdf_0`` and ``weight=1 ->
    bsdf_1``.  The binary mask therefore selects the analytic carrier at zero
    and the diffuse RGB-metamer paint at one.  A single rectangle is used for
    both, so painted pixels do not acquire an invented second interface.
    """
    if isinstance(paint_mask, np.ndarray):
        validate_binary_mask(paint_mask)
    if isinstance(paint_bitmap, np.ndarray) and isinstance(paint_mask, np.ndarray):
        SyntheticCel(name, paint_bitmap, paint_mask, carrier, size_m, center_m)
    if paint_path is None or mask_path is None:
        if not isinstance(paint_bitmap, np.ndarray) or not isinstance(paint_mask, np.ndarray):
            raise ValueError("paint_path and mask_path are required for bitmap paths")
        raise ValueError("paint_path and mask_path are required when building a scene")
    paint_file = _resolve_bitmap(paint_bitmap, paint_path, mask=False)
    mask_file = _resolve_bitmap(paint_mask, mask_path, mask=True)
    import mitsuba as mi

    width, height = size_m
    diffuse_reflectance: dict[str, object] = {
        "type": "bitmap",
        "filename": str(paint_file),
        "filter_type": "nearest",
        "raw": False,
    }
    surface = paint_surface or PaintSurfaceProxy("lambertian", "lambertian")
    return {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().scale([width / 2.0, height / 2.0, 1.0]),
        "bsdf": {
            "type": "blendbsdf",
            "weight": {
                "type": "bitmap",
                "filename": str(mask_file),
                "filter_type": "nearest",
                # This is an exact scalar selector, not artwork.  raw avoids
                # asking Mitsuba to convert the RGB mask into a colour spectrum
                # before blendbsdf queries it as a monochromatic weight.
                "raw": True,
            },
            "bsdf_0": carrier.bsdf_dict(),
            "bsdf_1": surface.bsdf_dict(diffuse_reflectance),
        },
    }


def build_chart(size: int = DEFAULT_RESOLUTION) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return paint RGB, first-cel paint mask, and second-cel paint mask."""
    if size < CHART_MIN_SIZE:
        raise ValueError(f"ordinary rostrum chart must be at least {CHART_MIN_SIZE} square")
    yy, xx = np.indices((size, size))
    u, v = xx / size, yy / size
    paint = np.full((size, size, 3), 0.18, dtype=np.float64)
    first = np.zeros((size, size), dtype=np.float64)
    second = np.zeros((size, size), dtype=np.float64)
    # A value of one is painted RGB; zero is clear carrier in blendbsdf.  Both
    # masks cover a physical cel; their explicit zero-valued windows below are
    # the measurement regions for receiver-only/one-/two-carrier ordering.
    first[(u > 0.10) & (u < 0.90) & (v > 0.06) & (v < 0.92)] = 1.0

    # Large Kodak-style 3%, 18%, and 90% reflectance patches; 18% is centered.
    for name, value in (("neutral_3", 0.03), ("neutral_18", 0.18), ("neutral_90", 0.90)):
        x0, y0, x1, y1 = CHART_REGIONS[name]
        paint[int(y0 * size) : int(y1 * size), int(x0 * size) : int(x1 * size)] = value
    colors = np.array(
        [
            [0.85, 0.08, 0.06],
            [0.82, 0.78, 0.04],
            [0.08, 0.62, 0.15],
            [0.04, 0.52, 0.82],
            [0.12, 0.18, 0.78],
            [0.76, 0.08, 0.56],
        ],
        dtype=np.float64,
    )
    for color, region in zip(colors, CHART_COLORS, strict=True):
        x0, y0, x1, y1 = region
        paint[int(y0 * size) : int(y1 * size), int(x0 * size) : int(x1 * size)] = color

    # 4:1 slanted edges at centre and four field positions. They are low
    # contrast by design, leaving clipping out of the MTF diagnostic.
    for cx, cy in ((0.24, 0.60), (0.50, 0.60), (0.76, 0.60), (0.24, 0.76), (0.76, 0.76)):
        distance = np.abs((u - cx) + 0.55 * (v - cy))
        edge = (distance < 0.008) | ((distance > 0.024) & (distance < 0.032))
        paint[edge] = [0.04, 0.04, 0.04]
    # Fine ink-like outlines, clear windows, and registration crosses.
    outline = (np.abs(u - 0.10) < 0.004) | (np.abs(u - 0.90) < 0.004)
    outline |= (np.abs(v - 0.10) < 0.004) | (np.abs(v - 0.90) < 0.004)
    paint[outline] = 0.01

    def box(region: tuple[float, float, float, float]) -> np.ndarray:
        x0, y0, x1, y1 = region
        return (u >= x0) & (u < x1) & (v >= y0) & (v < y1)

    # one-carrier: first cel is clear while the second physical strip is
    # absent. two-carrier: both clear carrier interfaces overlap physically.
    first[box(CHART_REGIONS["carrier_one"])] = 0.0
    first[box(CHART_REGIONS["carrier_two"])] = 0.0
    second[box(CHART_REGIONS["carrier_two"])] = 0.0
    # Each shadow marker belongs to exactly one sheet.  The paint bitmap is
    # shared for deterministic registration, so clear the other sheet at the
    # marker ROI rather than accidentally stacking the same dark marker twice.
    first[box(CHART_REGIONS["shadow_6mm"])] = 0.0
    second[box(CHART_REGIONS["shadow_12mm"])] = 0.0
    # Explicit dark markers are painted onto the two cels at their declared z.
    for mask, region in (
        # The first cel is 12 mm in front of the receiver (receiver z=.018,
        # cel z=.006); the later cel is 6 mm in front (z=.012).  The marker
        # rows are named by the physical separation they exercise.
        (first, CHART_REGIONS["shadow_6mm"]),
        (second, CHART_REGIONS["shadow_12mm"]),
    ):
        _, y0, _, y1 = region
        marker = ((u - MARKER_SOURCE_U) / 0.018) ** 2 + ((v - (y0 + y1) / 2) / 0.018) ** 2 < 1.0
        mask[marker] = 1.0
        paint[marker] = [0.01, 0.01, 0.01]
    for cx, cy in ((0.04, 0.04), (0.96, 0.04), (0.04, 0.96), (0.96, 0.96)):
        paint[(np.abs(u - cx) < 0.012) | (np.abs(v - cy) < 0.012)] = 0.01
    return np.clip(paint, 0.0, 1.0), first, second


def _scene(
    paint_path: Path,
    mask_path: Path,
    second_mask_path: Path,
    bands: list,
    *,
    size: int,
    spp: int,
    exposure_time: float = 1.0,
    lamp_temperature_k: float = ROSTRUM_TEMPERATURE_K,
    lamp_angle_deg: float = LAMP_ANGLE_DEG,
    lamp_extent_scale: float = 1.0,
    right_lamp_extent_scale: float = 1.0,
    include_second_cel: bool = True,
    second_cel_z_m: float = SECOND_CEL_Z_M,
    focus_offset_mm: float = 0.0,
    aperture_diameter_mm: float | None = None,
    ghost_path: tuple[int, int] | None = None,
    paint_surface: PaintSurfaceProxy | None = None,
) -> SceneSpec:
    import mitsuba as mi

    carrier = late_cel_era_carrier_prior()
    lens = parse_pbrt_lens(DATA)
    conjugate = finite_conjugate(lens, OBJECT_DISTANCE_M)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    object_z = conjugate.image_distance_m + lens_length + OBJECT_DISTANCE_M
    foreground = build_synthetic_cel(
        "foreground_cel",
        paint_path,
        mask_path,
        carrier,
        paint_path=paint_path,
        mask_path=mask_path,
        size_m=(1.6, 1.6),
        center_m=(0.0, 0.0),
        paint_surface=paint_surface,
    )
    second = build_synthetic_cel(
        "second_cel",
        paint_path,
        second_mask_path,
        carrier,
        paint_path=paint_path,
        mask_path=second_mask_path,
        # Narrow partial carrier strip; its bitmap is otherwise clear, so it
        # exercises overlap without duplicating the chart.
        size_m=(1.6, 1.6),
        center_m=(0.50, 0.0),
        paint_surface=paint_surface,
    )
    foreground["to_world"] = (
        mi.ScalarTransform4f()
        .translate([0.0, 0.0, object_z + FOREGROUND_Z_M])
        .rotate(axis=[1, 0, 0], angle=180)
        .scale([0.26, 0.26, 1.0])
    )
    second["to_world"] = (
        mi.ScalarTransform4f()
        .translate([SECOND_CEL_CENTER_X_M, 0.0, object_z + second_cel_z_m])
        .rotate(axis=[1, 0, 0], angle=180)
        # Narrow partial cel: it covers the one-/two-carrier windows and the
        # centered shadow marker, while the adjacent no-carrier window sees
        # the receiver directly.
        .scale([0.08, 0.30, 1.0])
    )
    receiver = {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f()
        .translate([0.0, 0.0, object_z + 0.018])
        .rotate(axis=[1, 0, 0], angle=180)
        .scale([1.0, 1.0, 1.0]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.18}},
    }
    lights: dict[str, dict[str, Any]] = {}
    x = LAMP_HEIGHT_M * np.tan(np.deg2rad(lamp_angle_deg))
    for name, px in (("lamp_left", -x), ("lamp_right", x)):
        # Artwork is an XY plane and the camera is on -Z. "Above" means
        # toward the camera by 1.2 m, with x offset ±35 degrees.
        position = [float(px), 0.0, object_z - LAMP_HEIGHT_M]
        target = [0.0, 0.0, object_z]
        lights[name] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f()
            .look_at(origin=position, target=target, up=[0, 1, 0])
            .scale(
                [
                    0.30
                    * lamp_extent_scale
                    * (right_lamp_extent_scale if name == "lamp_right" else 1.0),
                    0.20 * lamp_extent_scale,
                    1.0,
                ]
            ),
            "emitter": blackbody_area_light(lamp_temperature_k),
        }
    objects = {"receiver": receiver, "foreground_cel": foreground, **lights}
    if include_second_cel:
        objects["second_cel"] = second
    return SceneSpec(
        name="ordinary_rostrum",
        description="front-lit synthetic cel chart through D-Gauss compound lens",
        film=FilmSpec(width=size, height=size, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0, 0, 0],
            target=[0, 0, 1],
            lens_file=str(DATA),
            film_diagonal_mm=FILM_FORMAT.sensor_diagonal_mm(size, size),
            film_distance_mm=conjugate.image_distance_m * 1000.0 + focus_offset_mm,
            aperture_diameter_mm=aperture_diameter_mm,
            ghost_path=ghost_path,
            exposure_time=exposure_time,
        ),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=8, hide_emitters=True),
        objects=objects,
    )


def _layers(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{c}") for c in ("red", "green", "blue")], axis=-1
    ).astype(np.float64)


def _preview(array: np.ndarray, path: Path, *, scale: float | None = None) -> Path:
    if scale is None:
        scale = float(np.percentile(np.maximum(array, 0.0), 99.5))
    return write_artwork_png(
        np.clip(np.maximum(array, 0.0) / max(scale, 1e-30), 0.0, 1.0), path
    )


def _xy_from_xyz(xyz: np.ndarray) -> np.ndarray:
    denominator = np.sum(xyz, axis=-1)
    return xyz[..., :2] / np.maximum(denominator[..., None], 1e-30)


def _estimate_mtf50(image: np.ndarray, region: np.ndarray) -> float:
    """Estimate cycles/pixel at 50% MTF from a box-filtered edge profile."""
    luminance = np.mean(image, axis=-1)
    rows, cols = np.where(region)
    if rows.size < 8 or cols.size < 8:
        return 0.0
    profile = np.mean(
        luminance[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1], axis=0
    )
    profile = (profile - profile.min()) / max(float(profile.max() - profile.min()), 1e-12)
    edge = np.gradient(profile)
    spectrum = np.abs(np.fft.rfft(edge))
    if spectrum.size < 3 or spectrum[0] <= 0:
        return 0.0
    spectrum /= spectrum[0]
    crossing = np.flatnonzero(spectrum <= 0.5)
    if crossing.size == 0:
        return 0.5
    return float(crossing[0] / max(profile.size, 1))


def _shadow_spread(image: np.ndarray, region: np.ndarray) -> float:
    """Measure two-sided shadow spread around the known marker centre.

    The two symmetric front lamps produce paired lateral lobes, so a centroid
    would cancel toward zero.  Use the deficit-weighted mean absolute lateral
    distance instead.  The authored marker core is excluded using a fraction
    of the ROI width, keeping the statistic resolution-independent.
    """
    luminance = np.mean(image, axis=-1)
    rows, cols = np.where(region)
    crop = luminance[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    deficit = np.maximum(float(np.percentile(crop, 75)) - crop, 0.0)
    yy, xx = np.indices(crop.shape)
    center_x = (crop.shape[1] - 1) / 2.0
    center_y = (crop.shape[0] - 1) / 2.0
    # The partial second cel has physical side edges outside the marker. Keep
    # a normalized interior lateral support so those unrelated edges cannot be
    # mistaken for lamp penumbrae; the support scales with resolution.
    interior = np.abs(xx - center_x) <= 0.15 * crop.shape[1]
    deficit[~interior] = 0.0
    # Remove the authored opaque marker core; the remaining deficit is the
    # transport-generated receiver shadow/penumbra.
    core_radius = 0.30 * min(crop.shape)
    deficit[(xx - center_x) ** 2 + (yy - center_y) ** 2 <= core_radius**2] = 0.0
    total = float(deficit.sum())
    if total <= 1e-12:
        return 0.0
    return float((deficit * np.abs(xx - center_x)).sum() / total)


@dataclass(frozen=True)
class OrdinaryRostrumResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def run_ordinary_rostrum(
    out_dir: Path | None = None,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    spp: int = DEFAULT_SPP,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> OrdinaryRostrumResult:
    """Render the ordinary front-lit chart and its complete photo chain."""
    directory = out_dir or RUN_ROOT / new_run_id("ordinary-rostrum")
    directory.mkdir(parents=True, exist_ok=True)
    paint, first_mask, second_mask = build_chart(resolution)
    paint_path = write_artwork_png(paint, directory / "00_paint_bitmap.png")
    mask_path = write_artwork_png(
        np.repeat(first_mask[..., None], 3, axis=-1), directory / "01_foreground_mask.png"
    )
    second_mask_path = write_artwork_png(
        np.repeat(second_mask[..., None], 3, axis=-1), directory / "02_second_mask.png"
    )
    stock = load_vision3_500t()
    do_render = render if render_fn is None else render_fn
    base_spec = _scene(
        paint_path, mask_path, second_mask_path, stock.bands(), size=resolution, spp=spp
    )
    rendered = do_render(base_spec)
    raw = _layers(rendered)
    # Central 18% patch in the declared rendered/source coordinate convention.
    meter = _image_region(resolution, CHART_REGIONS["neutral_18"], inset=0.15)
    measured_layers = np.mean(raw[meter], axis=0)
    neutral_inversion = invert_profile_midscale_neutral(stock)
    target_layers = 10.0**neutral_inversion.layer_log_exposure
    # A shutter is one physical scalar, not three white-balance gains.  This is
    # the closed-form least-squares solution in log-layer exposure coordinates.
    log_layer_scale = float(
        np.mean(np.log(target_layers) - np.log(np.maximum(measured_layers, 1e-30)))
    )
    shutter_scale = float(np.exp(log_layer_scale))
    phase13_target = 10.0**0.5
    measured_geomean = float(np.exp(np.mean(np.log(np.maximum(measured_layers, 1e-30)))))
    phase13_shutter_scale = phase13_target / measured_geomean
    exposures = {
        "minus1": raw * shutter_scale * 0.5,
        "nominal": raw * shutter_scale,
        "plus1": raw * shutter_scale * 2.0,
    }
    negative_stock = stock
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    panels: list[tuple[str, Path]] = [
        ("Paint bitmap", paint_path),
        ("Foreground mask", mask_path),
        ("Second mask", second_mask_path),
    ]
    stage_paths: list[str] = []
    endpoint_values: dict[str, dict[str, np.ndarray]] = {}
    endpoint_xyz: dict[str, dict[str, np.ndarray]] = {}
    for label, exposure in exposures.items():
        negative = NegativePipeline(
            negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
        ).process_exposure(exposure)
        raw_negative = NegativePipeline(
            negative_stock, LEGACY_10UM_PITCH, halation=None, grain=None
        ).process_exposure(exposure)
        printed = PrintPipeline(print_stock, timing.light).process(negative)
        k75p_display = scan_spectral_density(
            printed.spectral_density,
            printed.wavelengths_nm,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        )
        d65_display = scan_spectral_density(
            printed.spectral_density,
            printed.wavelengths_nm,
            endpoint="d65_scan",
            chromatic_adaptation=False,
        )
        k75p = k75p_display.linear_srgb
        d65 = d65_display.linear_srgb
        endpoint_values[label] = {"k75p": k75p, "d65": d65}
        endpoint_xyz[label] = {"k75p": k75p_display.xyz, "d65": d65_display.xyz}
        for suffix, array, channels in (
            ("film_exposure", exposure, ("film_red", "film_green", "film_blue")),
            (
                "negative",
                negative.spectral_density,
                tuple(f"lambda_{i}" for i in range(negative.spectral_density.shape[-1])),
            ),
            (
                "print",
                printed.spectral_density,
                tuple(f"lambda_{i}" for i in range(printed.spectral_density.shape[-1])),
            ),
            ("k75p", k75p, ("R", "G", "B")),
            ("d65", d65, ("R", "G", "B")),
        ):
            path = directory / f"{label}_{suffix}.exr"
            write_exr(SpectralImage(array.astype(np.float32), channels), path)
            stage_paths.append(str(path))
        # Keep this explicit in provenance; the grain-free path is the release
        # diagnostic and the fixed-seed grained nominal is added below.
        _ = raw_negative

    # Process the former +0.5-logH camera target through the unchanged printer
    # for a fixed-transform before/after comparison.  It is diagnostic only and
    # is not another exposure bracket in the retargeted benchmark.
    phase13_exposure = raw * phase13_shutter_scale
    phase13_negative = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
    ).process_exposure(phase13_exposure)
    phase13_print = PrintPipeline(print_stock, timing.light).process(phase13_negative)
    phase13_displays = {
        "k75p": scan_spectral_density(
            phase13_print.spectral_density,
            phase13_print.wavelengths_nm,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        ),
        "d65": scan_spectral_density(
            phase13_print.spectral_density,
            phase13_print.wavelengths_nm,
            endpoint="d65_scan",
            chromatic_adaptation=False,
        ),
    }
    fixed_scales: dict[str, float] = {}
    for endpoint in ("k75p", "d65"):
        arrays = [
            phase13_displays[endpoint].linear_srgb,
            *(endpoint_values[label][endpoint] for label in ("minus1", "nominal", "plus1")),
        ]
        fixed_scales[endpoint] = float(
            np.percentile(
                np.maximum(np.concatenate([a.reshape(-1, 3) for a in arrays]), 0), 99.5
            )
        )
    for label in ("minus1", "nominal", "plus1"):
        for endpoint in ("k75p", "d65"):
            panels.append(
                (
                    f"{label} {endpoint.upper()} fixed",
                    _preview(
                        endpoint_values[label][endpoint],
                        directory / f"{label}_{endpoint}_fixed.png",
                        scale=fixed_scales[endpoint],
                    ),
                )
            )
    for endpoint in ("k75p", "d65"):
        panels.append(
            (
                f"Phase 13 +0.5 {endpoint.upper()} fixed",
                _preview(
                    phase13_displays[endpoint].linear_srgb,
                    directory / f"phase13_plus0_5_{endpoint}_fixed.png",
                    scale=fixed_scales[endpoint],
                ),
            )
        )
    grain_negative = NegativePipeline(
        negative_stock,
        FILM_FORMAT,
        halation=HalationSpec(),
        grain=GrainSpec(),
        seed=17,
    ).process_exposure(exposures["nominal"])
    grain_print = PrintPipeline(print_stock, timing.light).process(grain_negative)
    grain_k75p = scan_spectral_density(
        grain_print.spectral_density,
        grain_print.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb
    grain_path = directory / "nominal_grained_k75p.exr"
    write_exr(SpectralImage(grain_k75p.astype(np.float32), ("R", "G", "B")), grain_path)
    stage_paths.append(str(grain_path))
    panels.append(
        (
            "Nominal fixed-seed grain",
            _preview(grain_k75p, directory / "nominal_grained_k75p.png"),
        )
    )
    final = endpoint_values["nominal"]["k75p"]
    # Region checks use the source chart and rendered orientation. The second cel
    # is physically partial, so the left margin is no-carrier while the clear
    # window and overlap regions exercise one and two analytic carrier sheets.
    # These are three adjacent source-aligned windows at the clear strip's
    # rendered row. The foreground rectangle occupies approximately x=.10-.90
    # of the film; the left window is receiver-only, the middle is its clear
    # carrier, and the right is the clear overlap with the second carrier.
    no_carrier = _film_region(resolution, CARRIER_FILM_REGIONS["none"], inset=0.15)
    one_carrier = _image_region(resolution, CHART_REGIONS["carrier_one"], inset=0.15)
    two_carrier = _image_region(resolution, CHART_REGIONS["carrier_two"], inset=0.15)
    raw_region_means = [
        float(np.mean(np.sum(raw[region], axis=-1)))
        for region in (no_carrier, one_carrier, two_carrier)
    ]
    neutral_regions = [
        _image_region(resolution, CHART_REGIONS[name], inset=0.15)
        for name in ("neutral_3", "neutral_18", "neutral_90")
    ]
    neutral_values = [float(np.mean(np.sum(raw[r], axis=-1))) for r in neutral_regions]
    neutral_final_means = [
        float(np.mean(endpoint_values["nominal"]["k75p"][r])) for r in neutral_regions
    ]
    meter_negative = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(exposures["nominal"])
    meter_developed_spectrum = np.mean(meter_negative.spectral_density[meter], axis=0)
    finite_midscale = np.isfinite(meter_developed_spectrum) & np.isfinite(
        negative_stock.midscale_neutral_density
    )
    midscale_residual = (
        meter_developed_spectrum[finite_midscale]
        - negative_stock.midscale_neutral_density[finite_midscale]
    )
    neutral_endpoint_metrics: dict[str, dict[str, Any]] = {}
    endpoint_tone_checks: dict[str, bool] = {}
    endpoint_change_metrics: dict[str, dict[str, Any]] = {}
    for endpoint in ("k75p", "d65"):
        xyz_means = np.array(
            [
                np.mean(endpoint_xyz["nominal"][endpoint][region], axis=0)
                for region in neutral_regions
            ]
        )
        luminance = xyz_means[:, 1]
        log_separation = np.diff(np.log10(np.maximum(luminance, 1e-30)))
        endpoint_tone_checks[endpoint] = bool(
            np.all(log_separation >= MIN_POSITIVE_TONE_LOG10_Y_SEPARATION)
        )
        neutral_endpoint_metrics[endpoint] = {
            "patch_reflectances": [0.03, 0.18, 0.90],
            "mean_xyz": xyz_means.tolist(),
            "mean_xy_chromaticity": _xy_from_xyz(xyz_means).tolist(),
            "mean_luminance_y": luminance.tolist(),
            "adjacent_log10_y_separation": log_separation.tolist(),
            "minimum_required_log10_y_separation": MIN_POSITIVE_TONE_LOG10_Y_SEPARATION,
        }
        old_xyz = np.mean(phase13_displays[endpoint].xyz[meter], axis=0)
        new_xyz = np.mean(endpoint_xyz["nominal"][endpoint][meter], axis=0)
        endpoint_change_metrics[endpoint] = {
            "phase13_plus0_5_mean_xyz": old_xyz.tolist(),
            "profile_neutral_scalar_mean_xyz": new_xyz.tolist(),
            "phase13_plus0_5_mean_xy": _xy_from_xyz(old_xyz).tolist(),
            "profile_neutral_scalar_mean_xy": _xy_from_xyz(new_xyz).tolist(),
            "luminance_y_ratio_after_over_before": float(new_xyz[1] / old_xyz[1]),
            "xy_delta_after_minus_before": (
                _xy_from_xyz(new_xyz) - _xy_from_xyz(old_xyz)
            ).tolist(),
            "fixed_linear_rgb_preview_scale": fixed_scales[endpoint],
        }
    color_regions = [_image_region(resolution, region, inset=0.15) for region in CHART_COLORS]
    color_values = [np.mean(final[r], axis=0) for r in color_regions]
    shadow_spreads = [
        _shadow_spread(raw, _image_region(resolution, CHART_REGIONS["shadow_12mm"])),
        _shadow_spread(raw, _image_region(resolution, CHART_REGIONS["shadow_6mm"])),
    ]
    mtf50 = {
        f"field_{index}": _estimate_mtf50(final, _image_region(resolution, region))
        for index, region in enumerate(EDGE_REGIONS)
    }
    checks = {
        "compound_lens_used": base_spec.sensor.type == "compound_lens",
        "exactly_two_front_blackbody_lights": sum("lamp_" in name for name in base_spec.objects)
        == 2,
        "no_environment_or_backlight": not any(
            name in base_spec.objects for name in ("env", "backlight")
        ),
        "camera_neutral_scalar_is_log_layer_least_squares": abs(
            float(
                np.mean(
                    np.log(np.maximum(np.mean(exposures["nominal"][meter], axis=0), 1e-30))
                    - np.log(target_layers)
                )
            )
        )
        < 1e-12,
        "brackets_scale_0_5_1_2": np.allclose(
            exposures["minus1"], exposures["nominal"] * 0.5, rtol=0, atol=0
        )
        and np.allclose(exposures["plus1"], exposures["nominal"] * 2, rtol=0, atol=0),
        "neutral_ordered_scene": neutral_values[0] < neutral_values[1] < neutral_values[2],
        "neutral_positive_tone_k75p": endpoint_tone_checks["k75p"],
        "neutral_positive_tone_d65": endpoint_tone_checks["d65"],
        "colors_finite_and_distinct": bool(
            np.all(np.isfinite(color_values))
            and len({tuple(np.round(v, 6)) for v in color_values}) == 6
        ),
        "carrier_region_ordered": raw_region_means[0]
        > raw_region_means[1]
        > raw_region_means[2],
        "separation_shadow_spread_ordered": shadow_spreads[1] > shadow_spreads[0],
        "all_outputs_finite": bool(
            all(
                np.all(np.isfinite(value))
                for value in (
                    *exposures.values(),
                    *(
                        array
                        for endpoints in endpoint_values.values()
                        for array in endpoints.values()
                    ),
                    grain_k75p,
                )
            )
        ),
    }
    checks = {name: bool(passed) for name, passed in checks.items()}
    # MTF/outline metrics are diagnostics only. The values are edge-profile
    # Fourier estimates; an edge with no 50% crossing is reported at Nyquist.
    payload = {
        "benchmark": "phase14_3_ordinary_camera_neutral_v2",
        "checks": checks,
        "diagnostics": {
            "resolution": resolution,
            "spp": spp,
            "chart_regions_source_uv": {key: value for key, value in CHART_REGIONS.items()},
            "carrier_film_regions": CARRIER_FILM_REGIONS,
            "projected_sheet_bounds_film_uv": {
                "foreground": FOREGROUND_FILM_BOUNDS,
                "second_partial": SECOND_FILM_BOUNDS,
            },
            "chart_projection": {
                "source_chart_bounds_uv": SOURCE_CHART_BOUNDS,
                "projected_chart_bounds_film_uv": PROJECTED_CHART_BOUNDS,
                "orientation": "identity after artwork/lens inversion cancellation",
                "roi_inset_fraction": 0.15,
                "provenance": "512px fiducial render of chart border and registration marks",
            },
            "metered_layers_at_unit_shutter": measured_layers.tolist(),
            "camera_neutral_target": {
                "source": "certified inversion of bundled 5219 midscale_neutral_density",
                "target_layer_log10_exposure": neutral_inversion.layer_log_exposure.tolist(),
                "target_layer_exposure": target_layers.tolist(),
                "scalar_fit": "least squares in natural-log layer exposure coordinates",
                "metered_layer_log10_exposure": np.log10(
                    np.maximum(np.mean(exposures["nominal"][meter], axis=0), 1e-30)
                ).tolist(),
                "developed_spectral_rms_density_vs_bundled_midscale": float(
                    np.sqrt(np.mean(midscale_residual**2))
                ),
                "developed_spectral_max_abs_density_vs_bundled_midscale": float(
                    np.max(np.abs(midscale_residual))
                ),
                "certified_inversion_rms_density_bound": 0.02,
                "conforms_to_certified_spectral_bound": bool(
                    np.sqrt(np.mean(midscale_residual**2)) < 0.02
                ),
                "interpretation": (
                    "one physical shutter scalar cannot remove the chromatic layer mismatch "
                    "between the RGB-derived D65 metamer under 3200 K and the profile neutral; "
                    "the residual is a material/metamerism diagnostic, not a passed neutral "
                    "gate"
                ),
            },
            "shutter_scale": shutter_scale,
            "phase13_plus0_5_shutter_scale": phase13_shutter_scale,
            "shutter_scale_ratio_vs_phase13": shutter_scale / phase13_shutter_scale,
            "implied_exposure_stops_vs_phase13": float(
                np.log2(shutter_scale / phase13_shutter_scale)
            ),
            "bracket_scales": {"minus1": 0.5, "nominal": 1.0, "plus1": 2.0},
            "neutral_scene_means": neutral_values,
            "neutral_final_means": neutral_final_means,
            "neutral_endpoint_tone_and_chromaticity": neutral_endpoint_metrics,
            "fixed_transform_endpoint_change": endpoint_change_metrics,
            "carrier_region_scene_means": raw_region_means,
            "color_patch_final_means": [v.tolist() for v in color_values],
            "shadow_spread_from_marker_px": shadow_spreads,
            "slanted_edge_mtf50_cycles_per_pixel": mtf50,
            "illumination": {
                "temperature_k": ROSTRUM_TEMPERATURE_K,
                "lamp_height_m": LAMP_HEIGHT_M,
                "lamp_angle_deg": LAMP_ANGLE_DEG,
                "lamp_count": 2,
            },
            "carrier": {
                "provenance": late_cel_era_carrier_prior().provenance,
                "limitation": (
                    "analytic generic CTA; paint is RGB-derived D65 metamer, "
                    "not measured acrylic"
                ),
            },
        },
        "human_review": [
            "illumination is even across the chart",
            "fine outlines survive the compound lens and print",
            "clear windows and carrier shadows remain legible",
            "neutral and color patches avoid objectionable clipping",
            "the result reads as an ordinary front-lit photographed cel",
        ],
        "scene_spec": base_spec.manifest_dict(),
        "scene_hash": base_spec.content_hash(),
        "outputs": stage_paths,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    index = directory / "index.svg"
    _contact_sheet(index, panels, payload["human_review"])
    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        raise AssertionError(f"ordinary-rostrum checks failed: {failed}")
    return OrdinaryRostrumResult(directory, index, metrics, checks)
