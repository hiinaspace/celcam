"""Static high-frequency glint fields and direct compound-lens transfer (p18-01)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np

from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.film import (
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
from celcam.optics.film_format import LEGACY_20MM_DIAGONAL
from celcam.optics.paraxial import finite_conjugate
from celcam.optics.prescription import parse_pbrt_lens
from celcam.render import RenderResult, render
from celcam.scene.artwork import write_artwork_png
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

SUPERSAMPLE = 4
# Declared, not derived: the pre-p23-04 20 mm diagonal, kept so this
# benchmark's historical outputs reproduce exactly (celcam.optics.film_format).
FILM_FORMAT = LEGACY_20MM_DIAGONAL
OBJECT_DISTANCE_M = 2.0
FOCUS_OFFSETS_MM = (0.0, 2.0, 4.0)


@dataclass(frozen=True)
class StaticShimmerResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def _stamp_disk(field: np.ndarray, cx: float, cy: float, radius: float, value: float) -> None:
    y0, y1 = max(0, int(cy - radius - 1)), min(field.shape[0], int(cy + radius + 2))
    x0, x1 = max(0, int(cx - radius - 1)), min(field.shape[1], int(cx + radius + 2))
    yy, xx = np.indices((y1 - y0, x1 - x0))
    field[y0:y1, x0:x1] += value * (
        (xx + x0 + 0.5 - cx) ** 2 + (yy + y0 + 0.5 - cy) ** 2 <= radius**2
    )


def _poisson_points(
    rng: np.random.Generator, count: int, size: int, min_distance: float
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for _ in range(count * 100):
        point = tuple(rng.uniform(0.04 * size, 0.96 * size, 2))
        if all(np.hypot(point[0] - x, point[1] - y) >= min_distance for x, y in points):
            points.append(point)
            if len(points) == count:
                break
    if len(points) != count:
        raise RuntimeError("could not place declared Poisson glint field")
    return points


def build_glint_field(
    resolution: int,
    *,
    kind: Literal["isolated", "overhead", "horizon"],
    tail: Literal["bounded", "hdr"] = "bounded",
    seed: int = 181,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Build an energy-normalized source field without authored bloom footprints."""
    if resolution < 32 or supersample < 1:
        raise ValueError("resolution must be >=32 and supersample must be positive")
    size = resolution * supersample
    field = np.zeros((size, size), dtype=np.float64)
    rng = np.random.default_rng(seed)
    if kind == "isolated":
        radii = np.array([0.35, 0.7, 1.4, 2.8, 5.6]) * supersample
        for row, y in enumerate((0.28, 0.52, 0.76)):
            for column, radius in enumerate(radii):
                _stamp_disk(
                    field,
                    size * (0.17 + 0.165 * column),
                    size * y,
                    radius,
                    1.0 if row != 1 else 0.35,
                )
    else:
        count = 180 if kind == "overhead" else 260
        points = _poisson_points(rng, count, size, 2.2 * supersample)
        raw = rng.uniform(0.55, 1.0, count)
        if tail == "hdr":
            raw = np.where(rng.random(count) < 0.08, raw * 8.0, raw * 0.35)
        for (x, y), value in zip(points, raw, strict=True):
            u, v = x / size, y / size
            if kind == "overhead":
                envelope = np.exp(-((u - 0.56) ** 2 / 0.055 + (v - 0.55) ** 2 / 0.08))
                radius = rng.uniform(0.35, 1.3) * supersample
                if rng.random() < envelope:
                    _stamp_disk(field, x, y, radius, float(value))
            elif 0.38 < v < 0.62:
                # Short source glints, not flare streaks: max aspect is 4:1 and
                # max length remains below two output pixels.
                length = int(rng.integers(supersample, 2 * supersample + 1))
                field[int(y), max(0, int(x) - length) : min(size, int(x) + length + 1)] += value
    energy = float(np.sum(field))
    if energy <= 0.0:
        raise RuntimeError("empty glint field")
    field /= energy
    return np.repeat(field[..., None], 3, axis=-1)


def downsample_energy(field: np.ndarray, factor: int = SUPERSAMPLE) -> np.ndarray:
    """Sum subpixels, preserving integrated source energy exactly."""
    height, width, channels = field.shape
    if height % factor or width % factor:
        raise ValueError("field dimensions must be divisible by downsample factor")
    return field.reshape(height // factor, factor, width // factor, factor, channels).sum(
        axis=(1, 3)
    )


def field_statistics(field: np.ndarray) -> dict[str, object]:
    scalar = np.sum(field, axis=-1) / field.shape[-1]
    support = scalar > 0
    y, x = np.nonzero(support)
    spectrum = np.abs(np.fft.rfft2(scalar)) ** 2
    yy, xx = np.indices(spectrum.shape)
    radius = np.hypot(yy, xx)
    edges = np.linspace(0.0, float(np.max(radius)), 17)
    radial = [
        float(np.mean(spectrum[(radius >= lo) & (radius < hi)])) for lo, hi in pairwise(edges)
    ]
    nearest: list[float] = []
    # Pixel-support nearest-neighbour is intentionally a raster statistic; the
    # exact authored component parameters remain encoded by the deterministic seed.
    if len(x) > 1:
        coords = np.stack((x, y), axis=1).astype(np.float64)
        for index in np.linspace(0, len(coords) - 1, min(len(coords), 512), dtype=int):
            delta = coords - coords[index]
            distance = np.hypot(delta[:, 0], delta[:, 1])
            distance[index] = np.inf
            nearest.append(float(np.min(distance)))
    return {
        "shape": list(field.shape),
        "total_energy_rgb": np.sum(field, axis=(0, 1)).tolist(),
        "occupied_fraction": float(np.mean(support)),
        "support_pixel_count": int(np.count_nonzero(support)),
        "radiance_min_positive": float(np.min(scalar[support])),
        "radiance_max": float(np.max(scalar)),
        "power_spectrum_radial_edges": edges.tolist(),
        "power_spectrum_radial_mean": radial,
        "nearest_support_pixel_distance_mean": float(np.mean(nearest)) if nearest else None,
    }


def _scene(
    path: Path,
    bands: list,
    *,
    size: int,
    spp: int,
    focus_offset_mm: float,
    seed: int,
) -> SceneSpec:
    import mitsuba as mi

    lens = parse_pbrt_lens(DATA)
    conjugate = finite_conjugate(lens, OBJECT_DISTANCE_M)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    object_z = conjugate.image_distance_m + lens_length + OBJECT_DISTANCE_M
    return SceneSpec(
        name=f"static_shimmer_{path.stem}_{focus_offset_mm:+.1f}mm",
        description="static supersampled glint radiance field through direct compound lens",
        film=FilmSpec(width=size, height=size, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0, 0, 0],
            target=[0, 0, 1],
            lens_file=str(DATA),
            film_diagonal_mm=FILM_FORMAT.sensor_diagonal_mm(size, size),
            film_distance_mm=conjugate.image_distance_m * 1000.0 + focus_offset_mm,
        ),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=8),
        seed=seed,
        objects={
            "glint_plate": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f()
                .translate([0, 0, object_z])
                .rotate(axis=[1, 0, 0], angle=180)
                .scale([0.36, 0.36, 1]),
                "emitter": {
                    "type": "area",
                    "radiance": {
                        "type": "bitmap",
                        "filename": str(path),
                        "filter_type": "bilinear",
                        "raw": False,
                    },
                },
            }
        },
    )


def _layers(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{name}") for name in ("red", "green", "blue")], axis=-1
    ).astype(np.float64)


def _moments(image: np.ndarray) -> dict[str, Any]:
    weight = np.maximum(np.sum(image, axis=-1), 0.0)
    total = float(np.sum(weight))
    yy, xx = np.indices(weight.shape)
    cx = float(np.sum(xx * weight) / max(total, 1e-30))
    cy = float(np.sum(yy * weight) / max(total, 1e-30))
    radius = np.hypot(xx - cx, yy - cy)
    order = np.argsort(radius.ravel())
    cumulative = np.cumsum(weight.ravel()[order])
    sorted_radius = radius.ravel()[order]
    encircled = {
        str(fraction): float(sorted_radius[np.searchsorted(cumulative, fraction * total)])
        for fraction in (0.5, 0.8, 0.95)
    }
    return {"energy": total, "centroid_xy": [cx, cy], "encircled_energy_radius_px": encircled}


def _comparison_sheet(
    path: Path, rows: list[tuple[str, Path, Path, Path]], review: list[str]
) -> None:
    """Write a method-stable sheet: cases are rows and methods never wrap."""
    columns = ("Authored source", "Direct: best focus", "Direct: +4.0 mm defocus")
    row_height, image_width, image_height = 260, 270, 210
    width = 1040
    height = 70 + len(rows) * row_height + 105
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.label{font:16px sans-serif;fill:#eee}"
        ".case{font:bold 16px sans-serif;fill:#ffd27f}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
    ]
    for column, label in enumerate(columns):
        body.append(f'<text x="{175 + 290 * column}" y="28" class="label">{label}</text>')
    for row, (case, source, focused, defocused) in enumerate(rows):
        y = 50 + row * row_height
        body.append(f'<text x="10" y="{y + 22}" class="case">{case}</text>')
        for column, image in enumerate((source, focused, defocused)):
            body.append(
                f'<image href="{image.name}" x="{175 + 290 * column}" y="{y}" '
                f'width="{image_width}" height="{image_height}" '
                'preserveAspectRatio="xMidYMid meet"/>'
            )
    review_y = 65 + len(rows) * row_height
    body.extend(
        [
            f'<text x="10" y="{review_y}" class="label">HUMAN REVIEW - diagnostic only</text>',
            f'<foreignObject x="10" y="{review_y + 12}" width="{width - 20}" height="80">',
            '<div xmlns="http://www.w3.org/1999/xhtml" '
            'style="color:#ddd;font:14px sans-serif">',
            " &#8226; ".join(review),
            "</div></foreignObject></svg>",
        ]
    )
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def _endpoint_sheet(
    path: Path, rows: list[tuple[str, Path, Path]], endpoint: str, scale: float
) -> None:
    """Write a fixed-scale endpoint sheet with invariant focus columns."""
    width, row_height = 760, 255
    height = 65 + len(rows) * row_height + 45
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.label{font:16px sans-serif;fill:#eee}"
        ".case{font:bold 16px sans-serif;fill:#ffd27f}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
        f'<text x="180" y="28" class="label">{endpoint}: best focus</text>',
        f'<text x="465" y="28" class="label">{endpoint}: +4.0 mm defocus</text>',
    ]
    for row, (label, focused, defocused) in enumerate(rows):
        y = 48 + row * row_height
        body.append(f'<text x="10" y="{y + 22}" class="case">{label}</text>')
        for column, image in enumerate((focused, defocused)):
            body.append(
                f'<image href="{image.name}" x="{180 + 285 * column}" y="{y}" '
                'width="270" height="210" preserveAspectRatio="xMidYMid meet"/>'
            )
    body.append(
        f'<text x="10" y="{height - 18}" class="label">one fixed linear scale: '
        f"{scale:.8g}; no case retiming</text></svg>"
    )
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def run_static_shimmer(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 2048,
    seed: int = 181,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> StaticShimmerResult:
    directory = out_dir or RUN_ROOT / new_run_id("static-shimmer")
    directory.mkdir(parents=True, exist_ok=True)
    do_render = render if render_fn is None else render_fn
    stock = load_vision3_500t()
    review_rows: dict[str, dict[float | str, Path]] = {}
    source_stats: dict[str, Any] = {}
    render_stats: dict[str, Any] = {}
    passes: list[dict[str, Any]] = []
    raw_layers: dict[str, np.ndarray] = {}
    convergence: dict[str, Any] = {}
    supersampling_convergence: dict[str, float] = {}
    energy_errors: list[float] = []

    for kind in ("isolated", "overhead", "horizon"):
        tails = ("bounded",) if kind == "isolated" else ("bounded", "hdr")
        for tail in tails:
            role = f"{kind}_{tail}"
            source = build_glint_field(resolution, kind=kind, tail=tail, seed=seed)
            downsampled = downsample_energy(source)
            energy_errors.append(abs(float(np.sum(source)) - float(np.sum(downsampled))))
            source_8x = build_glint_field(
                resolution, kind=kind, tail=tail, seed=seed, supersample=8
            )
            downsampled_8x = downsample_energy(source_8x, factor=8)
            supersampling_convergence[role] = float(
                np.sum(np.abs(downsampled - downsampled_8x))
                / max(float(np.sum(np.abs(downsampled_8x))), 1e-30)
            )
            source_stats[role] = field_statistics(source)
            # PNG is only the transport texture. A float EXR preserves the exact
            # normalized source independently of its 8-bit texture encoding.
            source_exr = write_exr(
                SpectralImage(source.astype(np.float32), ("R", "G", "B")),
                directory / f"source_{role}.exr",
            )
            display_source = source / max(float(np.max(source)), 1e-30)
            source_png = write_artwork_png(display_source, directory / f"source_{role}.png")
            review_rows[role] = {"source": source_png}
            offsets = FOCUS_OFFSETS_MM if kind == "isolated" else (0.0, 4.0)
            for offset in offsets:
                spec = _scene(
                    source_exr,
                    stock.bands(),
                    size=resolution,
                    spp=spp,
                    focus_offset_mm=offset,
                    seed=seed,
                )
                result = do_render(spec)
                layer = _layers(result)
                label = f"{role}_{offset:+.1f}mm"
                raw_layers[label] = layer
                write_exr(
                    SpectralImage(
                        layer.astype(np.float32), ("film_red", "film_green", "film_blue")
                    ),
                    directory / f"exposure_{label}.exr",
                )
                preview = _write_png(
                    _normalize_preview(layer)[::-1], directory / f"exposure_{label}.png"
                )
                review_rows[role][offset] = preview
                render_stats[label] = _moments(layer)
                passes.append(
                    {
                        "role": label,
                        "scene_hash": spec.content_hash(),
                        "scene": spec.manifest_dict(),
                        "seed": result.seed,
                        "seconds": result.seconds,
                    }
                )
                low_spec = spec.model_copy(
                    update={
                        "sampler": spec.sampler.model_copy(
                            update={"sample_count": max(1, spp // 4)}
                        ),
                        "seed": seed + 1009,
                    }
                )
                low_result = do_render(low_spec)
                low_layer = _layers(low_result)
                full_metric, low_metric = _moments(layer), _moments(low_layer)
                convergence[label] = {
                    "full_spp": spp,
                    "full_seed": result.seed,
                    "quarter_spp": max(1, spp // 4),
                    "quarter_seed": low_result.seed,
                    "relative_energy_difference": abs(
                        float(full_metric["energy"]) - float(low_metric["energy"])
                    )
                    / max(float(full_metric["energy"]), 1e-30),
                    "centroid_distance_px": float(
                        np.linalg.norm(
                            np.asarray(full_metric["centroid_xy"])
                            - np.asarray(low_metric["centroid_xy"])
                        )
                    ),
                    "r80_difference_px": abs(
                        float(full_metric["encircled_energy_radius_px"]["0.8"])  # type: ignore[index]
                        - float(low_metric["encircled_energy_radius_px"]["0.8"])  # type: ignore[index]
                    ),
                }
                passes.append(
                    {
                        "role": f"{label}_quarter_spp_convergence",
                        "scene_hash": low_spec.content_hash(),
                        "scene": low_spec.manifest_dict(),
                        "seed": low_result.seed,
                        "seconds": low_result.seconds,
                    }
                )

    neutral_target = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    calibration_layer = raw_layers["overhead_bounded_+0.0mm"]
    measured_highlight = float(np.percentile(calibration_layer[calibration_layer > 0], 99.5))
    target_highlight = float(np.exp(np.mean(np.log(neutral_target)))) * 16.0
    source_exposure_scale = target_highlight / measured_highlight
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    endpoints: dict[str, dict[str, np.ndarray]] = {"k75p": {}, "d65": {}}
    for label, raw in raw_layers.items():
        exposure = raw * source_exposure_scale
        no_halo = NegativePipeline(
            stock, FILM_FORMAT, halation=None, grain=None
        ).process_exposure(exposure)
        negative = NegativePipeline(
            stock, FILM_FORMAT, halation=HalationSpec(), grain=None
        ).process_exposure(exposure)
        printed = PrintPipeline(print_stock, timing.light).process(negative)
        halation_delta = negative.layer_exposure - no_halo.layer_exposure
        for suffix, value, channels in (
            ("calibrated_exposure", exposure, ("film_red", "film_green", "film_blue")),
            (
                "halation_delta",
                halation_delta,
                ("film_red", "film_green", "film_blue"),
            ),
            (
                "negative_density",
                negative.spectral_density,
                tuple(f"lambda_{i}" for i in range(negative.spectral_density.shape[-1])),
            ),
            (
                "print_density",
                printed.spectral_density,
                tuple(f"lambda_{i}" for i in range(printed.spectral_density.shape[-1])),
            ),
        ):
            write_exr(
                SpectralImage(value.astype(np.float32), channels),
                directory / f"{suffix}_{label}.exr",
            )
        for endpoint, endpoint_name in (
            ("k75p", "k75p_projector"),
            ("d65", "d65_scan"),
        ):
            display = scan_spectral_density(
                printed.spectral_density,
                printed.wavelengths_nm,
                endpoint=endpoint_name,  # type: ignore[arg-type]
                chromatic_adaptation=endpoint == "k75p",
            )
            rgb = display.linear_srgb
            endpoints[endpoint][label] = rgb
            write_exr(
                SpectralImage(rgb.astype(np.float32), ("R", "G", "B")),
                directory / f"{endpoint}_{label}.exr",
            )
    endpoint_scales = {
        endpoint: float(
            np.percentile(
                np.maximum(
                    np.concatenate([value.reshape(-1, 3) for value in values.values()]),
                    0.0,
                ),
                99.5,
            )
        )
        for endpoint, values in endpoints.items()
    }
    endpoint_pngs: dict[str, dict[str, Path]] = {"k75p": {}, "d65": {}}
    for endpoint, values in endpoints.items():
        for label, rgb in values.items():
            endpoint_pngs[endpoint][label] = _write_png(
                _normalize_preview(rgb, endpoint_scales[endpoint]),
                directory / f"{endpoint}_{label}.png",
            )
        endpoint_rows = []
        for role, case_label in (
            ("overhead_bounded", "Overhead - bounded"),
            ("overhead_hdr", "Overhead - sparse HDR"),
            ("horizon_bounded", "Horizon - bounded"),
            ("horizon_hdr", "Horizon - sparse HDR"),
        ):
            endpoint_rows.append(
                (
                    case_label,
                    endpoint_pngs[endpoint][f"{role}_+0.0mm"],
                    endpoint_pngs[endpoint][f"{role}_+4.0mm"],
                )
            )
        _endpoint_sheet(
            directory / f"endpoint_{endpoint}.svg",
            endpoint_rows,
            endpoint.upper(),
            endpoint_scales[endpoint],
        )

    checks = {
        "source_supersampling_is_declared": SUPERSAMPLE >= 4,
        "downsample_preserves_energy": max(energy_errors) < 1e-12,
        "all_source_fields_are_energy_normalized": all(
            abs(sum(value["total_energy_rgb"]) - 3.0) < 1e-12 for value in source_stats.values()
        ),  # type: ignore[index]
        "all_render_metrics_are_finite": bool(
            all(
                np.isfinite(value["energy"]) and value["energy"] > 0
                for value in render_stats.values()
            )
        ),  # type: ignore[index]
        "isolated_defocus_broadens_encircled_energy": bool(
            render_stats["isolated_bounded_+4.0mm"]["encircled_energy_radius_px"]["0.8"]
            > render_stats["isolated_bounded_+0.0mm"]["encircled_energy_radius_px"]["0.8"]
        ),  # type: ignore[index]
        "no_ghost_path_is_enabled": all(
            item["scene"]["sensor"]["ghost_path"] is None for item in passes
        ),  # type: ignore[index]
        "quarter_spp_energy_is_resolved": max(
            item["relative_energy_difference"] for item in convergence.values()
        )
        < 0.15,
        "quarter_spp_centroid_is_resolved": max(
            item["centroid_distance_px"] for item in convergence.values()
        )
        < 3.0,
        "quarter_spp_r80_is_resolved": max(
            item["r80_difference_px"] for item in convergence.values()
        )
        < 3.0,
        "source_4x_vs_8x_is_resolved": max(supersampling_convergence.values()) < 0.15,
        "endpoint_outputs_are_finite": all(
            np.all(np.isfinite(value))
            for endpoint in endpoints.values()
            for value in endpoint.values()
        ),
    }
    review = [
        "focus offsets broaden lens footprints rather than the source texture",
        "overhead patch survives as many glints rather than one authored glow",
        "horizon highlights remain distinct from a flare streak",
        "bounded and sparse-HDR tails differ without hidden total-energy changes",
    ]
    payload = {
        "benchmark": "phase18_static_glint_direct_bokeh_v1",
        "source_model": {
            "supersample": SUPERSAMPLE,
            "seed": seed,
            "emitter_rgb": [1.0, 1.0, 1.0],
            "normalization": "unit integrated RGB energy before transport texture scaling",
        },
        "focus_offsets_mm": FOCUS_OFFSETS_MM,
        "source_statistics": source_stats,
        "source_supersampling_convergence": {
            "comparison": "normalized L1 of energy-preserving 4x and 8x rasterizations",
            "threshold": 0.15,
            "cases": supersampling_convergence,
        },
        "direct_render_statistics": render_stats,
        "convergence": convergence,
        "film_chain": {
            "source_exposure_scale": source_exposure_scale,
            "calibration_case": "overhead_bounded_+0.0mm",
            "calibration_statistic": "99.5th positive individual film-layer percentile",
            "target": "four stops above geometric-mean profile-neutral layer exposure",
            "profile_neutral_layer_exposure": neutral_target.tolist(),
            "printer": "p14-05 internal K75P-neutral proxy; fixed for all cases",
            "halation": "default pre-development HalationSpec; no grain",
            "endpoint_fixed_linear_scales": endpoint_scales,
        },
        "energy_downsample_absolute_errors": energy_errors,
        "checks": checks,
        "passes": passes,
        "human_review": review,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    index = directory / "index.svg"
    rows = []
    for role, label in (
        ("isolated_bounded", "Isolated size/radiance chart"),
        ("overhead_bounded", "Overhead patch - bounded tail"),
        ("overhead_hdr", "Overhead patch - sparse HDR tail"),
        ("horizon_bounded", "Horizon strip - bounded tail"),
        ("horizon_hdr", "Horizon strip - sparse HDR tail"),
    ):
        item = review_rows[role]
        rows.append((label, item["source"], item[0.0], item[4.0]))
    _comparison_sheet(index, rows, review)
    if not all(checks.values()):
        raise AssertionError(
            f"static-shimmer checks failed: {[name for name, ok in checks.items() if not ok]}"
        )
    return StaticShimmerResult(directory, index, metrics, checks)
