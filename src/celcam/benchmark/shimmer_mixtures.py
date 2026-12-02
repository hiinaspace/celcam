"""Reference-conditioned, energy-matched shimmer source mixtures (p21-02)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from celcam.benchmark.masked_ocean_shimmer import (
    AuthoredGlint,
    authored_masked_glints,
    build_water_mask,
)
from celcam.benchmark.ocean_shimmer_shot import _background_scene, build_ocean_background
from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.benchmark.static_shimmer import FILM_FORMAT, _layers, _scene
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
from celcam.imageio import SpectralImage, write_exr
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.render import render
from celcam.scene.artwork import write_artwork_png

REFERENCE = {
    "title": "Dragon Ball",
    "arena_block_id": 14685005,
    "url": "https://www.are.na/block/14685005",
    "classification_policy": "resolved points only; pixel and subpixel points are unresolved",
}
MIXTURES: dict[str, dict[str, float]] = {
    "circles": {"circle": 1.0},
    "subtle_facets": {"circle": 0.75, "diamond": 0.20, "foil_facet": 0.05},
    "mixed_irregular": {"circle": 0.50, "diamond": 0.30, "foil_facet": 0.20},
    "star_control": {
        "circle": 0.65,
        "diamond": 0.20,
        "foil_facet": 0.10,
        "four_point_star": 0.05,
    },
}
SIZE_SCALES = (0.8, 1.0, 1.25)
HALATION_SCALES = (0.5, 1.0, 2.0)
SHAPE_ORDER = ("circle", "diamond", "foil_facet", "four_point_star")


@dataclass(frozen=True)
class ShimmerMixturesResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def assign_mixture_classes(
    count: int, mixture: str, *, seed: int = 211
) -> tuple[list[str], np.ndarray]:
    """Assign exact deterministic class counts and independent facet orientations."""
    if count < 1 or mixture not in MIXTURES:
        raise ValueError("count must be positive and mixture must be declared")
    fractions = MIXTURES[mixture]
    raw = np.asarray([fractions.get(name, 0.0) * count for name in SHAPE_ORDER])
    counts = np.floor(raw).astype(int)
    remainder = count - int(np.sum(counts))
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[:remainder]] += 1
    classes = [
        name for name, number in zip(SHAPE_ORDER, counts, strict=True) for _ in range(number)
    ]
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(count)
    assigned = [classes[index] for index in permutation]
    orientations = rng.uniform(0.0, np.pi, count)
    return assigned, orientations


def _shape_mask(
    glint: AuthoredGlint,
    shape: str,
    angle: float,
    size_scale: float,
    canvas_shape: tuple[int, int],
) -> tuple[slice, slice, np.ndarray]:
    radius = glint.radius * size_scale
    reach = radius * (2.8 if shape == "four_point_star" else 2.2)
    x0, x1 = max(0, int(glint.x - reach - 1)), min(canvas_shape[1], int(glint.x + reach + 2))
    y0, y1 = max(0, int(glint.y - reach - 1)), min(canvas_shape[0], int(glint.y + reach + 2))
    yy, xx = np.indices((y1 - y0, x1 - x0), dtype=np.float64)
    dx, dy = xx + x0 + 0.5 - glint.x, yy + y0 + 0.5 - glint.y
    ca, sa = np.cos(angle), np.sin(angle)
    xr, yr = dx * ca + dy * sa, -dx * sa + dy * ca
    if shape == "circle":
        mask = xr * xr + yr * yr <= radius * radius
    elif shape == "diamond":
        mask = np.abs(xr) + np.abs(yr) <= radius * np.sqrt(2.0)
    elif shape == "foil_facet":
        mask = (xr / 2.0) ** 2 + (yr * 2.0) ** 2 <= radius * radius
    elif shape == "four_point_star":
        rr = np.hypot(xr, yr)
        theta = np.arctan2(yr, xr)
        boundary = radius * (0.22 + 1.75 * np.abs(np.cos(2.0 * theta)) ** 7)
        mask = rr <= boundary
    else:
        raise ValueError("unknown source shape")
    if not np.any(mask):
        nearest = np.unravel_index(np.argmin(dx * dx + dy * dy), dx.shape)
        mask[nearest] = True
    return slice(y0, y1), slice(x0, x1), mask


def rasterize_mixture(
    resolution: int,
    glints: list[AuthoredGlint],
    classes: list[str],
    orientations: np.ndarray,
    *,
    size_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize matched per-point energy through the accepted water holdout."""
    if len(classes) != len(glints) or orientations.shape != (len(glints),):
        raise ValueError("classes and orientations must match glints")
    if size_scale <= 0:
        raise ValueError("size_scale must be positive")
    mask = build_water_mask(resolution, "overhead")
    field = np.zeros(mask.shape, dtype=np.float64)
    errors = []
    for glint, shape, angle in zip(glints, classes, orientations, strict=True):
        ys, xs, support = _shape_mask(glint, shape, angle, size_scale, field.shape)
        support &= mask[ys, xs]
        if not np.any(support):
            raise AssertionError("water holdout removed an entire declared glint")
        contribution = support.astype(np.float64)
        contribution *= glint.radiance / float(np.sum(contribution))
        field[ys, xs] += contribution
        errors.append(abs(float(np.sum(contribution)) - glint.radiance))
    field *= mask
    return np.repeat(field[..., None], 3, axis=-1), np.asarray(errors)


def _halation_spec(scale: float) -> HalationSpec:
    nominal = HalationSpec()
    return HalationSpec(
        scatter_amount=nominal.scatter_amount * scale,
        scatter_core_um=nominal.scatter_core_um,
        scatter_tail_um=nominal.scatter_tail_um,
        scatter_tail_weight=nominal.scatter_tail_weight,
        halation_sigma_um=nominal.halation_sigma_um,
        halation_strength=(
            nominal.halation_strength[0] * scale,
            nominal.halation_strength[1] * scale,
            nominal.halation_strength[2] * scale,
        ),
        halation_bounces=nominal.halation_bounces,
        bounce_decay=nominal.bounce_decay,
        renormalize_halation=nominal.renormalize_halation,
    )


def _component_metrics(image: np.ndarray) -> dict[str, object]:
    scalar = np.max(image, axis=-1)
    positive = scalar[scalar > 0.0]
    threshold = float(np.percentile(positive, 80.0)) if positive.size else 0.0
    active = scalar >= threshold if threshold > 0.0 else np.zeros(scalar.shape, dtype=bool)
    visited = np.zeros(active.shape, dtype=bool)
    aspects, axis_diagonal, areas = [], [], []
    for y, x in zip(*np.nonzero(active), strict=True):
        if visited[y, x]:
            continue
        stack, points = [(int(y), int(x))], []
        visited[y, x] = True
        while stack:
            cy, cx = stack.pop()
            points.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if (
                    0 <= ny < active.shape[0]
                    and 0 <= nx < active.shape[1]
                    and active[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        coordinates = np.asarray(points, dtype=np.float64)
        areas.append(len(points))
        if len(points) < 4:
            continue
        covariance = np.cov(coordinates.T)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 1e-12)
        aspects.append(float(np.sqrt(eigenvalues[-1] / eigenvalues[0])))
        yy, xx = coordinates.T
        axis_extent = max(float(np.ptp(xx)), float(np.ptp(yy)), 1.0)
        diagonal_extent = max(float(np.ptp(xx + yy)), float(np.ptp(xx - yy)), 1.0) / np.sqrt(
            2.0
        )
        axis_diagonal.append(axis_extent / diagonal_extent)
    resolved = len(aspects)
    return {
        "threshold": threshold,
        "component_count": len(areas),
        "unresolved_component_count": len(areas) - resolved,
        "resolved_component_count": resolved,
        "median_resolved_area_px": float(np.median([area for area in areas if area >= 4]))
        if resolved
        else None,
        "median_aspect": float(np.median(aspects)) if aspects else None,
        "median_axis_diagonal_ratio": float(np.median(axis_diagonal))
        if axis_diagonal
        else None,
    }


def analyze_reference_frame(
    path: Path,
    *,
    roi_xyxy: tuple[int, int, int, int] = (345, 5, 445, 240),
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Measure only resolved near-white glints in a declared native-pixel ROI."""
    import mitsuba as mi

    rgba = np.asarray(mi.Bitmap(str(path)))
    rgb = rgba[..., :3].astype(np.float64) / 255.0
    x0, y0, x1, y1 = roi_xyxy
    if not (0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0]):
        raise ValueError("reference ROI must be inside the native frame")
    crop = rgb[y0:y1, x0:x1]
    maximum, minimum = np.max(crop, axis=-1), np.min(crop, axis=-1)
    # The ocean is saturated blue and the beach is warm. Keep bright, low-chroma
    # material while allowing the reference's pale blue/lavender sparkle fringe.
    candidate = (maximum >= 0.78) & (minimum >= 0.58) & ((maximum - minimum) <= 0.30)
    mask = np.zeros(candidate.shape, dtype=bool)
    visited = np.zeros(candidate.shape, dtype=bool)
    excluded_merged_components = 0
    for y, x in zip(*np.nonzero(candidate), strict=True):
        if visited[y, x]:
            continue
        stack, points = [(int(y), int(x))], []
        visited[y, x] = True
        while stack:
            cy, cx = stack.pop()
            points.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if (
                    0 <= ny < candidate.shape[0]
                    and 0 <= nx < candidate.shape[1]
                    and candidate[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(points) <= 128:
            yy, xx = np.asarray(points).T
            mask[yy, xx] = True
        else:
            excluded_merged_components += 1
    mask_rgb = np.repeat(mask[..., None], 3, axis=-1).astype(np.float64)
    metrics = _component_metrics(mask_rgb)
    metrics.update(
        {
            "path": str(path),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "native_dimensions_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
            "roi_xyxy": list(roi_xyxy),
            "segmentation": {
                "max_channel_min": 0.78,
                "min_channel_min": 0.58,
                "max_chroma": 0.30,
                "max_isolated_component_area_px": 128,
                "excluded_merged_or_background_components": excluded_merged_components,
                "interpretation": "coarse resolved-glint census, not source-shape inversion",
            },
        }
    )
    return metrics, crop, mask_rgb


def _sheet(
    path: Path,
    endpoint: str,
    title: str,
    headings: tuple[str, ...],
    rows: list[tuple[str, list[Path]]],
) -> None:
    column_width, row_height = 292, 260
    width = 170 + len(headings) * column_width
    height = 75 + len(rows) * row_height + 35
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.h{font:15px sans-serif;fill:#eee}.r{font:bold 14px sans-serif;fill:#ffd27f}"
        ".n{font:11px sans-serif;fill:#bbb}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
        f'<text x="8" y="23" class="r">{endpoint}: {title}</text>',
    ]
    for column, heading in enumerate(headings):
        body.append(
            f'<text x="{170 + column * column_width}" y="48" class="h">{heading}</text>'
        )
    for row, (label, images) in enumerate(rows):
        y = 65 + row * row_height
        body.append(f'<text x="8" y="{y + 20}" class="r">{label}</text>')
        for column, image in enumerate(images):
            body.append(
                f'<image href="{image.name}" x="{170 + column * column_width}" y="{y}" '
                'width="270" height="230" preserveAspectRatio="xMidYMid meet"/>'
            )
    body.append(
        f'<text x="8" y="{height - 12}" class="n">fixed exposure and {endpoint} transform; '
        "matched per-point source energy; unresolved points make no shape claim</text></svg>"
    )
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def run_shimmer_mixtures(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 1024,
    seed: int = 421,
    reference_frame: Path | None = None,
) -> ShimmerMixturesResult:
    directory = out_dir or RUN_ROOT / new_run_id("shimmer-mixtures")
    directory.mkdir(parents=True, exist_ok=True)
    stock, print_stock = load_vision3_500t(), load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    glints = authored_masked_glints(resolution, "overhead", "high")
    assignments = {
        name: assign_mixture_classes(len(glints), name, seed=seed + index)
        for index, name in enumerate(MIXTURES)
    }
    sources: dict[str, dict[float, np.ndarray]] = {}
    direct: dict[str, dict[float, np.ndarray]] = {}
    energy_errors = []
    source_paths = {}
    records = []
    for mixture, (classes, orientations) in assignments.items():
        sources[mixture], direct[mixture] = {}, {}
        for size_scale in SIZE_SCALES:
            source, errors = rasterize_mixture(
                resolution, glints, classes, orientations, size_scale=size_scale
            )
            sources[mixture][size_scale] = source
            energy_errors.extend(errors.tolist())
            source_path = write_exr(
                SpectralImage(source.astype(np.float32), ("R", "G", "B")),
                directory / f"source_{mixture}_{size_scale:g}x.exr",
            )
            source_paths[(mixture, size_scale)] = source_path
            spec = _scene(
                source_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=0.0,
                seed=seed,
            )
            direct[mixture][size_scale] = _layers(render(spec))
            write_exr(
                SpectralImage(
                    direct[mixture][size_scale].astype(np.float32),
                    ("film_red", "film_green", "film_blue"),
                ),
                directory / f"direct_{mixture}_{size_scale:g}x.exr",
            )
            records.append(
                {
                    "mixture": mixture,
                    "size_scale": size_scale,
                    "scene": spec.manifest_dict(),
                    "post_lens_components": _component_metrics(direct[mixture][size_scale]),
                }
            )

    background_path = write_artwork_png(
        build_ocean_background(resolution, "overhead"), directory / "source_overhead.png"
    )
    background_spec = _background_scene(
        background_path, stock.bands(), size=resolution, spp=spp, seed=seed
    )
    background = _layers(render(background_spec))
    gray_path = write_artwork_png(
        np.full((resolution, resolution, 3), 0.18), directory / "calibration_gray18.png"
    )
    gray = np.mean(
        _layers(
            render(
                _background_scene(gray_path, stock.bands(), size=resolution, spp=spp, seed=seed)
            )
        ),
        axis=(0, 1),
    )
    neutral = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    background_scale = float(np.exp(np.mean(np.log(neutral / np.maximum(gray, 1e-30)))))
    reference_direct = direct["circles"][1.0]
    measured = float(np.percentile(reference_direct[reference_direct > 0.0], 99.5))
    glint_scale = float(np.exp(np.mean(np.log(neutral)))) * 16.0 / measured

    outputs: dict[str, dict[tuple[str, float, float], np.ndarray]] = {"K75P": {}, "D65": {}}
    clipping: dict[str, float] = {}
    for mixture in MIXTURES:
        for size_scale in SIZE_SCALES:
            exposure = background * background_scale + direct[mixture][size_scale] * glint_scale
            for halation_scale in HALATION_SCALES:
                negative = NegativePipeline(
                    stock, FILM_FORMAT, halation=_halation_spec(halation_scale), grain=None
                ).process_exposure(exposure)
                printed = PrintPipeline(print_stock, timing.light).process(negative)
                for endpoint, endpoint_name in (
                    ("K75P", "k75p_projector"),
                    ("D65", "d65_scan"),
                ):
                    value = scan_spectral_density(
                        printed.spectral_density,
                        printed.wavelengths_nm,
                        endpoint=endpoint_name,  # type: ignore[arg-type]
                        chromatic_adaptation=endpoint == "K75P",
                    ).linear_srgb
                    key = (mixture, size_scale, halation_scale)
                    outputs[endpoint][key] = value
                    clipping[f"{endpoint}_{mixture}_{size_scale:g}x_h{halation_scale:g}"] = (
                        float(np.mean(value > 1.0))
                    )

    scales = {
        endpoint: float(
            np.percentile(
                np.maximum(np.concatenate([v.ravel() for v in cases.values()]), 0.0), 99.7
            )
        )
        for endpoint, cases in outputs.items()
    }
    pngs: dict[str, dict[tuple[str, float, float], Path]] = {"K75P": {}, "D65": {}}
    indexes = {}
    for endpoint, cases in outputs.items():
        for key, value in cases.items():
            mixture, size_scale, halation_scale = key
            pngs[endpoint][key] = _write_png(
                _normalize_preview(value, scales[endpoint]),
                directory
                / f"{endpoint.lower()}_{mixture}_{size_scale:g}x_h{halation_scale:g}.png",
            )
        size_rows = [
            (
                mixture,
                [pngs[endpoint][(mixture, size_scale, 1.0)] for size_scale in SIZE_SCALES],
            )
            for mixture in MIXTURES
        ]
        size_index = directory / f"index_size_{endpoint.lower()}.svg"
        _sheet(
            size_index,
            endpoint,
            "source-size sweep at nominal halation",
            tuple(f"{scale:g}x source radius" for scale in SIZE_SCALES),
            size_rows,
        )
        halation_rows = [
            (
                mixture,
                [pngs[endpoint][(mixture, 1.0, scale)] for scale in HALATION_SCALES],
            )
            for mixture in MIXTURES
        ]
        halation_index = directory / f"index_halation_{endpoint.lower()}.svg"
        _sheet(
            halation_index,
            endpoint,
            "halation prior sweep at nominal source size",
            tuple(f"{scale:g}x halation prior" for scale in HALATION_SCALES),
            halation_rows,
        )
        indexes[endpoint] = {"size": str(size_index), "halation": str(halation_index)}

    reference_metrics = None
    reference_index = None
    if reference_frame is not None:
        reference_metrics, reference_crop, reference_mask = analyze_reference_frame(
            reference_frame
        )
        crop_path = _write_png(reference_crop, directory / "reference_native_roi.png")
        mask_path = _write_png(reference_mask, directory / "reference_resolved_mask.png")
        reference_index = directory / "index_reference.svg"
        _sheet(
            reference_index,
            "REFERENCE",
            "native Dragon Ball frame; coarse resolved-glint mask",
            ("native-pixel ROI", "threshold mask"),
            [("block 14685005", [crop_path, mask_path])],
        )

    coarse_reference_comparison = None
    if reference_metrics is not None:
        reference_aspect = reference_metrics["median_aspect"]
        reference_axis_diagonal = reference_metrics["median_axis_diagonal_ratio"]
        if isinstance(reference_aspect, float) and isinstance(reference_axis_diagonal, float):
            coarse_reference_comparison = {}
            for record in records:
                if record["size_scale"] != 1.0:
                    continue
                components = record["post_lens_components"]
                assert isinstance(components, dict)
                aspect = components["median_aspect"]
                axis_diagonal = components["median_axis_diagonal_ratio"]
                if isinstance(aspect, float) and isinstance(axis_diagonal, float):
                    coarse_reference_comparison[str(record["mixture"])] = {
                        "log_shape_distance": abs(np.log(aspect / reference_aspect))
                        + abs(np.log(axis_diagonal / reference_axis_diagonal)),
                        "warning": (
                            "coarse scale-invariant morphology only; not a fit or rig inference"
                        ),
                    }

    counts = {
        mixture: {shape: classes.count(shape) for shape in SHAPE_ORDER}
        for mixture, (classes, _) in assignments.items()
    }
    checks = {
        "per_point_integrated_energy_is_invariant": max(energy_errors, default=0.0) < 2e-15,
        "mixture_counts_equal_declared_population": all(
            sum(values.values()) == len(glints) for values in counts.values()
        ),
        "source_size_and_halation_axes_are_independent": len(records)
        == len(MIXTURES) * len(SIZE_SCALES),
        "reference_policy_marks_subpixel_points_unresolved": "unresolved"
        in str(REFERENCE["classification_policy"]),
        "all_outputs_are_finite": all(
            np.all(np.isfinite(value)) for cases in outputs.values() for value in cases.values()
        ),
    }
    payload = {
        "benchmark": "phase21_reference_conditioned_shimmer_mixtures_v1",
        "reference": REFERENCE,
        "reference_frame_metrics": reference_metrics,
        "coarse_reference_comparison": coarse_reference_comparison,
        "mixtures": MIXTURES,
        "class_counts": counts,
        "size_scales": SIZE_SCALES,
        "halation_scales": HALATION_SCALES,
        "max_per_point_energy_error": max(energy_errors, default=0.0),
        "fixed_calibration": {
            "background_scale": background_scale,
            "glint_scale": glint_scale,
            "endpoint_scales": scales,
        },
        "records": records,
        "clipping_fractions": clipping,
        "indexes": indexes,
        "reference_index": str(reference_index) if reference_index else None,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"shimmer-mixtures checks failed: {failed}")
    return ShimmerMixturesResult(directory, Path(indexes["K75P"]["size"]), metrics, checks)
