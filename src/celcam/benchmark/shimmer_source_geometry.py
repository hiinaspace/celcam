"""Projected-film shimmer source geometry and sampling decision gate (p21-01)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.benchmark.static_shimmer import FILM_FORMAT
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
from celcam.optics.diffraction import bin_psf_to_pitch

ANALYSIS_PITCH_UM = 2.0
ANALYSIS_SIZE = 513
RADII_UM = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
FAMILY_RADIUS_UM = 20.0
FAMILIES = (
    "circle",
    "four_point_star",
    "diamond",
    "foil_facet",
    "crossed_creases",
    "woven_scrim",
    "diffuser",
)
SAMPLE_PITCHES_UM = (
    10.0,
    20_000.0 / (1024.0 * np.sqrt(2.0)),
    20_000.0 / (512.0 * np.sqrt(2.0)),
    20_000.0 / (256.0 * np.sqrt(2.0)),
)
# Exact-energy binning differs only by floating reduction order. Sixty-four
# float64 epsilons bounds the measured worst case (8.44e-15) without becoming a
# physical tolerance or hiding lost support.
SAMPLING_SUM_TOL = 64.0 * np.finfo(np.float64).eps


@dataclass(frozen=True)
class ShimmerSourceGeometryResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def _coordinates() -> tuple[np.ndarray, np.ndarray]:
    coordinate = (np.arange(ANALYSIS_SIZE) - ANALYSIS_SIZE // 2) * ANALYSIS_PITCH_UM
    return np.meshgrid(coordinate, coordinate, indexing="xy")


def _equal_area_mask(score: np.ndarray, eligible: np.ndarray, target_count: int) -> np.ndarray:
    indices = np.flatnonzero(eligible)
    if indices.size < target_count:
        raise ValueError("geometry envelope cannot hold the equal-area support")
    selected = indices[np.argpartition(score.ravel()[indices], target_count - 1)[:target_count]]
    mask = np.zeros(score.size, dtype=bool)
    mask[selected] = True
    return mask.reshape(score.shape)


def build_source_family(name: str, radius_um: float = FAMILY_RADIUS_UM) -> np.ndarray:
    """Build a unit-energy projected-film source; non-diffuse masks have equal area."""
    if radius_um <= 0 or name not in FAMILIES:
        raise ValueError("name must be a declared family and radius must be positive")
    xx, yy = _coordinates()
    rr = np.hypot(xx, yy)
    target = rr <= radius_um
    target_count = int(np.count_nonzero(target))
    if name == "circle":
        source = target.astype(np.float64)
    elif name == "diffuser":
        sigma = radius_um / 1.5
        source = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    else:
        theta = np.arctan2(yy, xx)
        if name == "four_point_star":
            boundary = 0.18 + 0.82 * np.abs(np.cos(2.0 * theta)) ** 7
            score = rr / boundary
            eligible = rr <= 3.0 * radius_um
        elif name == "diamond":
            score = np.abs(xx) + np.abs(yy)
            eligible = rr <= 2.0 * radius_um
        elif name == "foil_facet":
            angle = np.deg2rad(24.0)
            xr = xx * np.cos(angle) + yy * np.sin(angle)
            yr = -xx * np.sin(angle) + yy * np.cos(angle)
            score = np.hypot(xr / 4.0, yr)
            eligible = rr <= 3.0 * radius_um
        elif name == "crossed_creases":
            angle = np.deg2rad(28.0)
            distances = []
            for sign in (-1.0, 1.0):
                xr = xx * np.cos(sign * angle) + yy * np.sin(sign * angle)
                yr = -xx * np.sin(sign * angle) + yy * np.cos(sign * angle)
                distances.append(np.hypot(xr / 4.5, yr))
            score = np.minimum(*distances)
            eligible = rr <= 2.5 * radius_um
        else:
            pitch = radius_um * 0.72
            lattice_x = np.abs((xx + pitch / 2.0) % pitch - pitch / 2.0)
            lattice_y = np.abs((yy + pitch / 2.0) % pitch - pitch / 2.0)
            score = np.hypot(lattice_x, lattice_y) + 0.05 * rr
            eligible = rr <= 2.0 * radius_um
        source = _equal_area_mask(score, eligible, target_count).astype(np.float64)
    energy = float(np.sum(source))
    return source / energy


def _crop_physical(image: np.ndarray, half_extent_um: float, pitch_um: float) -> np.ndarray:
    half = min(image.shape[0] // 2, round(half_extent_um / pitch_um))
    center = image.shape[0] // 2
    return image[center - half : center + half + 1, center - half : center + half + 1]


def _rgb_preview(image: np.ndarray, scale: float | None = None) -> np.ndarray:
    normalized = image / (float(np.max(image)) if scale is None else scale)
    return np.repeat(np.sqrt(np.clip(normalized, 0.0, 1.0))[..., None], 3, axis=-1)


def _moments(source: np.ndarray) -> dict[str, object]:
    xx, yy = _coordinates()
    cx, cy = float(np.sum(xx * source)), float(np.sum(yy * source))
    dx, dy = xx - cx, yy - cy
    covariance = np.array(
        [
            [np.sum(source * dx * dx), np.sum(source * dx * dy)],
            [np.sum(source * dx * dy), np.sum(source * dy * dy)],
        ]
    )
    eigenvalues = np.linalg.eigvalsh(covariance)
    return {
        "centroid_um": [cx, cy],
        "second_moment_eigenvalues_um2": eigenvalues.tolist(),
        "second_moment_aspect": float(np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1e-30))),
    }


def _sheet(
    path: Path, title: str, headings: tuple[str, ...], rows: list[tuple[str, list[Path], str]]
) -> None:
    column_width, row_height = 285, 260
    width = 145 + len(headings) * column_width
    height = 65 + len(rows) * row_height + 30
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.t{font:15px sans-serif;fill:#eee}"
        ".r{font:bold 14px sans-serif;fill:#ffd27f}"
        ".m{font:11px monospace;fill:#ccc}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
        f'<text x="8" y="23" class="r">{title}</text>',
    ]
    for column, heading in enumerate(headings):
        body.append(
            f'<text x="{145 + column * column_width}" y="48" class="t">{heading}</text>'
        )
    for row, (label, images, metric) in enumerate(rows):
        y = 60 + row * row_height
        body.append(f'<text x="8" y="{y + 20}" class="r">{label}</text>')
        for column, image in enumerate(images):
            body.append(
                f'<image href="{image.name}" x="{145 + column * column_width}" '
                f'y="{y}" width="260" height="220" '
                'preserveAspectRatio="xMidYMid meet"/>'
            )
        body.append(f'<text x="145" y="{y + 242}" class="m">{metric}</text>')
    body.append("</svg>")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def run_shimmer_source_geometry(out_dir: Path | None = None) -> ShimmerSourceGeometryResult:
    directory = out_dir or RUN_ROOT / new_run_id("shimmer-source-geometry")
    directory.mkdir(parents=True, exist_ok=True)
    sources = {name: build_source_family(name) for name in FAMILIES}
    circle_sizes = {radius: build_source_family("circle", radius) for radius in RADII_UM}
    sampled_families = {}
    sampled_sizes = {}
    captured_errors = []
    for name, source in sources.items():
        sampled_families[name] = {}
        for pitch in SAMPLE_PITCHES_UM:
            sampled, captured = bin_psf_to_pitch(source, ANALYSIS_PITCH_UM, pitch)
            sampled_families[name][pitch] = sampled
            captured_errors.append(abs(float(np.sum(sampled)) - captured))
    for radius, source in circle_sizes.items():
        sampled_sizes[radius] = {}
        for pitch in SAMPLE_PITCHES_UM:
            sampled, captured = bin_psf_to_pitch(source, ANALYSIS_PITCH_UM, pitch)
            sampled_sizes[radius][pitch] = sampled
            captured_errors.append(abs(float(np.sum(sampled)) - captured))

    size_rows: list[tuple[str, list[Path], str]] = []
    fixed_size_scale = max(
        float(np.max(value)) for cases in sampled_sizes.values() for value in cases.values()
    )
    for radius, source in circle_sizes.items():
        images = [
            _write_png(
                _rgb_preview(_crop_physical(source, 110.0, ANALYSIS_PITCH_UM)),
                directory / f"circle_{radius:g}um_source.png",
            )
        ]
        for pitch in SAMPLE_PITCHES_UM:
            sampled = sampled_sizes[radius][pitch]
            images.append(
                _write_png(
                    _rgb_preview(_crop_physical(sampled, 110.0, pitch), fixed_size_scale),
                    directory / f"circle_{radius:g}um_sample_{pitch:.2f}.png",
                )
            )
        size_rows.append(
            (f"radius {radius:g} µm", images, f"unit energy; diameter {2 * radius:g} µm")
        )
    size_index = directory / "index_size_sampling.svg"
    _sheet(
        size_index,
        "Circular holes: fixed physical size, matched energy",
        ("2 µm source", "10 µm", "13.81 µm", "27.62 µm", "55.24 µm"),
        size_rows,
    )

    stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    neutral = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    reference_peak = float(np.max(sampled_families["circle"][10.0]))
    exposure_scale = float(np.exp(np.mean(np.log(neutral)))) * 16.0 / reference_peak
    outputs = {"k75p": {}, "d65": {}}
    family_stage_paths = []
    halation_extents = {}
    for name in FAMILIES:
        sampled = sampled_families[name][10.0]
        exposure = np.repeat((sampled * exposure_scale)[..., None], 3, axis=-1)
        plain = NegativePipeline(
            stock, FILM_FORMAT, halation=None, grain=None
        ).process_exposure(exposure)
        negative = NegativePipeline(
            stock, FILM_FORMAT, halation=HalationSpec(), grain=None
        ).process_exposure(exposure)
        delta = negative.layer_exposure - plain.layer_exposure
        printed = PrintPipeline(print_stock, timing.light).process(negative)
        halation_extents[name] = float(np.mean(np.any(delta > 1e-6 * np.max(delta), axis=-1)))
        for suffix, value, channels in (
            ("exposure", exposure, ("film_red", "film_green", "film_blue")),
            ("halation_delta", delta, ("film_red", "film_green", "film_blue")),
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
        ):
            family_stage_paths.append(
                str(
                    write_exr(
                        SpectralImage(value.astype(np.float32), channels),
                        directory / f"{name}_{suffix}.exr",
                    )
                )
            )
        for endpoint, endpoint_name in (("k75p", "k75p_projector"), ("d65", "d65_scan")):
            outputs[endpoint][name] = scan_spectral_density(
                printed.spectral_density,
                printed.wavelengths_nm,
                endpoint=endpoint_name,
                chromatic_adaptation=endpoint == "k75p",
            ).linear_srgb  # type: ignore[arg-type]

    endpoint_scales = {
        # Sparse sources occupy far less than 0.5% of the frame, so a percentile
        # would select the background and clip every highlight.  Fix both sheets
        # to the nominal circular-source peak instead.
        endpoint: float(np.max(np.maximum(values["circle"], 0.0)))
        for endpoint, values in outputs.items()
    }
    family_rows: list[tuple[str, list[Path], str]] = []
    family_linear_scale = max(float(np.max(value[10.0])) for value in sampled_families.values())
    for name in FAMILIES:
        source_png = _write_png(
            _rgb_preview(_crop_physical(sources[name], 110.0, ANALYSIS_PITCH_UM)),
            directory / f"family_{name}_source.png",
        )
        linear_png = _write_png(
            _rgb_preview(
                _crop_physical(sampled_families[name][10.0], 110.0, 10.0), family_linear_scale
            ),
            directory / f"family_{name}_linear10um.png",
        )
        endpoint_pngs = []
        for endpoint in ("k75p", "d65"):
            value = outputs[endpoint][name]
            write_exr(
                SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                directory / f"{endpoint}_{name}.exr",
            )
            endpoint_pngs.append(
                _write_png(
                    _normalize_preview(value, endpoint_scales[endpoint]),
                    directory / f"{endpoint}_{name}.png",
                )
            )
        family_rows.append(
            (
                name.replace("_", " "),
                [source_png, linear_png, *endpoint_pngs],
                f"aspect {_moments(sources[name])['second_moment_aspect']:.2f}; "
                f"halation support {halation_extents[name]:.3f}",
            )
        )
    family_index = directory / "index_source_families.svg"
    _sheet(
        family_index,
        "Equal-energy source families at 20 µm equivalent radius",
        ("2 µm geometry", "10 µm exposure", "K75P fixed", "D65 fixed"),
        family_rows,
    )

    non_diffuse_counts = [
        int(np.count_nonzero(sources[name])) for name in FAMILIES if name != "diffuser"
    ]
    circle_support_counts = [int(np.count_nonzero(circle_sizes[r])) for r in RADII_UM]
    metrics_payload = {
        "benchmark": "phase21_shimmer_source_geometry_sampling_v1",
        "analysis_pitch_um": ANALYSIS_PITCH_UM,
        "sample_pitches_um": SAMPLE_PITCHES_UM,
        "radii_um": RADII_UM,
        "family_radius_um": FAMILY_RADIUS_UM,
        "source_claims": {
            "foil_facet": "anisotropic radiance-footprint proxy, not measured foil",
            "crossed_creases": "two-facet/crease proxy, not measured foil",
            "woven_scrim": "incoherent geometric aperture cluster, not diffraction",
            "diffuser": "Gaussian softening negative control",
        },
        "family_metrics": {
            name: {
                "energy": float(np.sum(source)),
                "occupied_support": int(np.count_nonzero(source)),
                **_moments(source),
                "sampled_peak_by_pitch": {
                    str(pitch): float(np.max(sampled_families[name][pitch]))
                    for pitch in SAMPLE_PITCHES_UM
                },
                "halation_support_fraction": halation_extents[name],
            }
            for name, source in sources.items()
        },
        "circle_size_metrics": {
            str(radius): {
                "energy": float(np.sum(source)),
                "occupied_support": int(np.count_nonzero(source)),
                "sampled_peak_by_pitch": {
                    str(pitch): float(np.max(sampled_sizes[radius][pitch]))
                    for pitch in SAMPLE_PITCHES_UM
                },
            }
            for radius, source in circle_sizes.items()
        },
        "exposure_scale": exposure_scale,
        "endpoint_fixed_scales": endpoint_scales,
        "indexes": {"size_sampling": str(size_index), "source_families": str(family_index)},
        "checks": {
            "all_sources_have_unit_energy": all(
                abs(float(np.sum(source)) - 1.0) < 5e-15
                for source in [*sources.values(), *circle_sizes.values()]
            ),
            "non_diffuse_families_have_equal_area": len(set(non_diffuse_counts)) == 1,
            "sampling_conserves_energy": max(captured_errors) < SAMPLING_SUM_TOL,
            "physical_radius_changes_support": all(
                a < b for a, b in pairwise(circle_support_counts)
            ),
            "all_film_stages_are_preserved": len(family_stage_paths) == len(FAMILIES) * 4,
            "all_outputs_are_finite": all(
                np.all(np.isfinite(value))
                for values in outputs.values()
                for value in values.values()
            ),
        },
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics_payload["checks"] = {
        name: bool(passed) for name, passed in metrics_payload["checks"].items()
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    checks = metrics_payload["checks"]
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"shimmer-source-geometry checks failed: {failed}")
    return ShimmerSourceGeometryResult(directory, family_index, metrics, checks)
