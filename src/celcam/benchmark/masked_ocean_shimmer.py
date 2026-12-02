"""Masked, dense, focused-only ocean-shimmer compositions (p19-02)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from celcam.benchmark.ocean_shimmer_shot import _background_scene, build_ocean_background
from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.benchmark.static_shimmer import FILM_FORMAT, _layers, _scene, _stamp_disk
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

SUPERSAMPLE = 4
DENSITY_COUNTS = {
    "overhead": {"medium": 700, "high": 1400},
    "horizon": {"medium": 1000, "high": 2000},
}


@dataclass(frozen=True)
class MaskedOceanShimmerResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


@dataclass(frozen=True)
class AuthoredGlint:
    x: float
    y: float
    radius: float
    radiance: float


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def build_water_mask(
    resolution: int,
    kind: Literal["overhead", "horizon"],
    *,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Return the declared sparkle-source support at source-plate resolution."""
    if resolution < 64 or supersample < 1:
        raise ValueError("resolution must be >=64 and supersample must be positive")
    size = resolution * supersample
    yy, xx = np.indices((size, size), dtype=np.float64)
    u, v = (xx + 0.5) / size, (yy + 0.5) / size
    if kind == "overhead":
        shoreline = ((u - 0.43) / 0.19) ** 2 + ((v - 0.54) / 0.15) ** 2 < 1.0
        return ~shoreline
    if kind == "horizon":
        return v >= 0.49
    raise ValueError("kind must be overhead or horizon")


def authored_masked_glints(
    resolution: int,
    kind: Literal["overhead", "horizon"],
    density: Literal["medium", "high"],
    *,
    seed: int = 319,
    supersample: int = SUPERSAMPLE,
) -> list[AuthoredGlint]:
    """Return deterministic point identities before overlapping rasterization."""
    if density not in ("medium", "high"):
        raise ValueError("density must be medium or high")
    mask = build_water_mask(resolution, kind, supersample=supersample)
    size = mask.shape[0]
    count = DENSITY_COUNTS[kind][density]
    rng = np.random.default_rng(seed + (0 if kind == "overhead" else 1000))
    glints = []
    while len(glints) < count:
        if kind == "overhead":
            u = float(np.clip(rng.normal(0.57, 0.19), 0.02, 0.98))
            v = float(np.clip(rng.normal(0.56, 0.20), 0.02, 0.98))
        else:
            u = float(rng.uniform(0.02, 0.98))
            v = float(0.49 + 0.34 * rng.beta(1.15, 5.0))
        x, y = u * size, v * size
        if not mask[min(int(y), size - 1), min(int(x), size - 1)]:
            continue
        value = float(rng.uniform(0.55, 1.0))
        if rng.random() < 0.08:
            value *= 8.0
        else:
            value *= 0.35
        radius = float(rng.uniform(0.35, 1.15) * supersample)
        glints.append(AuthoredGlint(x, y, radius, value))
    return glints


def rasterize_masked_glints(
    resolution: int,
    kind: Literal["overhead", "horizon"],
    glints: list[AuthoredGlint],
    *,
    factors: np.ndarray | None = None,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Rasterize authored point identities, optionally with per-point radiance factors."""
    mask = build_water_mask(resolution, kind, supersample=supersample)
    field = np.zeros(mask.shape, dtype=np.float64)
    weights = np.ones(len(glints)) if factors is None else np.asarray(factors, dtype=np.float64)
    if weights.shape != (len(glints),):
        raise ValueError("factors must have one value per authored glint")
    for glint, factor in zip(glints, weights, strict=True):
        _stamp_disk(field, glint.x, glint.y, glint.radius, glint.radiance * float(factor))
    field *= mask
    return np.repeat(field[..., None], 3, axis=-1)


def build_masked_glint_field(
    resolution: int,
    kind: Literal["overhead", "horizon"],
    density: Literal["medium", "high"],
    *,
    seed: int = 319,
    supersample: int = SUPERSAMPLE,
) -> np.ndarray:
    """Build fixed-radiance glints whose authored support is only water."""
    glints = authored_masked_glints(
        resolution, kind, density, seed=seed, supersample=supersample
    )
    return rasterize_masked_glints(resolution, kind, glints, supersample=supersample)


def _sheet(
    path: Path,
    rows: list[tuple[str, Path, Path, Path, Path]],
    endpoint: str,
) -> None:
    width, row_height = 1360, 300
    height = 55 + len(rows) * row_height + 35
    labels = ("Synthetic context", "Water holdout", "Medium density", "High density")
    x_positions = (150, 450, 750, 1050)
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.h{font:16px sans-serif;fill:#eee}"
        ".r{font:bold 15px sans-serif;fill:#ffd27f}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
    ]
    for x, label in zip(x_positions, labels, strict=True):
        body.append(f'<text x="{x}" y="27" class="h">{label}</text>')
    for row, values in enumerate(rows):
        label, *images = values
        y = 45 + row * row_height
        body.append(f'<text x="8" y="{y + 20}" class="r">{label}</text>')
        for x, image in zip(x_positions, images, strict=True):
            body.append(
                f'<image href="{image.name}" x="{x}" y="{y}" width="280" height="260" '
                'preserveAspectRatio="xMidYMid meet"/>'
            )
    body.append(
        f'<text x="8" y="{height - 12}" class="h">{endpoint}; fixed transform and '
        "per-glint radiance; focused direct transfer only</text></svg>"
    )
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def run_masked_ocean_shimmer(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 2048,
    seed: int = 347,
) -> MaskedOceanShimmerResult:
    directory = out_dir or RUN_ROOT / new_run_id("masked-ocean-shimmer")
    directory.mkdir(parents=True, exist_ok=True)
    stock = load_vision3_500t()
    source_paths: dict[str, Path] = {}
    mask_paths: dict[str, Path] = {}
    masks: dict[str, np.ndarray] = {}
    backgrounds: dict[str, np.ndarray] = {}
    glints: dict[str, dict[str, np.ndarray]] = {}
    source_support_valid = []
    records = []

    for kind in ("overhead", "horizon"):
        source_paths[kind] = write_artwork_png(
            build_ocean_background(resolution, kind), directory / f"source_{kind}.png"
        )
        background_spec = _background_scene(
            source_paths[kind], stock.bands(), size=resolution, spp=spp, seed=seed
        )
        backgrounds[kind] = _layers(render(background_spec))
        masks[kind] = build_water_mask(resolution, kind)
        mask_paths[kind] = write_artwork_png(
            np.repeat(masks[kind][..., None], 3, axis=-1).astype(np.float64),
            directory / f"water_holdout_{kind}.png",
        )
        glints[kind] = {}
        for density in ("medium", "high"):
            source = build_masked_glint_field(resolution, kind, density)
            source_support_valid.append(bool(np.all(source[~masks[kind]] == 0.0)))
            source_path = write_exr(
                SpectralImage(source.astype(np.float32), ("R", "G", "B")),
                directory / f"glint_source_{kind}_{density}.exr",
            )
            spec = _scene(
                source_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=0.0,
                seed=seed,
            )
            glints[kind][density] = _layers(render(spec))
            records.append(
                {
                    "kind": kind,
                    "density": density,
                    "authored_point_count": DENSITY_COUNTS[kind][density],
                    "focus_offset_mm": 0.0,
                    "scene": spec.manifest_dict(),
                }
            )

    gray_path = write_artwork_png(
        np.full((resolution, resolution, 3), 0.18), directory / "calibration_gray18.png"
    )
    gray_spec = _background_scene(gray_path, stock.bands(), size=resolution, spp=spp, seed=seed)
    gray_layers = np.mean(_layers(render(gray_spec)), axis=(0, 1))
    neutral_target = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    background_scale = float(
        np.exp(np.mean(np.log(neutral_target) - np.log(np.maximum(gray_layers, 1e-30))))
    )
    calibration_glints = glints["overhead"]["medium"]
    measured = float(np.percentile(calibration_glints[calibration_glints > 0], 99.5))
    glint_scale = float(np.exp(np.mean(np.log(neutral_target)))) * 16.0 / measured

    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    outputs: dict[str, dict[str, np.ndarray]] = {"k75p": {}, "d65": {}}
    stage_paths = []
    for kind in ("overhead", "horizon"):
        for density in ("medium", "high"):
            key = f"{kind}_{density}"
            exposure = (
                backgrounds[kind] * background_scale + glints[kind][density] * glint_scale
            )
            plain = NegativePipeline(
                stock, FILM_FORMAT, halation=None, grain=None
            ).process_exposure(exposure)
            negative = NegativePipeline(
                stock, FILM_FORMAT, halation=HalationSpec(), grain=None
            ).process_exposure(exposure)
            printed = PrintPipeline(print_stock, timing.light).process(negative)
            for suffix, value, channels in (
                ("exposure", exposure, ("film_red", "film_green", "film_blue")),
                (
                    "halation_delta",
                    negative.layer_exposure - plain.layer_exposure,
                    ("film_red", "film_green", "film_blue"),
                ),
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
                stage_paths.append(
                    str(
                        write_exr(
                            SpectralImage(value.astype(np.float32), channels),
                            directory / f"{key}_{suffix}.exr",
                        )
                    )
                )
            for endpoint, endpoint_name in (
                ("k75p", "k75p_projector"),
                ("d65", "d65_scan"),
            ):
                outputs[endpoint][key] = scan_spectral_density(
                    printed.spectral_density,
                    printed.wavelengths_nm,
                    endpoint=endpoint_name,  # type: ignore[arg-type]
                    chromatic_adaptation=endpoint == "k75p",
                ).linear_srgb

    scales = {
        endpoint: float(
            np.percentile(
                np.maximum(np.concatenate([value.ravel() for value in cases.values()]), 0.0),
                99.5,
            )
        )
        for endpoint, cases in outputs.items()
    }
    indexes = {}
    for endpoint, cases in outputs.items():
        pngs = {}
        for key, value in cases.items():
            write_exr(
                SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                directory / f"{endpoint}_{key}.exr",
            )
            pngs[key] = _write_png(
                _normalize_preview(value, scales[endpoint]), directory / f"{endpoint}_{key}.png"
            )
        rows = [
            (
                kind,
                source_paths[kind],
                mask_paths[kind],
                pngs[f"{kind}_medium"],
                pngs[f"{kind}_high"],
            )
            for kind in ("overhead", "horizon")
        ]
        index = directory / f"index_{endpoint}.svg"
        _sheet(index, rows, endpoint.upper())
        indexes[endpoint] = str(index)

    checks = {
        "source_support_is_inside_water_holdout": all(source_support_valid),
        "density_counts_increase_at_fixed_source_model": all(
            DENSITY_COUNTS[kind]["high"] > DENSITY_COUNTS[kind]["medium"]
            for kind in ("overhead", "horizon")
        ),
        "focused_direct_transfer_only": all(
            record["focus_offset_mm"] == 0.0 for record in records
        ),
        "all_outputs_are_finite": all(
            np.all(np.isfinite(value)) for cases in outputs.values() for value in cases.values()
        ),
        "all_stages_are_preserved": len(stage_paths) == 2 * 2 * 4,
    }
    payload = {
        "benchmark": "phase19_masked_dense_ocean_shimmer_v1",
        "density_counts": DENSITY_COUNTS,
        "fixed_per_glint_source_distribution": {
            "ordinary_uniform_range": [0.55 * 0.35, 1.0 * 0.35],
            "hdr_uniform_range": [0.55 * 8.0, 1.0 * 8.0],
            "hdr_probability": 0.08,
        },
        "background_calibration": {
            "gray18_layers": gray_layers.tolist(),
            "profile_neutral_target": neutral_target.tolist(),
            "scale": background_scale,
        },
        "glint_scale": glint_scale,
        "endpoint_fixed_scales": scales,
        "records": records,
        "indexes": indexes,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"masked-ocean-shimmer checks failed: {failed}")
    return MaskedOceanShimmerResult(directory, Path(indexes["k75p"]), metrics, checks)
