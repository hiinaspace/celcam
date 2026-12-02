"""Static overhead and horizon ocean-shimmer shot compositions (p19-01)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.benchmark.static_shimmer import _layers, _scene, build_glint_field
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
from celcam.render import render
from celcam.scene.artwork import write_artwork_png
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

OBJECT_DISTANCE_M = 2.0
# Declared, not derived: the pre-p23-04 20 mm diagonal, kept so this
# benchmark's historical outputs reproduce exactly (celcam.optics.film_format).
FILM_FORMAT = LEGACY_20MM_DIAGONAL
BRACKETS = {"minus2": 0.25, "minus1": 0.5, "nominal": 1.0}


@dataclass(frozen=True)
class OceanShimmerShotResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def build_ocean_background(resolution: int, kind: str) -> np.ndarray:
    """Style-neutral synthetic context with no authored glints or optical effects."""
    if resolution < 64 or kind not in ("overhead", "horizon"):
        raise ValueError("resolution must be >=64 and kind overhead or horizon")
    yy, xx = np.indices((resolution, resolution), dtype=np.float64)
    u, v = (xx + 0.5) / resolution, (yy + 0.5) / resolution
    if kind == "overhead":
        wave = 0.008 * (np.sin(55 * u + 18 * v) + np.sin(34 * u - 47 * v))
        image = np.stack((0.018 + wave, 0.070 + wave, 0.095 + 1.4 * wave), axis=-1)
        island = ((u - 0.43) / 0.17) ** 2 + ((v - 0.54) / 0.13) ** 2 < 1
        shore = ((u - 0.43) / 0.19) ** 2 + ((v - 0.54) / 0.15) ** 2 < 1
        image[shore] = [0.20, 0.16, 0.08]
        image[island] = [0.035, 0.16, 0.055]
        house = (abs(u - 0.43) < 0.045) & (abs(v - 0.54) < 0.035)
        roof = (abs(u - 0.43) + 1.4 * abs(v - 0.495)) < 0.065
        image[house] = [0.55, 0.48, 0.34]
        image[roof] = [0.45, 0.055, 0.035]
    else:
        sky = np.stack((0.10 + 0.10 * v, 0.18 + 0.11 * v, 0.28 + 0.10 * v), axis=-1)
        wave = 0.007 * (np.sin(80 * u + 11 * v) + np.sin(43 * u - 29 * v))
        ocean = np.stack((0.018 + wave, 0.060 + wave, 0.085 + 1.3 * wave), axis=-1)
        image = np.where((v < 0.48)[..., None], sky, ocean)
        image[(v >= 0.475) & (v < 0.485)] = [0.035, 0.055, 0.065]
    return np.clip(image, 0.0, 0.9)


def _background_scene(path: Path, bands: list, *, size: int, spp: int, seed: int) -> SceneSpec:
    import mitsuba as mi

    lens = parse_pbrt_lens(DATA)
    conjugate = finite_conjugate(lens, OBJECT_DISTANCE_M)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    object_z = conjugate.image_distance_m + lens_length + OBJECT_DISTANCE_M
    return SceneSpec(
        name=f"ocean_background_{path.stem}",
        description="synthetic diffuse ocean context under uniform front illumination",
        film=FilmSpec(width=size, height=size, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0, 0, 0],
            target=[0, 0, 1],
            lens_file=str(DATA),
            film_diagonal_mm=FILM_FORMAT.sensor_diagonal_mm(size, size),
            film_distance_mm=conjugate.image_distance_m * 1000.0,
        ),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=4),
        seed=seed,
        objects={
            "background": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f()
                .translate([0, 0, object_z])
                .rotate(axis=[1, 0, 0], angle=180)
                .scale([0.36, 0.36, 1]),
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {
                        "type": "bitmap",
                        "filename": str(path),
                        "filter_type": "bilinear",
                        "raw": False,
                    },
                },
            },
            "front_light": {"type": "constant", "radiance": 1.0},
        },
    )


def _sheet(path: Path, rows: list[tuple[str, Path, Path, Path]], endpoint: str) -> None:
    width, row_height = 1050, 250
    height = 60 + len(rows) * row_height + 35
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.h{font:16px sans-serif;fill:#eee}"
        ".r{font:bold 15px sans-serif;fill:#ffd27f}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
        '<text x="175" y="27" class="h">Synthetic context</text>',
        f'<text x="465" y="27" class="h">{endpoint}: focused sparkle</text>',
        f'<text x="755" y="27" class="h">{endpoint}: focused + defocused</text>',
    ]
    for row, (label, source, focused, defocused) in enumerate(rows):
        y = 45 + row * row_height
        body.append(f'<text x="8" y="{y + 20}" class="r">{label}</text>')
        for column, image in enumerate((source, focused, defocused)):
            body.append(
                f'<image href="{image.name}" x="{175 + 290 * column}" y="{y}" '
                'width="270" height="205" preserveAspectRatio="xMidYMid meet"/>'
            )
    body.append(
        f'<text x="8" y="{height - 12}" class="h">fixed {endpoint} transform; '
        "rows are shot and glint-radiance brackets</text></svg>"
    )
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def run_ocean_shimmer_shot(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 2048,
    seed: int = 241,
) -> OceanShimmerShotResult:
    directory = out_dir or RUN_ROOT / new_run_id("ocean-shimmer-shot")
    directory.mkdir(parents=True, exist_ok=True)
    stock = load_vision3_500t()
    source_paths: dict[str, Path] = {}
    raw_background: dict[str, np.ndarray] = {}
    raw_glints: dict[str, dict[str, np.ndarray]] = {}
    records = []
    ghost_paths_absent = []
    for kind in ("overhead", "horizon"):
        background = build_ocean_background(resolution, kind)
        background_path = write_artwork_png(background, directory / f"source_{kind}.png")
        source_paths[kind] = background_path
        background_spec = _background_scene(
            background_path, stock.bands(), size=resolution, spp=spp, seed=seed
        )
        background_result = render(background_spec)
        raw_background[kind] = _layers(background_result)
        glint = build_glint_field(resolution, kind=kind, tail="hdr", seed=181)
        glint_path = write_exr(
            SpectralImage(glint.astype(np.float32), ("R", "G", "B")),
            directory / f"glint_source_{kind}.exr",
        )
        raw_glints[kind] = {}
        for role, offset in (("focused", 0.0), ("defocused", 4.0)):
            spec = _scene(
                glint_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=offset,
                seed=seed,
            )
            result = render(spec)
            raw_glints[kind][role] = _layers(result)
            write_exr(
                SpectralImage(
                    raw_glints[kind][role].astype(np.float32),
                    ("film_red", "film_green", "film_blue"),
                ),
                directory / f"glint_{kind}_{role}_raw.exr",
            )
            records.append(
                {"kind": kind, "role": role, "scene": spec.manifest_dict(), "seed": result.seed}
            )
            ghost_paths_absent.append(spec.sensor.ghost_path is None)

    gray_path = write_artwork_png(
        np.full((resolution, resolution, 3), 0.18), directory / "calibration_gray18.png"
    )
    gray_spec = _background_scene(gray_path, stock.bands(), size=resolution, spp=spp, seed=seed)
    gray_result = render(gray_spec)
    gray_layers = np.mean(_layers(gray_result), axis=(0, 1))
    neutral_target = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    background_scale = float(
        np.exp(np.mean(np.log(neutral_target) - np.log(np.maximum(gray_layers, 1e-30))))
    )
    glint_calibration = raw_glints["overhead"]["focused"]
    glint_measured = float(np.percentile(glint_calibration[glint_calibration > 0], 99.5))
    glint_scale = float(np.exp(np.mean(np.log(neutral_target)))) * 16.0 / glint_measured

    for kind in ("overhead", "horizon"):
        write_exr(
            SpectralImage(
                (raw_background[kind] * background_scale).astype(np.float32),
                ("film_red", "film_green", "film_blue"),
            ),
            directory / f"background_{kind}_calibrated.exr",
        )

    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    outputs: dict[str, dict[str, dict[str, np.ndarray]]] = {"k75p": {}, "d65": {}}
    stage_paths = []
    for kind in ("overhead", "horizon"):
        for bracket, factor in BRACKETS.items():
            key = f"{kind}_{bracket}"
            outputs["k75p"][key], outputs["d65"][key] = {}, {}
            for composition, glint_roles in (
                ("focused", ("focused",)),
                ("focused_defocused", ("focused", "defocused")),
            ):
                exposure = raw_background[kind] * background_scale
                exposure = exposure + glint_scale * factor * sum(
                    (raw_glints[kind][role] for role in glint_roles),
                    start=np.zeros_like(exposure),
                )
                plain = NegativePipeline(
                    stock, FILM_FORMAT, halation=None, grain=None
                ).process_exposure(exposure)
                negative = NegativePipeline(
                    stock, FILM_FORMAT, halation=HalationSpec(), grain=None
                ).process_exposure(exposure)
                halo_delta = negative.layer_exposure - plain.layer_exposure
                printed = PrintPipeline(print_stock, timing.light).process(negative)
                for suffix, value, channels in (
                    ("exposure", exposure, ("film_red", "film_green", "film_blue")),
                    ("halation_delta", halo_delta, ("film_red", "film_green", "film_blue")),
                    (
                        "negative",
                        negative.spectral_density,
                        tuple(
                            f"lambda_{i}" for i in range(negative.spectral_density.shape[-1])
                        ),
                    ),
                    (
                        "print",
                        printed.spectral_density,
                        tuple(f"lambda_{i}" for i in range(printed.spectral_density.shape[-1])),
                    ),
                ):
                    stage = write_exr(
                        SpectralImage(value.astype(np.float32), channels),
                        directory / f"{key}_{composition}_{suffix}.exr",
                    )
                    stage_paths.append(str(stage))
                for endpoint, endpoint_name in (
                    ("k75p", "k75p_projector"),
                    ("d65", "d65_scan"),
                ):
                    outputs[endpoint][key][composition] = scan_spectral_density(
                        printed.spectral_density,
                        printed.wavelengths_nm,
                        endpoint=endpoint_name,  # type: ignore[arg-type]
                        chromatic_adaptation=endpoint == "k75p",
                    ).linear_srgb

    scales = {
        endpoint: float(
            np.percentile(
                np.maximum(
                    np.concatenate(
                        [
                            value.reshape(-1, 3)
                            for row in cases.values()
                            for value in row.values()
                        ]
                    ),
                    0.0,
                ),
                99.5,
            )
        )
        for endpoint, cases in outputs.items()
    }
    indexes = {}
    for endpoint, cases in outputs.items():
        rows = []
        for kind in ("overhead", "horizon"):
            for bracket in BRACKETS:
                key = f"{kind}_{bracket}"
                pngs = {}
                for composition, value in cases[key].items():
                    write_exr(
                        SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                        directory / f"{endpoint}_{key}_{composition}.exr",
                    )
                    pngs[composition] = _write_png(
                        _normalize_preview(value, scales[endpoint]),
                        directory / f"{endpoint}_{key}_{composition}.png",
                    )
                rows.append(
                    (
                        f"{kind} | {bracket}",
                        source_paths[kind],
                        pngs["focused"],
                        pngs["focused_defocused"],
                    )
                )
        index = directory / f"index_{endpoint}.svg"
        _sheet(index, rows, endpoint.upper())
        indexes[endpoint] = str(index)
    checks = {
        "backgrounds_are_deterministic": all(
            np.array_equal(
                build_ocean_background(resolution, kind),
                build_ocean_background(resolution, kind),
            )
            for kind in ("overhead", "horizon")
        ),
        "gray18_calibration_is_finite": bool(
            np.all(np.isfinite(gray_layers)) and background_scale > 0
        ),
        "named_ghosts_are_absent": all(ghost_paths_absent),
        "all_outputs_are_finite": all(
            np.all(np.isfinite(value))
            for cases in outputs.values()
            for row in cases.values()
            for value in row.values()
        ),
        "all_stages_are_preserved": len(stage_paths) == 2 * 3 * 2 * 4,
    }
    payload = {
        "benchmark": "phase19_static_ocean_shimmer_shot_v1",
        "background_calibration": {
            "gray18_layers": gray_layers.tolist(),
            "profile_neutral_target": neutral_target.tolist(),
            "scale": background_scale,
        },
        "glint_calibration": {
            "scale": glint_scale,
            "brackets": BRACKETS,
            "nominal_target": (
                "99.5th positive layer percentile four stops above profile neutral"
            ),
        },
        "endpoint_fixed_scales": scales,
        "indexes": indexes,
        "records": records,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"ocean-shimmer-shot checks failed: {failed}")
    return OceanShimmerShotResult(directory, Path(indexes["k75p"]), metrics, checks)
