"""Fixed-support, radiance-only temporal ocean shimmer (p20-01)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

from celcam.benchmark.masked_ocean_shimmer import (
    authored_masked_glints,
    build_masked_glint_field,
    rasterize_masked_glints,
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

FRAME_COUNT = 12
MAX_ENERGY_DRIFT = 1e-12
MIN_TEMPORAL_CV = 0.18
MIN_WINK_FRACTION = 0.35
MAX_CENTROID_DRIFT_FRACTION = 0.08
LOOP_CORRELATION_MARGIN = 0.05


@dataclass(frozen=True)
class TemporalOceanShimmerResult:
    directory: Path
    index: Path
    player: Path
    metrics: Path
    checks: dict[str, bool]


class SourceTemporalMetrics(TypedDict):
    latent_support_recovered: bool
    active_support_change_fraction: float
    wink_fraction: float
    relative_energy_drift: float
    temporal_cv_active_support: float
    adjacent_correlations_including_loop: list[float]
    loop_edge_correlation: float
    centroids_xy: list[list[float]]
    max_centroid_drift_px: float
    max_centroid_drift_fraction: float


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def build_winking_frames(
    resolution: int,
    kind: str,
    *,
    seed: int = 733,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Rasterize independently winking authored points without merging their identity."""
    if kind not in ("overhead", "horizon"):
        raise ValueError("kind must be overhead or horizon")
    glints = authored_masked_glints(
        resolution,
        kind,
        "high",
    )
    base = rasterize_masked_glints(
        resolution,
        kind,
        glints,
    )
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, len(glints))
    rates = rng.choice(np.array([-2, -1, 1, 1, 1, 2]), len(glints))
    base_energy = np.sum(base, axis=(0, 1))
    frames = []
    for frame in range(FRAME_COUNT):
        time = 2.0 * np.pi * frame / FRAME_COUNT
        wave = np.sin(phases + rates * time)
        factors = np.clip((wave + 0.35) / 1.35, 0.0, 1.0) ** 1.4
        result = rasterize_masked_glints(
            resolution,
            kind,
            glints,
            factors=factors,
        )
        result_energy = np.sum(result, axis=(0, 1))
        result *= (base_energy / np.maximum(result_energy, 1e-30))[None, None, :]
        frames.append(result)
    return base, frames


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    av, bv = a.ravel() - np.mean(a), b.ravel() - np.mean(b)
    denominator = float(np.sqrt(np.dot(av, av) * np.dot(bv, bv)))
    return float(np.dot(av, bv) / max(denominator, 1e-30))


def _centroid(image: np.ndarray) -> tuple[float, float]:
    weight = np.sum(image, axis=-1)
    yy, xx = np.indices(weight.shape)
    total = float(np.sum(weight))
    return float(np.sum(xx * weight) / total), float(np.sum(yy * weight) / total)


def source_temporal_metrics(
    frames: list[np.ndarray], latent_support: np.ndarray | None = None
) -> SourceTemporalMetrics:
    support = [np.any(frame > 0.0, axis=-1) for frame in frames]
    recovered_support = np.any(np.stack(support), axis=0)
    if latent_support is None:
        latent_support = recovered_support
    energies = np.asarray([np.sum(frame) for frame in frames])
    mean_energy = float(np.mean(energies))
    scalar = np.stack([np.sum(frame, axis=-1) for frame in frames])
    active = np.mean(scalar, axis=0) > 0.0
    mean = np.mean(scalar, axis=0)
    temporal_cv = float(np.mean(np.std(scalar, axis=0)[active] / mean[active]))
    correlations = [
        _correlation(scalar[index], scalar[(index + 1) % len(frames)])
        for index in range(len(frames))
    ]
    centroids = np.asarray([_centroid(frame) for frame in frames])
    center = np.mean(centroids, axis=0)
    drift = np.hypot(*(centroids - center).T)
    return {
        "latent_support_recovered": bool(np.array_equal(recovered_support, latent_support)),
        "active_support_change_fraction": float(
            np.mean(
                np.any(
                    np.stack(
                        [
                            a != b
                            for a, b in zip(support, support[1:] + support[:1], strict=True)
                        ]
                    ),
                    axis=0,
                )[latent_support]
            )
        ),
        "wink_fraction": float(
            np.mean(
                (np.any(np.stack(support), axis=0) & ~np.all(np.stack(support), axis=0))[
                    latent_support
                ]
            )
        ),
        "relative_energy_drift": float((np.max(energies) - np.min(energies)) / mean_energy),
        "temporal_cv_active_support": temporal_cv,
        "adjacent_correlations_including_loop": correlations,
        "loop_edge_correlation": correlations[-1],
        "centroids_xy": centroids.tolist(),
        "max_centroid_drift_px": float(np.max(drift)),
        "max_centroid_drift_fraction": float(np.max(drift) / max(frames[0].shape[:2])),
    }


def _write_player(path: Path, endpoint: str) -> None:
    frames = json.dumps([f"{frame:02d}" for frame in range(FRAME_COUNT)])
    path.write_text(
        f"""<!doctype html>
<meta charset="utf-8"><title>p20-01 {endpoint} fixed-support shimmer</title>
<style>
body{{background:#222;color:#eee;font:16px sans-serif;margin:2rem}}
.views{{display:flex;gap:2rem;flex-wrap:wrap}} img{{width:480px;background:#000}}
button,input{{font:inherit}} .note{{color:#ffd27f;max-width:70rem}}
</style>
<h1>{endpoint} fixed-support ocean shimmer</h1>
<p class="note">Latent point positions and total glint-source energy are fixed. Individual
glint components independently wink off and on. No traveling field, bokeh, stars, or ghosts.</p>
<button id="toggle">Pause</button> <label>fps <input id="fps" type="range" min="2"
max="18" value="8"></label> <span id="counter"></span>
<div class="views"><figure><figcaption>Overhead</figcaption><img id="overhead"></figure>
<figure><figcaption>Horizon</figcaption><img id="horizon"></figure></div>
<script>
const frames={frames}; let i=0,playing=true,timer;
const overhead=document.querySelector('#overhead'),horizon=document.querySelector('#horizon');
function show(){{const f=frames[i];overhead.src=`{endpoint.lower()}_overhead_${{f}}.png`;
horizon.src=`{endpoint.lower()}_horizon_${{f}}.png`;
document.querySelector('#counter').textContent=`frame ${{i+1}}/${{frames.length}}`;}}
function schedule(){{clearTimeout(timer);if(playing)timer=setTimeout(()=>{{
i=(i+1)%frames.length;show();schedule();}},1000/+document.querySelector('#fps').value);}}
document.querySelector('#toggle').onclick=()=>{{playing=!playing;
document.querySelector('#toggle').textContent=playing?'Pause':'Play';schedule();}};
document.querySelector('#fps').oninput=schedule;show();schedule();
</script>
""",
        encoding="utf-8",
    )


def _write_contact_sheet(
    path: Path,
    endpoint: str,
    pngs: dict[str, Path],
) -> None:
    phases = (0, 3, 6, 9)
    width, height = 720, 1130
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.t{font:16px sans-serif;fill:#eee}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
        f'<text x="20" y="28" class="t">{endpoint}: fixed transform, phases 0/3/6/9</text>',
        '<text x="85" y="55" class="t">Overhead</text>',
        '<text x="420" y="55" class="t">Horizon</text>',
    ]
    for row, frame in enumerate(phases):
        y = 65 + row * 260
        body.append(f'<text x="10" y="{y + 20}" class="t">{frame:02d}</text>')
        for column, kind in enumerate(("overhead", "horizon")):
            image = pngs[f"{kind}_{frame:02d}"]
            body.append(
                f'<image href="{image.name}" x="{45 + 335 * column}" y="{y}" '
                'width="300" height="240" preserveAspectRatio="xMidYMid meet"/>'
            )
    body.append("</svg>")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def run_temporal_ocean_shimmer(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 1024,
    seed: int = 401,
) -> TemporalOceanShimmerResult:
    directory = out_dir or RUN_ROOT / new_run_id("temporal-ocean-shimmer")
    directory.mkdir(parents=True, exist_ok=True)
    stock = load_vision3_500t()
    backgrounds = {}
    source_frames: dict[str, list[np.ndarray]] = {}
    latent_sources: dict[str, np.ndarray] = {}
    rendered_glints: dict[str, list[np.ndarray]] = {}
    records = []
    for kind in ("overhead", "horizon"):
        background_path = write_artwork_png(
            build_ocean_background(resolution, kind), directory / f"source_{kind}.png"
        )
        backgrounds[kind] = _layers(
            render(
                _background_scene(
                    background_path, stock.bands(), size=resolution, spp=spp, seed=seed
                )
            )
        )
        base, frames = build_winking_frames(resolution, kind)
        latent_sources[kind] = base
        source_frames[kind] = frames
        rendered_glints[kind] = []
        for frame, source in enumerate(source_frames[kind]):
            source_path = write_exr(
                SpectralImage(source.astype(np.float32), ("R", "G", "B")),
                directory / f"glint_source_{kind}_{frame:02d}.exr",
            )
            spec = _scene(
                source_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=0.0,
                seed=seed,
            )
            rendered_glints[kind].append(_layers(render(spec)))
            records.append(
                {
                    "kind": kind,
                    "frame": frame,
                    "focus_offset_mm": 0.0,
                    "scene": spec.manifest_dict(),
                }
            )

    gray_path = write_artwork_png(
        np.full((resolution, resolution, 3), 0.18), directory / "calibration_gray18.png"
    )
    gray_layers = np.mean(
        _layers(
            render(
                _background_scene(gray_path, stock.bands(), size=resolution, spp=spp, seed=seed)
            )
        ),
        axis=(0, 1),
    )
    neutral_target = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    background_scale = float(
        np.exp(np.mean(np.log(neutral_target) - np.log(np.maximum(gray_layers, 1e-30))))
    )
    calibration_source = build_masked_glint_field(resolution, "overhead", "medium")
    calibration_path = write_exr(
        SpectralImage(calibration_source.astype(np.float32), ("R", "G", "B")),
        directory / "glint_calibration_overhead_medium.exr",
    )
    calibration_layers = _layers(
        render(
            _scene(
                calibration_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=0.0,
                seed=seed,
            )
        )
    )
    measured = float(np.percentile(calibration_layers[calibration_layers > 0], 99.5))
    glint_scale = float(np.exp(np.mean(np.log(neutral_target)))) * 16.0 / measured

    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    outputs: dict[str, dict[str, list[np.ndarray]]] = {
        "k75p": {"overhead": [], "horizon": []},
        "d65": {"overhead": [], "horizon": []},
    }
    stage_paths = []
    for kind in ("overhead", "horizon"):
        for frame, glint in enumerate(rendered_glints[kind]):
            exposure = backgrounds[kind] * background_scale + glint * glint_scale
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
                            directory / f"{kind}_{frame:02d}_{suffix}.exr",
                        )
                    )
                )
            for endpoint, endpoint_name in (
                ("k75p", "k75p_projector"),
                ("d65", "d65_scan"),
            ):
                outputs[endpoint][kind].append(
                    scan_spectral_density(
                        printed.spectral_density,
                        printed.wavelengths_nm,
                        endpoint=endpoint_name,  # type: ignore[arg-type]
                        chromatic_adaptation=endpoint == "k75p",
                    ).linear_srgb
                )

    endpoint_scales = {
        endpoint: float(
            np.percentile(
                np.maximum(
                    np.concatenate([frames[0].ravel() for frames in kinds.values()]), 0.0
                ),
                99.5,
            )
        )
        for endpoint, kinds in outputs.items()
    }
    indexes = {}
    players = {}
    clipping = {}
    for endpoint, kinds in outputs.items():
        pngs = {}
        clipping[endpoint] = {}
        for kind, frames in kinds.items():
            clipping[endpoint][kind] = []
            for frame, value in enumerate(frames):
                write_exr(
                    SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                    directory / f"{endpoint}_{kind}_{frame:02d}.exr",
                )
                pngs[f"{kind}_{frame:02d}"] = _write_png(
                    _normalize_preview(value, endpoint_scales[endpoint]),
                    directory / f"{endpoint}_{kind}_{frame:02d}.png",
                )
                clipping[endpoint][kind].append(
                    float(np.mean(np.max(value, axis=-1) > endpoint_scales[endpoint]))
                )
        index = directory / f"index_{endpoint}.svg"
        _write_contact_sheet(index, endpoint.upper(), pngs)
        player = directory / f"player_{endpoint}.html"
        _write_player(player, endpoint.upper())
        indexes[endpoint], players[endpoint] = str(index), str(player)

    temporal = {
        kind: source_temporal_metrics(frames, np.any(latent_sources[kind] > 0.0, axis=-1))
        for kind, frames in source_frames.items()
    }
    checks = {
        "latent_source_positions_are_fixed": all(
            metrics["latent_support_recovered"] for metrics in temporal.values()
        ),
        "individual_glints_wink": all(
            metrics["wink_fraction"] > MIN_WINK_FRACTION
            and metrics["active_support_change_fraction"] > MIN_WINK_FRACTION
            for metrics in temporal.values()
        ),
        "source_energy_is_fixed": all(
            float(metrics["relative_energy_drift"]) < MAX_ENERGY_DRIFT
            for metrics in temporal.values()
        ),
        "radiance_variation_is_visible": all(
            float(metrics["temporal_cv_active_support"]) > MIN_TEMPORAL_CV
            for metrics in temporal.values()
        ),
        "loop_edge_is_continuous": all(
            float(metrics["loop_edge_correlation"])
            >= min(metrics["adjacent_correlations_including_loop"][:-1])
            - LOOP_CORRELATION_MARGIN
            for metrics in temporal.values()
        ),
        "centroid_drift_is_bounded": all(
            float(metrics["max_centroid_drift_fraction"]) < MAX_CENTROID_DRIFT_FRACTION
            for metrics in temporal.values()
        ),
        "focused_direct_transfer_only": all(
            record["focus_offset_mm"] == 0.0 for record in records
        ),
        "all_stages_are_preserved": len(stage_paths) == 2 * FRAME_COUNT * 4,
    }
    payload = {
        "benchmark": "phase20_fixed_support_individual_wink_cadence_v2",
        "frame_count": FRAME_COUNT,
        "modulation": {
            "model": "independent loop-periodic radiance per connected latent glint",
            "source_energy_normalized_per_frame": True,
        },
        "bounds": {
            "max_energy_drift": MAX_ENERGY_DRIFT,
            "min_temporal_cv": MIN_TEMPORAL_CV,
            "min_wink_fraction": MIN_WINK_FRACTION,
            "max_centroid_drift_fraction": MAX_CENTROID_DRIFT_FRACTION,
            "loop_correlation_margin": LOOP_CORRELATION_MARGIN,
        },
        "source_temporal_metrics": temporal,
        "background_scale": background_scale,
        "glint_scale_from_p19_medium_calibration": glint_scale,
        "endpoint_frame0_scales": endpoint_scales,
        "endpoint_clipping_fractions": clipping,
        "indexes": indexes,
        "players": players,
        "records": records,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics_path = directory / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"temporal-ocean-shimmer checks failed: {failed}")
    return TemporalOceanShimmerResult(
        directory,
        Path(indexes["k75p"]),
        Path(players["k75p"]),
        metrics_path,
        checks,
    )
