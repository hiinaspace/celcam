"""Selected 2800/3500-point shimmer at the native reference cadence (p21-04)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from celcam.benchmark.ocean_shimmer_shot import _background_scene, build_ocean_background
from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.benchmark.shimmer_density import (
    HALATION_SCALE,
    apply_energy_policy,
    generate_density_glints,
)
from celcam.benchmark.shimmer_mixtures import _halation_spec, rasterize_mixture
from celcam.benchmark.static_shimmer import FILM_FORMAT, _layers, _scene
from celcam.benchmark.temporal_ocean_shimmer import source_temporal_metrics
from celcam.film import (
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

FRAME_COUNT = 11
FPS = 12.5
DENSITIES = (2800, 3500)
ENVELOPE_SCALE = 0.5
MAX_ENERGY_DRIFT = 1e-12
MIN_WINK_FRACTION = 0.35


@dataclass(frozen=True)
class SelectedShimmerMotionResult:
    directory: Path
    index: Path
    player: Path
    metrics: Path
    gifs: dict[str, dict[int, Path]]
    checks: dict[str, bool]


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def build_selected_motion_frames(
    resolution: int,
    count: int,
    *,
    seed: int = 617,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Build fixed-support, independently scintillating, loop-periodic source frames."""
    if count not in DENSITIES:
        raise ValueError("count must be one of the declared density brackets")
    master, _ = generate_density_glints(
        resolution, ENVELOPE_SCALE, count=max(DENSITIES), seed=509
    )
    selected = apply_energy_policy(master[:count], "fixed_per_point", 1.0)
    classes = ["circle"] * count
    orientations = np.zeros(count)
    base, _ = rasterize_mixture(resolution, selected, classes, orientations)
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, max(DENSITIES))[:count]
    rates = rng.choice(np.array([-2, -1, 1, 1, 1, 2]), max(DENSITIES))[:count]
    base_energy = np.sum(base, axis=(0, 1))
    frames = []
    for frame in range(FRAME_COUNT):
        time = 2.0 * np.pi * frame / FRAME_COUNT
        wave = np.sin(phases + rates * time)
        factors = np.clip((wave + 0.35) / 1.35, 0.0, 1.0) ** 1.4
        modulated = [
            type(glint)(
                glint.x,
                glint.y,
                glint.radius,
                glint.radiance * float(factor),
            )
            for glint, factor in zip(selected, factors, strict=True)
        ]
        result, _ = rasterize_mixture(resolution, modulated, classes, orientations)
        result *= (base_energy / np.maximum(np.sum(result, axis=(0, 1)), 1e-30))[None, None, :]
        frames.append(result)
    return base, frames


def _write_player(path: Path, endpoint: str) -> None:
    path.write_text(
        f"""<!doctype html><meta charset="utf-8"><title>p21-04 {endpoint}</title>
<style>body{{background:#222;color:#eee;font:16px sans-serif;margin:2rem}}
.views{{display:flex;gap:2rem;flex-wrap:wrap}}img{{width:480px;background:#000}}
input,button{{font:inherit}}.note{{color:#ffd27f;max-width:75rem}}</style>
<h1>{endpoint}: selected shimmer motion</h1>
<p class="note">11 frames at 12.5 fps. Fixed circular positions, independent scintillation,
fixed per-frame source energy, 0.5x envelope and the 1.0x halation prior.</p>
<button id="toggle">Pause</button> <span id="counter"></span>
<div class="views"><figure><figcaption>2800 points</figcaption><img id="d2800"></figure>
<figure><figcaption>3500 points</figcaption><img id="d3500"></figure></div>
<script>let i=0,playing=true,timer;const n={FRAME_COUNT};
function show(){{const f=String(i).padStart(2,'0');
for(const d of [2800,3500])
document.querySelector('#d'+d).src='{endpoint.lower()}_'+d+'_'+f+'.png';
document.querySelector('#counter').textContent=`frame ${{i+1}}/${{n}}`;}}
function tick(){{clearTimeout(timer);if(playing)
timer=setTimeout(()=>{{i=(i+1)%n;show();tick();}},80);}}
document.querySelector('#toggle').onclick=()=>{{playing=!playing;
document.querySelector('#toggle').textContent=playing?'Pause':'Play';tick();}};show();tick();</script>
""",
        encoding="utf-8",
    )


def _write_contact_sheet(path: Path, endpoint: str, pngs: dict[tuple[int, int], Path]) -> None:
    phases = (0, 2, 4, 6, 8, 10)
    width, height = 760, 60 + len(phases) * 270
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.t{font:15px sans-serif;fill:#eee}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
        f'<text x="15" y="25" class="t">{endpoint}: 11 frames at 12.5 fps</text>',
        '<text x="120" y="50" class="t">2800 points</text>',
        '<text x="455" y="50" class="t">3500 points</text>',
    ]
    for row, frame in enumerate(phases):
        y = 60 + row * 270
        body.append(f'<text x="10" y="{y + 20}" class="t">{frame:02d}</text>')
        for column, density in enumerate(DENSITIES):
            body.append(
                f'<image href="{pngs[(density, frame)].name}" x="{45 + column * 350}" '
                f'y="{y}" width="320" height="250" preserveAspectRatio="xMidYMid meet"/>'
            )
    body.append("</svg>")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def _write_gif(directory: Path, endpoint: str, density: int) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the review GIF")
    output = directory / f"{endpoint}_{density}_12.5fps.gif"
    pattern = directory / f"{endpoint}_{density}_%02d.png"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-start_number",
            "0",
            "-i",
            str(pattern),
            "-vf",
            "split[s0][s1];[s0]palettegen=stats_mode=full[p];[s1][p]paletteuse=dither=sierra2_4a",
            "-loop",
            "0",
            str(output),
        ],
        check=True,
    )
    return output


def run_selected_shimmer_motion(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 1024,
    seed: int = 617,
) -> SelectedShimmerMotionResult:
    directory = out_dir or RUN_ROOT / new_run_id("selected-shimmer-motion")
    directory.mkdir(parents=True, exist_ok=True)
    stock, print_stock = load_vision3_500t(), load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    source_bases, source_frames, direct_frames = {}, {}, {}
    records = []
    for density in DENSITIES:
        base, frames = build_selected_motion_frames(resolution, density, seed=seed)
        source_bases[density], source_frames[density], direct_frames[density] = base, frames, []
        for frame, source in enumerate(frames):
            source_path = write_exr(
                SpectralImage(source.astype(np.float32), ("R", "G", "B")),
                directory / f"source_{density}_{frame:02d}.exr",
            )
            spec = _scene(
                source_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=0.0,
                seed=seed,
            )
            direct_frames[density].append(_layers(render(spec)))
            records.append({"density": density, "frame": frame, "scene": spec.manifest_dict()})

    background_path = write_artwork_png(
        build_ocean_background(resolution, "overhead"), directory / "source_overhead.png"
    )
    background = _layers(
        render(
            _background_scene(
                background_path, stock.bands(), size=resolution, spp=spp, seed=seed
            )
        )
    )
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
    calibration_glints, _ = generate_density_glints(resolution, 1.0, count=1400, seed=509)
    calibration_source, _ = rasterize_mixture(
        resolution, calibration_glints, ["circle"] * 1400, np.zeros(1400)
    )
    calibration_path = write_exr(
        SpectralImage(calibration_source.astype(np.float32), ("R", "G", "B")),
        directory / "calibration_glints.exr",
    )
    calibration_direct = _layers(
        render(
            _scene(
                calibration_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=0.0,
                seed=509,
            )
        )
    )
    measured = float(np.percentile(calibration_direct[calibration_direct > 0.0], 99.5))
    glint_scale = float(np.exp(np.mean(np.log(neutral)))) * 16.0 / measured

    outputs: dict[str, dict[int, list[np.ndarray]]] = {
        "k75p": {density: [] for density in DENSITIES},
        "d65": {density: [] for density in DENSITIES},
    }
    stage_paths = []
    for density in DENSITIES:
        for frame, glint in enumerate(direct_frames[density]):
            exposure = background * background_scale + glint * glint_scale
            plain = NegativePipeline(
                stock, FILM_FORMAT, halation=None, grain=None
            ).process_exposure(exposure)
            negative = NegativePipeline(
                stock, FILM_FORMAT, halation=_halation_spec(HALATION_SCALE), grain=None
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
                    tuple(
                        f"lambda_{index}"
                        for index in range(negative.spectral_density.shape[-1])
                    ),
                ),
                (
                    "print",
                    printed.spectral_density,
                    tuple(
                        f"lambda_{index}" for index in range(printed.spectral_density.shape[-1])
                    ),
                ),
            ):
                stage_paths.append(
                    str(
                        write_exr(
                            SpectralImage(value.astype(np.float32), channels),
                            directory / f"{density}_{frame:02d}_{suffix}.exr",
                        )
                    )
                )
            for endpoint, endpoint_name in (("k75p", "k75p_projector"), ("d65", "d65_scan")):
                outputs[endpoint][density].append(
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
                    np.concatenate(
                        [frame.ravel() for frames in densities.values() for frame in frames]
                    ),
                    0.0,
                ),
                99.7,
            )
        )
        for endpoint, densities in outputs.items()
    }
    gifs: dict[str, dict[int, Path]] = {"k75p": {}, "d65": {}}
    indexes, players, clipping = {}, {}, {}
    for endpoint, densities in outputs.items():
        pngs = {}
        clipping[endpoint] = {}
        for density, frames in densities.items():
            clipping[endpoint][density] = []
            for frame, value in enumerate(frames):
                write_exr(
                    SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                    directory / f"{endpoint}_{density}_{frame:02d}.exr",
                )
                pngs[(density, frame)] = _write_png(
                    _normalize_preview(value, endpoint_scales[endpoint]),
                    directory / f"{endpoint}_{density}_{frame:02d}.png",
                )
                clipping[endpoint][density].append(float(np.mean(value > 1.0)))
            gifs[endpoint][density] = _write_gif(directory, endpoint, density)
        index = directory / f"index_{endpoint}.svg"
        _write_contact_sheet(index, endpoint.upper(), pngs)
        player = directory / f"player_{endpoint}.html"
        _write_player(player, endpoint.upper())
        indexes[endpoint], players[endpoint] = str(index), str(player)

    temporal = {
        density: source_temporal_metrics(frames, np.any(source_bases[density] > 0.0, axis=-1))
        for density, frames in source_frames.items()
    }
    checks = {
        "native_reference_cadence_is_exact": FRAME_COUNT == 11 and FPS == 12.5,
        "latent_source_positions_are_fixed": all(
            metrics["latent_support_recovered"] for metrics in temporal.values()
        ),
        "individual_glints_wink": all(
            metrics["wink_fraction"] > MIN_WINK_FRACTION for metrics in temporal.values()
        ),
        "source_energy_is_fixed": all(
            metrics["relative_energy_drift"] < MAX_ENERGY_DRIFT for metrics in temporal.values()
        ),
        "all_float_stages_are_preserved": len(stage_paths) == len(DENSITIES) * FRAME_COUNT * 4,
        "all_outputs_are_finite": all(
            np.all(np.isfinite(frame))
            for densities in outputs.values()
            for frames in densities.values()
            for frame in frames
        ),
    }
    payload = {
        "benchmark": "phase21_selected_shimmer_motion_v1",
        "reference_cadence": {"frames": FRAME_COUNT, "fps": FPS, "duration_seconds": 0.88},
        "densities": DENSITIES,
        "envelope_scale": ENVELOPE_SCALE,
        "halation_scale": HALATION_SCALE,
        "fixed_calibration": {
            "background_scale": background_scale,
            "glint_scale": glint_scale,
            "endpoint_scales": endpoint_scales,
        },
        "temporal_metrics": temporal,
        "clipping_fractions": clipping,
        "gifs": {
            endpoint: {str(density): str(path) for density, path in values.items()}
            for endpoint, values in gifs.items()
        },
        "indexes": indexes,
        "players": players,
        "records": records,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"selected-shimmer-motion checks failed: {failed}")
    return SelectedShimmerMotionResult(
        directory,
        Path(indexes["k75p"]),
        Path(players["k75p"]),
        metrics,
        gifs,
        checks,
    )
