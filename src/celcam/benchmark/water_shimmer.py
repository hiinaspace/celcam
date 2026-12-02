"""Temporal transmitted-light water-shimmer hypothesis and report."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.film import (
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.film_format import LEGACY_10UM_PITCH
from celcam.render import RenderResult, render
from celcam.scene.artwork import write_artwork_png
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

SIZE = 96
FRAME_COUNT = 6
STEP_X_PX = 3


@dataclass(frozen=True)
class WaterShimmerResult:
    directory: Path
    index: Path
    player: Path
    metrics: Path
    checks: dict[str, bool]


def base_shimmer_matte(seed: int = 19) -> np.ndarray:
    """Sparse perforation/streak hypothesis, authored in square physical pixels."""
    rng = np.random.default_rng(seed)
    matte = np.zeros((SIZE, SIZE, 3), dtype=np.float64)
    yy, xx = np.ogrid[:SIZE, :SIZE]
    for _ in range(42):
        cx = int(rng.integers(3, SIZE - 3))
        cy = int(rng.integers(SIZE // 3, SIZE - 5))
        radius = int(rng.integers(1, 3))
        color = np.array([0.45, 0.72, 1.0]) * float(rng.uniform(0.55, 1.0))
        matte[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2] = color
        if rng.random() < 0.45:
            length = int(rng.integers(2, 7))
            matte[cy, cx : min(SIZE, cx + length)] = color
    return matte


def shimmer_matte(frame: int) -> np.ndarray:
    if frame < 0 or frame >= FRAME_COUNT:
        raise ValueError(f"frame must be in [0, {FRAME_COUNT})")
    # A lateral slide is the documented camera-department vocabulary. The small
    # vertical oscillation is declared rather than inferred from a reference.
    y_offset = (0, 1, 1, 0, -1, -1)[frame]
    return np.roll(base_shimmer_matte(), (y_offset, STEP_X_PX * frame), axis=(0, 1))


def wave_glass_height(frame: int) -> np.ndarray:
    """Moving crossed-wave height proxy for a textured acrylic/glass plate."""
    if frame < 0 or frame >= FRAME_COUNT:
        raise ValueError(f"frame must be in [0, {FRAME_COUNT})")
    y, x = np.indices((SIZE, SIZE), dtype=np.float64)
    phase = 2.0 * np.pi * frame / FRAME_COUNT
    height = np.sin(2.0 * np.pi * (x / 31.0 + y / 47.0) + phase) + 0.55 * np.sin(
        2.0 * np.pi * (x / 17.0 - y / 29.0) - 1.7 * phase
    )
    height -= np.min(height)
    height /= np.max(height)
    return np.repeat(height[..., None], 3, axis=-1)


def _scene(path: Path, wave_path: Path, bands: list, *, frame: int, spp: int) -> SceneSpec:
    import mitsuba as mi

    return SceneSpec(
        name=f"water_shimmer_{frame:02d}",
        description=(
            "sparse translated transmitted-light matte through moving bump-mapped "
            "rough dielectric; "
            "procedural hypothesis, not a claimed historical rig"
        ),
        film=FilmSpec(width=SIZE, height=SIZE, bands=bands),
        sensor=SensorSpec(type="orthographic", origin=[0.0, 0.0, 3.0]),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=8),
        objects={
            "matte_light": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([0.0, 0.0, -1.0]),
                "emitter": {
                    "type": "area",
                    "radiance": {
                        "type": "bitmap",
                        "filename": str(path),
                        "filter_type": "nearest",
                        "raw": False,
                    },
                },
            },
            "wave_glass": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([0.0, 0.0, -0.30]).scale(1.2),
                "bsdf": {
                    "type": "bumpmap",
                    "scale": 0.18,
                    "height": {
                        "type": "bitmap",
                        "filename": str(wave_path),
                        "filter_type": "bilinear",
                        "raw": True,
                    },
                    "material": {
                        "type": "roughdielectric",
                        "distribution": "beckmann",
                        "alpha": 0.018,
                        "int_ior": 1.5,
                        "ext_ior": 1.0,
                    },
                },
            },
        },
    )


def _layers(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{name}") for name in ("red", "green", "blue")],
        axis=-1,
    ).astype(np.float64)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    av, bv = a.ravel() - np.mean(a), b.ravel() - np.mean(b)
    return float(np.dot(av, bv) / np.sqrt(np.dot(av, av) * np.dot(bv, bv)))


def _best_x_shift(a: np.ndarray, b: np.ndarray, limit: int = 7) -> int:
    scores = {
        shift: _correlation(np.roll(a, shift, axis=1), b) for shift in range(-limit, limit + 1)
    }
    return max(scores, key=scores.__getitem__)


def _write_player(path: Path) -> None:
    frames = json.dumps([f"{index:02d}" for index in range(FRAME_COUNT)])
    html = f"""<!doctype html>
<meta charset="utf-8"><title>Phase 9 water shimmer review</title>
<style>
body{{background:#222;color:#eee;font:16px sans-serif;margin:2rem}}
.views{{display:flex;gap:2rem;flex-wrap:wrap}}
img{{width:384px;image-rendering:auto;background:#000}}
button,input{{font:inherit}} .warning{{color:#ffd27f;max-width:52rem}}
</style>
<h1>Water-shimmer human review</h1>
<p class="warning">Diagnostic player only. The print view has one shared white balance;
neither view is a numeric release gate. Judge coherence, blob merging, cadence, and flicker.</p>
<div><button id="toggle">Pause</button> <label>fps <input id="fps" type="range" min="2"
max="18" value="8"></label> <span id="counter"></span></div>
<div class="views"><figure><figcaption>Physical diffused exposure</figcaption>
<img id="exposure"></figure><figure><figcaption>Neutralized print</figcaption>
<img id="print"></figure></div>
<script>
const frames={frames}; let i=0, playing=true, timer;
const exposure=document.querySelector('#exposure'), print=document.querySelector('#print');
function show(){{const f=frames[i]; exposure.src=`exposure_${{f}}.png`;
 print.src=`print_${{f}}.png`;
 document.querySelector('#counter').textContent=`frame ${{i+1}}/${{frames.length}}`;}}
function schedule(){{clearTimeout(timer); if(playing) timer=setTimeout(()=>{{
 i=(i+1)%frames.length;show();schedule();
}},1000/+document.querySelector('#fps').value);}}
document.querySelector('#toggle').onclick=()=>{{playing=!playing;document.querySelector('#toggle').textContent=playing?'Pause':'Play';schedule();}};
document.querySelector('#fps').oninput=schedule; show(); schedule();
</script>"""
    path.write_text(html + "\n", encoding="utf-8")


def run_water_shimmer(
    out_dir: Path | None = None,
    *,
    spp: int = 256,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> WaterShimmerResult:
    directory = out_dir or RUN_ROOT / new_run_id("water-shimmer")
    directory.mkdir(parents=True, exist_ok=True)
    stock = load_vision3_500t()
    do_render = render if render_fn is None else render_fn
    results: list[RenderResult] = []
    source_paths: list[Path] = []
    for frame in range(FRAME_COUNT):
        source = write_artwork_png(shimmer_matte(frame), directory / f"matte_{frame:02d}.png")
        wave = write_artwork_png(
            wave_glass_height(frame), directory / f"wave_glass_{frame:02d}.png"
        )
        source_paths.append(source)
        results.append(do_render(_scene(source, wave, stock.bands(), frame=frame, spp=spp)))
    layers = [_layers(result) for result in results]
    luminance = [np.sum(layer, axis=-1) for layer in layers]
    for frame, layer in enumerate(layers):
        _write_png(_normalize_preview(layer)[::-1], directory / f"exposure_{frame:02d}.png")
    adjacent_correlation = [_correlation(a, b) for a, b in itertools.pairwise(luminance)]
    recovered_shifts = [_best_x_shift(a, b) for a, b in itertools.pairwise(luminance)]
    density = [float(np.mean(frame > 0.08 * np.max(frame))) for frame in luminance]
    aligned = np.stack(
        [np.roll(value, -STEP_X_PX * frame, axis=1) for frame, value in enumerate(luminance)]
    )
    support = np.mean(aligned, axis=0) > 0.05 * float(np.max(np.mean(aligned, axis=0)))
    aligned_variation = float(
        np.mean(
            np.std(aligned, axis=0)[support]
            / np.maximum(np.mean(aligned, axis=0)[support], 1e-12)
        )
    )
    states = aligned > 0.30 * np.max(aligned, axis=(1, 2), keepdims=True)
    state_change_fraction = float(np.mean(np.any(states[1:] != states[:-1], axis=0)[support]))

    negative = NegativePipeline(stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None)
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    printer = PrintPipeline(print_stock, timing.light)
    print_rgbs = []
    for layer in layers:
        developed = negative.process_exposure(layer * 3e-4)
        printed = printer.process(developed)
        print_rgbs.append(
            scan_spectral_density(
                printed.spectral_density,
                printed.wavelengths_nm,
                endpoint="k75p_projector",
                chromatic_adaptation=True,
            ).linear_srgb
        )
    # Neutralize all frames by one shared first-frame gray; diagnostic only.
    reference = np.mean(np.maximum(print_rgbs[0], 0.0), axis=(0, 1))
    gain = float(np.mean(reference)) / np.maximum(reference, 1e-12)
    neutral = [rgb * gain for rgb in print_rgbs]
    scale = float(np.percentile(np.maximum(np.concatenate(neutral, axis=0), 0.0), 99.5))
    panels: list[tuple[str, Path]] = []
    for frame, (source, effect) in enumerate(zip(source_paths, neutral, strict=True)):
        if frame in (0, FRAME_COUNT // 2):
            panels.append((f"Source matte {frame}", source))
        path = _write_png(
            _normalize_preview(effect, scale)[::-1], directory / f"print_{frame:02d}.png"
        )
        panels.append((f"Printed shimmer frame {frame}", path))

    checks = {
        "frame_count_is_declared": len(results) == FRAME_COUNT,
        "adjacent_frames_change": all(value < 0.995 for value in adjacent_correlation),
        "recovered_motion_is_consistently_positive_x": all(
            shift > 0 for shift in recovered_shifts
        ),
        "wave_glass_adds_variation_beyond_translation": aligned_variation > 0.0,
        "sparkles_have_finite_bright_state": state_change_fraction > 0.0,
        "sparkle_density_remains_bounded": max(density) - min(density) < 0.03,
        "all_outputs_finite": bool(all(np.all(np.isfinite(rgb)) for rgb in print_rgbs)),
    }
    review = [
        "frames imply one coherent moving reflective surface rather than independent noise",
        "sparkles remain distinct after diffusion and film instead of merging into blobs",
        "three-pixel cadence is not distractingly mechanical or loop-like",
        "individual highlights visibly change brightness or lifetime after "
        "compensating for translation",
        "sequence is worth evaluating as motion before adding more historical hypotheses",
    ]
    payload = {
        "benchmark": "phase9_water_shimmer_v1",
        "hypothesis": (
            "translated sparse perforation/streak matte through a moving bump-mapped "
            "rough-dielectric wave-glass proxy"
        ),
        "checks": checks,
        "diagnostics": {
            "authored_step_x_px": STEP_X_PX,
            "recovered_adjacent_x_shifts_px": recovered_shifts,
            "adjacent_frame_correlation": adjacent_correlation,
            "sparkle_density_fraction": density,
            "translation_compensated_intensity_cv": aligned_variation,
            "translation_compensated_state_change_fraction": state_change_fraction,
            "print_timing": {
                "name": timing.light.name,
                "exposure": timing.light.exposure,
                "cmy_cc": timing.light.cmy_cc,
                "view": "K75P adapted explicitly to D65",
            },
        },
        "human_review": review,
        "frames": [
            {
                "frame": index,
                "scene_hash": result.spec.content_hash(),
                "scene": result.spec.manifest_dict(),
                "seed": result.seed,
            }
            for index, result in enumerate(results)
        ],
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics_path = directory / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    index = directory / "index.svg"
    _contact_sheet(index, panels, review)
    player = directory / "player.html"
    _write_player(player)
    if not all(checks.values()):
        raise AssertionError(
            f"water-shimmer checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return WaterShimmerResult(directory, index, player, metrics_path, checks)
