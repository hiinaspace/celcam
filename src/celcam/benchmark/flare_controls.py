"""Canonical solar-source artistic flare controls for p18-02."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from celcam.benchmark.ghost_ranking import build_canonical_flare_source
from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.benchmark.static_shimmer import _layers, _scene
from celcam.bloom import BloomSettings, eevee_bloom
from celcam.film import load_vision3_500t
from celcam.glare import blender_ghost_glare, horizontal_streak
from celcam.imageio import SpectralImage, write_exr
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.render import render

BLENDER_REVISION = "2d5132b6664534fb098c8d131bfaf81e002be974"


@dataclass(frozen=True)
class FlareControlsResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def _display(image: np.ndarray) -> np.ndarray:
    positive = np.maximum(image, 0.0)
    luminance = positive @ np.array([0.2126, 0.7152, 0.0722])
    mapped = luminance / (1.0 + luminance)
    return positive * (mapped / np.maximum(luminance, 1e-30))[..., None]


def run_flare_controls(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 8192,
    seed: int = 227,
) -> FlareControlsResult:
    directory = out_dir or RUN_ROOT / new_run_id("flare-controls")
    directory.mkdir(parents=True, exist_ok=True)
    source = build_canonical_flare_source(resolution)
    source_path = write_exr(
        SpectralImage(source.astype(np.float32), ("R", "G", "B")),
        directory / "source_canonical_sun.exr",
    )
    stock = load_vision3_500t()
    spec = _scene(
        source_path,
        stock.bands(),
        size=resolution,
        spp=spp,
        focus_offset_mm=0.0,
        seed=seed,
    )
    rendered = render(spec)
    direct = np.maximum(_layers(rendered), 0.0)
    hdr_scale = 16.0 / max(float(np.max(direct)), 1e-30)
    hdr = direct * hdr_scale
    ghosts = blender_ghost_glare(hdr, threshold=1.0, iterations=3, color_modulation=0.25)
    bloom = eevee_bloom(hdr, BloomSettings(threshold=1.0, knee=0.1, radius=6.5, intensity=0.05))
    streak = horizontal_streak(hdr, threshold=1.0, radius=resolution // 3, intensity=0.2)
    methods = {
        "direct_hdr": (np.zeros_like(hdr), hdr),
        "blender_ghosts": (ghosts.glare, ghosts.composite),
        "legacy_eevee_bloom": (bloom.bloom, bloom.composite),
        "horizontal_streak": (streak.glare, streak.composite),
    }
    composite_panels = []
    glare_arrays = []
    method_metrics = {}
    for name, (glare, composite) in methods.items():
        for suffix, value in (("glare", glare), ("composite", composite)):
            write_exr(
                SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                directory / f"{name}_{suffix}.exr",
            )
        composite_panels.append(
            (
                name.replace("_", " ").title(),
                _write_png(_display(composite), directory / f"{name}_composite.png"),
            )
        )
        if name != "direct_hdr":
            glare_arrays.append(glare)
        method_metrics[name] = {
            "glare_energy": float(np.sum(np.maximum(glare, 0.0))),
            "composite_energy": float(np.sum(np.maximum(composite, 0.0))),
            "glare_max": float(np.max(glare)),
            "nonzero_glare_fraction": float(np.mean(np.max(glare, axis=-1) > 0.0)),
        }
    index = directory / "index.svg"
    _contact_sheet(
        index,
        composite_panels,
        [
            "same focused direct HDR image; peak is +4 stops over threshold 1.0",
            "Blender Ghosts / legacy Eevee bloom / horizontal streak are artistic controls",
        ],
    )
    glare_scale = float(
        np.percentile(
            np.maximum(np.concatenate([value.reshape(-1, 3) for value in glare_arrays]), 0.0),
            99.5,
        )
    )
    glare_panels = []
    for name, (glare, _) in methods.items():
        if name == "direct_hdr":
            continue
        glare_panels.append(
            (
                f"{name.replace('_', ' ').title()} | glare only",
                _write_png(
                    _normalize_preview(glare, glare_scale),
                    directory / f"{name}_glare_fixed.png",
                ),
            )
        )
    glare_index = directory / "glare_only.svg"
    _contact_sheet(
        glare_index,
        glare_panels,
        ["one fixed glare-only scale across all three controls"],
    )
    checks = {
        "direct_hdr_peak_is_declared": abs(float(np.max(hdr)) - 16.0) < 1e-10,
        "all_controls_share_exact_direct_input": all(
            np.array_equal(composite, hdr + glare) for glare, composite in methods.values()
        ),
        "all_controls_trigger": all(
            metrics["glare_energy"] > 0
            for name, metrics in method_metrics.items()
            if name != "direct_hdr"
        ),
        "all_outputs_are_finite": all(
            np.all(np.isfinite(value)) for pair in methods.values() for value in pair
        ),
    }
    payload = {
        "benchmark": "phase18_canonical_sun_artistic_controls_v1",
        "source": {
            "direct_scene": spec.manifest_dict(),
            "seed": rendered.seed,
            "spp": spp,
            "hdr_scale": hdr_scale,
            "peak_relative_to_threshold_stops": 4.0,
        },
        "blender_current_ghosts": {
            "revision": BLENDER_REVISION,
            "source": "source/blender/nodes/composite/nodes/node_composite_glare.cc",
            "settings": {"threshold": 1.0, "iterations": 3, "color_modulation": 0.25},
            "port_difference": (
                "unsmoothed threshold extraction; ghost geometry is source-faithful"
            ),
        },
        "legacy_eevee_bloom": {
            "settings": {"threshold": 1.0, "knee": 0.1, "radius": 6.5, "intensity": 0.05}
        },
        "horizontal_streak": {
            "classification": "explicit artistic convolution; not historical or physical optics"
        },
        "method_metrics": method_metrics,
        "glare_only_fixed_scale": glare_scale,
        "glare_only_sheet": str(glare_index),
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"flare-controls checks failed: {failed}")
    return FlareControlsResult(directory, index, metrics, checks)
