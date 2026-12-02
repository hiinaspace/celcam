"""Phase 17 synthetic paint-surface sensitivity envelope."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from celcam.benchmark.ordinary_rostrum import (
    CHART_REGIONS,
    _image_region,
    _layers,
    _preview,
    _scene,
    build_chart,
)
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
from celcam.materials import PaintSurfaceProxy
from celcam.optics.film_format import LEGACY_10UM_PITCH
from celcam.render import RenderResult, render
from celcam.scene.artwork import write_artwork_png
from celcam.scene.spec import SceneSpec


@dataclass(frozen=True)
class PaintSurfaceEnvelopeResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


SURFACES = (
    PaintSurfaceProxy("lambertian", "lambertian"),
    PaintSurfaceProxy("smooth_coated", "smooth_coated"),
    PaintSurfaceProxy("rough_coated_0_03", "rough_coated", roughness_alpha=0.03),
    PaintSurfaceProxy("rough_coated_0_12", "rough_coated", roughness_alpha=0.12),
    PaintSurfaceProxy("rough_coated_0_35_upper", "rough_coated", roughness_alpha=0.35),
)


def _material_sheet(path: Path, rows: list[tuple[str, list[tuple[str, Path]]]]) -> None:
    cell_w, cell_h = 260, 250
    width, height = len(SURFACES) * cell_w, len(rows) * cell_h + 70
    items: list[str] = []
    for row_index, (row_label, panels) in enumerate(rows):
        y = row_index * cell_h
        for column, (label, image_path) in enumerate(panels):
            x = column * cell_w
            items.append(
                f'<text x="{x + 8}" y="{y + 20}" class="label">'
                f"{escape(row_label)} | {escape(label)}</text>"
            )
            items.append(
                f'<image href="{escape(image_path.name)}" x="{x + 8}" y="{y + 30}" '
                'width="244" height="210" preserveAspectRatio="xMidYMid meet"/>'
            )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
 viewBox="0 0 {width} {height}">
<style>.label{{font:13px sans-serif;fill:#eee}}</style>
<rect width="100%" height="100%" fill="#222"/>{"".join(items)}
<text x="8" y="{len(rows) * cell_h + 30}" class="label">
HUMAN REVIEW — fixed endpoint scale; signed-delta gray is unchanged</text>
</svg>'''
    path.write_text(svg + "\n", encoding="utf-8")


def _print_endpoints(exposure: np.ndarray) -> dict[str, np.ndarray]:
    negative_stock = load_vision3_500t()
    negative = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
    ).process_exposure(exposure)
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    printed = PrintPipeline(print_stock, timing.light).process(negative)
    return {
        "k75p": scan_spectral_density(
            printed.spectral_density,
            printed.wavelengths_nm,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        ).linear_srgb,
        "d65": scan_spectral_density(
            printed.spectral_density,
            printed.wavelengths_nm,
            endpoint="d65_scan",
            chromatic_adaptation=False,
        ).linear_srgb,
    }


def run_paint_surface_envelope(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 1024,
    seed: int = 41,
    render_fn: Callable[[SceneSpec, int | None], RenderResult] | None = None,
) -> PaintSurfaceEnvelopeResult:
    if resolution < 128 or spp < 4:
        raise ValueError("paint-surface envelope requires resolution >=128 and spp >=4")
    directory = out_dir or RUN_ROOT / new_run_id("paint-surface-envelope")
    directory.mkdir(parents=True, exist_ok=True)
    paint, first_mask, second_mask = build_chart(resolution)
    paint_path = write_artwork_png(paint, directory / "00_paint_bitmap.png")
    mask_path = write_artwork_png(
        np.repeat(first_mask[..., None], 3, axis=-1), directory / "01_foreground_mask.png"
    )
    second_path = write_artwork_png(
        np.repeat(second_mask[..., None], 3, axis=-1), directory / "02_second_mask.png"
    )
    stock = load_vision3_500t()
    do_render = render if render_fn is None else render_fn

    def render_surface(
        surface: PaintSurfaceProxy, sample_count: int, sample_seed: int
    ) -> np.ndarray:
        spec = _scene(
            paint_path,
            mask_path,
            second_path,
            stock.bands(),
            size=resolution,
            spp=sample_count,
            paint_surface=surface,
        )
        return _layers(do_render(spec, sample_seed))

    baseline = render_surface(SURFACES[0], spp, seed)
    quarter = render_surface(SURFACES[0], max(1, spp // 4), seed + 1000)
    meter = _image_region(resolution, CHART_REGIONS["neutral_18"], inset=0.15)
    measured_layers = np.mean(baseline[meter], axis=0)
    target_layers = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    shutter = float(
        np.exp(np.mean(np.log(target_layers) - np.log(np.maximum(measured_layers, 1e-30))))
    )
    raw = {SURFACES[0].name: baseline}
    for index, surface in enumerate(SURFACES[1:], start=1):
        raw[surface.name] = render_surface(surface, spp, seed + index)
    endpoints = {name: _print_endpoints(image * shutter) for name, image in raw.items()}
    noise_rms = float(np.sqrt(np.mean((baseline - quarter) ** 2)))
    delta_rms = {
        name: float(np.sqrt(np.mean((image - baseline) ** 2))) for name, image in raw.items()
    }
    resolved = {name: value > 3.0 * noise_rms for name, value in delta_rms.items()}
    resolved[SURFACES[0].name] = True

    fixed_scales = {
        endpoint: float(
            np.percentile(
                np.maximum(
                    np.concatenate(
                        [endpoints[s.name][endpoint].reshape(-1, 3) for s in SURFACES]
                    ),
                    0.0,
                ),
                99.5,
            )
        )
        for endpoint in ("k75p", "d65")
    }
    output_paths: list[str] = []
    metrics_by_surface: dict[str, dict[str, object]] = {}
    baseline_endpoints = endpoints[SURFACES[0].name]
    delta_scales = {
        endpoint: max(
            float(
                np.percentile(
                    np.abs(endpoints[s.name][endpoint] - baseline_endpoints[endpoint]), 99.5
                )
            )
            for s in SURFACES[1:]
        )
        for endpoint in ("k75p", "d65")
    }
    sheet_rows: dict[str, dict[str, list[tuple[str, Path]]]] = {
        endpoint: {"final": [], "delta": []} for endpoint in ("k75p", "d65")
    }
    for surface in SURFACES:
        name = surface.name
        k75p = endpoints[name]["k75p"]
        for endpoint in ("k75p", "d65"):
            value = endpoints[name][endpoint]
            final_png = _preview(
                value,
                directory / f"{name}_{endpoint}.png",
                scale=fixed_scales[endpoint],
            )
            signed_delta = value - baseline_endpoints[endpoint]
            delta_png = _preview(
                0.5 + 0.5 * signed_delta / max(delta_scales[endpoint], 1e-30),
                directory / f"{name}_{endpoint}_delta.png",
                scale=1.0,
            )
            sheet_rows[endpoint]["final"].append((name, final_png))
            sheet_rows[endpoint]["delta"].append((name, delta_png))
            path = write_exr(
                SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                directory / f"{name}_{endpoint}.exr",
            )
            output_paths.append(str(path))
        patch = k75p[meter]
        mean = np.mean(patch, axis=0)
        metrics_by_surface[name] = {
            "proxy": asdict(surface),
            "raw_delta_rms": delta_rms[name],
            "resolved_above_3x_baseline_full_quarter_rms": resolved[name],
            "neutral_18_mean_k75p_rgb": mean.tolist(),
            "neutral_18_coefficient_of_variation": float(
                np.std(np.mean(patch, axis=-1)) / max(float(np.mean(patch)), 1e-30)
            ),
            "k75p_p99_9": float(np.percentile(k75p, 99.9)),
            "k75p_clipped_fraction_at_fixed_scale": float(
                np.mean(np.max(k75p, axis=-1) > fixed_scales["k75p"])
            ),
        }
    index = directory / "index.svg"
    d65_index = directory / "d65.svg"
    _material_sheet(
        index,
        [
            ("K75P final", sheet_rows["k75p"]["final"]),
            ("signed delta", sheet_rows["k75p"]["delta"]),
        ],
    )
    _material_sheet(
        d65_index,
        [
            ("D65 final", sheet_rows["d65"]["final"]),
            ("signed delta", sheet_rows["d65"]["delta"]),
        ],
    )
    checks = {
        "default_is_lambertian": SURFACES[0].family == "lambertian",
        "one_fixed_camera_shutter": shutter > 0.0,
        "one_fixed_endpoint_scale": all(value > 0 for value in fixed_scales.values()),
        "all_outputs_finite": all(
            np.all(np.isfinite(value))
            for result in endpoints.values()
            for value in result.values()
        ),
        "at_least_one_coated_effect_resolved": any(resolved[s.name] for s in SURFACES[1:]),
    }
    payload = {
        "benchmark": "phase17_synthetic_paint_surface_envelope_v1",
        "checks": checks,
        "fixed_controls": {
            "camera_shutter": shutter,
            "printer_timing": "unchanged p14-05 internal K75P proxy",
            "endpoint_scales": fixed_scales,
            "delta_scales": delta_scales,
            "resolution": resolution,
            "full_spp": spp,
            "quarter_spp": max(1, spp // 4),
            "full_seed": seed,
            "quarter_seed": seed + 1000,
        },
        "convergence": {
            "lambertian_full_vs_independent_quarter_raw_rms": noise_rms,
            "resolved_threshold_3x_rms": 3.0 * noise_rms,
        },
        "surfaces": metrics_by_surface,
        "lossless_outputs": output_paths,
        "review_sheets": {"k75p": str(index), "d65": str(d65_index)},
        "claim": "synthetic coated-diffuse sensitivity only; not measured animation paint",
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        raise AssertionError(
            f"paint-surface checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return PaintSurfaceEnvelopeResult(directory, index, metrics, checks)
