"""Phase 15 one-factor-at-a-time synthetic rostrum sensitivity study."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np

from celcam.benchmark.ordinary_rostrum import (
    CHART_REGIONS,
    EDGE_REGIONS,
    _estimate_mtf50,
    _image_region,
    _layers,
    _preview,
    _scene,
    _shadow_spread,
    _xy_from_xyz,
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
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.film_format import LEGACY_10UM_PITCH
from celcam.render import RenderResult, render
from celcam.scene.artwork import write_artwork_png
from celcam.scene.spec import SceneSpec

DEFAULT_RESOLUTION = 256
DEFAULT_SPP = 512
GHOST_PATH = (6, 9)


@dataclass(frozen=True)
class EnvelopeCase:
    name: str
    family: str
    value: str
    rationale: str
    scene: dict[str, Any]
    ghost: bool = False


CASES = (
    EnvelopeCase("nominal", "control", "accepted p14-03", "fixed reference", {}),
    EnvelopeCase(
        "lamp_2800k",
        "lamp_temperature",
        "2800 K",
        "broad tungsten-like bracket",
        {"lamp_temperature_k": 2800.0},
    ),
    EnvelopeCase(
        "lamp_3600k",
        "lamp_temperature",
        "3600 K",
        "broad tungsten-like bracket",
        {"lamp_temperature_k": 3600.0},
    ),
    EnvelopeCase(
        "lamp_angle_25deg",
        "lamp_angle",
        "25 deg",
        "geometry sensitivity bracket",
        {"lamp_angle_deg": 25.0},
    ),
    EnvelopeCase(
        "lamp_angle_45deg",
        "lamp_angle",
        "45 deg",
        "geometry sensitivity bracket",
        {"lamp_angle_deg": 45.0},
    ),
    EnvelopeCase(
        "lamp_extent_0p67",
        "emitter_extent",
        "0.67 x linear",
        "penumbra sensitivity bracket",
        {"lamp_extent_scale": 0.67},
    ),
    EnvelopeCase(
        "lamp_extent_1p33",
        "emitter_extent",
        "1.33 x linear",
        "penumbra sensitivity bracket",
        {"lamp_extent_scale": 1.33},
    ),
    EnvelopeCase(
        "right_lamp_0p70_extent",
        "illumination_imbalance",
        "right emitter width 0.70 x",
        "declared scene-light imbalance",
        {"right_lamp_extent_scale": 0.70},
    ),
    EnvelopeCase(
        "one_carrier",
        "carrier_count",
        "second partial carrier absent",
        "supported carrier-count bracket",
        {"include_second_cel": False},
    ),
    EnvelopeCase(
        "carrier_spacing_3mm",
        "carrier_spacing",
        "3 mm inter-layer",
        "supported spacing bracket",
        {"second_cel_z_m": 0.009},
    ),
    EnvelopeCase(
        "carrier_spacing_9mm",
        "carrier_spacing",
        "9 mm inter-layer",
        "supported spacing bracket",
        {"second_cel_z_m": 0.015},
    ),
    EnvelopeCase(
        "aperture_12mm",
        "aperture",
        "12 mm stop diameter",
        "within modeled 17.1 mm prescription stop",
        {"aperture_diameter_mm": 12.0},
    ),
    EnvelopeCase(
        "focus_minus0p5mm",
        "focus",
        "-0.5 mm film offset",
        "validated compound-sensor focus control",
        {"focus_offset_mm": -0.5},
    ),
    EnvelopeCase(
        "focus_plus0p5mm",
        "focus",
        "+0.5 mm film offset",
        "validated compound-sensor focus control",
        {"focus_offset_mm": 0.5},
    ),
    EnvelopeCase(
        "ghost_g06_09",
        "ghost_flare",
        "direct + named G06-G09",
        "validated named low-order path",
        {},
        True,
    ),
)


@dataclass(frozen=True)
class RostrumEnvelopeResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def _envelope_contact_sheet(directory: Path, path: Path) -> None:
    """Write an endpoint-column sheet with an explicit reference per family."""
    families: list[tuple[str, list[EnvelopeCase]]] = []
    for case in CASES[1:]:
        if not families or families[-1][0] != case.family:
            families.append((case.family, []))
        families[-1][1].append(case)

    label_w, image_w, row_h = 230, 300, 330
    width = label_w + 2 * image_w
    heading_h, top_h, review_h = 44, 76, 90
    content_h = sum(heading_h + row_h * (1 + len(cases)) for _, cases in families)
    height = top_h + content_h + review_h
    items = [
        '<text x="12" y="28" class="title">Phase 15 synthetic rostrum envelope</text>',
        f'<text x="{label_w + image_w / 2}" y="62" class="column">K75P fixed</text>',
        f'<text x="{label_w + 1.5 * image_w}" y="62" class="column">D65 fixed</text>',
    ]
    y = top_h
    for family, cases in families:
        title = family.replace("_", " ").title()
        items.append(f'<rect x="0" y="{y}" width="{width}" height="{heading_h}" class="bar"/>')
        items.append(f'<text x="12" y="{y + 29}" class="family">{escape(title)}</text>')
        y += heading_h
        for case in (CASES[0], *cases):
            reference = case.name == "nominal"
            label = "REFERENCE — nominal" if reference else f"CASE — {case.name}"
            items.append(f'<rect x="0" y="{y}" width="{width}" height="{row_h}" class="row"/>')
            items.append(f'<text x="12" y="{y + 30}" class="case">{escape(label)}</text>')
            items.append(
                f'<text x="12" y="{y + 54}" class="detail">{escape(case.value)}</text>'
            )
            if not reference:
                items.append(
                    f'<text x="12" y="{y + 78}" class="detail">{escape(case.rationale)}</text>'
                )
            for column, endpoint in enumerate(("k75p", "d65")):
                image_path = directory / f"{case.name}_{endpoint}_fixed.png"
                image_x = label_w + column * image_w + 10
                items.append(
                    f'<image href="{escape(image_path.name)}" x="{image_x}" y="{y + 10}" '
                    'width="280" height="300" preserveAspectRatio="xMidYMid meet"/>'
                )
            y += row_h
    items.append(
        f'<text x="12" y="{y + 32}" class="review">HUMAN REVIEW — compare each CASE only '
        "to the REFERENCE immediately above it, within the same endpoint column.</text>"
    )
    items.append(
        f'<text x="12" y="{y + 58}" class="detail">Transforms are fixed per endpoint; '
        "ranges are model sensitivity brackets, not historical tolerances.</text>"
    )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
 viewBox="0 0 {width} {height}"><style>
.title{{font:bold 22px sans-serif;fill:#fff}}
.column{{font:bold 18px sans-serif;fill:#fff;text-anchor:middle}}
.family{{font:bold 18px sans-serif;fill:#fff}} .case{{font:bold 15px sans-serif;fill:#eee}}
.detail{{font:13px sans-serif;fill:#bbb}} .review{{font:bold 14px sans-serif;fill:#eee}}
.bar{{fill:#3b4652}} .row{{fill:#222;stroke:#444;stroke-width:1}}
</style><rect width="100%" height="100%" fill="#181818"/>{"".join(items)}</svg>'''
    path.write_text(svg + "\n", encoding="utf-8")


def _case_metrics(
    raw: np.ndarray,
    negative_density: np.ndarray,
    displays: dict[str, Any],
    resolution: int,
) -> dict[str, Any]:
    meter = _image_region(resolution, CHART_REGIONS["neutral_18"], inset=0.15)
    yy, xx = np.indices((resolution, resolution))
    radius = np.hypot(xx - (resolution - 1) / 2, yy - (resolution - 1) / 2)
    center = radius < 0.15 * resolution
    edge = radius > 0.50 * resolution
    left = xx < 0.35 * resolution
    right = xx > 0.65 * resolution
    raw_y = np.sum(raw, axis=-1)
    result: dict[str, Any] = {
        "film_layer_exposure_18pct_mean": np.mean(raw[meter], axis=0).tolist(),
        "developed_negative_density_18pct_mean": np.mean(
            negative_density[meter], axis=0
        ).tolist(),
        "spatial_uniformity": {
            "edge_to_center_exposure_ratio": float(
                np.mean(raw_y[edge]) / np.mean(raw_y[center])
            ),
            "right_to_left_exposure_ratio": float(np.mean(raw_y[right]) / np.mean(raw_y[left])),
        },
        "carrier_two_region_layer_exposure_mean": np.mean(
            raw[_image_region(resolution, CHART_REGIONS["carrier_two"], inset=0.15)],
            axis=0,
        ).tolist(),
        "shadow_spread_px": {
            name: _shadow_spread(raw, _image_region(resolution, CHART_REGIONS[name]))
            for name in ("shadow_6mm", "shadow_12mm")
        },
    }
    for endpoint, display in displays.items():
        xyz = np.mean(display.xyz[meter], axis=0)
        result[endpoint] = {
            "mean_xyz_18pct": xyz.tolist(),
            "mean_xy_18pct": _xy_from_xyz(xyz).tolist(),
            "mean_luminance_y_18pct": float(xyz[1]),
            "edge_mtf50_cycles_per_pixel": {
                f"field_{i}": _estimate_mtf50(
                    display.linear_srgb, _image_region(resolution, region)
                )
                for i, region in enumerate(EDGE_REGIONS)
            },
        }
    return result


def run_rostrum_envelope(
    out_dir: Path | None = None,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    spp: int = DEFAULT_SPP,
    seed: int = 23,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> RostrumEnvelopeResult:
    """Render the declared OFAT envelope with fixed camera/printer/display controls."""
    directory = out_dir or RUN_ROOT / new_run_id("rostrum-envelope")
    directory.mkdir(parents=True, exist_ok=True)
    paint, first, second = build_chart(resolution)
    paint_path = write_artwork_png(paint, directory / "paint.png")
    first_path = write_artwork_png(
        np.repeat(first[..., None], 3, axis=-1), directory / "foreground_mask.png"
    )
    second_path = write_artwork_png(
        np.repeat(second[..., None], 3, axis=-1), directory / "second_mask.png"
    )
    negative_stock, print_stock = load_vision3_500t(), load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    do_render = render if render_fn is None else render_fn

    specs: dict[str, SceneSpec] = {}
    raw_cases: dict[str, np.ndarray] = {}
    ghost_plate: np.ndarray | None = None
    render_records: list[dict[str, Any]] = []
    for case in CASES:
        direct_spec = _scene(
            paint_path,
            first_path,
            second_path,
            negative_stock.bands(),
            size=resolution,
            spp=spp,
            **case.scene,
        )
        direct_spec = direct_spec.model_copy(
            update={"name": f"envelope_{case.name}", "seed": seed}
        )
        direct_result = do_render(direct_spec)
        raw = _layers(direct_result)
        render_records.append(
            {
                "case": case.name,
                "path": "direct",
                "seed": direct_result.seed,
                "seconds": direct_result.seconds,
                "scene_hash": direct_spec.content_hash(),
            }
        )
        if case.ghost:
            ghost_spec = _scene(
                paint_path,
                first_path,
                second_path,
                negative_stock.bands(),
                size=resolution,
                spp=spp,
                ghost_path=GHOST_PATH,
                **case.scene,
            )
            ghost_spec = ghost_spec.model_copy(
                update={"name": f"envelope_{case.name}_ghost", "seed": seed}
            )
            ghost_result = do_render(ghost_spec)
            ghost_plate = _layers(ghost_result)
            raw = raw + ghost_plate
            specs[f"{case.name}_ghost"] = ghost_spec
            render_records.append(
                {
                    "case": case.name,
                    "path": "G06-G09",
                    "seed": ghost_result.seed,
                    "seconds": ghost_result.seconds,
                    "scene_hash": ghost_spec.content_hash(),
                }
            )
        specs[case.name] = direct_spec
        raw_cases[case.name] = raw

    meter = _image_region(resolution, CHART_REGIONS["neutral_18"], inset=0.15)
    nominal_meter = np.mean(raw_cases["nominal"][meter], axis=0)
    convergence_spec = specs["nominal"].model_copy(
        update={"name": "envelope_nominal_convergence", "seed": seed + 1}
    )
    convergence_result = do_render(convergence_spec)
    convergence_raw = _layers(convergence_result)
    convergence_meter = np.mean(convergence_raw[meter], axis=0)
    convergence_relative_bound = float(
        np.max(
            np.abs(convergence_meter - nominal_meter) / np.maximum(np.abs(nominal_meter), 1e-30)
        )
    )
    render_records.append(
        {
            "case": "nominal",
            "path": "independent convergence replicate",
            "seed": convergence_result.seed,
            "seconds": convergence_result.seconds,
            "scene_hash": convergence_spec.content_hash(),
        }
    )
    low_spp = max(1, spp // 4)
    low_spec = specs["nominal"].model_copy(
        update={
            "name": "envelope_nominal_low_spp",
            "seed": seed + 2,
            "sampler": specs["nominal"].sampler.model_copy(update={"sample_count": low_spp}),
        }
    )
    low_result = do_render(low_spec)
    low_raw = _layers(low_result)
    low_meter = np.mean(low_raw[meter], axis=0)
    low_relative_difference = float(
        np.max(np.abs(low_meter - nominal_meter) / np.maximum(np.abs(nominal_meter), 1e-30))
    )
    render_records.append(
        {
            "case": "nominal",
            "path": "low-SPP convergence level",
            "seed": low_result.seed,
            "spp": low_spp,
            "seconds": low_result.seconds,
            "scene_hash": low_spec.content_hash(),
        }
    )
    target = 10.0 ** invert_profile_midscale_neutral(negative_stock).layer_log_exposure
    shutter_scale = float(
        np.exp(np.mean(np.log(target) - np.log(np.maximum(nominal_meter, 1e-30))))
    )
    endpoints: dict[str, dict[str, Any]] = {}
    case_metrics: dict[str, dict[str, Any]] = {}
    for case in CASES:
        exposure = raw_cases[case.name] * shutter_scale
        negative = NegativePipeline(
            negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
        ).process_exposure(exposure)
        printed = PrintPipeline(print_stock, timing.light).process(negative)
        displays = {
            "k75p": scan_spectral_density(
                printed.spectral_density,
                printed.wavelengths_nm,
                endpoint="k75p_projector",
                chromatic_adaptation=True,
            ),
            "d65": scan_spectral_density(
                printed.spectral_density,
                printed.wavelengths_nm,
                endpoint="d65_scan",
                chromatic_adaptation=False,
            ),
        }
        endpoints[case.name] = displays
        case_metrics[case.name] = _case_metrics(
            exposure, negative.spectral_density, displays, resolution
        )

    convergence_exposure = convergence_raw * shutter_scale
    convergence_negative = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
    ).process_exposure(convergence_exposure)
    convergence_print = PrintPipeline(print_stock, timing.light).process(convergence_negative)
    convergence_displays = {
        "k75p": scan_spectral_density(
            convergence_print.spectral_density,
            convergence_print.wavelengths_nm,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        ),
        "d65": scan_spectral_density(
            convergence_print.spectral_density,
            convergence_print.wavelengths_nm,
            endpoint="d65_scan",
            chromatic_adaptation=False,
        ),
    }
    convergence_metrics = _case_metrics(
        convergence_exposure,
        convergence_negative.spectral_density,
        convergence_displays,
        resolution,
    )

    scales = {
        endpoint: float(
            np.percentile(np.maximum(endpoints["nominal"][endpoint].linear_srgb, 0), 99.5)
        )
        for endpoint in ("k75p", "d65")
    }
    for case in CASES:
        for endpoint in ("k75p", "d65"):
            rgb = endpoints[case.name][endpoint].linear_srgb
            case_metrics[case.name][endpoint]["preview_clipped_channel_fraction"] = float(
                np.mean(rgb > scales[endpoint])
            )
    for case in CASES:
        for endpoint in ("k75p", "d65"):
            _preview(
                endpoints[case.name][endpoint].linear_srgb,
                directory / f"{case.name}_{endpoint}_fixed.png",
                scale=scales[endpoint],
            )

    nominal = case_metrics["nominal"]
    uniformity_bound = abs(
        convergence_metrics["spatial_uniformity"]["right_to_left_exposure_ratio"]
        - nominal["spatial_uniformity"]["right_to_left_exposure_ratio"]
    )
    shadow_bound = max(
        abs(convergence_metrics["shadow_spread_px"][name] - nominal["shadow_spread_px"][name])
        for name in ("shadow_6mm", "shadow_12mm")
    )
    nominal_mtf = float(np.mean(list(nominal["k75p"]["edge_mtf50_cycles_per_pixel"].values())))
    convergence_mtf = float(
        np.mean(list(convergence_metrics["k75p"]["edge_mtf50_cycles_per_pixel"].values()))
    )
    mtf_bound = abs(convergence_mtf - nominal_mtf)
    carrier_relative_bound = abs(
        np.mean(convergence_metrics["carrier_two_region_layer_exposure_mean"])
        / np.mean(nominal["carrier_two_region_layer_exposure_mean"])
        - 1.0
    )
    global_energy_relative_bound = abs(
        float(np.sum(convergence_raw) / np.sum(raw_cases["nominal"]) - 1.0)
    )
    consequences: dict[str, float] = {}
    for case in CASES[1:]:
        metric = case_metrics[case.name]
        lum = abs(
            np.log2(
                max(metric["k75p"]["mean_luminance_y_18pct"], 1e-30)
                / max(nominal["k75p"]["mean_luminance_y_18pct"], 1e-30)
            )
        )
        xy = float(
            np.linalg.norm(
                np.array(metric["k75p"]["mean_xy_18pct"])
                - np.array(nominal["k75p"]["mean_xy_18pct"])
            )
        )
        uniform = abs(
            metric["spatial_uniformity"]["right_to_left_exposure_ratio"]
            - nominal["spatial_uniformity"]["right_to_left_exposure_ratio"]
        )
        mtf = abs(
            np.mean(list(metric["k75p"]["edge_mtf50_cycles_per_pixel"].values()))
            - np.mean(list(nominal["k75p"]["edge_mtf50_cycles_per_pixel"].values()))
        )
        consequences[case.name] = float(max(lum, 10 * xy, uniform, mtf))
    convergence_lum = abs(
        np.log2(
            max(convergence_metrics["k75p"]["mean_luminance_y_18pct"], 1e-30)
            / max(nominal["k75p"]["mean_luminance_y_18pct"], 1e-30)
        )
    )
    convergence_xy = float(
        np.linalg.norm(
            np.array(convergence_metrics["k75p"]["mean_xy_18pct"])
            - np.array(nominal["k75p"]["mean_xy_18pct"])
        )
    )
    consequence_noise_bound = float(
        max(convergence_lum, 10 * convergence_xy, uniformity_bound, mtf_bound)
    )
    assert ghost_plate is not None
    ghost_energy_ratio = float(np.sum(ghost_plate) / np.sum(raw_cases["nominal"]))
    ghost_resolved = ghost_energy_ratio > 3.0 * global_energy_relative_bound
    rankable = {
        name: score
        for name, score in consequences.items()
        if score > 3.0 * consequence_noise_bound and (name != "ghost_g06_09" or ghost_resolved)
    }
    ranking = sorted(rankable, key=lambda name: rankable[name], reverse=True)
    family_best: dict[str, tuple[str, float]] = {}
    for name in ranking:
        family = next(case.family for case in CASES if case.name == name)
        if family not in family_best:
            family_best[family] = (name, rankable[name])
    family_ranking = sorted(
        family_best, key=lambda family: family_best[family][1], reverse=True
    )
    spacing_effect = abs(
        case_metrics["carrier_spacing_3mm"]["shadow_spread_px"]["shadow_6mm"]
        - case_metrics["carrier_spacing_9mm"]["shadow_spread_px"]["shadow_6mm"]
    )
    focus_effect = max(
        abs(
            np.mean(list(case_metrics[name]["k75p"]["edge_mtf50_cycles_per_pixel"].values()))
            - nominal_mtf
        )
        for name in ("focus_minus0p5mm", "focus_plus0p5mm")
    )
    checks = {
        "temperature_changes_layer_chromaticity": float(
            np.max(
                np.abs(
                    np.array(case_metrics["lamp_2800k"]["film_layer_exposure_18pct_mean"])
                    / np.array(case_metrics["lamp_3600k"]["film_layer_exposure_18pct_mean"])
                    - 1.0
                )
            )
        )
        > 3.0 * convergence_relative_bound,
        "declared_imbalance_moves_right_left_ratio": abs(
            case_metrics["right_lamp_0p70_extent"]["spatial_uniformity"][
                "right_to_left_exposure_ratio"
            ]
            - nominal["spatial_uniformity"]["right_to_left_exposure_ratio"]
        )
        > 3.0 * uniformity_bound,
        "carrier_count_changes_clear_region_energy": abs(
            np.mean(case_metrics["one_carrier"]["carrier_two_region_layer_exposure_mean"])
            / np.mean(nominal["carrier_two_region_layer_exposure_mean"])
            - 1.0
        )
        > 3.0 * carrier_relative_bound,
        "carrier_spacing_effect_is_classified": np.isfinite(spacing_effect),
        "narrow_aperture_reduces_energy": (
            1.0
            - np.mean(case_metrics["aperture_12mm"]["film_layer_exposure_18pct_mean"])
            / np.mean(nominal["film_layer_exposure_18pct_mean"])
        )
        > 3.0 * convergence_relative_bound,
        "focus_effect_is_classified": np.isfinite(focus_effect),
        "named_ghost_plate_is_finite_and_subordinate": bool(
            np.all(np.isfinite(ghost_plate)) and abs(ghost_energy_ratio) < 0.1
        ),
        "all_outputs_finite": all(
            np.all(np.isfinite(display[endpoint].linear_srgb))
            for display in endpoints.values()
            for endpoint in ("k75p", "d65")
        ),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    acquisition = {
        "lamp_temperature": "identified stand lamp SPD and regulated voltage",
        "lamp_angle": "lamp reflector baffle and artwork-plane geometry",
        "emitter_extent": "lamp reflector baffle and artwork-plane geometry",
        "illumination_imbalance": "artwork-plane lux and chromaticity grid",
        "carrier_count": "identified carrier stack and gauge",
        "carrier_spacing": "identified carrier stack spacing",
        "aperture": "identified lens effective T-stop",
        "focus": "identified lens focus and image-plane measurement",
        "ghost_flare": "identified lens veiling-glare and point-source ghost measurement",
    }
    payload = {
        "benchmark": "phase15_1_synthetic_rostrum_operational_envelope",
        "label": "synthetic material / model parameter study; not historical tolerances",
        "fixed_controls": {
            "camera": "p14-03 certified profile-neutral scalar from nominal only",
            "printer": "p14-05 internal K75P-neutral proxy; no case retiming",
            "endpoint_preview_scales": scales,
        },
        "renderer": {
            "resolution": resolution,
            "spp": spp,
            "seed": seed,
            "variant": environment_provenance().get("mitsuba_variant"),
        },
        "cases": [
            {
                "name": c.name,
                "family": c.family,
                "value": c.value,
                "rationale": c.rationale,
                "scene_parameters": c.scene,
                "ghost_path": GHOST_PATH if c.ghost else None,
                "metrics": case_metrics[c.name],
            }
            for c in CASES
        ],
        "render_records": render_records,
        "checks": checks,
        "ghost_energy_ratio_vs_direct": ghost_energy_ratio,
        "convergence": {
            "method": "independent nominal seeds at the declared SPP",
            "seeds": [seed, seed + 1],
            "max_relative_18pct_layer_difference": convergence_relative_bound,
            "quarter_spp": low_spp,
            "quarter_spp_relative_18pct_layer_difference": low_relative_difference,
            "observed_difference_reduces_with_spp": bool(
                convergence_relative_bound < low_relative_difference
            ),
            "directional_effect_threshold": 3.0 * convergence_relative_bound,
            "uniformity_absolute_bound": uniformity_bound,
            "shadow_spread_px_bound": shadow_bound,
            "mean_mtf50_absolute_bound": mtf_bound,
            "carrier_region_relative_bound": carrier_relative_bound,
            "global_energy_relative_bound": global_energy_relative_bound,
            "consequence_score_noise_bound": consequence_noise_bound,
            "ranking_threshold": 3.0 * consequence_noise_bound,
            "ghost_effect_resolved_above_threshold": ghost_resolved,
            "interpretation": (
                "a non-positive or sub-threshold ghost estimate is unresolved and must "
                "not be ranked as a measured consequence"
            ),
        },
        "effect_resolution": {
            "carrier_spacing": {
                "effect_shadow_spread_px": spacing_effect,
                "resolved_above_3x_noise": bool(spacing_effect > 3.0 * shadow_bound),
            },
            "focus": {
                "effect_mean_mtf50": focus_effect,
                "resolved_above_3x_noise": bool(focus_effect > 3.0 * mtf_bound),
            },
            "ghost_flare": {
                "effect_energy_ratio": ghost_energy_ratio,
                "resolved_above_3x_noise": ghost_resolved,
            },
        },
        "consequence_ranking": [
            {
                "family": family,
                "strongest_resolved_case": family_best[family][0],
                "score": family_best[family][1],
                "future_acquisition": acquisition[family],
            }
            for family in family_ranking
        ],
        "scene_manifests": {name: spec.manifest_dict() for name, spec in specs.items()},
        "git": git_provenance(),
        "environment": environment_provenance(),
        "limitations": [
            "ranges are sensitivity brackets, not inferred historical tolerances",
            "generic smooth CTA and RGB-derived diffuse paint",
            "K75P and D65 are mathematical endpoints, not characterized viewing systems",
        ],
    }
    metrics_path = directory / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    index = directory / "index.svg"
    _envelope_contact_sheet(directory, index)
    if not all(checks.values()):
        raise AssertionError(
            f"rostrum-envelope checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return RostrumEnvelopeResult(directory, index, metrics_path, checks)
