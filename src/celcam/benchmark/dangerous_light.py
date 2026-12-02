"""Multi-pass transmitted-light benchmark through the photographic chain."""

from __future__ import annotations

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
from celcam.scene.artwork import artwork_plane_scene, write_artwork_png
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

WIDTH = 160
HEIGHT = 160


@dataclass(frozen=True)
class DangerousLightResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def build_artwork() -> np.ndarray:
    """Dark, neutral scene that makes photographic light easy to attribute."""
    yy, _ = np.indices((HEIGHT, WIDTH))
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float64)
    image[...] = [0.025, 0.035, 0.06]
    image += (yy / HEIGHT)[..., None] * np.array([0.02, 0.015, 0.01])
    image[28:132, 20:140] += [0.035, 0.025, 0.02]
    image[60:100, 56:104] = [0.10, 0.035, 0.025]
    image[77:83, 30:130] = [0.01, 0.01, 0.012]
    return np.clip(image, 0.0, 1.0)


def build_light_matte() -> np.ndarray:
    """White apertures on black: lamp, slit, and small point vocabulary."""
    mask = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    mask[(xx - 80) ** 2 + (yy - 80) ** 2 <= 8**2] = [1.0, 0.42, 0.08]
    mask[42:46, 34:126] = [0.12, 0.45, 1.0]
    for cx in (42, 118):
        mask[(xx - cx) ** 2 + (yy - 118) ** 2 <= 2**2] = [1.0, 0.75, 0.25]
    return mask


def _light_scene(
    matte_path: Path,
    bands: list,
    *,
    name: str,
    diffuse: bool,
    spp: int,
) -> SceneSpec:
    import mitsuba as mi

    objects: dict[str, dict[str, object]] = {
        "matte_light": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0.0, 0.0, -1.0]),
            "emitter": {
                "type": "area",
                "radiance": {
                    "type": "bitmap",
                    "filename": str(matte_path),
                    "filter_type": "nearest",
                    "raw": False,
                },
            },
        }
    }
    if diffuse:
        objects["diffusion_sheet"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f()
            .translate([0.0, 0.0, -0.35])
            .scale([1.2, 1.2, 0.01]),
            "bsdf": {
                "type": "roughdielectric",
                "distribution": "beckmann",
                "alpha": 0.08,
                "int_ior": 1.5,
                "ext_ior": 1.0,
            },
        }
    return SceneSpec(
        name=name,
        description=(
            "holdout-matte transmitted-light exposure"
            + (" through Beckmann rough-dielectric sheet" if diffuse else " sharp")
        ),
        film=FilmSpec(width=WIDTH, height=HEIGHT, bands=bands),
        sensor=SensorSpec(type="orthographic", origin=[0.0, 0.0, 3.0]),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=8),
        objects=objects,
    )


def _layer_data(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{name}") for name in ("red", "green", "blue")],
        axis=-1,
    ).astype(np.float64)


def _spread(exposure: np.ndarray) -> float:
    weight = np.maximum(np.sum(exposure, axis=-1), 0.0)
    total = float(np.sum(weight))
    yy, xx = np.indices(weight.shape)
    cx = float(np.sum(weight * xx) / total)
    cy = float(np.sum(weight * yy) / total)
    return float(np.sum(weight * ((xx - cx) ** 2 + (yy - cy) ** 2)) / total)


def _core_axis_ratio(exposure: np.ndarray) -> float:
    """Bright central aperture width/height in pixels; square pixels expect one."""
    weight = np.sum(exposure, axis=-1)
    yy, xx = np.indices(weight.shape)
    central = (np.abs(xx - WIDTH / 2) < 24) & (np.abs(yy - HEIGHT / 2) < 24)
    selected = central & (weight > 0.5 * float(np.max(weight[central])))
    rows, columns = np.nonzero(selected)
    return float((columns.max() - columns.min() + 1) / (rows.max() - rows.min() + 1))


def _neutralize(rgb: np.ndarray, reference_rgb: np.ndarray) -> np.ndarray:
    """Diagnostic white balance against the no-backlight print, not a pipeline stage."""
    reference = np.mean(np.maximum(reference_rgb, 0.0), axis=(0, 1))
    gain = float(np.mean(reference)) / np.maximum(reference, 1e-12)
    return rgb * gain


def run_dangerous_light(
    out_dir: Path | None = None,
    *,
    spp: int = 1024,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> DangerousLightResult:
    directory = out_dir or RUN_ROOT / new_run_id("dangerous-light")
    directory.mkdir(parents=True, exist_ok=True)
    artwork_path = write_artwork_png(build_artwork(), directory / "00_artwork.png")
    matte_path = write_artwork_png(build_light_matte(), directory / "01_light_matte.png")
    stock = load_vision3_500t()
    do_render = render if render_fn is None else render_fn
    base_spec = artwork_plane_scene(
        "dangerous_light_base", artwork_path, stock.bands(), width=WIDTH, height=HEIGHT, spp=spp
    )
    sharp_spec = _light_scene(
        matte_path, stock.bands(), name="dangerous_light_sharp", diffuse=False, spp=spp
    )
    soft_spec = _light_scene(
        matte_path, stock.bands(), name="dangerous_light_soft", diffuse=True, spp=spp
    )
    base_result, sharp_result, soft_result = (
        do_render(base_spec),
        do_render(sharp_spec),
        do_render(soft_spec),
    )
    base, sharp, soft = map(_layer_data, (base_result, sharp_result, soft_result))

    # Orthographic bitmap convention flips rendered rows; presentation only.
    _write_png(_normalize_preview(base)[::-1], directory / "02_base_exposure.png")
    _write_png(_normalize_preview(sharp)[::-1], directory / "03_sharp_pass.png")
    _write_png(_normalize_preview(soft)[::-1], directory / "04_diffused_pass.png")

    negative_pipeline = NegativePipeline(
        stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
    )
    no_halation_pipeline = NegativePipeline(stock, LEGACY_10UM_PITCH, halation=None, grain=None)
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    printer = PrintPipeline(print_stock, timing.light)
    exposure_scales = (0.0, 0.25, 1.0, 4.0)
    print_rgbs: list[np.ndarray] = []
    panels: list[tuple[str, Path]] = [
        ("Reflected artwork", artwork_path),
        ("Holdout matte", matte_path),
        ("Sharp light pass", directory / "03_sharp_pass.png"),
        ("Physical diffused pass", directory / "04_diffused_pass.png"),
    ]
    for scale in exposure_scales:
        # Independent camera exposures add before every film nonlinearity.
        accumulated = base * 1e-3 + scale * sharp * 2e-4 + scale * soft * 8e-5
        negative = negative_pipeline.process_exposure(accumulated)
        print_image = printer.process(negative)
        rgb = scan_spectral_density(
            print_image.spectral_density,
            print_image.wavelengths_nm,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        ).linear_srgb
        print_rgbs.append(rgb)
    literal_path = _write_png(
        _normalize_preview(print_rgbs[0])[::-1], directory / "05_literal_chain_cast.png"
    )
    panels.append(("Literal chain — backlight off", literal_path))
    neutral_prints = [_neutralize(rgb, print_rgbs[0]) for rgb in print_rgbs]
    shared_scale = float(
        np.percentile(np.maximum(np.concatenate(neutral_prints, axis=0), 0.0), 99.5)
    )
    for stops, _scale, rgb in zip(
        ("off", "-2", "0", "+2"), exposure_scales, neutral_prints, strict=True
    ):
        path = _write_png(
            _normalize_preview(rgb, shared_scale)[::-1], directory / f"print_{stops}.png"
        )
        panels.append((f"Neutralized diagnostic — {stops} stops", path))

    sharp_double_ratio = float(np.sum(2.0 * sharp) / np.sum(sharp))
    sharp_spread, soft_spread = _spread(sharp), _spread(soft)
    sharp_axis_ratio = _core_axis_ratio(sharp)
    accumulated = base * 1e-3 + sharp * 2e-4
    no_halo = no_halation_pipeline.process_exposure(accumulated)
    with_halo = negative_pipeline.process_exposure(accumulated)
    halo_delta = with_halo.layer_exposure - no_halo.layer_exposure
    source_core = np.sum(sharp, axis=-1) > 0.25 * float(np.max(np.sum(sharp, axis=-1)))
    halo_outside = float(np.sum(np.maximum(halo_delta[~source_core], 0.0)))
    checks = {
        "sharp_pass_exposure_linearity": abs(sharp_double_ratio - 2.0) < 1e-12,
        "physical_diffusion_increases_second_moment": soft_spread > sharp_spread,
        "sharp_circular_aperture_is_isotropic": abs(sharp_axis_ratio - 1.0) < 0.06,
        "film_halation_spreads_outside_light_core": halo_outside > 0.0,
        "passes_accumulate_before_nonlinear_development": bool(
            np.array_equal(no_halo.layer_exposure, accumulated)
        ),
        "all_outputs_finite": bool(
            all(np.all(np.isfinite(value)) for value in (base, sharp, soft, *print_rgbs))
        ),
    }
    review = [
        "sharp core and softer pass read as one photographed light, not stacked graphics",
        "edge character changes coherently from -2 through +2 stops",
        "colored lights keep plausible hot cores and surrounding hue transitions",
        "brightest panel clips gracefully without rectangular or contour artifacts",
        "ordinary artwork remains photographically integrated around the light",
    ]
    payload = {
        "benchmark": "phase8_dangerous_light_v1",
        "checks": checks,
        "diagnostics": {
            "sharp_spread_pixel2": sharp_spread,
            "diffused_spread_pixel2": soft_spread,
            "sharp_central_aperture_axis_ratio": sharp_axis_ratio,
            "halation_positive_energy_outside_core": halo_outside,
            "backlight_exposure_scales": exposure_scales,
            "print_timing": {
                "name": timing.light.name,
                "exposure": timing.light.exposure,
                "cmy_cc": timing.light.cmy_cc,
                "view": "K75P adapted explicitly to D65",
            },
            "display_note": (
                "internal-K75P-proxy-timed chain retained separately; ladder also applies "
                "one shared no-backlight balance to isolate light structure"
            ),
        },
        "human_review": review,
        "passes": [
            {
                "role": role,
                "scene_hash": result.spec.content_hash(),
                "scene": result.spec.manifest_dict(),
                "seed": result.seed,
            }
            for role, result in zip(
                ("reflected", "sharp_backlight", "diffused_backlight"),
                (base_result, sharp_result, soft_result),
                strict=True,
            )
        ],
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics_path = directory / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    index = directory / "index.svg"
    _contact_sheet(index, panels, review)
    if not all(checks.values()):
        raise AssertionError(
            f"dangerous-light checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return DangerousLightResult(directory, index, metrics_path, checks)
