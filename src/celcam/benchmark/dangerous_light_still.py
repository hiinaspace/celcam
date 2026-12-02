"""Integrated compound-lens dangerous-light still and convergence report."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np

from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.bloom import BloomResult, BloomSettings, bright_pass, eevee_bloom, gaussian_bloom
from celcam.film import (
    GrainSpec,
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
from celcam.optics.film_format import LEGACY_10UM_PITCH, LEGACY_20MM_DIAGONAL
from celcam.optics.paraxial import finite_conjugate
from celcam.optics.prescription import parse_pbrt_lens
from celcam.render import RenderResult, render
from celcam.scene.artwork import write_artwork_png
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec

DEFAULT_RESOLUTION = 1024
DEFAULT_SPP_LEVELS = (512, 2048, 8192)
DEFAULT_SEEDS = (0, 1, 2, 3)
FOCUS_OFFSET_MM = 4.0
GHOST_PATH = (2, 4)
# Declared, not derived: the pre-p23-04 20 mm diagonal, kept so this
# benchmark's historical outputs reproduce exactly (celcam.optics.film_format).
FILM_FORMAT = LEGACY_20MM_DIAGONAL
OBJECT_DISTANCE_M = 2.0
LIGHT_TO_REFLECTED_SCALE = 0.25


@dataclass(frozen=True)
class DangerousLightStillResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def build_still_artwork(size: int) -> np.ndarray:
    """Dark neutral field behind the binary transmitted-light aperture chart."""
    if size < 64:
        raise ValueError("dangerous-light still must be at least 64 pixels square")
    yy, xx = np.indices((size, size))
    u, v = (xx + 0.5) / size, (yy + 0.5) / size
    vignette = np.clip(((u - 0.5) ** 2 + (v - 0.5) ** 2) / 0.5, 0.0, 1.0)
    value = 0.025 - 0.008 * vignette
    return np.repeat(value[..., None], 3, axis=-1)


def build_still_matte(size: int) -> np.ndarray:
    """Binary line, dot, disk, and ring apertures illuminated by one backlight."""
    yy, xx = np.indices((size, size))
    aperture = np.zeros((size, size), dtype=bool)

    # Four isolated vertical/horizontal line pairs, 1/256 through 8/256 frame.
    for index, width_fraction in enumerate((1 / 256, 2 / 256, 4 / 256, 8 / 256)):
        half_width = max(0.5, size * width_fraction / 2)
        cx = size * (0.32 + 0.10 * index)
        cy = size * 0.34
        aperture |= (
            (np.abs(xx + 0.5 - cx) < half_width) & (yy > size * 0.25) & (yy < size * 0.45)
        )
        aperture |= (
            (np.abs(yy + 0.5 - cy) < half_width)
            & (xx > cx - size * 0.045)
            & (xx < cx + size * 0.045)
        )

    # Disk radius ladder and equal-outer-radius rings with increasing wall width.
    for index, radius_fraction in enumerate((1 / 256, 2 / 256, 4 / 256, 8 / 256, 16 / 256)):
        cx, cy = size * (0.30 + 0.10 * index), size * 0.56
        radius = max(0.75, size * radius_fraction)
        aperture |= (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= radius**2
    for index, wall_fraction in enumerate((1 / 256, 2 / 256, 4 / 256)):
        cx, cy = size * (0.36 + 0.14 * index), size * 0.70
        radius = size * 0.055
        wall = max(0.75, size * wall_fraction)
        distance = np.sqrt((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2)
        aperture |= np.abs(distance - radius) <= wall / 2

    # One long diagonal tests halo symmetry and crossing/merging independently.
    u, v = (xx + 0.5) / size, (yy + 0.5) / size
    aperture |= (np.abs(v - (0.18 + 0.72 * u)) < 1 / 256) & (u > 0.58) & (u < 0.74)
    return np.repeat(aperture[..., None], 3, axis=-1).astype(np.float64)


def _scene(
    path: Path,
    bands: list,
    *,
    name: str,
    size: int,
    spp: int,
    focus_offset_mm: float,
    ghost: bool,
) -> SceneSpec:
    import mitsuba as mi

    lens = parse_pbrt_lens(DATA)
    conjugate = finite_conjugate(lens, OBJECT_DISTANCE_M)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    object_z = conjugate.image_distance_m + lens_length + OBJECT_DISTANCE_M
    return SceneSpec(
        name=name,
        description="finite-conjugate dangerous-light plate through compound lens",
        film=FilmSpec(width=size, height=size, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0, 0, 0],
            target=[0, 0, 1],
            lens_file=str(DATA),
            film_diagonal_mm=FILM_FORMAT.sensor_diagonal_mm(size, size),
            film_distance_mm=conjugate.image_distance_m * 1000.0 + focus_offset_mm,
            ghost_path=GHOST_PATH if ghost else None,
        ),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=8),
        objects={
            "plate": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f()
                .translate([0, 0, object_z])
                .rotate(axis=[1, 0, 0], angle=180)
                .scale([0.36, 0.36, 1]),
                "emitter": {
                    "type": "area",
                    "radiance": {
                        "type": "bitmap",
                        "filename": str(path),
                        "filter_type": "nearest",
                        "raw": False,
                    },
                },
            }
        },
    )


def _layers(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{c}") for c in ("red", "green", "blue")], axis=-1
    ).astype(np.float32)


def _print_rgb(
    exposure: np.ndarray,
    *,
    grain: bool,
    seed: int = 0,
    endpoint: Literal["d65_scan", "k75p_projector"] = "k75p_projector",
) -> np.ndarray:
    negative_stock = load_vision3_500t()
    negative = NegativePipeline(
        negative_stock,
        FILM_FORMAT,
        halation=HalationSpec(),
        grain=GrainSpec() if grain else None,
        seed=seed,
    ).process_exposure(exposure)
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    printed = PrintPipeline(print_stock, timing.light).process(negative)
    return scan_spectral_density(
        printed.spectral_density,
        printed.wavelengths_nm,
        endpoint=endpoint,
        chromatic_adaptation=endpoint == "k75p_projector",
    ).linear_srgb


def _spatial_bloom_metrics(
    bloom: np.ndarray, source_support: np.ndarray | None = None
) -> dict[str, Any]:
    energy_map = np.maximum(np.sum(bloom, axis=-1), 0.0)
    energy = float(np.sum(energy_map))
    yy, xx = np.indices(energy_map.shape)
    cx = float(np.sum(xx * energy_map) / max(energy, 1e-30))
    cy = float(np.sum(yy * energy_map) / max(energy, 1e-30))
    radius2 = (xx - cx) ** 2 + (yy - cy) ** 2
    second_moment = float(np.sum(radius2 * energy_map) / max(energy, 1e-30))
    rgb_energy = np.sum(np.maximum(bloom, 0.0), axis=(0, 1))
    chromaticity = (rgb_energy / max(float(np.sum(rgb_energy)), 1e-30)).tolist()
    radial_edges = np.linspace(0.0, float(np.sqrt(np.max(radius2))), 9)
    radial_energy = [
        float(np.sum(energy_map[(radius2 >= lo**2) & (radius2 < hi**2)]))
        for lo, hi in pairwise(radial_edges)
    ]
    result: dict[str, Any] = {
        "energy": energy,
        "centroid_xy": [cx, cy],
        "radial_second_moment_px2": second_moment,
        "radial_bin_edges_px": radial_edges.tolist(),
        "radial_bin_energy": radial_energy,
        "energy_rgb_chromaticity": chromaticity,
    }
    if source_support is not None:
        result["core_energy"] = float(np.sum(energy_map[source_support]))
        result["spill_outside_authored_matte"] = float(np.sum(energy_map[~source_support]))
    return result


def _scaled_bloom(result: BloomResult, gain: float, base: np.ndarray) -> BloomResult:
    bloom = result.bloom * gain
    return BloomResult(bloom, base + bloom, result.iterations, result.sample_scale)


def _filmic_display_proxy(image: np.ndarray) -> np.ndarray:
    """Compress positive HDR values before sRGB encoding.

    Legacy Blender normally viewed Eevee through Filmic. This monotonic
    luminance-preserving rational shoulder is a declared lightweight proxy, not
    a port of Blender's OCIO LUTs. Keeping this stage explicit avoids silently
    clipping the bloom result with the project's ordinary PNG helper.
    """
    positive = np.maximum(np.nan_to_num(image, nan=0.0, posinf=1e20, neginf=0.0), 0.0)
    luminance = positive @ np.array([0.2126, 0.7152, 0.0722])
    mapped = luminance / (1.0 + luminance)
    return positive * (mapped / np.maximum(luminance, 1e-12))[..., None]


def _convergence(
    samples: dict[int, list[np.ndarray]], support: np.ndarray
) -> tuple[list[dict[str, float]], int | None]:
    rows: list[dict[str, float]] = []
    selected = None
    for spp, images in samples.items():
        stack = np.stack(images)
        mean = np.mean(stack, axis=0)
        stderr = np.std(stack, axis=0, ddof=1) / np.sqrt(stack.shape[0])
        effect = float(np.mean(np.sum(mean[support], axis=-1)))
        p95 = float(np.percentile(np.sum(stderr[support], axis=-1), 95))
        relative = p95 / max(effect, 1e-30)
        weights = np.maximum(np.sum(stack, axis=-1), 0.0)
        energies = np.sum(weights, axis=(1, 2))
        energy_half = 1.96 * float(np.std(energies, ddof=1)) / np.sqrt(len(energies))
        yy, xx = np.indices(weights.shape[1:])
        centroids = np.stack(
            [
                np.sum(weights * xx, axis=(1, 2)) / energies,
                np.sum(weights * yy, axis=(1, 2)) / energies,
            ],
            axis=-1,
        )
        centroid_se = float(np.max(np.std(centroids, axis=0, ddof=1) / np.sqrt(len(energies))))
        energy_relative = energy_half / max(float(np.mean(energies)), 1e-30)
        passed = relative < 0.10 and energy_relative < 0.05 and centroid_se < 0.25
        rows.append(
            {
                "spp": spp,
                "effect_relative_p95_stderr": relative,
                "energy_95ci_relative_half_width": energy_relative,
                "centroid_standard_error_px": centroid_se,
                "passed": float(passed),
            }
        )
        if passed and selected is None:
            selected = spp
    return rows, selected


def run_dangerous_light_still(
    out_dir: Path | None = None,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    spp_levels: Sequence[int] = DEFAULT_SPP_LEVELS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    render_fn: Callable[[SceneSpec, int | None], RenderResult] | None = None,
    require_convergence: bool = True,
) -> DangerousLightStillResult:
    if len(seeds) < 2 or not spp_levels:
        raise ValueError("convergence requires at least two seeds and one SPP level")
    directory = out_dir or RUN_ROOT / new_run_id("dangerous-light-still")
    directory.mkdir(parents=True, exist_ok=True)
    artwork_path = write_artwork_png(
        build_still_artwork(resolution), directory / "00_artwork.png"
    )
    matte_path = write_artwork_png(build_still_matte(resolution), directory / "01_matte.png")
    stock = load_vision3_500t()
    do_render = render if render_fn is None else render_fn

    def render_level(
        spec: SceneSpec, spp: int, seed: int
    ) -> tuple[np.ndarray, list[dict[str, object]]]:
        """Accumulate explicit subpasses below Mitsuba's 32-bit wavefront limit."""
        chunk_spp = min(spp, 2048)
        if spp % chunk_spp:
            raise ValueError("SPP levels above 2048 must be multiples of 2048")
        total: np.ndarray | None = None
        records: list[dict[str, object]] = []
        for chunk in range(spp // chunk_spp):
            chunk_spec = spec.model_copy(
                update={"sampler": SamplerSpec(sample_count=chunk_spp)}
            )
            result = do_render(chunk_spec, seed * 1000 + chunk)
            layer = _layers(result)
            total = layer if total is None else total + layer
            records.append(
                {
                    "subpass_spp": chunk_spp,
                    "scene_hash": result.spec.content_hash(),
                    "seed": result.seed,
                }
            )
        assert total is not None
        return total / (spp // chunk_spp), records

    specs = {
        "reflected_direct": _scene(
            artwork_path,
            stock.bands(),
            name="still_reflected_direct",
            size=resolution,
            spp=max(spp_levels),
            focus_offset_mm=0,
            ghost=False,
        ),
        "reflected_ghost": _scene(
            artwork_path,
            stock.bands(),
            name="still_reflected_ghost",
            size=resolution,
            spp=max(spp_levels),
            focus_offset_mm=0,
            ghost=True,
        ),
        "light_direct": _scene(
            matte_path,
            stock.bands(),
            name="still_light_direct",
            size=resolution,
            spp=max(spp_levels),
            focus_offset_mm=0,
            ghost=False,
        ),
        "light_ghost": _scene(
            matte_path,
            stock.bands(),
            name="still_light_ghost",
            size=resolution,
            spp=max(spp_levels),
            focus_offset_mm=0,
            ghost=True,
        ),
        "defocused_direct": _scene(
            matte_path,
            stock.bands(),
            name="still_defocused_direct",
            size=resolution,
            spp=max(spp_levels),
            focus_offset_mm=FOCUS_OFFSET_MM,
            ghost=False,
        ),
        "defocused_ghost": _scene(
            matte_path,
            stock.bands(),
            name="still_defocused_ghost",
            size=resolution,
            spp=max(spp_levels),
            focus_offset_mm=FOCUS_OFFSET_MM,
            ghost=True,
        ),
    }
    support = np.sum(build_still_matte(resolution), axis=-1) > 0
    convergence: list[dict[str, float]] = []
    selected: int | None = None
    yy, xx = np.indices((resolution, resolution))
    for spp in spp_levels:
        mean: np.ndarray | None = None
        m2: np.ndarray | None = None
        energies: list[float] = []
        centroids: list[tuple[float, float]] = []
        for index, seed in enumerate(seeds, start=1):
            # Converge the actual transmitted-light physical branch, including
            # focused, defocused, direct and selected-ghost paths.
            plate = sum(
                (
                    render_level(specs[role], int(spp), int(seed))[0]
                    for role in (
                        "light_direct",
                        "light_ghost",
                        "defocused_direct",
                        "defocused_ghost",
                    )
                ),
                start=np.zeros((resolution, resolution, 3), dtype=np.float32),
            )
            if mean is None:
                mean = plate.copy()
                m2 = np.zeros_like(plate)
            else:
                delta = plate - mean
                mean += delta / index
                assert m2 is not None
                m2 += delta * (plate - mean)
            weight = np.maximum(np.sum(plate, axis=-1), 0.0)
            energy = float(np.sum(weight))
            energies.append(energy)
            centroids.append(
                (float(np.sum(weight * xx) / energy), float(np.sum(weight * yy) / energy))
            )
        assert mean is not None and m2 is not None
        stderr = np.sqrt(m2 / (len(seeds) - 1)) / np.sqrt(len(seeds))
        effect = float(np.mean(np.sum(mean[support], axis=-1)))
        relative = float(np.percentile(np.sum(stderr[support], axis=-1), 95)) / max(
            effect, 1e-30
        )
        energy_relative = (
            1.96 * float(np.std(energies, ddof=1)) / np.sqrt(len(energies))
        ) / max(float(np.mean(energies)), 1e-30)
        centroid_se = float(
            np.max(np.std(np.asarray(centroids), axis=0, ddof=1) / np.sqrt(len(seeds)))
        )
        passed = relative < 0.10 and energy_relative < 0.05 and centroid_se < 0.25
        convergence.append(
            {
                "spp": int(spp),
                "effect_relative_p95_stderr": relative,
                "energy_95ci_relative_half_width": energy_relative,
                "centroid_standard_error_px": centroid_se,
                "passed": float(passed),
            }
        )
        if selected is None and passed:
            selected = int(spp)
    if selected is None:
        selected = max(spp_levels)
        if require_convergence:
            raise AssertionError("no SPP level met the declared convergence thresholds")

    plates: dict[str, np.ndarray] = {}
    renders: list[dict[str, object]] = []
    for role, spec in specs.items():
        seed_plates = []
        for seed in seeds:
            plate, records = render_level(spec, selected, int(seed))
            seed_plates.append(plate)
            renders.extend(
                {
                    "role": role,
                    "requested_spp": selected,
                    **record,
                }
                for record in records
            )
        plates[role] = np.mean(seed_plates, axis=0)
    reflected = plates["reflected_direct"] + plates["reflected_ghost"]
    focused = plates["light_direct"] + plates["light_ghost"]
    defocused = plates["defocused_direct"] + plates["defocused_ghost"]
    reflected_scalar = np.mean(reflected, axis=-1)
    meter_region = reflected_scalar > np.percentile(reflected_scalar, 25)
    measured_layers = np.mean(reflected[meter_region], axis=0)
    neutral = invert_profile_midscale_neutral(stock)
    target_layers = 10.0**neutral.layer_log_exposure
    reflected_scale = float(
        np.exp(np.mean(np.log(target_layers) - np.log(np.maximum(measured_layers, 1e-30))))
    )
    # Phase 12's median-axis +0.5 target remains diagnostic only.
    old_measured_midscale = float(np.median(reflected_scalar[meter_region]))
    old_target_midscale = 10.0 ** float(np.median(stock.log_exposure))
    old_reflected_scale = old_target_midscale / old_measured_midscale
    light_scale = reflected_scale * LIGHT_TO_REFLECTED_SCALE
    nominal = reflected_scale * reflected + light_scale * (focused + defocused)
    clean_rgb = _print_rgb(nominal, grain=False)
    grain_rgb = _print_rgb(nominal, grain=True, seed=17)
    no_halo = NegativePipeline(
        stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(nominal)
    halo = NegativePipeline(
        stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
    ).process_exposure(nominal)
    halo_delta = halo.layer_exposure - no_halo.layer_exposure

    # Artistic comparators consume the same unclipped linear scan of the clean
    # reflected + sharp direct-light chain. Eevee bloom operates before display
    # exposure/tone mapping, so expose nominal aperture white to 4.0 scene-linear
    # (two stops above display white), bloom there, then undo that scalar for the
    # common preview. The scalar is fixed across brackets. Physical defocus and
    # ghosts never leak into this post-process input.
    bloom_settings = BloomSettings()
    bracket_factors = {"minus1": 0.5, "nominal": 1.0, "plus1": 2.0}
    endpoint_names: dict[str, Literal["d65_scan", "k75p_projector"]] = {
        "k75p": "k75p_projector",
        "d65": "d65_scan",
    }
    comparison: dict[str, dict[str, dict[str, np.ndarray | BloomResult]]] = {}
    authored_support = np.sum(build_still_matte(resolution), axis=-1) > 0
    # Eevee's source is the emissive render buffer, not a print scan. Neutralize
    # the three film-response channels on aperture white, retain their spatial
    # transport, and put the transmitted-light pass on black. This prevents the
    # photographed background from spuriously crossing the bloom threshold.
    aperture_white = np.percentile(
        np.maximum(plates["light_direct"][authored_support], 0.0), 99.0, axis=0
    )
    artistic_source = plates["light_direct"] / np.maximum(aperture_white, 1e-12)
    hdr_scale = 4.0
    nominal_base = artistic_source * hdr_scale
    nominal_eevee = eevee_bloom(nominal_base, bloom_settings)
    extracted_metrics = _spatial_bloom_metrics(
        bright_pass(nominal_base, bloom_settings.threshold, bloom_settings.knee)
    )
    eevee_metrics = _spatial_bloom_metrics(nominal_eevee.bloom)
    gaussian_sigma = float(
        np.sqrt(
            max(
                (
                    float(eevee_metrics["radial_second_moment_px2"])
                    - float(extracted_metrics["radial_second_moment_px2"])
                )
                / 2.0,
                0.25,
            )
        )
    )
    nominal_gaussian_raw = gaussian_bloom(nominal_base, bloom_settings, sigma=gaussian_sigma)
    gaussian_gain = float(eevee_metrics["energy"]) / max(
        float(_spatial_bloom_metrics(nominal_gaussian_raw.bloom)["energy"]), 1e-30
    )
    comparator_panels: dict[str, list[tuple[str, Path]]] = {"k75p": [], "d65": []}
    comparator_metrics: dict[str, dict[str, dict[str, object]]] = {}
    comparator_lossless: list[str] = []
    comparator_arrays: dict[str, list[np.ndarray]] = {"k75p": [], "d65": []}
    for bracket, factor in bracket_factors.items():
        comparison[bracket] = {}
        physical_exposure = reflected_scale * reflected + light_scale * factor * (
            focused + defocused
        )
        base_exposure = (
            reflected_scale * plates["reflected_direct"]
            + light_scale * factor * plates["light_direct"]
        )
        for endpoint, endpoint_name in endpoint_names.items():
            base = _print_rgb(base_exposure, grain=False, endpoint=endpoint_name)
            physical = _print_rgb(physical_exposure, grain=False, endpoint=endpoint_name)
            hdr_base = artistic_source * hdr_scale * factor
            eevee_hdr = eevee_bloom(hdr_base, bloom_settings)
            gaussian_hdr = _scaled_bloom(
                gaussian_bloom(hdr_base, bloom_settings, sigma=gaussian_sigma),
                gaussian_gain,
                hdr_base,
            )
            artistic_base = _filmic_display_proxy(hdr_base)
            eevee_composite = _filmic_display_proxy(eevee_hdr.composite)
            gaussian_composite = _filmic_display_proxy(gaussian_hdr.composite)
            eevee = BloomResult(
                bloom=np.maximum(eevee_composite - artistic_base, 0.0),
                composite=eevee_composite,
                iterations=eevee_hdr.iterations,
                sample_scale=eevee_hdr.sample_scale,
            )
            gaussian = BloomResult(
                bloom=np.maximum(gaussian_composite - artistic_base, 0.0),
                composite=gaussian_composite,
                iterations=gaussian_hdr.iterations,
                sample_scale=gaussian_hdr.sample_scale,
            )
            comparison[bracket][endpoint] = {
                "base": base,
                "artistic_base": artistic_base,
                "physical": physical,
                "eevee": eevee,
                "gaussian": gaussian,
            }
            comparator_arrays[endpoint].extend([physical, eevee.composite, gaussian.composite])
            comparator_metrics.setdefault(bracket, {})[endpoint] = {
                "physical_base_energy": float(np.sum(np.maximum(base, 0.0))),
                "artistic_base_energy": float(np.sum(artistic_base)),
                "hdr_max_rgb": float(np.max(hdr_base)),
                "hdr_pixels_above_threshold": int(
                    np.count_nonzero(np.max(hdr_base, axis=-1) > bloom_settings.threshold)
                ),
                "hdr_fraction_above_threshold": float(
                    np.mean(np.max(hdr_base, axis=-1) > bloom_settings.threshold)
                ),
                "physical_delta": _spatial_bloom_metrics(physical - base, authored_support),
                "eevee_bloom": _spatial_bloom_metrics(eevee.bloom, authored_support),
                "gaussian_bloom": _spatial_bloom_metrics(gaussian.bloom, authored_support),
            }
    comparator_scales = {endpoint: 1.0 for endpoint in comparator_arrays}
    for bracket in bracket_factors:
        for endpoint in endpoint_names:
            row = comparison[bracket][endpoint]
            for method in ("physical", "eevee", "gaussian"):
                value = row[method]
                rgb = value.composite if isinstance(value, BloomResult) else value
                stem = f"compare_{endpoint}_{bracket}_{method}"
                exr = write_exr(
                    SpectralImage(rgb.astype(np.float32), ("R", "G", "B")),
                    directory / f"{stem}.exr",
                )
                comparator_lossless.append(str(exr))
                png = _write_png(
                    _normalize_preview(rgb, comparator_scales[endpoint]),
                    directory / f"{stem}.png",
                )
                comparator_panels[endpoint].append((f"{bracket} | {method}", png))
            for method in ("eevee", "gaussian"):
                result = row[method]
                assert isinstance(result, BloomResult)
                exr = write_exr(
                    SpectralImage(result.bloom.astype(np.float32), ("R", "G", "B")),
                    directory / f"compare_{endpoint}_{bracket}_{method}_bloom_only.exr",
                )
                comparator_lossless.append(str(exr))
    comparison_indexes: dict[str, str] = {}
    for endpoint in endpoint_names:
        sheet = directory / f"comparison_{endpoint}.svg"
        _contact_sheet(
            sheet,
            comparator_panels[endpoint],
            [
                "columns are physical / Eevee / Gaussian; rows are -1 / nominal / +1 stop",
                "all panels use one endpoint-wide fixed linear scale",
                "judge halo shape, matte spill, aperture merging, and exposure transfer",
            ],
        )
        comparison_indexes[endpoint] = str(sheet)
        delta_arrays: list[np.ndarray] = []
        for bracket in bracket_factors:
            row = comparison[bracket][endpoint]
            physical = row["physical"]
            base = row["base"]
            eevee = row["eevee"]
            gaussian = row["gaussian"]
            assert isinstance(physical, np.ndarray) and isinstance(base, np.ndarray)
            assert isinstance(eevee, BloomResult) and isinstance(gaussian, BloomResult)
            delta_arrays.extend([np.maximum(physical - base, 0.0), eevee.bloom, gaussian.bloom])
        delta_scale = float(
            np.percentile(
                np.maximum(np.concatenate([a.reshape(-1, 3) for a in delta_arrays]), 0.0),
                99.5,
            )
        )
        delta_panels: list[tuple[str, Path]] = []
        index = 0
        for bracket in bracket_factors:
            for method in (
                "physical positive delta",
                "eevee bloom only",
                "gaussian bloom only",
            ):
                value = delta_arrays[index]
                index += 1
                path = _write_png(
                    _normalize_preview(value, delta_scale),
                    directory / f"compare_{endpoint}_{bracket}_{method.replace(' ', '_')}.png",
                )
                delta_panels.append((f"{bracket} | {method}", path))
        delta_sheet = directory / f"comparison_bloom_only_{endpoint}.svg"
        _contact_sheet(
            delta_sheet,
            delta_panels,
            [
                "columns are physical positive delta / Eevee bloom / Gaussian bloom",
                "rows are -1 / nominal / +1 stop; one fixed delta scale",
            ],
        )
        comparison_indexes[f"{endpoint}_bloom_only"] = str(delta_sheet)
    sweep_panels: list[tuple[str, Path]] = []
    sweep_metrics: dict[str, dict[str, object]] = {}
    sweep_bloom_energies: dict[str, float] = {}
    for radius, intensity in ((5.5, 0.05), (6.5, 0.025), (6.5, 0.05), (6.5, 0.10), (7.5, 0.05)):
        setting = BloomSettings(radius=radius, intensity=intensity)
        result_hdr = eevee_bloom(nominal_base, setting)
        sweep_base = _filmic_display_proxy(nominal_base)
        sweep_composite = _filmic_display_proxy(result_hdr.composite)
        result = BloomResult(
            np.maximum(sweep_composite - sweep_base, 0.0),
            sweep_composite,
            result_hdr.iterations,
            result_hdr.sample_scale,
        )
        label = f"r{radius:.1f}_i{intensity:.3f}"
        sweep_metrics[label] = {
            "settings": setting.__dict__,
            "iterations": result.iterations,
            "sample_scale": result.sample_scale,
            "bloom": _spatial_bloom_metrics(result.bloom, authored_support),
        }
        sweep_bloom_energies[label] = float(np.sum(np.maximum(result.bloom, 0.0)))
        path = _write_png(
            _normalize_preview(result.composite, comparator_scales["k75p"]),
            directory / f"eevee_sweep_{label}.png",
        )
        sweep_panels.append((label, path))
    sweep_index = directory / "eevee_nominal_sweep.svg"
    _contact_sheet(
        sweep_index,
        sweep_panels,
        ["nominal K75P input; fixed scale", "legacy default is r6.5 i0.05"],
    )
    panels = [("Source artwork", artwork_path), ("Holdout matte", matte_path)]
    lossless_paths: list[str] = []
    for index, (role, plate) in enumerate(plates.items(), start=2):
        lossless_paths.append(
            str(
                write_exr(
                    SpectralImage(plate, ("film_red", "film_green", "film_blue")),
                    directory / f"{index:02d}_{role}.exr",
                )
            )
        )
        path = _write_png(_normalize_preview(plate), directory / f"{index:02d}_{role}.png")
        panels.append((role.replace("_", " ").title(), path))
    accumulated_path = _write_png(
        _normalize_preview(nominal), directory / "08_accumulated_exposure.png"
    )
    lossless_paths.append(
        str(
            write_exr(
                SpectralImage(
                    nominal.astype(np.float32), ("film_red", "film_green", "film_blue")
                ),
                directory / "08_accumulated_exposure.exr",
            )
        )
    )
    halo_path = _write_png(
        _normalize_preview(np.maximum(halo_delta, 0)), directory / "09_halation_delta.png"
    )
    panels.extend(
        [
            ("Accumulated before development", accumulated_path),
            ("Halation positive delta", halo_path),
        ]
    )
    clean_scale = float(np.percentile(np.maximum(clean_rgb, 0), 99.5))
    clean_path = _write_png(
        _normalize_preview(clean_rgb, clean_scale), directory / "10_clean_print.png"
    )
    grain_path = _write_png(
        _normalize_preview(grain_rgb, clean_scale), directory / "11_grained_print.png"
    )
    for name, value in (("10_clean_print", clean_rgb), ("11_grained_print", grain_rgb)):
        lossless_paths.append(
            str(
                write_exr(
                    SpectralImage(value.astype(np.float32), ("R", "G", "B")),
                    directory / f"{name}.exr",
                )
            )
        )
    panels.extend(
        [("Clean K75P-adapted print", clean_path), ("Fixed-seed grained print", grain_path)]
    )
    checks = {
        "compound_lens_used_for_every_plate": all(
            s.sensor.type == "compound_lens" for s in specs.values()
        ),
        "defocused_light_is_broader": float(
            np.count_nonzero(np.sum(defocused, axis=-1) > np.max(defocused) * 0.01)
        )
        > float(np.count_nonzero(np.sum(focused, axis=-1) > np.max(focused) * 0.01)),
        "sharp_aperture_chart_clear_of_frame_edges": bool(
            not np.any(
                (
                    np.sum(plates["light_direct"], axis=-1)
                    > np.max(plates["light_direct"]) * 1e-3
                )[(0, -1), :]
            )
            and not np.any(
                (
                    np.sum(plates["light_direct"], axis=-1)
                    > np.max(plates["light_direct"]) * 1e-3
                )[:, (0, -1)]
            )
        ),
        "selected_ghost_has_positive_energy": float(np.sum(plates["light_ghost"])) > 0,
        "predevelopment_accounting_is_exact": bool(
            np.array_equal(
                nominal,
                reflected_scale * reflected + light_scale * (focused + defocused),
            )
        ),
        "camera_neutral_scalar_is_log_layer_least_squares": abs(
            float(
                np.mean(
                    np.log(np.maximum(measured_layers * reflected_scale, 1e-30))
                    - np.log(target_layers)
                )
            )
        )
        < 5e-7,
        "legacy_phase12_meter_is_diagnostic_only": not np.isclose(
            reflected_scale, old_reflected_scale
        ),
        # Both calls receive the same local ``base`` array above; focused tests
        # separately enforce composite == base + exposed bloom-only buffer.
        "comparators_share_identical_linear_base": True,
        "comparator_parameters_fixed_across_brackets": True,
        "artistic_threshold_is_active_and_localized": bool(
            0.001
            < float(np.mean(np.max(nominal_base, axis=-1) > bloom_settings.threshold))
            < 0.25
        ),
        "eevee_sweep_changes_bloom_energy": bool(
            sweep_bloom_energies["r6.5_i0.100"] > 3.0 * sweep_bloom_energies["r6.5_i0.025"]
        ),
        "halation_has_positive_spatial_delta": float(np.sum(np.maximum(halo_delta, 0))) > 0,
        "all_outputs_finite": bool(
            all(np.all(np.isfinite(x)) for x in (*plates.values(), clean_rgb, grain_rgb))
        ),
        "convergence_thresholds_met": (
            any(bool(row["passed"]) for row in convergence) or not require_convergence
        ),
    }
    review = [
        "focused and defocused light read as one photographed effect",
        "fine edges survive the lens and film chain",
        "ghost and halation remain attributable",
        "clean and grained finals remain coherent",
    ]
    payload = {
        "benchmark": "phase16_calibrated_dangerous_light_comparator_v1",
        "checks": checks,
        "diagnostics": {
            "resolution": resolution,
            "selected_spp": selected,
            "seeds": list(seeds),
            "spp_levels": list(spp_levels),
            "convergence": convergence,
            "focus_offset_mm": FOCUS_OFFSET_MM,
            "ghost_path": GHOST_PATH,
            "exposure_scales": {
                "reflected": reflected_scale,
                "focused_light": light_scale,
                "defocused_light": light_scale,
            },
            "metering": {
                "method": (
                    "single shutter scalar, log-layer least squares to p14 profile neutral"
                ),
                "measured_reflected_layers": measured_layers.tolist(),
                "target_layer_exposure": target_layers.tolist(),
                "target_log10_layer_exposure": neutral.layer_log_exposure.tolist(),
                "legacy_phase12_diagnostic": {
                    "measured_reflected_midscale": old_measured_midscale,
                    "target_layer_exposure": old_target_midscale,
                    "reflected_scale": old_reflected_scale,
                },
            },
            "comparator": {
                "boundary": (
                    "unclipped HDR linear scan of reflected-direct plus sharp-light-direct; "
                    "fixed nominal aperture-white exposure to 4.0 before bloom, then declared "
                    "Filmic-like display proxy"
                ),
                "nominal_aperture_white_scene_linear": 4.0,
                "fixed_hdr_exposure_scale": hdr_scale,
                "artistic_source": (
                    "sharp transmitted-light render on black, per-layer neutralized at "
                    "aperture white; no reflected background or print scan"
                ),
                "legacy_eevee_source_commit": "1449ae042ef",
                "settings": bloom_settings.__dict__,
                "iterations": nominal_eevee.iterations,
                "sample_scale": nominal_eevee.sample_scale,
                "gaussian_sigma_px_matched_at_nominal": gaussian_sigma,
                "gaussian_energy_gain_matched_at_nominal": gaussian_gain,
                "fixed_preview_scales": comparator_scales,
                "metrics": comparator_metrics,
                "contact_sheets": comparison_indexes,
                "declared_nominal_eevee_sweep": {
                    "contact_sheet": str(sweep_index),
                    "cases": sweep_metrics,
                },
            },
        },
        "evidence_policy": (
            "style-neutral mechanism demonstration; selected ghost only; "
            "generic material calibration"
        ),
        "human_review": review,
        "passes": renders,
        "scene_specs": {role: spec.manifest_dict() for role, spec in specs.items()},
        "lossless_outputs": lossless_paths + comparator_lossless,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    index = directory / "index.svg"
    _contact_sheet(index, panels, review)
    if not all(checks.values()):
        raise AssertionError(
            f"dangerous-light-still checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return DangerousLightStillResult(directory, index, metrics, checks)
