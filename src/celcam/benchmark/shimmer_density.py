"""Circular-source shimmer density and spatial-envelope sweep (p21-03)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from celcam.benchmark.masked_ocean_shimmer import AuthoredGlint, build_water_mask
from celcam.benchmark.ocean_shimmer_shot import _background_scene, build_ocean_background
from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.benchmark.shimmer_mixtures import (
    _component_metrics,
    _halation_spec,
    _sheet,
    analyze_reference_frame,
    rasterize_mixture,
)
from celcam.benchmark.static_shimmer import FILM_FORMAT, _layers, _scene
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

BASE_COUNT = 1400
COUNT_MULTIPLIERS = (1, 2, 4)
ENVELOPE_SCALES = (1.0, 0.7, 0.5)
ENERGY_POLICIES = ("matched_total", "fixed_per_point")

# Back to the declared prior. p21-02 review preferred 0.5x, but that review was
# looking at a halo inflated 5.5x by the hardcoded 10 um film pitch: the shimmer
# family images through a 20 mm diagonal at 256 px, so the real pitch is
# 55.2 um/px and HalationSpec's 50 um sigma is 0.91 px -- sub-pixel.
#
# Measured at the corrected pitch on a point impulse, the centre pixel keeps
# 99.94% of the row and 0.013% lands beyond one pixel; at 10 um it kept 85.4%
# and spread 2.6%, a 200x difference in the energy that forms a visible halo.
# Across the whole p21-02 sweep, 0.5x against 2x now differs by 0.27 code values
# RMS with 8.9% of pixels moving at all.
#
# So the 0.5x was a response to an artefact rather than a judgement about
# halation, and there is no longer a reason to sit off the prior. This is a
# revert to the declared value, not the choice of a new look.
HALATION_SCALE = 1.0


@dataclass(frozen=True)
class ShimmerDensityResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def generate_density_glints(
    resolution: int,
    envelope_scale: float,
    *,
    count: int = BASE_COUNT * max(COUNT_MULTIPLIERS),
    seed: int = 509,
) -> tuple[list[AuthoredGlint], int]:
    """Generate one deterministic maximum population; count sweeps use prefixes."""
    if resolution < 64 or count < 1 or envelope_scale <= 0:
        raise ValueError("resolution/count/envelope_scale outside declared domain")
    supersample = 4
    size = resolution * supersample
    mask = build_water_mask(resolution, "overhead", supersample=supersample)
    rng = np.random.default_rng(seed)
    glints: list[AuthoredGlint] = []
    attempts = 0
    while len(glints) < count:
        attempts += 1
        u = float(np.clip(rng.normal(0.57, 0.19 * envelope_scale), 0.02, 0.98))
        v = float(np.clip(rng.normal(0.56, 0.20 * envelope_scale), 0.02, 0.98))
        x, y = u * size, v * size
        if not mask[min(int(y), size - 1), min(int(x), size - 1)]:
            continue
        radiance = float(rng.uniform(0.55, 1.0))
        radiance *= 8.0 if rng.random() < 0.08 else 0.35
        radius = float(rng.uniform(0.35, 1.15) * supersample)
        glints.append(AuthoredGlint(x, y, radius, radiance))
    return glints, attempts


def apply_energy_policy(
    glints: list[AuthoredGlint], policy: str, target_energy: float
) -> list[AuthoredGlint]:
    """Either match total plate energy or retain each deterministic point draw."""
    if policy not in ENERGY_POLICIES or target_energy <= 0:
        raise ValueError("policy or target_energy outside declared domain")
    if policy == "fixed_per_point":
        return glints
    current = sum(glint.radiance for glint in glints)
    scale = target_energy / current
    return [replace(glint, radiance=glint.radiance * scale) for glint in glints]


def _nearest_neighbor_quantiles(glints: list[AuthoredGlint]) -> list[float]:
    """Return nearest-neighbor distance quantiles using a bounded spatial hash."""
    points = np.asarray([(glint.x, glint.y) for glint in glints])
    cell_size = max(2.0, np.sqrt(np.ptp(points[:, 0]) * np.ptp(points[:, 1]) / len(points)))
    cells: dict[tuple[int, int], list[int]] = {}
    indices = np.floor(points / cell_size).astype(int)
    for index, cell in enumerate(indices):
        cells.setdefault((int(cell[0]), int(cell[1])), []).append(index)
    distances = np.full(len(points), np.inf)
    for index, (cx, cy) in enumerate(indices):
        radius = 0
        while not np.isfinite(distances[index]):
            radius += 1
            candidates = []
            for gx in range(int(cx) - radius, int(cx) + radius + 1):
                for gy in range(int(cy) - radius, int(cy) + radius + 1):
                    candidates.extend(cells.get((gx, gy), []))
            candidates = [candidate for candidate in candidates if candidate != index]
            if candidates:
                delta = points[candidates] - points[index]
                distances[index] = float(np.min(np.hypot(delta[:, 0], delta[:, 1])))
    return np.quantile(distances, (0.1, 0.5, 0.9)).tolist()


def _source_metrics(glints: list[AuthoredGlint], source: np.ndarray) -> dict[str, object]:
    points = np.asarray([(glint.x, glint.y) for glint in glints])
    center = np.asarray((0.57, 0.56)) * source.shape[0]
    radial = np.hypot(points[:, 0] - center[0], points[:, 1] - center[1])
    return {
        "authored_count": len(glints),
        "total_source_energy": float(np.sum(source[..., 0])),
        "mean_energy_per_point": float(np.sum(source[..., 0]) / len(glints)),
        "occupied_fraction": float(np.mean(source[..., 0] > 0.0)),
        "radial_distance_quantiles_source_px": np.quantile(radial, (0.1, 0.5, 0.9)).tolist(),
        "nearest_neighbor_quantiles_source_px": _nearest_neighbor_quantiles(glints),
    }


def _density_sheet(
    path: Path,
    endpoint: str,
    policy: str,
    pngs: dict[tuple[float, int], Path],
) -> None:
    rows = [
        (
            f"{envelope:g}x envelope",
            [pngs[(envelope, count)] for count in COUNT_MULTIPLIERS],
        )
        for envelope in ENVELOPE_SCALES
    ]
    _sheet(
        path,
        endpoint,
        f"{policy.replace('_', ' ')}; {HALATION_SCALE:g}x halation",
        tuple(f"{count}x count ({BASE_COUNT * count})" for count in COUNT_MULTIPLIERS),
        rows,
    )


def run_shimmer_density(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 1024,
    seed: int = 509,
    reference_frame: Path | None = None,
) -> ShimmerDensityResult:
    directory = out_dir or RUN_ROOT / new_run_id("shimmer-density")
    directory.mkdir(parents=True, exist_ok=True)
    stock, print_stock = load_vision3_500t(), load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    master: dict[float, list[AuthoredGlint]] = {}
    placement_attempts = {}
    for envelope in ENVELOPE_SCALES:
        master[envelope], placement_attempts[str(envelope)] = generate_density_glints(
            resolution, envelope, seed=seed
        )
    baseline_energy = sum(glint.radiance for glint in master[1.0][:BASE_COUNT])

    sources: dict[tuple[str, float, int], np.ndarray] = {}
    direct: dict[tuple[str, float, int], np.ndarray] = {}
    source_records = []
    source_energies: dict[tuple[str, float, int], float] = {}
    energy_errors = []
    for policy in ENERGY_POLICIES:
        for envelope in ENVELOPE_SCALES:
            for count_multiplier in COUNT_MULTIPLIERS:
                count = BASE_COUNT * count_multiplier
                selected = apply_energy_policy(
                    master[envelope][:count], policy, baseline_energy
                )
                classes = ["circle"] * count
                source, errors = rasterize_mixture(
                    resolution, selected, classes, np.zeros(count), size_scale=1.0
                )
                key = (policy, envelope, count_multiplier)
                sources[key] = source
                energy_errors.extend(errors.tolist())
                source_path = write_exr(
                    SpectralImage(source.astype(np.float32), ("R", "G", "B")),
                    directory / f"source_{policy}_e{envelope:g}_c{count_multiplier}x.exr",
                )
                spec = _scene(
                    source_path,
                    stock.bands(),
                    size=resolution,
                    spp=spp,
                    focus_offset_mm=0.0,
                    seed=seed,
                )
                direct[key] = _layers(render(spec))
                source_records.append(
                    {
                        "policy": policy,
                        "envelope_scale": envelope,
                        "count_multiplier": count_multiplier,
                        **_source_metrics(selected, source),
                        "post_lens_components": _component_metrics(direct[key]),
                        "scene": spec.manifest_dict(),
                    }
                )
                source_energies[key] = float(np.sum(source[..., 0]))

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
    baseline_direct = direct[("fixed_per_point", 1.0, 1)]
    measured = float(np.percentile(baseline_direct[baseline_direct > 0.0], 99.5))
    glint_scale = float(np.exp(np.mean(np.log(neutral)))) * 16.0 / measured

    outputs: dict[str, dict[tuple[str, float, int], np.ndarray]] = {"K75P": {}, "D65": {}}
    clipping = {}
    for key, glint_exposure in direct.items():
        exposure = background * background_scale + glint_exposure * glint_scale
        negative = NegativePipeline(
            stock, FILM_FORMAT, halation=_halation_spec(HALATION_SCALE), grain=None
        ).process_exposure(exposure)
        printed = PrintPipeline(print_stock, timing.light).process(negative)
        for endpoint, endpoint_name in (("K75P", "k75p_projector"), ("D65", "d65_scan")):
            value = scan_spectral_density(
                printed.spectral_density,
                printed.wavelengths_nm,
                endpoint=endpoint_name,  # type: ignore[arg-type]
                chromatic_adaptation=endpoint == "K75P",
            ).linear_srgb
            outputs[endpoint][key] = value
            policy, envelope, count = key
            clipping[f"{endpoint}_{policy}_e{envelope:g}_c{count}x"] = float(
                np.mean(value > 1.0)
            )

    scales = {
        endpoint: float(
            np.percentile(np.maximum(cases[("fixed_per_point", 1.0, 1)], 0.0), 99.7)
        )
        for endpoint, cases in outputs.items()
    }
    indexes = {}
    for endpoint, cases in outputs.items():
        indexes[endpoint] = {}
        for policy in ENERGY_POLICIES:
            pngs = {}
            for envelope in ENVELOPE_SCALES:
                for count in COUNT_MULTIPLIERS:
                    key = (policy, envelope, count)
                    pngs[(envelope, count)] = _write_png(
                        _normalize_preview(cases[key], scales[endpoint]),
                        directory / f"{endpoint.lower()}_{policy}_e{envelope:g}_c{count}x.png",
                    )
            index = directory / f"index_{endpoint.lower()}_{policy}.svg"
            _density_sheet(index, endpoint, policy, pngs)
            indexes[endpoint][policy] = str(index)

    source_scale = max(
        float(np.max(sources[("fixed_per_point", envelope, count)]))
        for envelope in ENVELOPE_SCALES
        for count in COUNT_MULTIPLIERS
    )
    source_pngs = {}
    for envelope in ENVELOPE_SCALES:
        for count in COUNT_MULTIPLIERS:
            scalar = sources[("fixed_per_point", envelope, count)][..., 0] / source_scale
            preview = np.repeat(np.sqrt(np.clip(scalar, 0.0, 1.0))[..., None], 3, axis=-1)
            source_pngs[(envelope, count)] = _write_png(
                preview, directory / f"source_diagnostic_e{envelope:g}_c{count}x.png"
            )
    source_index = directory / "index_source_density.svg"
    _density_sheet(source_index, "SOURCE", "fixed per-point source diagnostic", source_pngs)

    reference_metrics = None
    reference_index = None
    if reference_frame is not None:
        reference_metrics, reference_crop, reference_mask = analyze_reference_frame(
            reference_frame
        )
        crop_path = _write_png(reference_crop, directory / "reference_native_roi.png")
        mask_path = _write_png(reference_mask, directory / "reference_resolved_mask.png")
        reference_index = directory / "index_reference.svg"
        _sheet(
            reference_index,
            "REFERENCE",
            "native Dragon Ball frame; coarse resolved-glint mask",
            ("native-pixel ROI", "threshold mask"),
            [("block 14685005", [crop_path, mask_path])],
        )

    matched_energies = [
        source_energies[("matched_total", envelope, count)]
        for envelope in ENVELOPE_SCALES
        for count in COUNT_MULTIPLIERS
    ]
    fixed_energy_by_count = {
        count: np.mean(
            [
                source_energies[("fixed_per_point", envelope, count)]
                for envelope in ENVELOPE_SCALES
            ]
        )
        for count in COUNT_MULTIPLIERS
    }
    checks = {
        "count_and_envelope_axes_are_complete": len(source_records)
        == len(ENERGY_POLICIES) * len(ENVELOPE_SCALES) * len(COUNT_MULTIPLIERS),
        "matched_policy_conserves_total_energy": bool(
            np.ptp(matched_energies) / baseline_energy < 2e-15
        ),
        "fixed_per_point_energy_increases_with_count": bool(
            all(
                fixed_energy_by_count[a] < fixed_energy_by_count[b]
                for a, b in pairwise(COUNT_MULTIPLIERS)
            )
        ),
        "per_point_raster_energy_is_preserved": max(energy_errors, default=0.0) < 2e-15,
        "all_outputs_are_finite": all(
            np.all(np.isfinite(value)) for cases in outputs.values() for value in cases.values()
        ),
    }
    payload = {
        "benchmark": "phase21_shimmer_density_envelope_v1",
        "base_count": BASE_COUNT,
        "count_multipliers": COUNT_MULTIPLIERS,
        "envelope_scales": ENVELOPE_SCALES,
        "energy_policies": ENERGY_POLICIES,
        "halation_scale": HALATION_SCALE,
        "placement_attempts_for_max_population": placement_attempts,
        "baseline_source_energy": baseline_energy,
        "fixed_calibration": {
            "background_scale": background_scale,
            "glint_scale": glint_scale,
            "endpoint_scales": scales,
        },
        "source_records": source_records,
        "reference_frame_metrics": reference_metrics,
        "clipping_fractions": clipping,
        "indexes": indexes,
        "source_index": str(source_index),
        "reference_index": str(reference_index) if reference_index else None,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"shimmer-density checks failed: {failed}")
    return ShimmerDensityResult(
        directory, Path(indexes["K75P"]["matched_total"]), metrics, checks
    )
