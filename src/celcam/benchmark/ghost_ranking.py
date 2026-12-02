"""Field-aware ranking and isolated rendering of named lens-ghost paths (p18-02)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.benchmark.static_shimmer import _layers, _moments, _scene
from celcam.film import load_vision3_500t
from celcam.fixtures.lens import DATA
from celcam.imageio import SpectralImage, write_exr
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.ghost import enumerate_double_reflections, trace_ghost_from_film
from celcam.optics.paraxial import finite_conjugate
from celcam.optics.prescription import LensPrescription, parse_pbrt_lens
from celcam.optics.raytrace import Ray
from celcam.render import RenderResult, render
from celcam.scene.artwork import write_artwork_png

SUN_ANGULAR_DIAMETER_DEG = 0.53
SOURCE_PLANE_WIDTH_M = 0.72
OBJECT_DISTANCE_M = 2.0


@dataclass(frozen=True)
class GhostRank:
    name: str
    surfaces: tuple[int, int]
    valid_fraction: float
    mean_throughput: float
    min_throughput: float
    max_throughput: float
    score: float
    classification: str


@dataclass(frozen=True)
class GhostRankingResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def build_canonical_flare_source(
    resolution: int,
    *,
    position_uv: tuple[float, float] = (0.68, 0.38),
    occluded: bool = False,
    supersample: int = 4,
) -> np.ndarray:
    """A unit-energy 0.53-degree sun disk on the declared finite source plane."""
    if resolution < 32 or supersample < 1:
        raise ValueError("resolution must be >=32 and supersample must be positive")
    size = resolution * supersample
    diameter_m = 2.0 * OBJECT_DISTANCE_M * np.tan(np.deg2rad(SUN_ANGULAR_DIAMETER_DEG / 2.0))
    radius_px = 0.5 * diameter_m / SOURCE_PLANE_WIDTH_M * size
    yy, xx = np.indices((size, size))
    cx, cy = position_uv[0] * size, position_uv[1] * size
    support = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= radius_px**2
    if occluded:
        # A hard foreground edge crossing 40% into the disk. This is an
        # occlusion transfer test, not a palm-leaf reconstruction.
        support &= xx + 0.5 > cx - 0.4 * radius_px
    field = support.astype(np.float64)
    field /= float(np.sum(field))
    return np.repeat(field[..., None], 3, axis=-1)


def _field_rays(
    lens: LensPrescription, object_distance_m: float = 2.0, grid_size: int = 5
) -> tuple[Ray, ...]:
    conjugate = finite_conjugate(lens, object_distance_m)
    rear_z = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    film_z = rear_z + conjugate.image_distance_m
    extent = 0.004
    return tuple(
        Ray(
            np.array([x, y, film_z]),
            np.array([-x, -y, -conjugate.image_distance_m]),
        )
        for y in np.linspace(-extent, extent, grid_size)
        for x in np.linspace(-extent, extent, grid_size)
    )


def rank_ghost_paths(
    lens: LensPrescription,
    *,
    grid_size: int = 5,
    negligible_relative_score: float = 0.01,
) -> tuple[GhostRank, ...]:
    """Rank all named paths with the float64 oracle over a declared film grid."""
    rays = _field_rays(lens, grid_size=grid_size)
    provisional = []
    for path in enumerate_double_reflections(lens):
        results = [trace_ghost_from_film(ray, lens, path) for ray in rays]
        throughputs = np.array(
            [result.throughput for result in results if result.transmitted], dtype=np.float64
        )
        valid_fraction = len(throughputs) / len(rays)
        mean = float(np.mean(throughputs)) if len(throughputs) else 0.0
        provisional.append((path, valid_fraction, mean, throughputs))
    peak = max(valid_fraction * mean for _, valid_fraction, mean, _ in provisional)
    rows = []
    for path, valid_fraction, mean, throughputs in provisional:
        score = valid_fraction * mean
        if valid_fraction < 0.8:
            classification = "field-blocked"
        elif score < negligible_relative_score * peak:
            classification = "negligible-oracle-throughput"
        else:
            classification = "render-candidate"
        rows.append(
            GhostRank(
                path.name,
                (path.first_surface, path.second_surface),
                valid_fraction,
                mean,
                float(np.min(throughputs)) if len(throughputs) else 0.0,
                float(np.max(throughputs)) if len(throughputs) else 0.0,
                score,
                classification,
            )
        )
    return tuple(sorted(rows, key=lambda row: row.score, reverse=True))


def run_ghost_ranking(
    out_dir: Path | None = None,
    *,
    resolution: int = 128,
    spp: int = 512,
    seed: int = 211,
    candidate_count: int = 8,
    render_fn: Callable[[object], RenderResult] | None = None,
) -> GhostRankingResult:
    directory = out_dir or RUN_ROOT / new_run_id("ghost-ranking")
    directory.mkdir(parents=True, exist_ok=True)
    lens = parse_pbrt_lens(DATA)
    ranking = rank_ghost_paths(lens)
    candidates = [row for row in ranking if row.classification == "render-candidate"][
        :candidate_count
    ]
    stock = load_vision3_500t()
    source = build_canonical_flare_source(resolution)
    source_path = write_exr(
        SpectralImage(source.astype(np.float32), ("R", "G", "B")),
        directory / "source_canonical_sun.exr",
    )
    source_png = write_artwork_png(
        source / float(np.max(source)), directory / "source_canonical_sun.png"
    )
    do_render = render if render_fn is None else render_fn
    plates: dict[str, np.ndarray] = {}
    convergence: dict[str, dict[str, Any]] = {}
    records = []
    direct_spec = _scene(
        source_path,
        stock.bands(),
        size=resolution,
        spp=spp,
        focus_offset_mm=0.0,
        seed=seed,
    )
    direct_result = do_render(direct_spec)
    direct_plate = _layers(direct_result)
    direct_png = _write_png(
        _normalize_preview(direct_plate), directory / "direct_canonical_sun.png"
    )
    for row in candidates:
        base = _scene(
            source_path,
            stock.bands(),
            size=resolution,
            spp=spp,
            focus_offset_mm=0.0,
            seed=seed,
        )
        spec = base.model_copy(
            update={
                "name": f"isolated_ghost_{row.name}",
                "sensor": base.sensor.model_copy(update={"ghost_path": row.surfaces}),
            }
        )
        result = do_render(spec)
        plate = _layers(result)
        plates[row.name] = plate
        low_spec = spec.model_copy(
            update={
                "sampler": spec.sampler.model_copy(update={"sample_count": max(1, spp // 4)}),
                "seed": seed + 1009,
            }
        )
        low_result = do_render(low_spec)
        low_plate = _layers(low_result)
        full_metric, low_metric = _moments(plate), _moments(low_plate)
        mean_signal = np.maximum((plate + low_plate) / 2.0, 0.0)
        support = np.sum(mean_signal, axis=-1) > 0.01 * float(
            np.max(np.sum(mean_signal, axis=-1))
        )
        pixel_delta = np.sum(np.abs(plate - low_plate), axis=-1)
        pixel_signal = np.sum(mean_signal, axis=-1)
        convergence[row.name] = {
            "full_spp": spp,
            "full_seed": result.seed,
            "quarter_spp": max(1, spp // 4),
            "quarter_seed": low_result.seed,
            "relative_energy_difference": abs(
                float(full_metric["energy"]) - float(low_metric["energy"])
            )
            / max(float(full_metric["energy"]), 1e-30),
            "centroid_distance_px": float(
                np.linalg.norm(
                    np.asarray(full_metric["centroid_xy"])
                    - np.asarray(low_metric["centroid_xy"])
                )
            ),
            "r80_difference_px": abs(
                float(full_metric["encircled_energy_radius_px"]["0.8"])
                - float(low_metric["encircled_energy_radius_px"]["0.8"])
            ),
            "p95_relative_pixel_delta": float(
                np.percentile(pixel_delta[support], 95)
                / max(float(np.mean(pixel_signal[support])), 1e-30)
            ),
        }
        write_exr(
            SpectralImage(plate.astype(np.float32), ("film_red", "film_green", "film_blue")),
            directory / f"ghost_{row.name}.exr",
        )
        records.append(
            {
                "path": row.name,
                "scene_hash": spec.content_hash(),
                "scene": spec.manifest_dict(),
                "seed": result.seed,
                "seconds": result.seconds,
                "quarter_spp_seconds": low_result.seconds,
                "render_metrics": _moments(plate),
                "oracle": asdict(row),
            }
        )
    fixed_scale = float(
        np.percentile(
            np.maximum(np.concatenate([plate.reshape(-1, 3) for plate in plates.values()]), 0),
            99.5,
        )
    )
    fixed_panels = []
    normalized_panels = []
    for row in candidates:
        plate = plates[row.name]
        fixed_panels.append(
            (
                f"{row.name} | oracle {row.score:.3e}",
                _write_png(
                    _normalize_preview(plate, fixed_scale),
                    directory / f"ghost_{row.name}_fixed.png",
                ),
            )
        )
        normalized_panels.append(
            (
                f"{row.name} | normalized geometry only",
                _write_png(
                    _normalize_preview(plate), directory / f"ghost_{row.name}_normalized.png"
                ),
            )
        )
    index = directory / "index.svg"
    _contact_sheet(
        index,
        fixed_panels,
        [
            "one fixed scale exposes relative path energy; no per-path normalization",
            "top oracle candidates only; dense shimmer composition is not yet authorized",
        ],
    )
    normalized_index = directory / "normalized_geometry.svg"
    _contact_sheet(
        normalized_index,
        normalized_panels,
        ["geometry diagnostic only; every panel is normalized independently"],
    )
    context_index = directory / "source_and_direct.svg"
    _contact_sheet(
        context_index,
        [("0.53 degree authored source", source_png), ("focused direct", direct_png)],
        ["off-axis canonical sun instrument; both panels normalized for geometry"],
    )
    rendered_energy = {
        name: float(np.sum(np.maximum(value, 0.0))) for name, value in plates.items()
    }
    resolved = {
        name: bool(
            metric["relative_energy_difference"] < 0.10
            and metric["centroid_distance_px"] < 2.0
            and metric["r80_difference_px"] < 2.0
            and metric["p95_relative_pixel_delta"] < 1.0
        )
        for name, metric in convergence.items()
    }
    selected: list[str] = []
    redundancy: dict[str, dict[str, object]] = {}
    for name in sorted(plates, key=rendered_energy.__getitem__, reverse=True):
        if not resolved[name]:
            redundancy[name] = {"classification": "unresolved", "redundant_with": None}
            continue
        candidate = np.maximum(plates[name], 0.0).ravel()
        redundant_with = None
        best_correlation = 0.0
        for accepted in selected:
            reference = np.maximum(plates[accepted], 0.0).ravel()
            correlation = float(
                np.dot(candidate, reference)
                / max(float(np.linalg.norm(candidate) * np.linalg.norm(reference)), 1e-30)
            )
            if correlation > best_correlation:
                best_correlation, redundant_with = correlation, accepted
        if best_correlation >= 0.995:
            redundancy[name] = {
                "classification": "render-redundant",
                "redundant_with": redundant_with,
                "normalized_cosine_similarity": best_correlation,
            }
        else:
            selected.append(name)
            redundancy[name] = {
                "classification": "selected-for-dense-gate",
                "redundant_with": None,
                "maximum_prior_similarity": best_correlation,
            }
    checks = {
        "all_45_paths_are_ranked": len(ranking) == 45,
        "stop_surface_is_absent": all(5 not in row.surfaces for row in ranking),
        "ranking_is_monotonic": all(a.score >= b.score for a, b in pairwise(ranking)),
        "blocked_and_negligible_paths_are_not_rendered": all(
            row.classification == "render-candidate" for row in candidates
        ),
        "rendered_paths_have_finite_positive_energy": all(
            np.isfinite(value) and value > 0.0 for value in rendered_energy.values()
        ),
        "at_least_one_path_meets_convergence_budget": bool(selected),
        "only_resolved_nonredundant_paths_are_selected": all(
            resolved[name] and redundancy[name]["classification"] == "selected-for-dense-gate"
            for name in selected
        ),
        "prescription_limitation_is_explicit": "monochromatic"
        in (lens.provenance.notes or "").lower(),
        "canonical_source_is_unit_energy": bool(np.allclose(np.sum(source, axis=(0, 1)), 1.0)),
    }
    payload = {
        "benchmark": "phase18_named_ghost_ranking_v1",
        "canonical_source": {
            "angular_diameter_deg": SUN_ANGULAR_DIAMETER_DEG,
            "object_distance_m": OBJECT_DISTANCE_M,
            "source_plane_width_m": SOURCE_PLANE_WIDTH_M,
            "position_uv": [0.68, 0.38],
            "integrated_rgb_energy": np.sum(source, axis=(0, 1)).tolist(),
            "context_sheet": str(context_index),
        },
        "oracle": {
            "grid": "5x5 film points spanning +/-4 mm in x and y",
            "score": "valid_fraction * mean scalar Fresnel throughput",
            "negligible_threshold": "below 1% of peak oracle score",
            "limitation": (
                "bundled D-Gauss prescription is monochromatic/no dispersion; wavelength-aware "
                "ghost geometry ranking is unavailable and is not inferred"
            ),
        },
        "ranking": [asdict(row) for row in ranking],
        "rendered_candidates": records,
        "rendered_energy": rendered_energy,
        "convergence": convergence,
        "convergence_thresholds": {
            "relative_energy_difference": 0.10,
            "centroid_distance_px": 2.0,
            "r80_difference_px": 2.0,
            "p95_relative_pixel_delta": 1.0,
        },
        "resolved": resolved,
        "redundancy": redundancy,
        "selected_for_dense_gate": selected,
        "fixed_preview_scale": fixed_scale,
        "normalized_geometry_sheet": str(normalized_index),
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        raise AssertionError(
            f"ghost-ranking checks failed: {[k for k, v in checks.items() if not v]}"
        )
    return GhostRankingResult(directory, index, metrics, checks)
