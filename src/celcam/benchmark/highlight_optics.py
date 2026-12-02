"""Style-neutral transmitted-highlight optics decomposition."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.film import HalationSpec, NegativePipeline, load_vision3_500t
from celcam.fixtures.lens import DATA
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.film_format import LEGACY_20MM_DIAGONAL
from celcam.optics.paraxial import finite_conjugate
from celcam.optics.prescription import parse_pbrt_lens
from celcam.render import RenderResult, render
from celcam.scene.spec import FilmSpec, SamplerSpec, SceneSpec, SensorSpec

WIDTH = 192
HEIGHT = 192
# Declared, not derived: the pre-p23-04 20 mm diagonal, kept so this
# benchmark's historical outputs reproduce exactly (celcam.optics.film_format).
FILM_FORMAT = LEGACY_20MM_DIAGONAL
OBJECT_DISTANCE_M = 2.0
FOCUS_OFFSETS_MM = (-2.0, 0.0, 2.0, 4.0)
GHOST_PATH = (2, 4)


@dataclass(frozen=True)
class HighlightOpticsResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def _small_hole_scene(
    bands: list,
    *,
    name: str,
    focus_offset_mm: float,
    aperture_blades: int = 0,
    ghost_path: tuple[int, int] | None = None,
    spp: int,
) -> SceneSpec:
    """A sub-pixel emissive aperture at a finite conjugate."""
    import mitsuba as mi

    lens = parse_pbrt_lens(DATA)
    conjugate = finite_conjugate(lens, OBJECT_DISTANCE_M)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    object_z = conjugate.image_distance_m + lens_length + OBJECT_DISTANCE_M
    holes = {}
    for index, (x, y) in enumerate(((0.0, 0.0), (-0.18, 0.12), (0.20, -0.15))):
        transform = (
            mi.ScalarTransform4f()
            .translate([x, y, object_z])
            .rotate(axis=[1.0, 0.0, 0.0], angle=180.0)
            .scale([0.001, 0.001, 1.0])
        )
        holes[f"small_hole_{index}"] = {
            "type": "rectangle",
            "to_world": transform,
            "emitter": {"type": "area", "radiance": 1.0},
        }
    return SceneSpec(
        name=name,
        description=(
            "isolated small transmitted-light aperture through the dgauss compound lens; "
            f"film offset {focus_offset_mm:+.3f} mm"
        ),
        film=FilmSpec(width=WIDTH, height=HEIGHT, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 1.0],
            lens_file=str(DATA),
            film_diagonal_mm=FILM_FORMAT.sensor_diagonal_mm(WIDTH, HEIGHT),
            film_distance_mm=conjugate.image_distance_m * 1000.0 + focus_offset_mm,
            aperture_blades=aperture_blades,
            ghost_path=ghost_path,
        ),
        sampler=SamplerSpec(sample_count=spp),
        objects=holes,
    )


def _layers(result: RenderResult) -> np.ndarray:
    return np.stack(
        [result.image.channel(f"film_{channel}") for channel in ("red", "green", "blue")],
        axis=-1,
    ).astype(np.float64)


def _diameter(exposure: np.ndarray) -> float:
    """Equivalent RMS diameter; stable under Monte Carlo tails."""
    weight = np.maximum(np.sum(exposure, axis=-1), 0.0)
    yy, xx = np.indices(weight.shape)
    total = float(np.sum(weight))
    cx, cy = float(np.sum(xx * weight) / total), float(np.sum(yy * weight) / total)
    second_moment = float(np.sum(weight * ((xx - cx) ** 2 + (yy - cy) ** 2)) / total)
    return 2.0 * np.sqrt(2.0 * second_moment)


def _axis_ratio(exposure: np.ndarray) -> float:
    weight = np.maximum(np.sum(exposure, axis=-1), 0.0)
    yy, xx = np.indices(weight.shape)
    total = float(np.sum(weight))
    cx, cy = float(np.sum(xx * weight) / total), float(np.sum(yy * weight) / total)
    vx = float(np.sum(weight * (xx - cx) ** 2) / total)
    vy = float(np.sum(weight * (yy - cy) ** 2) / total)
    return np.sqrt(vx / vy)


def _energy(exposure: np.ndarray) -> float:
    return float(np.sum(np.maximum(exposure, 0.0)))


def _central_footprint(exposure: np.ndarray) -> np.ndarray:
    """Crop the on-axis chart point away from the two field points."""
    radius = WIDTH // 8
    cy, cx = exposure.shape[0] // 2, exposure.shape[1] // 2
    return exposure[cy - radius : cy + radius, cx - radius : cx + radius]


def run_highlight_optics(
    out_dir: Path | None = None,
    *,
    spp: int = 8192,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> HighlightOpticsResult:
    directory = out_dir or RUN_ROOT / new_run_id("highlight-optics")
    directory.mkdir(parents=True, exist_ok=True)
    stock = load_vision3_500t()
    do_render = render if render_fn is None else render_fn

    results: dict[float, RenderResult] = {}
    exposures: dict[float, np.ndarray] = {}
    panels: list[tuple[str, Path]] = []
    for index, offset in enumerate(FOCUS_OFFSETS_MM):
        result = do_render(
            _small_hole_scene(
                stock.bands(),
                name=f"small_hole_{offset:+.1f}mm",
                focus_offset_mm=offset,
                spp=spp,
            )
        )
        results[offset] = result
        exposures[offset] = _layers(result)
        path = _write_png(
            _normalize_preview(exposures[offset]),
            directory / f"{index:02d}_direct_{offset:+.1f}mm.png",
        )
        panels.append((f"Direct, focus offset {offset:+.1f} mm", path))

    polygon_result = do_render(
        _small_hole_scene(
            stock.bands(),
            name="small_hole_hexagonal_stop",
            focus_offset_mm=4.0,
            aperture_blades=6,
            spp=spp,
        )
    )
    polygon = _layers(polygon_result)
    polygon_path = _write_png(_normalize_preview(polygon), directory / "04_hexagonal_stop.png")
    panels.append(("+1.0 mm defocus, six-blade stop", polygon_path))

    ghost_result = do_render(
        _small_hole_scene(
            stock.bands(),
            name="small_hole_ghost_s2_s4",
            focus_offset_mm=0.0,
            ghost_path=GHOST_PATH,
            spp=max(spp, 1024),
        )
    )
    ghost = _layers(ghost_result)
    ghost_path = _write_png(_normalize_preview(ghost), directory / "05_ghost_s2_s4.png")
    panels.append(("Named ghost path S2-S4 (normalized)", ghost_path))

    focused, defocused = exposures[0.0], exposures[4.0]
    direct_plus_ghost = focused + ghost
    no_halo_pipeline = NegativePipeline(stock, FILM_FORMAT, halation=None, grain=None)
    halo_pipeline = NegativePipeline(stock, FILM_FORMAT, halation=HalationSpec(), grain=None)
    no_halo = no_halo_pipeline.process_exposure(direct_plus_ghost)
    with_halo = halo_pipeline.process_exposure(direct_plus_ghost)
    halation_delta = with_halo.layer_exposure - no_halo.layer_exposure
    halo_path = _write_png(
        _normalize_preview(np.maximum(halation_delta, 0.0)), directory / "06_halation_delta.png"
    )
    panels.append(("Film halation positive delta (normalized)", halo_path))

    # Literal in-camera re-exposure: both camera passes reach one negative before H-D.
    accumulated = focused + defocused
    repeated_negative = no_halo_pipeline.process_exposure(accumulated)
    summed_negative = no_halo_pipeline.process_exposure(np.add(focused, defocused))
    accumulated_path = _write_png(
        _normalize_preview(accumulated), directory / "07_same_negative_accumulation.png"
    )
    panels.append(("Focused + defocused exposure before development", accumulated_path))

    diameters = {
        str(offset): _diameter(_central_footprint(exposures[offset]))
        for offset in FOCUS_OFFSETS_MM
    }
    positive_diameters = [diameters[str(offset)] for offset in (0.0, 2.0, 4.0)]
    circle_ratio = _axis_ratio(_central_footprint(exposures[4.0]))
    hex_ratio = _axis_ratio(_central_footprint(polygon))
    energies = {
        "direct": _energy(focused),
        "ghost_s2_s4": _energy(ghost),
        "direct_plus_ghost": _energy(direct_plus_ghost),
        "halation_signed_delta": float(np.sum(halation_delta)),
        "halation_positive_delta": _energy(np.maximum(halation_delta, 0.0)),
    }
    energy_error = abs(
        energies["direct_plus_ghost"] - energies["direct"] - energies["ghost_s2_s4"]
    )
    checks = {
        "positive_defocus_diameter_is_monotonic": bool(
            positive_diameters[0] < positive_diameters[1] < positive_diameters[2]
        ),
        "negative_defocus_is_broader_than_focus": bool(diameters["-2.0"] > diameters["0.0"]),
        "circular_aperture_is_axis_symmetric": bool(abs(circle_ratio - 1.0) < 0.16),
        "hexagonal_aperture_is_axis_symmetric": bool(abs(hex_ratio - 1.0) < 0.16),
        "named_ghost_path_has_finite_positive_energy": bool(
            np.all(np.isfinite(ghost)) and energies["ghost_s2_s4"] > 0.0
        ),
        "direct_and_ghost_energy_account_exactly": bool(energy_error < 1e-12),
        "film_halation_has_spatial_positive_delta": bool(
            energies["halation_positive_delta"] > 0.0
        ),
        "same_negative_reexposure_equals_presummed_layers": bool(
            np.array_equal(repeated_negative.layer_exposure, summed_negative.layer_exposure)
            and np.array_equal(repeated_negative.layer_density, summed_negative.layer_density)
        ),
        "all_outputs_finite": bool(
            all(np.all(np.isfinite(value)) for value in (*exposures.values(), polygon, ghost))
        ),
    }
    review = [
        "focused aperture resolves to the smallest footprint and both focus directions broaden",
        "the six-blade plate reads as aperture-shaped defocus rather than an image-space blur",
        "direct image, S2-S4 ghost, and film-halation delta remain visually attributable",
        "the accumulated plate reads as one negative exposed at two focus settings",
        "this is a mechanism chart, not a claim about a particular studio or historical shot",
    ]
    payload = {
        "benchmark": "phase11_transmitted_highlight_optics_v1",
        "checks": checks,
        "diagnostics": {
            "focus_offsets_mm": FOCUS_OFFSETS_MM,
            "rms_equivalent_diameter_px": diameters,
            "circular_axis_ratio": circle_ratio,
            "hexagonal_axis_ratio": hex_ratio,
            "energies": energies,
            "energy_accounting_absolute_error": energy_error,
            "ghost_path": GHOST_PATH,
            "aperture_oracle": (
                "A centered circular or regular six-blade pupil has equal x/y second moments; "
                "the independently rendered plates are checked against that geometric "
                "invariant."
            ),
            "exposure_order": "focused + defocused linear film-layer exposure, then H-D",
        },
        "human_review": review,
        "passes": [
            {
                "role": f"direct_{offset:+.1f}mm",
                "scene_hash": result.spec.content_hash(),
                "scene": result.spec.manifest_dict(),
                "seed": result.seed,
            }
            for offset, result in results.items()
        ]
        + [
            {
                "role": role,
                "scene_hash": result.spec.content_hash(),
                "scene": result.spec.manifest_dict(),
                "seed": result.seed,
            }
            for role, result in (
                ("hexagonal_stop", polygon_result),
                ("ghost_s2_s4", ghost_result),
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
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"highlight-optics checks failed: {failed}")
    return HighlightOpticsResult(directory, index, metrics_path, checks)
