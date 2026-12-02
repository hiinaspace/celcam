"""Phase 3 named-path ghost geometry, energy, coating, and field fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.fixtures.lens import _off_axis_scene
from celcam.optics.coating import SingleLayerCoating, uncoated_normal_reflectance
from celcam.optics.ghost import GhostPath, enumerate_double_reflections, trace_ghost_from_film
from celcam.optics.paraxial import cardinal_results
from celcam.optics.prescription import parse_pbrt_lens
from celcam.optics.raytrace import Ray
from celcam.scene.spec import BandSpec, FilmSpec, SamplerSpec, SceneSpec, SensorSpec

ROOT = Path(__file__).resolve().parents[3]
LENS = ROOT / "data" / "lenses" / "dgauss.50mm.dat"


def _film_ray(lens, film_x: float = 0.0) -> Ray:
    rear_z = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    film_distance = cardinal_results(lens).bfd_m
    return Ray(
        np.array([film_x, 0.0, rear_z + film_distance]),
        np.array([-film_x, 0.0, -film_distance]),
    )


@fixture(
    name="f50_named_ghost_paths",
    description="Named double-reflection paths have explicit geometry and Fresnel energy",
)
def named_ghost_paths(ctx: FixtureContext) -> None:
    lens = parse_pbrt_lens(LENS)
    paths = enumerate_double_reflections(lens)
    ctx.log.check_absolute(
        "double_reflection_path_count",
        float(len(paths)),
        45.0,
        tol=0.0,
        note="ten refracting surfaces produce 10 choose 2 named paths; stop excluded",
    )
    for path in (GhostPath(0, 1), GhostPath(2, 4), GhostPath(6, 9), GhostPath(9, 10)):
        result = trace_ghost_from_film(_film_ray(lens), lens, path)
        ctx.log.check_absolute(
            f"{path.name}_returns_to_scene",
            float(result.ray is not None and result.ray.direction[2] < 0.0),
            1.0,
            tol=0.0,
            note="two specular reflections restore the film-to-scene propagation direction",
        )
        ctx.metrics[f"{path.name}_on_axis_throughput"] = result.throughput

    path = GhostPath(2, 4)
    baseline = trace_ghost_from_film(_film_ray(lens, 5e-4), lens, path)
    changed = lens.model_copy(
        update={
            "surfaces": (
                lens.surfaces[0].model_copy(
                    update={"radius_mm": lens.surfaces[0].radius_mm * 1.1}
                ),
                *lens.surfaces[1:],
            )
        }
    )
    perturbed = trace_ghost_from_film(_film_ray(changed, 5e-4), changed, path)
    assert baseline.ray is not None and perturbed.ray is not None
    angle_shift = abs(
        np.arctan2(baseline.ray.direction[0], -baseline.ray.direction[2])
        - np.arctan2(perturbed.ray.direction[0], -perturbed.ray.direction[2])
    )
    ctx.log.check_absolute(
        "prescription_change_moves_ghost_ray",
        float(angle_shift > 1e-6),
        1.0,
        tol=0.0,
        note="a declared first-surface radius perturbation changes named-path geometry",
    )
    ctx.metrics["radius_perturbation_ghost_angle_shift_rad"] = float(angle_shift)

    coating = SingleLayerCoating(film_index=1.38, design_wavelength_nm=550.0)
    coated = float(coating.reflectance(550.0, 1.67))
    uncoated = float(uncoated_normal_reflectance(1.0, 1.67))
    ctx.log.check_absolute(
        "coating_reduces_reflection",
        float(coated < uncoated),
        1.0,
        tol=0.0,
        note="single-layer design-wavelength reflectance is below bare glass",
    )


def _ghost_point_scene(
    object_height: float,
    *,
    spp: int = 8192,
    exposure_time: float = 1.0,
    aperture_diameter_mm: float | None = None,
) -> SceneSpec:
    scene, _ = _off_axis_scene(spp, object_height=object_height, exposure_time=exposure_time)
    return scene.model_copy(
        update={
            "name": f"ghost_point_{object_height:+.3f}",
            "sensor": scene.sensor.model_copy(
                update={
                    "ghost_path": (2, 4),
                    "aperture_diameter_mm": aperture_diameter_mm,
                }
            ),
        }
    )


def _centroid(image: np.ndarray) -> tuple[float, float, float]:
    rows, columns = np.indices(image.shape)
    energy = float(np.sum(image))
    return (
        energy,
        float(np.sum(columns * image) / energy),
        float(np.sum(rows * image) / energy),
    )


def _coating_scene(coated: bool, spp: int = 16384) -> SceneSpec:
    bands = [
        BandSpec.triangular("blue", 450.0, 30.0),
        BandSpec.triangular("green", 550.0, 30.0),
        BandSpec.triangular("red", 650.0, 30.0),
    ]
    return SceneSpec(
        name="coated_ghost" if coated else "bare_ghost",
        description="on-axis constant field through named ghost g06_09",
        film=FilmSpec(width=1, height=1, bands=bands),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 1.0],
            lens_file=str(LENS),
            film_diagonal_mm=0.001,
            ghost_path=(6, 9),
            coated_surfaces=(6, 9) if coated else (),
            coating_film_index=1.38 if coated else None,
            coating_design_wavelength_nm=550.0,
        ),
        sampler=SamplerSpec(sample_count=spp),
        objects={"environment": {"type": "constant", "radiance": 1.0}},
    )


@fixture(
    name="f51_rendered_ghosts",
    description="Point-source ghosts respond to field, exposure, aperture, and coating",
    slow=True,
)
def rendered_ghosts(ctx: FixtureContext) -> None:
    images = {
        field: ctx.render(_ghost_point_scene(field), seed=3).image.channel("flat")
        for field in (-0.1, 0.0, 0.1)
    }
    metrics = {field: _centroid(image) for field, image in images.items()}
    negative, center, positive = (metrics[field] for field in (-0.1, 0.0, 0.1))
    ctx.log.check_absolute(
        "field_order_moves_ghost",
        float(negative[1] < center[1] < positive[1]),
        1.0,
        tol=0.0,
        note="targeted centroid follows source field angle without image-space flare",
    )
    ctx.log.check_absolute(
        "field_symmetry_x",
        negative[1] + positive[1],
        63.0,
        tol=0.65,
        note=("rotational symmetry; six-seed 8192-spp sweep measured <=0.526 px error"),
    )
    ctx.log.check(
        "field_symmetry_energy",
        positive[0] / negative[0],
        1.0,
        tol=0.08,
        note="targeted integrated ghost energy, with bound from multi-seed convergence",
    )

    double = ctx.render(_ghost_point_scene(0.1, exposure_time=2.0), seed=3).image.channel(
        "flat"
    )
    ctx.log.check(
        "ghost_exposure_linearity",
        float(np.sum(double) / positive[0]),
        2.0,
        tol=1e-5,
        note="paired samples isolate exposure scaling of the named ghost",
    )
    narrow = _centroid(
        ctx.render(_ghost_point_scene(0.1, aperture_diameter_mm=8.0), seed=3).image.channel(
            "flat"
        )
    )
    ctx.log.check_absolute(
        "narrow_aperture_reduces_ghost_energy",
        float(narrow[0] < 0.75 * positive[0]),
        1.0,
        tol=0.0,
        note="mechanical stop clipping changes the traced ghost, not a post-process mask",
    )
    ctx.log.check_absolute(
        "narrow_aperture_moves_ghost_centroid",
        float(abs(narrow[1] - positive[1]) > 1.0),
        1.0,
        tol=0.0,
        note="aperture selects a different subset of aberrated named-path rays",
    )

    bare = ctx.render(_coating_scene(False), seed=7).image
    coated = ctx.render(_coating_scene(True), seed=7).image
    ratios = {
        band: float(coated.channel(band)[0, 0] / bare.channel(band)[0, 0])
        for band in ("blue", "green", "red")
    }
    ctx.log.check_absolute(
        "coating_reduces_ghost_all_bands",
        float(all(value < 1.0 for value in ratios.values())),
        1.0,
        tol=0.0,
        note="coating changes named-path energy through interface Fresnel factors",
    )
    ctx.log.check_absolute(
        "quarter_wave_coating_spectral_minimum",
        float(ratios["green"] < ratios["blue"] and ratios["green"] < ratios["red"]),
        1.0,
        tol=0.0,
        note="550 nm quarter-wave design suppresses green ghost energy most strongly",
    )
    ctx.metrics["field_metrics"] = {
        str(field): {"energy": values[0], "centroid_x": values[1], "centroid_y": values[2]}
        for field, values in metrics.items()
    }
    ctx.metrics["coated_to_bare_band_ratios"] = ratios
