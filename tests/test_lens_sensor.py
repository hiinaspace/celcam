from pathlib import Path

import mitsuba as mi
import numpy as np
import pytest
from pydantic import ValidationError

from celcam.determinism import configure
from celcam.optics.ghost import GhostPath, trace_ghost_from_film
from celcam.optics.paraxial import cardinal_results
from celcam.optics.prescription import parse_pbrt_lens
from celcam.optics.raytrace import Ray, trace_scene_to_film
from celcam.scene.spec import SensorSpec

ROOT = Path(__file__).parents[1]


def test_drjit_sensor_ray_matches_scalar_reverse_trace() -> None:
    configure()
    from celcam.optics.sensor import register_compound_lens_sensor

    register_compound_lens_sensor()
    lens_path = ROOT / "data/lenses/dgauss.50mm.dat"
    lens = parse_pbrt_lens(lens_path)
    film_distance = cardinal_results(lens).bfd_m
    film_diagonal = 0.01
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path"},
            "sensor": {
                "type": "compound_lens",
                "lens_file": str(lens_path),
                "film_diagonal_mm": film_diagonal * 1000,
                "film": {"type": "hdrfilm", "width": 10, "height": 10},
                "sampler": {"type": "independent", "sample_count": 1},
            },
            "environment": {"type": "constant"},
        }
    )
    sensor = scene.sensors()[0]
    ray, _ = sensor.sample_ray(
        mi.Float(0.0),
        mi.Float(0.2),
        mi.Point2f(0.4, 0.5),
        mi.Point2f(0.5, 0.5),
        mi.Bool(True),
    )

    film_x = (0.5 - 0.4) * film_diagonal / np.sqrt(2.0)
    scalar = trace_scene_to_film(
        Ray(
            np.array([film_x, 0.0, -film_distance]),
            np.array([-film_x, 0.0, film_distance]),
        ),
        lens.reversed(),
    )
    assert scalar.ray is not None
    # Mitsuba's configured LLVM variant uses float32 ray geometry; the scalar
    # oracle is float64, so this bound is representation precision, not optics fit.
    np.testing.assert_allclose(np.array(ray.d).ravel(), scalar.ray.direction, atol=1e-6)

    _, _, throughput = sensor._trace_from_film(  # ty: ignore[unresolved-attribute]
        mi.Point3f(0.0, 0.0, 0.0),
        mi.Vector3f(0.0, 0.0, 1.0),
        mi.Float(587.6),
        mi.Bool(True),
    )
    expected_throughput = 1.0
    medium = 1.0
    for surface in lens.surfaces:
        if surface.is_stop:
            continue
        next_medium = surface.index_after
        expected_throughput *= 4.0 * medium * next_medium / (medium + next_medium) ** 2
        medium = next_medium
    np.testing.assert_allclose(float(throughput[0]), expected_throughput, rtol=2e-6)


def test_compound_sensor_spec_requires_lens_and_valid_blade_count() -> None:
    with pytest.raises(ValidationError):
        SensorSpec(type="compound_lens")
    with pytest.raises(ValidationError):
        SensorSpec(
            type="compound_lens", lens_file="lens.dat", film_diagonal_mm=20.0, aperture_blades=2
        )
    assert (
        SensorSpec(
            type="compound_lens",
            lens_file="lens.dat",
            film_diagonal_mm=20.0,
            aperture_blades=6,
        ).aperture_blades
        == 6
    )


def test_drjit_named_ghost_matches_scalar_oracle() -> None:
    configure()
    from celcam.optics.sensor import register_compound_lens_sensor

    register_compound_lens_sensor()
    lens_path = ROOT / "data/lenses/dgauss.50mm.dat"
    lens = parse_pbrt_lens(lens_path)
    film_distance = cardinal_results(lens).bfd_m
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path"},
            "sensor": {
                "type": "compound_lens",
                "lens_file": str(lens_path),
                "ghost_path": "6,9",
                "film_diagonal_mm": 10.0,
                "film": {"type": "hdrfilm", "width": 4, "height": 4},
                "sampler": {"type": "independent", "sample_count": 1},
            },
            "environment": {"type": "constant"},
        }
    )
    sensor = scene.sensors()[0]
    _, direction, throughput = sensor._trace_from_film(  # ty: ignore[unresolved-attribute]
        mi.Point3f(0.0, 0.0, 0.0),
        mi.Vector3f(0.0, 0.0, 1.0),
        mi.Float(587.6),
        mi.Bool(True),
    )
    rear_z = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    scalar = trace_ghost_from_film(
        Ray(
            np.array([0.0, 0.0, rear_z + film_distance]),
            np.array([0.0, 0.0, -1.0]),
        ),
        lens,
        GhostPath(6, 9),
    )
    assert scalar.ray is not None
    sensor_direction_original = np.array([direction.x[0], direction.y[0], -direction.z[0]])
    np.testing.assert_allclose(sensor_direction_original, scalar.ray.direction, atol=1e-6)
    np.testing.assert_allclose(float(throughput[0]), scalar.throughput, rtol=3e-6)


def _emitter_scene(sensor_z: float, patch_z: float) -> "mi.Scene":
    from celcam.optics.sensor import register_compound_lens_sensor

    register_compound_lens_sensor()
    return mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path"},
            "sensor": {
                "type": "compound_lens",
                "lens_file": str(ROOT / "data/lenses/dgauss.50mm.dat"),
                "film_diagonal_mm": 20.0,
                "to_world": mi.ScalarTransform4f().look_at(
                    origin=[0.0, 0.0, sensor_z],
                    target=[0.0, 0.0, sensor_z + 1.0],
                    up=[0.0, 1.0, 0.0],
                ),
                "film": {
                    "type": "hdrfilm",
                    "width": 24,
                    "height": 16,
                    "pixel_format": "luminance",
                },
                "sampler": {"type": "independent", "sample_count": 64},
            },
            "patch": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f()
                .translate([0.0, 0.0, patch_z])
                .rotate([0.0, 1.0, 0.0], 180.0)
                .scale([0.04, 0.03, 1.0]),
                "emitter": {
                    "type": "area",
                    "radiance": {"type": "rgb", "value": [5.0, 5.0, 5.0]},
                },
            },
        }
    )


def test_translated_sensor_images_like_scene_moved() -> None:
    """Sensor translation applies to ray origins only (it used to also offset directions)."""
    configure()
    reference = np.array(mi.render(_emitter_scene(0.0, 1.0), spp=64, seed=3))
    shifted = np.array(mi.render(_emitter_scene(-0.5, 0.5), spp=64, seed=3))
    assert reference.max() > 0.0, "reference render is black; the test would be vacuous"
    assert shifted.max() > 0.0, "translated sensor rendered black"
    np.testing.assert_allclose(shifted, reference, rtol=2e-2, atol=2e-3 * reference.max())
