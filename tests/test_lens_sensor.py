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
                "sample_rear_element": True,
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


@pytest.mark.parametrize("film_mm", [37.5, 45.0])
@pytest.mark.parametrize(("aperture_mm", "blades"), [(12.6, 6), (9.0, 0), (6.3, 0)])
def test_aiming_at_the_exit_pupil_only_removes_wasted_rays(
    aperture_mm, blades, film_mm
) -> None:
    """Same light as aiming at the whole rear element, no lost rays, far fewer misses."""
    configure()
    from celcam.optics.sensor import register_compound_lens_sensor

    register_compound_lens_sensor()

    def sensor(rear: bool):
        return mi.load_dict(
            {
                "type": "compound_lens",
                "lens_file": str(ROOT / "data/lenses/dgauss.50mm.dat"),
                "film_diagonal_mm": 27.0,
                "film_distance_mm": film_mm,
                "aperture_diameter_mm": aperture_mm,
                "aperture_blades": blades,
                "sample_rear_element": rear,
                "film": {"type": "hdrfilm", "width": 1024, "height": 747},
            }
        )

    n = 1024
    cells = np.stack(np.meshgrid(np.arange(n), np.arange(n))).reshape(2, -1)
    jittered = (cells + np.random.default_rng(1).random(cells.shape)) / n
    u, v = (mi.Float(a.astype(np.float32)) for a in jittered)
    new, old = sensor(False), sensor(True)
    # The rear glass bulges, so at the corners some rays enter it from outside its own disc.
    # Aiming at exactly that disc lost up to 0.8 % of the corner light at wide stops.
    old.target_radius_m *= 1.15
    for film_x, film_y in ((0.5, 0.5), (1.0, 0.5), (0.0, 0.0)):
        at = mi.Point2f(film_x, film_y)
        light, hits = [], []
        for s in (new, old):
            _, weight = s.sample_ray(0.0, 0.5, at, mi.Point2f(u, v), True)
            w = np.array(weight)[0]
            light.append(w.mean())
            hits.append((w > 0).mean())
        assert light[0] == pytest.approx(light[1], rel=1e-3)
        if aperture_mm < 12:
            assert hits[0] > 0.7 and hits[0] > 2 * hits[1]

        # Every ray that gets through from the rear element crosses the smaller target.
        disk = np.array(mi.warp.square_to_uniform_disk_concentric(mi.Point2f(u, v)))
        film = np.array([(0.5 - film_x) * old.film_width_m, (film_y - 0.5) * old.film_height_m])
        rear = disk * old.target_radius_m
        scale = new.target_distance_m / old.target_distance_m
        crossing = film[:, None] + (rear - film[:, None]) * scale
        passed = w > 0
        assert np.hypot(*crossing[:, passed]).max() <= new.target_radius_m


def test_wide_open_lens_still_aims_at_the_rear_element() -> None:
    """There the exit pupil is no smaller than the glass, so aiming at it gains nothing."""
    configure()
    from celcam.optics.sensor import register_compound_lens_sensor

    register_compound_lens_sensor()
    sensor = mi.load_dict(
        {
            "type": "compound_lens",
            "lens_file": str(ROOT / "data/lenses/dgauss.50mm.dat"),
            "film_diagonal_mm": 27.0,
            "film_distance_mm": 45.0,
            "aperture_diameter_mm": 17.0,
            "film": {"type": "hdrfilm", "width": 8, "height": 6},
        }
    )
    assert sensor.target_distance_m == sensor.film_distance_m
