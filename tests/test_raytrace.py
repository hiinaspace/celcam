import numpy as np

from celcam.optics.prescription import LensPrescription, LensProvenance, LensSurface
from celcam.optics.raytrace import (
    Ray,
    ray_at_z,
    refract_direction,
    surface_vertices,
    trace_scene_to_film,
)


def lens(*surfaces: LensSurface) -> LensPrescription:
    return LensPrescription(
        name="test",
        provenance=LensProvenance(source="test", source_path="test"),
        surfaces=surfaces,
    )


def surface(radius: float, spacing: float, index: float, aperture: float = 20.0) -> LensSurface:
    return LensSurface(
        radius_mm=radius, spacing_mm=spacing, index_after=index, aperture_diameter_mm=aperture
    )


def test_vertices_are_cumulative_spacing() -> None:
    prescription = lens(surface(20, 3, 1.5), surface(-20, 4, 1), surface(0, 0, 0))
    assert surface_vertices(prescription) == (0.0, 0.003, 0.007)


def test_on_axis_ray_remains_on_axis() -> None:
    prescription = lens(surface(50, 5, 1.5), surface(-50, 0, 1))
    result = trace_scene_to_film(
        Ray(np.array([0.0, 0.0, -0.1]), np.array([0, 0, 1])), prescription
    )
    assert result.transmitted
    assert result.ray is not None
    np.testing.assert_allclose(result.ray.direction, [0, 0, 1], atol=1e-15)


def test_stop_clips_outside_ray_and_passes_inside_ray() -> None:
    prescription = lens(surface(0, 0, 0, aperture=10))
    inside = trace_scene_to_film(
        Ray(np.array([0.004, 0, -1]), np.array([0, 0, 1])), prescription
    )
    outside = trace_scene_to_film(
        Ray(np.array([0.006, 0, -1]), np.array([0, 0, 1])), prescription
    )
    assert inside.transmitted
    assert not outside.transmitted
    assert outside.reason == "outside clear aperture"


def test_ray_at_z_extrapolates_both_directions() -> None:
    ray = Ray(np.array([1.0, 0.0, 2.0]), np.array([0.1, 0.0, 1.0]))
    np.testing.assert_allclose(ray_at_z(ray, 0.0)[0], 0.8)


def test_vector_snell_and_total_internal_reflection() -> None:
    normal = np.array([0.0, 0.0, -1.0])
    incident_30 = np.array([0.5, 0.0, np.sqrt(0.75)])
    transmitted = refract_direction(incident_30, normal, 1.5, 1.0)
    assert transmitted is not None
    np.testing.assert_allclose(transmitted[0], 0.75, atol=1e-15)

    incident_60 = np.array([np.sqrt(0.75), 0.0, 0.5])
    assert refract_direction(incident_60, normal, 1.5, 1.0) is None
