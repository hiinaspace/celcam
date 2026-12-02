"""Named low-order compound-lens ghost paths and a float64 scalar oracle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from celcam.optics.fresnel import reflectance
from celcam.optics.prescription import LensPrescription
from celcam.optics.raytrace import Ray, refract_direction, surface_vertices

Event = Literal["transmit", "reflect"]


@dataclass(frozen=True, order=True)
class GhostPath:
    """Two reflecting surfaces, numbered in scene-to-film prescription order."""

    first_surface: int
    second_surface: int

    def validate_for(self, prescription: LensPrescription) -> None:
        count = len(prescription.surfaces)
        if not (0 <= self.first_surface < self.second_surface < count):
            raise ValueError("ghost path requires 0 <= first < second < surface count")
        if prescription.surfaces[self.first_surface].is_stop:
            raise ValueError("first ghost reflection cannot be the aperture stop")
        if prescription.surfaces[self.second_surface].is_stop:
            raise ValueError("second ghost reflection cannot be the aperture stop")

    def events(self, prescription: LensPrescription) -> tuple[tuple[int, Event], ...]:
        self.validate_for(prescription)
        i, j = self.first_surface, self.second_surface
        return tuple(
            [(k, "transmit") for k in range(len(prescription.surfaces) - 1, i, -1)]
            + [(i, "reflect")]
            + [(k, "transmit") for k in range(i + 1, j)]
            + [(j, "reflect")]
            + [(k, "transmit") for k in range(j - 1, -1, -1)]
        )

    @property
    def name(self) -> str:
        return f"g{self.first_surface:02d}_{self.second_surface:02d}"


@dataclass(frozen=True)
class GhostTraceResult:
    ray: Ray | None
    throughput: float
    blocked_at: int | None = None
    reason: str | None = None

    @property
    def transmitted(self) -> bool:
        return self.ray is not None


def enumerate_double_reflections(prescription: LensPrescription) -> tuple[GhostPath, ...]:
    refracting = [
        index for index, surface in enumerate(prescription.surfaces) if not surface.is_stop
    ]
    return tuple(GhostPath(i, j) for n, i in enumerate(refracting) for j in refracting[n + 1 :])


def _media_before(prescription: LensPrescription) -> list[float]:
    values: list[float] = []
    current = 1.0
    for surface in prescription.surfaces:
        values.append(current)
        if not surface.is_stop:
            current = surface.index_after
    return values


def _hit(ray: Ray, vertex_z: float, radius: float) -> tuple[np.ndarray, np.ndarray] | None:
    if radius == 0.0:
        if abs(float(ray.direction[2])) < 1e-15:
            return None
        t = (vertex_z - float(ray.origin[2])) / float(ray.direction[2])
        if t < -1e-12:
            return None
        point = ray.origin + max(t, 0.0) * ray.direction
        return point, np.array([0.0, 0.0, -np.sign(ray.direction[2])])
    center = np.array([0.0, 0.0, vertex_z + radius])
    offset = ray.origin - center
    b = float(np.dot(ray.direction, offset))
    c = float(np.dot(offset, offset) - radius * radius)
    discriminant = b * b - c
    if discriminant < 0.0:
        return None
    root = np.sqrt(max(discriminant, 0.0))
    use_closer = (ray.direction[2] > 0.0) != (radius < 0.0)
    roots = (-b - root, -b + root)
    t = min(roots) if use_closer else max(roots)
    if t < -1e-12:
        return None
    point = ray.origin + max(t, 0.0) * ray.direction
    normal = (point - center) / abs(radius)
    if float(np.dot(normal, ray.direction)) > 0.0:
        normal = -normal
    return point, normal


def trace_ghost_from_film(
    ray: Ray, prescription: LensPrescription, path: GhostPath
) -> GhostTraceResult:
    """Trace an explicit two-reflection path in scene-to-film coordinates."""
    vertices = surface_vertices(prescription)
    before = _media_before(prescription)
    current = ray
    throughput = 1.0
    for index, event in path.events(prescription):
        surface = prescription.surfaces[index]
        hit = _hit(current, vertices[index], surface.radius_m)
        if hit is None:
            return GhostTraceResult(None, 0.0, index, "missed surface")
        point, normal = hit
        if float(np.hypot(point[0], point[1])) > surface.aperture_diameter_m / 2.0 + 1e-14:
            return GhostTraceResult(None, 0.0, index, "outside clear aperture")
        if surface.is_stop:
            current = Ray(point, current.direction)
            continue

        toward_film = current.direction[2] > 0.0
        n_incident = before[index] if toward_film else surface.index_after
        n_other = surface.index_after if toward_film else before[index]
        fresnel_r = float(
            reflectance(abs(float(np.dot(normal, current.direction))), n_other / n_incident)
        )
        if event == "reflect":
            direction = current.direction - 2.0 * np.dot(current.direction, normal) * normal
            throughput *= fresnel_r
        else:
            direction = refract_direction(current.direction, normal, n_incident, n_other)
            if direction is None:
                return GhostTraceResult(None, 0.0, index, "total internal reflection")
            throughput *= 1.0 - fresnel_r
        current = Ray(point, direction)
    return GhostTraceResult(current, throughput)
