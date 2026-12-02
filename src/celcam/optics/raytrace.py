"""Deterministic exact ray tracing through spherical lens prescriptions.

This scalar NumPy implementation is the readable reference path.  A future
Dr.Jit sensor may vectorize the same equations, but is validated against this
module rather than becoming its own source of optical truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from celcam.optics.prescription import LensPrescription

Vec3 = NDArray[np.float64]


@dataclass(frozen=True)
class Ray:
    origin: Vec3
    direction: Vec3

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=np.float64)
        direction = np.asarray(self.direction, dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if origin.shape != (3,) or direction.shape != (3,) or norm == 0.0:
            raise ValueError("ray origin and nonzero direction must be three-vectors")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "direction", direction / norm)


@dataclass(frozen=True)
class TraceResult:
    ray: Ray | None
    blocked_at: int | None = None
    reason: str | None = None

    @property
    def transmitted(self) -> bool:
        return self.ray is not None


def surface_vertices(prescription: LensPrescription) -> tuple[float, ...]:
    """Return surface vertex positions, front-to-rear, in metres."""
    vertices: list[float] = []
    z = 0.0
    for surface in prescription.surfaces:
        vertices.append(z)
        z += surface.spacing_m
    return tuple(vertices)


def refract_direction(
    direction: Vec3, normal_against_incident: Vec3, n_incident: float, n_transmitted: float
) -> Vec3 | None:
    """Apply vector Snell refraction, or return ``None`` for total reflection."""
    if n_incident <= 0.0 or n_transmitted <= 0.0:
        raise ValueError("refractive indices must be positive")
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    normal_against_incident = np.asarray(normal_against_incident, dtype=np.float64)
    normal_against_incident = normal_against_incident / np.linalg.norm(normal_against_incident)
    cos_i = -float(np.dot(normal_against_incident, direction))
    if cos_i < 0.0:
        raise ValueError("normal must point against the incident direction")
    eta = n_incident / n_transmitted
    sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
    if sin2_t > 1.0:
        return None
    direction_t = (
        eta * direction + (eta * cos_i - np.sqrt(1.0 - sin2_t)) * normal_against_incident
    )
    return direction_t / np.linalg.norm(direction_t)


def _surface_hit(ray: Ray, vertex_z: float, radius_m: float) -> tuple[float, Vec3, Vec3] | None:
    """Intersect the vertex-side spherical cap, returning t, point, normal."""
    center = np.array([0.0, 0.0, vertex_z + radius_m])
    offset = ray.origin - center
    b = float(np.dot(ray.direction, offset))
    c = float(np.dot(offset, offset) - radius_m * radius_m)
    disc = b * b - c
    if disc < 0.0:
        return None
    root = np.sqrt(max(0.0, disc))
    candidates: list[tuple[float, Vec3]] = []
    for t in (-b - root, -b + root):
        if t >= -1e-12:
            point = ray.origin + max(0.0, t) * ray.direction
            # Select the hemisphere containing the prescription vertex.
            if (point[2] - center[2]) * radius_m <= 1e-12:
                candidates.append((max(0.0, t), point))
    if not candidates:
        return None
    t, point = min(candidates, key=lambda item: item[0])
    normal = (point - center) / abs(radius_m)
    if float(np.dot(normal, ray.direction)) > 0.0:
        normal = -normal
    return t, point, normal


def trace_scene_to_film(ray: Ray, prescription: LensPrescription) -> TraceResult:
    """Trace one ray through all surfaces, rejecting clips and total reflection."""
    current = ray
    n_before = 1.0
    for index, (surface, vertex_z) in enumerate(
        zip(prescription.surfaces, surface_vertices(prescription), strict=True)
    ):
        if surface.is_stop:
            dz = float(current.direction[2])
            if abs(dz) < 1e-15:
                return TraceResult(None, index, "parallel to stop")
            t = (vertex_z - float(current.origin[2])) / dz
            if t < -1e-12:
                return TraceResult(None, index, "stop behind ray")
            point = current.origin + max(0.0, t) * current.direction
            normal = None
        else:
            hit = _surface_hit(current, vertex_z, surface.radius_m)
            if hit is None:
                return TraceResult(None, index, "missed spherical surface")
            _, point, normal = hit

        if float(np.hypot(point[0], point[1])) > surface.aperture_diameter_m / 2.0 + 1e-14:
            return TraceResult(None, index, "outside clear aperture")
        if surface.is_stop:
            current = Ray(point, current.direction)
            continue
        assert normal is not None
        transmitted = refract_direction(
            current.direction, normal, n_before, surface.index_after
        )
        if transmitted is None:
            return TraceResult(None, index, "total internal reflection")
        current = Ray(point, transmitted)
        n_before = surface.index_after
    return TraceResult(current)


def ray_at_z(ray: Ray, z: float) -> Vec3:
    """Evaluate a ray at an axial plane."""
    if abs(float(ray.direction[2])) < 1e-15:
        raise ValueError("ray is parallel to axial plane")
    t = (z - float(ray.origin[2])) / float(ray.direction[2])
    return ray.origin + t * ray.direction
