"""Mitsuba Python sensor for direct paths through a compound spherical lens.

The plugin is intentionally written in Dr.Jit operations: Python constructs one
symbolic interface chain, while LLVM evaluates it over the ray wavefront.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import drjit as dr
import mitsuba as mi

from celcam.optics.dispersion import AbbeGlass, load_glass_catalog
from celcam.optics.ghost import GhostPath
from celcam.optics.paraxial import cardinal_results
from celcam.optics.prescription import parse_pbrt_lens

#: Real rays through the stop's rim miss its paraxial image by a little (pupil aberration);
#: tests/test_lens_sensor.py checks that this much slack holds all of them.
PUPIL_MARGIN = 1.12


class CompoundLensSensor(mi.Sensor):
    """Direct-path spherical compound lens, sampled from film toward scene."""

    def __init__(self, props: mi.Properties) -> None:
        super().__init__(props)
        lens_file = Path(str(props.get("lens_file")))
        self.prescription = parse_pbrt_lens(lens_file)
        glass_file = str(props.get("glass_file", ""))
        self.glasses = None
        if glass_file:
            catalog = load_glass_catalog(glass_file)
            catalog.validate_for(self.prescription)
            self.glasses = catalog.by_surface()
        aperture_diameter_mm = float(cast(float, props.get("aperture_diameter_mm", 0.0)))
        if aperture_diameter_mm > 0.0:
            stop = self.prescription.stop
            if stop is None:
                raise ValueError("aperture override requires a stop surface")
            if aperture_diameter_mm > stop.aperture_diameter_mm:
                raise ValueError("aperture override exceeds the prescription clear diameter")
            self.prescription = self.prescription.model_copy(
                update={
                    "surfaces": tuple(
                        surface.model_copy(
                            update={"aperture_diameter_mm": aperture_diameter_mm}
                        )
                        if surface.is_stop
                        else surface
                        for surface in self.prescription.surfaces
                    )
                }
            )
        self.exposure_time = float(cast(float, props.get("exposure_time", 1.0)))
        self.aperture_blades = int(cast(int, props.get("aperture_blades", 0)))
        if 0 < self.aperture_blades < 3:
            raise ValueError("aperture_blades must be zero or at least three")
        ghost_path = str(props.get("ghost_path", ""))
        self.ghost_path = None
        if ghost_path:
            parts = ghost_path.split(",")
            if len(parts) != 2:
                raise ValueError("ghost_path must be 'first,second'")
            self.ghost_path = GhostPath(int(parts[0]), int(parts[1]))
            self.ghost_path.validate_for(self.prescription)
        coated = str(props.get("coated_surfaces", ""))
        self.coated_surfaces = {int(value) for value in coated.split(",") if value}
        self.coating_film_index = float(cast(float, props.get("coating_film_index", 0.0)))
        self.coating_design_wavelength_nm = float(
            cast(float, props.get("coating_design_wavelength_nm", 550.0))
        )
        if self.coated_surfaces and self.coating_film_index <= 1.0:
            raise ValueError("coated surfaces require coating_film_index > 1")
        scalar_before = 1.0
        for index, surface in enumerate(self.prescription.surfaces):
            if index in self.coated_surfaces:
                if surface.is_stop:
                    raise ValueError("the aperture stop cannot be coated")
                if scalar_before != 1.0 and surface.index_after != 1.0:
                    raise ValueError(
                        "simplified coating model only supports air-glass boundaries"
                    )
            if not surface.is_stop:
                scalar_before = surface.index_after
        if any(
            index < 0 or index >= len(self.prescription.surfaces)
            for index in self.coated_surfaces
        ):
            raise ValueError("coated surface index is outside the prescription")
        # No default: a film size is a declaration (celcam.optics.film_format),
        # and a silent 35 mm here is exactly the class of bug p23-04 removed.
        if "film_diagonal_mm" not in props:
            raise ValueError(
                "compound_lens requires film_diagonal_mm; derive it from a declared "
                "FilmFormat with FilmFormat.sensor_diagonal_mm(width, height)"
            )
        self.film_diagonal_m = float(cast(float, props.get("film_diagonal_mm"))) * 1e-3
        film_distance_mm = float(cast(float, props.get("film_distance_mm", 0.0)))
        if film_distance_mm <= 0.0:
            film_distance_mm = cardinal_results(self.prescription).bfd_m * 1e3
        self.film_distance_m = film_distance_mm * 1e-3
        if self.exposure_time <= 0 or self.film_diagonal_m <= 0 or self.film_distance_m <= 0:
            raise ValueError("exposure time, film diagonal, and film distance must be positive")

        size = self.film().size()
        aspect = float(size.x) / float(size.y)
        self.film_height_m = self.film_diagonal_m / (1.0 + aspect * aspect) ** 0.5
        self.film_width_m = aspect * self.film_height_m

        models_after: list[float | AbbeGlass] = []
        for index, surface in enumerate(self.prescription.surfaces):
            models_after.append(
                self.glasses[index]
                if self.glasses is not None and index in self.glasses
                else surface.index_after
            )
        models_before: list[float | AbbeGlass] = []
        current_model: float | AbbeGlass = 1.0
        for index, surface in enumerate(self.prescription.surfaces):
            models_before.append(current_model)
            if not surface.is_stop:
                current_model = models_after[index]
        total_length = sum(surface.spacing_m for surface in self.prescription.surfaces[:-1])
        vertices: list[float] = []
        z = 0.0
        for surface in self.prescription.surfaces:
            vertices.append(z)
            z += surface.spacing_m
        # Camera coordinates put film at z=0 and scene along +z. This reverses
        # the prescription's scene-to-film z axis and therefore its radius signs.
        self.interfaces_by_index = [
            (
                surface,
                self.film_distance_m + total_length - vertices[index],
                -surface.radius_m,
                models_before[index] if not surface.is_stop else 0.0,
                models_after[index] if not surface.is_stop else 0.0,
                index,
            )
            for index, surface in enumerate(self.prescription.surfaces)
        ]
        if self.ghost_path is None:
            self.path_events = [
                (index, "transmit")
                for index in range(len(self.prescription.surfaces) - 1, -1, -1)
            ]
        else:
            self.path_events = list(self.ghost_path.events(self.prescription))
        rear_radius_m = self.prescription.surfaces[-1].aperture_diameter_m / 2.0
        # The disc that film rays are aimed at: (radius, distance from the film).
        self.target_radius_m, self.target_distance_m = rear_radius_m, self.film_distance_m
        if self.ghost_path is None and not props.get("sample_rear_element", False):
            pupil = self._exit_pupil()
            if pupil is not None:
                radius, distance = pupil[0] * PUPIL_MARGIN, pupil[1]
                if radius / distance < rear_radius_m / self.film_distance_m:
                    self.target_radius_m, self.target_distance_m = radius, distance

    def _exit_pupil(self) -> tuple[float, float] | None:
        """Paraxial image of the stop through the glass behind it: (radius, film distance)."""
        surfaces = self.prescription.surfaces
        stops = [i for i, s in enumerate(surfaces) if s.is_stop]
        if len(stops) != 1 or stops[0] == len(surfaces) - 1:
            return None
        i = stops[0]

        def at_d(model: float | AbbeGlass) -> float:
            return float(model.index(587.6)) if isinstance(model, AbbeGlass) else float(model)

        # Two paraxial rays leave the stop in the medium around it: from its rim, parallel
        # to the axis, and from its centre at unit slope.
        n = at_d(next((m[4] for m in reversed(self.interfaces_by_index[:i]) if m[4]), 1.0))
        rays = [[1.0, 0.0], [0.0, 1.0]]
        for ray in rays:
            ray[0] += surfaces[i].spacing_m * ray[1]
        for j in range(i + 1, len(surfaces)):
            n_after = at_d(self.interfaces_by_index[j][4])
            for ray in rays:
                power = (n_after - n) / surfaces[j].radius_m
                ray[1] = (n * ray[1] - power * ray[0]) / n_after
                if j < len(surfaces) - 1:
                    ray[0] += surfaces[j].spacing_m * ray[1]
            n = n_after
        (rim_y, rim_u), (centre_y, centre_u) = rays
        if abs(centre_u) < 1e-9:
            return None  # telecentric: no pupil at a finite distance
        image = -centre_y / centre_u  # from the last vertex, positive toward the film
        distance = self.film_distance_m - image
        if distance <= 0.0:
            return None
        radius = surfaces[i].aperture_diameter_m / 2.0
        return abs(rim_y + image * rim_u) * radius, distance

    @staticmethod
    def _index(model: float | AbbeGlass, wavelength_nm):
        return model.index(wavelength_nm) if isinstance(model, AbbeGlass) else model

    def _trace_from_film(self, origin, direction, wavelength_nm, active):
        throughput = mi.Float(1.0)
        valid = mi.Bool(active)
        for index, event in self.path_events:
            surface, vertex_z, radius, before_model, after_model, _ = self.interfaces_by_index[
                index
            ]
            if surface.is_stop:
                t = (vertex_z - origin.z) / direction.z
                hit = t >= 0.0
                point = origin + t * direction
            else:
                center = mi.Point3f(0.0, 0.0, vertex_z + radius)
                offset = origin - center
                b = dr.dot(direction, offset)
                c = dr.squared_norm(offset) - radius * radius
                discriminant = b * b - c
                root = dr.sqrt(dr.maximum(discriminant, 0.0))
                t0, t1 = -b - root, -b + root
                use_closer = (direction.z > 0.0) != (radius < 0.0)
                t = dr.select(use_closer, dr.minimum(t0, t1), dr.maximum(t0, t1))
                hit = (discriminant >= 0.0) & (t >= 0.0)
                point = origin + t * direction

            aperture_radius = surface.aperture_diameter_m / 2.0
            inside_aperture = point.x * point.x + point.y * point.y <= aperture_radius**2
            if surface.is_stop and self.aperture_blades:
                apothem = aperture_radius * dr.cos(dr.pi / self.aperture_blades)
                for edge in range(self.aperture_blades):
                    angle = 2.0 * dr.pi * (edge + 0.5) / self.aperture_blades
                    inside_aperture &= (
                        point.x * dr.cos(angle) + point.y * dr.sin(angle) <= apothem
                    )
            valid &= hit & inside_aperture
            if not surface.is_stop:
                toward_scene = direction.z > 0.0
                n_incident = dr.select(
                    toward_scene,
                    self._index(after_model, wavelength_nm),
                    self._index(before_model, wavelength_nm),
                )
                n_transmitted = dr.select(
                    toward_scene,
                    self._index(before_model, wavelength_nm),
                    self._index(after_model, wavelength_nm),
                )
                center = mi.Point3f(0.0, 0.0, vertex_z + radius)
                normal = dr.normalize(point - center)
                normal = dr.select(dr.dot(normal, direction) > 0.0, -normal, normal)
                cos_i = dr.dot(-direction, normal)
                fresnel, cos_t, _, eta_ti = mi.fresnel(
                    cos_i,
                    mi.Float(n_transmitted / n_incident),  # ty: ignore[invalid-argument-type]
                )
                if index in self.coated_surfaces:
                    substrate = dr.maximum(n_incident, n_transmitted)
                    film_index = self.coating_film_index
                    r01 = (1.0 - film_index) / (1.0 + film_index)
                    r12 = (film_index - substrate) / (film_index + substrate)
                    thickness = self.coating_design_wavelength_nm / (4.0 * film_index)
                    phase = 4.0 * dr.pi * film_index * thickness / wavelength_nm
                    cosine = dr.cos(phase)
                    coated = (r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * cosine) / (
                        1.0 + (r01 * r12) ** 2 + 2.0 * r01 * r12 * cosine
                    )
                    uncoated = (
                        (n_transmitted - n_incident) / (n_transmitted + n_incident)
                    ) ** 2
                    fresnel *= dr.select(uncoated > 0.0, coated / uncoated, 1.0)
                    fresnel = dr.clip(fresnel, 0.0, 1.0)
                if event == "reflect":
                    direction = direction - 2.0 * dr.dot(direction, normal) * normal
                    throughput *= fresnel
                else:
                    refracted = mi.refract(-direction, normal, cos_t, eta_ti)
                    refracts = dr.squared_norm(refracted) > 0.0
                    valid &= refracts
                    direction = dr.select(valid, refracted, direction)
                    throughput *= 1.0 - fresnel
            origin = dr.select(valid, point, origin)
        return origin, direction, dr.select(valid, throughput, 0.0)

    def sample_ray(self, time, sample1, sample2, sample3, active=True):
        wavelengths, wavelength_weight = self.sample_wavelengths(
            dr.zeros(mi.SurfaceInteraction3f),
            sample1,
            active,  # ty: ignore[invalid-argument-type]
        )
        film = mi.Point3f(
            (0.5 - sample2.x) * self.film_width_m,
            (sample2.y - 0.5) * self.film_height_m,
            0.0,
        )
        disk = mi.warp.square_to_uniform_disk_concentric(sample3)
        pupil = mi.Point3f(
            disk.x * self.target_radius_m,
            disk.y * self.target_radius_m,
            self.target_distance_m,
        )
        film_direction = dr.normalize(pupil - film)
        hero_wavelength = wavelengths[0]
        origin, direction, throughput = self._trace_from_film(
            film, film_direction, hero_wavelength, active
        )
        cos_theta = film_direction.z
        pupil_area = dr.pi * self.target_radius_m**2
        weight = (
            wavelength_weight
            * throughput
            * self.exposure_time
            * pupil_area
            * dr.power(cos_theta, 4)
            / self.target_distance_m**2
        )
        if self.glasses is not None or self.coated_surfaces:
            # A geometric ray has one direction, while Mitsuba normally carries
            # four wavelengths. Trace the first as a uniformly sampled hero and
            # zero the other lanes; multiplying by packet size keeps the spectral
            # estimator unbiased.
            weight *= dr.select(wavelengths == hero_wavelength, 4.0, 0.0)
        transform = self.world_transform()
        # Translation applies to the origin only. `direction` carries Point3f
        # arithmetic types, so it must be cast to a Vector3f or the transform adds
        # its translation to the direction too (and a translated sensor sees black).
        ray = mi.Ray3f(
            o=transform @ mi.Point3f(origin),
            d=transform @ mi.Vector3f(direction),
            time=time,
            wavelengths=wavelengths,
        )
        return ray, weight

    def sample_ray_differential(self, time, sample1, sample2, sample3, active=True):
        ray, weight = self.sample_ray(time, sample1, sample2, sample3, active)
        return mi.RayDifferential3f(ray), weight

    def to_string(self) -> str:
        path = self.ghost_path.name if self.ghost_path else "direct"
        return f"CompoundLensSensor[{self.prescription.name}, {path}]"


def register_compound_lens_sensor() -> None:
    """Register idempotently for dictionary scene loading."""
    try:
        mi.register_sensor("compound_lens", lambda props: CompoundLensSensor(props))
    except RuntimeError as exc:
        if "already" not in str(exc).lower():
            raise
