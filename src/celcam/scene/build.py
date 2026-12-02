"""SceneSpec → Mitsuba scene.

Keeps Mitsuba's stringly-typed ``load_dict`` API confined to this file, so the
rest of the codebase — and every fixture a delegated agent writes — deals in
validated objects instead of dictionaries that fail at render time.
"""

from __future__ import annotations

from typing import Any

from celcam.scene.spec import BandSpec, FilmSpec, SceneSpec, SensorSpec


def _band_dict(band: BandSpec) -> dict[str, Any]:
    # 'irregular' takes comma-separated strings, and is the right plugin for
    # measured data on a non-uniform wavelength grid (i.e. all published film
    # sensitivity curves).
    return {
        "type": "irregular",
        "wavelengths": ", ".join(f"{w:g}" for w in band.wavelengths),
        "values": ", ".join(f"{v:g}" for v in band.values),
    }


def _film_dict(film: FilmSpec) -> dict[str, Any]:
    common: dict[str, Any] = {
        "width": film.width,
        "height": film.height,
        "rfilter": {"type": film.rfilter},
    }
    if not film.bands:
        return {"type": "hdrfilm", "pixel_format": "rgb", **common}
    return {
        "type": "specfilm",
        **common,
        **{band.name: _band_dict(band) for band in film.bands},
    }


def _sensor_dict(sensor: SensorSpec, spec: SceneSpec) -> dict[str, Any]:
    import mitsuba as mi

    if sensor.type == "compound_lens":
        from celcam.optics.sensor import register_compound_lens_sensor

        register_compound_lens_sensor()

    to_world = mi.ScalarTransform4f().look_at(
        origin=sensor.origin, target=sensor.target, up=sensor.up
    )
    out: dict[str, Any] = {
        "type": sensor.type,
        "to_world": to_world,
        "film": _film_dict(spec.film),
        "sampler": {
            "type": spec.sampler.type,
            "sample_count": spec.sampler.sample_count,
        },
    }
    if sensor.type == "perspective":
        out["fov"] = sensor.fov
    elif sensor.type == "compound_lens":
        out.update(
            lens_file=sensor.lens_file,
            film_diagonal_mm=sensor.film_diagonal_mm,
            exposure_time=sensor.exposure_time,
            aperture_blades=sensor.aperture_blades,
        )
        if sensor.glass_file is not None:
            out["glass_file"] = sensor.glass_file
        if sensor.film_distance_mm is not None:
            out["film_distance_mm"] = sensor.film_distance_mm
        if sensor.aperture_diameter_mm is not None:
            out["aperture_diameter_mm"] = sensor.aperture_diameter_mm
        if sensor.ghost_path is not None:
            out["ghost_path"] = f"{sensor.ghost_path[0]},{sensor.ghost_path[1]}"
        if sensor.coated_surfaces:
            out["coated_surfaces"] = ",".join(str(index) for index in sensor.coated_surfaces)
            out["coating_film_index"] = sensor.coating_film_index
            out["coating_design_wavelength_nm"] = sensor.coating_design_wavelength_nm
    return out


def to_dict(spec: SceneSpec) -> dict[str, Any]:
    """Render-ready Mitsuba scene dictionary. Requires a variant to be set."""
    scene: dict[str, Any] = {
        "type": "scene",
        "integrator": {
            "type": spec.integrator.type,
            "max_depth": spec.integrator.max_depth,
            "rr_depth": spec.integrator.rr_depth,
            "hide_emitters": spec.integrator.hide_emitters,
        },
        "sensor": _sensor_dict(spec.sensor, spec),
    }
    for key, obj in spec.objects.items():
        if key in scene:
            raise ValueError(f"object id {key!r} collides with a reserved scene key")
        scene[key] = obj
    return scene


def build(spec: SceneSpec):
    """Load the spec into a Mitsuba ``Scene``."""
    import mitsuba as mi

    return mi.load_dict(to_dict(spec))
