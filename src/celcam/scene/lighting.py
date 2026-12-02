"""Reusable spectral emitter builders.

Builders return native Mitsuba plugin dictionaries, matching the intentionally
thin boundary in :mod:`celcam.scene.spec`.  The geometry dimensions and
positions are in scene metres.  A blackbody radiance has absolute SI units, so
there is deliberately no arbitrary intensity or fitted scale argument here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from celcam.spectral.illuminants import LAMBDA_MAX_NM, LAMBDA_MIN_NM


def blackbody_spectrum(
    temperature_k: float,
    *,
    wavelength_min_nm: float = LAMBDA_MIN_NM,
    wavelength_max_nm: float = LAMBDA_MAX_NM,
) -> dict[str, Any]:
    """Return a Mitsuba ``blackbody`` spectrum dictionary."""
    if temperature_k <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature_k}")
    if wavelength_min_nm >= wavelength_max_nm:
        raise ValueError("wavelength_min_nm must be below wavelength_max_nm")
    return {
        "type": "blackbody",
        "temperature": float(temperature_k),
        "wavelength_min": float(wavelength_min_nm),
        "wavelength_max": float(wavelength_max_nm),
    }


def blackbody_area_light(
    temperature_k: float,
    *,
    wavelength_min_nm: float = LAMBDA_MIN_NM,
    wavelength_max_nm: float = LAMBDA_MAX_NM,
) -> dict[str, Any]:
    """Return an area-emitter plugin using absolute blackbody radiance."""
    return {
        "type": "area",
        "radiance": blackbody_spectrum(
            temperature_k,
            wavelength_min_nm=wavelength_min_nm,
            wavelength_max_nm=wavelength_max_nm,
        ),
    }


def blackbody_backlight(
    temperature_k: float,
    *,
    position_m: Sequence[float] = (0.0, 0.0, -1.0),
    width_m: float = 2.0,
    height_m: float = 2.0,
    wavelength_min_nm: float = LAMBDA_MIN_NM,
    wavelength_max_nm: float = LAMBDA_MAX_NM,
) -> dict[str, Any]:
    """Return a rectangle area light positioned behind a cel plane.

    Mitsuba's unit rectangle spans ``[-1, 1]`` in local x/y, hence scaling by
    half the requested dimensions.  The default rectangle normal is +z, so a
    light at negative z emits toward the camera on +z and can backlight a stack
    at the origin.
    """
    if len(position_m) != 3:
        raise ValueError(f"position_m must contain 3 values, got {position_m}")
    if width_m <= 0.0 or height_m <= 0.0:
        raise ValueError("backlight width and height must be positive")
    import mitsuba as mi

    return {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f()
        .translate([float(v) for v in position_m])
        .scale([float(width_m) / 2.0, float(height_m) / 2.0, 1.0]),
        "emitter": blackbody_area_light(
            temperature_k,
            wavelength_min_nm=wavelength_min_nm,
            wavelength_max_nm=wavelength_max_nm,
        ),
    }


# Short names make scene construction read naturally while the explicit names
# above remain the public API used in task cards and fixtures.
area_light = blackbody_area_light
backlight = blackbody_backlight
