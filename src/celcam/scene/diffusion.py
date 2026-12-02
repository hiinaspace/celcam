"""Scene builders for physical diffusion sheets (p1-06).

The two mechanisms in this module deliberately remain visible in the scene
graph.  A rough interface is Mitsuba's ``roughdielectric`` with an explicit
Beckmann ``alpha``; a volumetric diffuser is a cube with a homogeneous medium.
There is no image-space filter, post-process, or pre-blurred texture hidden in
either builder.

Lengths are metres.  ``alpha`` is Mitsuba's Beckmann RMS microfacet slope
parameter (dimensionless), not a compositing alpha and not a user-facing
"percentage roughness".  A homogeneous medium is specified by absorption and
scattering coefficients in inverse metres.  Mitsuba represents those as
``sigma_t = sigma_a + sigma_s`` and single-scattering albedo
``sigma_s / sigma_t``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)

Interface = Literal["roughdielectric", "null"]


def _nonnegative(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return value


def diffusion_sheet_scene(
    name: str,
    bands: list[BandSpec],
    *,
    width: int = 48,
    height: int = 48,
    interface: Interface = "roughdielectric",
    alpha: float = 0.1,
    thickness_m: float = 0.02,
    sigma_a_per_m: float = 0.0,
    sigma_s_per_m: float = 0.0,
    sheet_z: float = 0.0,
    source_z: float = -1.0,
    source_half_size: float = 0.1,
    source_radiance: float = 1.0,
    environment_radiance: float = 0.0,
    lateral_half_extent: float = 2.0,
    sensor_origin: list[float] | None = None,
    sensor_target: list[float] | None = None,
    fov: float = 20.0,
    spp: int = 512,
) -> SceneSpec:
    """Build a rough-interface and/or participating-slab diffusion scene.

    ``interface="roughdielectric"`` puts a Beckmann rough dielectric on the
    sheet boundary.  ``interface="null"`` removes Fresnel scattering so a
    medium-only experiment can isolate Beer--Lambert and volume transport.
    Supplying non-zero ``sigma_a_per_m`` or ``sigma_s_per_m`` adds a homogeneous
    isotropic medium inside the same sheet; both terms may be used together.

    The small rectangular emitter is part of the builder so profile-spread
    fixtures have a reproducible physical source.  Its position is independent
    of ``sheet_z`` specifically so moving the sheet changes propagation rather
    than silently moving a post-process kernel.
    """
    if not bands:
        raise ValueError("at least one spectral band is required")
    if width <= 0 or height <= 0:
        raise ValueError(f"film dimensions must be positive, got {width}x{height}")
    thickness_m = float(thickness_m)
    lateral_half_extent = float(lateral_half_extent)
    source_half_size = float(source_half_size)
    if not math.isfinite(thickness_m) or thickness_m <= 0.0:
        raise ValueError(f"thickness_m must be finite and > 0, got {thickness_m!r}")
    if not math.isfinite(lateral_half_extent) or lateral_half_extent <= 0.0:
        raise ValueError("lateral_half_extent must be finite and > 0")
    if not math.isfinite(source_half_size) or source_half_size <= 0.0:
        raise ValueError("source_half_size must be finite and > 0")
    alpha = _nonnegative("alpha", alpha)
    sigma_a_per_m = _nonnegative("sigma_a_per_m", sigma_a_per_m)
    sigma_s_per_m = _nonnegative("sigma_s_per_m", sigma_s_per_m)
    source_radiance = _nonnegative("source_radiance", source_radiance)
    environment_radiance = _nonnegative("environment_radiance", environment_radiance)
    if interface not in ("roughdielectric", "null"):
        raise ValueError(f"unknown interface {interface!r}")

    import mitsuba as mi

    if sensor_origin is None:
        sensor_origin = [0.0, 0.0, 4.0]
    if sensor_target is None:
        sensor_target = [0.0, 0.0, 0.0]

    if interface == "roughdielectric":
        bsdf: dict[str, object] = {
            "type": "roughdielectric",
            "distribution": "beckmann",
            # alpha is intentionally passed as a scalar, not mapped through a
            # generic "roughness" curve.  It is an RMS microfacet slope.
            "alpha": alpha,
            "int_ior": 1.5,
            "ext_ior": 1.0,
        }
    else:
        bsdf = {"type": "null"}

    sheet: dict[str, object] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f()
        .translate([0.0, 0.0, sheet_z])
        .scale([lateral_half_extent, lateral_half_extent, thickness_m / 2.0]),
        "bsdf": bsdf,
    }
    sigma_t = sigma_a_per_m + sigma_s_per_m
    if sigma_t > 0.0:
        sheet["interior"] = {
            "type": "homogeneous",
            "sigma_t": sigma_t,
            "albedo": sigma_s_per_m / sigma_t,
        }

    objects: dict[str, dict[str, object]] = {
        "sheet": sheet,
        "source": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f()
            .translate([0.0, 0.0, source_z])
            .scale([source_half_size, source_half_size, 1.0]),
            "emitter": {
                "type": "area",
                "radiance": {"type": "uniform", "value": source_radiance},
            },
        },
    }
    if environment_radiance > 0.0:
        objects["environment"] = {
            "type": "constant",
            "radiance": {"type": "uniform", "value": environment_radiance},
        }

    integrator_type: Literal["path", "volpath"] = "volpath" if sigma_t > 0.0 else "path"
    return SceneSpec(
        name=name,
        description=(
            f"physical diffusion sheet: {interface}, Beckmann alpha={alpha:g}, "
            f"thickness={thickness_m:g}m, sigma_a={sigma_a_per_m:g}/m, "
            f"sigma_s={sigma_s_per_m:g}/m"
        ),
        film=FilmSpec(width=width, height=height, bands=bands),
        sensor=SensorSpec(
            type="perspective",
            fov=fov,
            origin=sensor_origin,
            target=sensor_target,
        ),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type=integrator_type, max_depth=16),
        objects=objects,
    )


def roughdielectric_sheet_scene(
    name: str,
    bands: list[BandSpec],
    *,
    alpha: float,
    **kwargs: Any,
) -> SceneSpec:
    """Convenience wrapper for a Beckmann roughdielectric sheet."""
    return diffusion_sheet_scene(
        name, bands, interface="roughdielectric", alpha=alpha, **kwargs
    )


def scattering_slab_scene(
    name: str,
    bands: list[BandSpec],
    *,
    thickness_m: float,
    sigma_a_per_m: float,
    sigma_s_per_m: float,
    **kwargs: Any,
) -> SceneSpec:
    """Convenience wrapper for a null-interface homogeneous isotropic slab."""
    return diffusion_sheet_scene(
        name,
        bands,
        interface="null",
        alpha=0.0,
        thickness_m=thickness_m,
        sigma_a_per_m=sigma_a_per_m,
        sigma_s_per_m=sigma_s_per_m,
        **kwargs,
    )
