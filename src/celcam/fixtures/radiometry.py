"""Radiometric fixtures — absolute energy, checked against closed form.

These are the foundation the whole charter rests on. If the renderer's absolute
radiometry is wrong by a constant factor, every later stage — film exposure,
halation thresholds, flare intensity — is wrong with it, and nothing downstream
would reveal it, because a constant factor looks like an exposure choice.

All of these use a **flat spectral band**, never RGB. In a spectral variant
Mitsuba's ``hdrfilm`` emits a CIE→sRGB conversion of spectral radiance, which is
~1.2× the radiance for a uniform spectrum and has no simple closed form. A flat
``specfilm`` band reports ``∫L(λ)S(λ)dλ = L · area`` exactly. This cost an hour
of confusion during Phase 0 and is why ``docs/CONVENTIONS.md`` says it twice.
"""

from __future__ import annotations

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)

# 400–700 nm, unit height: area exactly 300 nm.
REFERENCE_BAND = BandSpec.flat("flat", 400.0, 700.0)
BAND_AREA = 300.0


def _diffuse(albedo: float) -> dict:
    return {"type": "diffuse", "reflectance": {"type": "uniform", "value": albedo}}


@fixture(
    name="f01_white_furnace",
    description="Convex diffuse sphere, albedo 1, uniform environment — must vanish",
    slow=True,
)
def white_furnace(ctx: FixtureContext) -> None:
    """A unit-albedo convex diffuse body in a uniform field is invisible.

    For a convex object there is no self-interreflection, so a single bounce is
    the whole answer: outgoing radiance is ``∫ (ρ/π) L cosθ dω = ρL``. At ρ=1
    that equals the background exactly and the sphere disappears.

    This is the sharpest single test of energy conservation available — it fails
    if the ρ/π normalisation, the cosine factor, or the solid-angle measure is
    wrong by any amount, and unlike a golden image it needs no reference data.
    """
    env_radiance = 1.0
    spp = 1024

    for albedo in (1.0, 0.5):
        spec = SceneSpec(
            name=f"furnace_rho{albedo}",
            description=f"diffuse sphere albedo={albedo} in uniform environment",
            film=FilmSpec(width=32, height=32, bands=[REFERENCE_BAND]),
            sensor=SensorSpec(fov=45.0, origin=[0.0, 0.0, 5.0]),
            sampler=SamplerSpec(sample_count=spp),
            # Deep enough that truncation is not the error source; a convex body
            # needs only 2, so this is headroom rather than a requirement.
            integrator=IntegratorSpec(max_depth=24),
            objects={
                "sphere": {"type": "sphere", "radius": 1.0, "bsdf": _diffuse(albedo)},
                "env": {
                    "type": "constant",
                    "radiance": {"type": "uniform", "value": env_radiance},
                },
            },
        )
        result = ctx.render(spec)
        band = result.image.channel("flat")
        ctx.save(result.image, spec.name)

        centre = float(band[16, 16])
        background = float(band[0, 0])

        # Tolerance source: Monte Carlo noise on the sphere. Measured 1.9e-3 at
        # 4096 spp and 4.7e-3 at 1024 spp — consistent 1/sqrt(spp) convergence.
        # 1.5e-2 is ~3x the observed 1024-spp noise floor.
        ctx.log.check(
            f"sphere_radiance_rho{albedo}",
            centre,
            albedo * env_radiance * BAND_AREA,
            tol=1.5e-2,
            note="outgoing radiance = albedo * L for a convex diffuse body",
        )
        # The background is a direct environment hit: no sampling involved, so
        # this is deterministic and gets a tight tolerance.
        ctx.log.check(
            f"background_radiance_rho{albedo}",
            background,
            env_radiance * BAND_AREA,
            tol=1e-6,
            note="direct environment hit, no Monte Carlo estimator involved",
        )
        ctx.metrics[f"furnace_rho{albedo}_centre"] = centre
        ctx.metrics[f"furnace_rho{albedo}_background"] = background


@fixture(
    name="f02_inverse_square",
    description="Point-source irradiance falls as 1/d², checked absolutely and as a ratio",
)
def inverse_square(ctx: FixtureContext) -> None:
    """Radiance of a diffuse plane under an on-axis point light.

    Closed form at normal incidence: ``L = ρ I / (π d²)``.

    Both the absolute value and the 4:1 ratio across a doubling of distance are
    checked. The ratio alone would pass even if the ρ/π factor were wrong, and
    the absolute value alone would not isolate the falloff exponent.
    """
    albedo, intensity = 0.5, 1.0
    distances = (0.5, 1.0, 2.0)
    measured: list[float] = []

    for d in distances:
        spec = SceneSpec(
            name=f"invsq_d{d}",
            description=f"diffuse plane, point light at height {d} m",
            film=FilmSpec(width=16, height=16, bands=[REFERENCE_BAND]),
            # Narrow field of view keeps the pixel footprint small; see tolerance.
            sensor=SensorSpec(fov=2.0, origin=[0.0, 0.0, 6.0]),
            sampler=SamplerSpec(sample_count=128),
            integrator=IntegratorSpec(max_depth=2),
            objects={
                "plane": {"type": "rectangle", "bsdf": _diffuse(albedo)},
                "lamp": {
                    "type": "point",
                    "position": [0.0, 0.0, d],
                    "intensity": {"type": "uniform", "value": intensity},
                },
            },
        )
        result = ctx.render(spec)
        value = float(result.image.channel("flat")[8, 8])
        measured.append(value)
        ctx.metrics[f"invsq_d{d}"] = value

        predicted = albedo * intensity / (np.pi * d * d) * BAND_AREA
        # Tolerance source: pixel-footprint averaging, not noise. The prediction
        # is for the pixel centre; the render integrates over the pixel's solid
        # angle, across which 1/d² and cosθ both vary. The residual grows as the
        # source gets closer (measured 4.2e-3 at d=0.5, 2.6e-4 at d=2 with a 5°
        # fov) and shrinks with fov. Both delta emitters here, so MC noise is nil.
        ctx.log.check(
            f"absolute_radiance_d{d}",
            value,
            predicted,
            tol=5e-3,
            note="L = albedo * I / (pi * d^2); residual is pixel-footprint averaging",
        )

    for near, far in ((0, 1), (1, 2)):
        ratio = measured[near] / measured[far]
        ctx.log.check(
            f"falloff_ratio_{distances[near]}_to_{distances[far]}",
            ratio,
            4.0,
            tol=5e-3,
            note="doubling distance must quarter irradiance",
        )
        ctx.metrics[f"ratio_{distances[near]}_{distances[far]}"] = ratio


@fixture(
    name="f03_cosine_falloff",
    description="Lambert's cosine law across incidence angle",
)
def cosine_falloff(ctx: FixtureContext) -> None:
    """Irradiance on a surface scales with the cosine of the incidence angle.

    A directional emitter delivers ``E`` per unit area perpendicular to its
    direction; a surface tilted by θ therefore receives ``E cosθ`` and, if
    diffuse, emits ``ρ E cosθ / π``.

    Rotating the *light* rather than the surface keeps the camera and the pixel
    footprint identical across the sweep, so the comparison isolates the cosine.
    """
    albedo, irradiance = 0.5, 1.0

    for degrees in (0.0, 30.0, 45.0, 60.0, 75.0):
        theta = np.radians(degrees)
        direction = [-float(np.sin(theta)), 0.0, -float(np.cos(theta))]

        spec = SceneSpec(
            name=f"cosine_{degrees:g}deg",
            description=f"directional emitter at {degrees}° from the plane normal",
            film=FilmSpec(width=16, height=16, bands=[REFERENCE_BAND]),
            sensor=SensorSpec(fov=2.0, origin=[0.0, 0.0, 6.0]),
            sampler=SamplerSpec(sample_count=64),
            integrator=IntegratorSpec(max_depth=2),
            objects={
                "plane": {"type": "rectangle", "bsdf": _diffuse(albedo)},
                "sun": {
                    "type": "directional",
                    "direction": direction,
                    "irradiance": {"type": "uniform", "value": irradiance},
                },
            },
        )
        result = ctx.render(spec)
        value = float(result.image.channel("flat")[8, 8])
        predicted = albedo * irradiance * float(np.cos(theta)) / np.pi * BAND_AREA

        # Tolerance source: essentially nothing. A directional emitter and a flat
        # plane make this deterministic and footprint-free; measured error was
        # ~4e-7 (float32 round-off) across the sweep. A tight bound here is what
        # makes the fixture able to catch a real regression.
        ctx.log.check(
            f"radiance_{degrees:g}deg",
            value,
            predicted,
            tol=1e-5,
            note="L = albedo * E * cos(theta) / pi",
        )
        ctx.metrics[f"cosine_{degrees:g}deg"] = value
