"""Optical-interface fixtures.

Phase 2 traces rays through a compound lens and Phase 3 keeps the reflected
branch at every interface to build ghost flare. Both stand on Fresnel. This
fixture pins :mod:`celcam.optics.fresnel` — our own implementation — against
Mitsuba's, and against the closed-form landmarks (normal-incidence reflectance,
Brewster's angle, the critical angle).

Cross-checking two implementations is worth more than checking either alone: they
were written from the equations independently, so agreement across the full angle
sweep is real evidence, while a disagreement localises the bug to one of two
small files.
"""

from __future__ import annotations

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.optics.fresnel import (
    brewster_angle,
    critical_angle,
    fresnel_amplitudes,
    normal_incidence_reflectance,
    reflectance,
    transmittance,
)

# Cellulose acetate / acrylic cel material sits near 1.49; ordinary crown glass
# near 1.52. 1.5 is a stand-in for both until Phase 6 supplies measured data.
ETA_GLASS = 1.5


@fixture(
    name="f10_fresnel_dielectric",
    description="Analytic Fresnel vs Mitsuba, plus energy conservation and landmarks",
)
def fresnel_dielectric(ctx: FixtureContext) -> None:
    """Unpolarised Fresnel reflectance at a smooth dielectric interface."""
    import mitsuba as mi

    angles_deg = np.arange(0.0, 90.0, 2.5)
    cos_theta = np.cos(np.radians(angles_deg))

    ours = reflectance(cos_theta, ETA_GLASS)

    # mi.fresnel returns (R, cos_theta_t, eta_it, eta_ti); R is unpolarised power
    # reflectance, matching our convention. Called vectorised: in a JIT variant it
    # returns a Dr.Jit array, not a Python float, so the whole sweep goes through
    # in one call and comes back via numpy.
    # ty: the stub types both parameters more narrowly than the runtime accepts —
    # mi.Float from a numpy array and a Python float for eta both work.
    theirs = np.asarray(
        mi.fresnel(mi.Float(cos_theta), ETA_GLASS)[0],  # ty: ignore[invalid-argument-type]
        dtype=np.float64,
    )

    max_dev = float(np.abs(ours - theirs).max())
    # Tolerance source: float32 in Mitsuba vs float64 here. Anything above ~1e-6
    # is a genuine formulation difference, not precision.
    ctx.log.check_absolute(
        "max_deviation_from_mitsuba",
        max_dev,
        0.0,
        tol=1e-6,
        note="independent implementations of the same equations must agree",
    )
    ctx.metrics["max_deviation_from_mitsuba"] = max_dev
    ctx.metrics["reflectance_by_angle"] = {
        f"{d:g}deg": float(r) for d, r in zip(angles_deg, ours, strict=True)
    }

    # Energy conservation at a lossless interface.
    total = ours + transmittance(cos_theta, ETA_GLASS)
    ctx.log.check_absolute(
        "energy_conservation_max_error",
        float(np.abs(total - 1.0).max()),
        0.0,
        tol=1e-12,
        note="R + T = 1 at every incidence angle",
    )

    # Normal incidence: ((n-1)/(n+1))^2 = 4% for n=1.5. This is the number every
    # AR coating in Phase 3 exists to reduce, so it is worth naming explicitly.
    ctx.log.check(
        "normal_incidence_reflectance",
        float(reflectance(1.0, ETA_GLASS)),
        normal_incidence_reflectance(ETA_GLASS),
        tol=1e-12,
        note="~4% per uncoated air-glass surface",
    )

    # Brewster's angle: the p-polarised amplitude vanishes.
    brewster = brewster_angle(ETA_GLASS)
    _, r_p = fresnel_amplitudes(np.cos(brewster), ETA_GLASS)
    ctx.log.check_absolute(
        "brewster_rp_amplitude",
        float(abs(r_p)),
        0.0,
        tol=1e-12,
        note=f"r_p vanishes at arctan(eta) = {np.degrees(brewster):.2f} deg",
    )
    ctx.metrics["brewster_deg"] = float(np.degrees(brewster))

    # Total internal reflection, going the other way (glass to air).
    eta_internal = 1.0 / ETA_GLASS
    theta_c = critical_angle(eta_internal)
    assert theta_c is not None
    just_past = min(theta_c + np.radians(1.0), np.pi / 2 - 1e-9)
    ctx.log.check(
        "tir_reflectance_past_critical",
        float(reflectance(np.cos(just_past), eta_internal)),
        1.0,
        tol=1e-12,
        note=f"total internal reflection beyond {np.degrees(theta_c):.2f} deg",
    )
    ctx.log.check_absolute(
        "reflectance_below_critical_is_partial",
        float(reflectance(np.cos(theta_c - np.radians(5.0)), eta_internal) < 1.0),
        1.0,
        tol=0.0,
        note="guards against a formulation that returns 1 everywhere",
    )
    ctx.metrics["critical_angle_deg"] = float(np.degrees(theta_c))
