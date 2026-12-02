"""Beer-Lambert spectral transmission for the cel carrier and paint (p1-02).

Decision record: ``docs/tasks/p1-02-transmission-representation.md`` and the
"Spectral transmission" section of ``docs/CONVENTIONS.md``. Summary, because it
is the whole reason this module -- rather than a reuse of the p1-01 lift --
exists:

* **Not the Jakob & Hanika reflectance lift.** J&H's ``[0, 1]`` output is a
  *reflectance* metamer with no thickness dependence; reusing it for
  transmission would be arithmetically possible and physically meaningless (no
  path-length behaviour, no ``R + T + A <= 1`` coupling to a real interface).
  See ``celcam.spectral.lift``'s module docstring for the reflectance side.
* **Beer-Lambert, explicit parameters.** Transmission is authored directly as a
  spectral absorption coefficient sigma_a(lambda) [1/m, matching this project's
  scene-length convention -- see ``docs/CONVENTIONS.md`` and ``units.py``] and a
  thickness ``d`` [m]:

      T(lambda) = exp(-sigma_a(lambda) * d)

  Pure absorption only (no ``sigma_s``) -- per the card, multiple scattering is
  deferred until a fixture demonstrates it is needed.
* **Fixture spectra are authored, not measured.** Every concrete ``SpectralAbsorption`` in this
  module is a plausible, hand-picked curve, not fitted to reproduce any
  particular RGB colour and not derived from measured acetate/pigment data.
  Phase 6 does not promote these fixture constants. Calibrated/proxy carriers
  live in ``celcam.materials`` and retain provenance; the *form* (Beer-Lambert
  over an explicit coefficient and thickness) is inherited unchanged.
* **The Fresnel interface is a separate concern.** :func:`slab_round_trip_response`
  composes this module's pure Beer-Lambert transmittance with
  ``celcam.optics.fresnel.normal_incidence_reflectance`` (the same function
  ``f10_fresnel_dielectric`` validates against Mitsuba) to predict a real
  dielectric slab's reflectance/transmittance including internal multiple
  reflection. It imports from ``optics.fresnel`` rather than duplicating
  anything there, so a change to the Fresnel implementation is felt in exactly
  one place and ``f10`` stays an independent check of that module alone.

**Measured renderer characteristic: thin slabs bias the transmitted radiance
high.** ``f31_transmission`` grades Mitsuba's actual volumetric transport
against this module's closed forms, not just this module against itself.
Doing that turned up a small, real, reproducible effect: for a homogeneous
absorbing medium bounded by a *thin* slab (thickness comparable to a ray
self-intersection epsilon), the rendered transmittance is measurably *higher*
than ``exp(-sigma_a d)`` predicts -- e.g. +16% at ``d=0.5mm`` (real cel
thickness) with ``sigma_a`` chosen to hold optical depth fixed at 0.5, falling
to +0.01% by ``d=0.5m``. Isolated in ``probes/transmission_thin_slab_bias.py``:
the effect is independent of the Fresnel interface (present with a bare
``null`` BSDF), independent of emitter type (``constant`` vs ``area``),
independent of ``has_spectral_extinction``, and independent of the slab's
lateral (x/y) extent -- but grows sharply as thickness shrinks at fixed optical
depth, and is negligible in the lossless limit (``sigma_a -> 0``). That
pattern -- fixed *absolute* length scale, present only when there is a
medium to traverse, worse for thinner geometry -- is the signature of a ray
self-intersection epsilon (a small fixed offset applied when a ray re-enters
geometry it just touched) eating a larger *fraction* of a thinner slab's
absorbing path; the exact code path was not pinned down further. This module's
``sigma_a`` values and ``f31``'s sweep thicknesses are chosen large enough
(tens of cm) that the effect stays far below the fixture's Monte Carlo noise
floor. Real sub-millimetre carrier geometry must not use that volumetric path:
``celcam.materials.CelCarrier`` instead uses an analytic paired-interface
sheet with an absorption multiplier, preserving metres and absolute exposure
without asking a ray to traverse less than ``RayEpsilon``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from celcam.optics.fresnel import normal_incidence_reflectance

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SpectralAbsorption:
    """sigma_a(lambda): a per-length absorption coefficient, piecewise-linear.

    ``sigma_a_per_m`` is in inverse metres, matching Mitsuba's own convention
    for a medium's ``sigma_t`` ("Extinction coefficient in inverse scene
    units", ``src/media/homogeneous.cpp``) and this project's scene-length
    convention (``docs/CONVENTIONS.md``: scene length is metres everywhere
    except lens prescriptions) -- so no conversion factor is needed to hand a
    value from here straight to a Mitsuba medium's ``sigma_t``.

    Values in this module are authored fixture control points. Calibrated or
    explicitly provisional material data enters through ``celcam.materials``
    and retains provenance there.
    """

    wavelengths_nm: FloatArray
    sigma_a_per_m: FloatArray
    name: str = ""

    def __call__(self, wavelengths_nm: FloatArray | float) -> FloatArray:
        wl = np.asarray(wavelengths_nm, dtype=np.float64)
        lo, hi = self.wavelengths_nm[0], self.wavelengths_nm[-1]
        if np.any(wl < lo) or np.any(wl > hi):
            raise ValueError(
                f"{self.name or 'SpectralAbsorption'}: wavelength outside the "
                f"authored control range [{lo}, {hi}] nm; extrapolation was never "
                "validated, so this raises rather than silently guessing."
            )
        return np.interp(wl, self.wavelengths_nm, self.sigma_a_per_m)


def beer_lambert_transmittance(
    sigma_a_per_m: SpectralAbsorption | FloatArray | float,
    thickness_m: float,
    wavelengths_nm: FloatArray | float | None = None,
) -> FloatArray:
    """T(lambda) = exp(-sigma_a(lambda) * d) -- pure absorption, first cut (per the card).

    ``sigma_a_per_m`` is either a bare coefficient (or array of them) or a
    :class:`SpectralAbsorption`, in which case ``wavelengths_nm`` is required
    and the coefficient is evaluated there first. No ``sigma_s`` term: adding
    scattering is explicitly deferred (see module docstring / task card
    non-goals) until a fixture demonstrates pure absorption is insufficient.
    """
    if thickness_m < 0:
        raise ValueError(f"thickness must be >= 0, got {thickness_m}")
    if isinstance(sigma_a_per_m, SpectralAbsorption):
        if wavelengths_nm is None:
            raise ValueError("wavelengths_nm is required when sigma_a_per_m is spectral")
        sigma = sigma_a_per_m(wavelengths_nm)
    else:
        sigma = np.asarray(sigma_a_per_m, dtype=np.float64)
    return np.exp(-sigma * thickness_m)


def slab_round_trip_response(
    eta: float,
    sigma_a_per_m: SpectralAbsorption | FloatArray | float,
    thickness_m: float,
    wavelengths_nm: FloatArray | float | None = None,
) -> tuple[FloatArray, FloatArray]:
    """(R_total, T_total) for a plane-parallel absorbing dielectric slab.

    Incoherent multiple-reflection sum over round trips inside the slab: a
    fraction ``rho = normal_incidence_reflectance(eta)`` reflects at each of
    the two identical interfaces (both faces have the same relative index at
    normal incidence, by symmetry), and a fraction ``t = exp(-sigma_a d)``
    survives one traversal of the medium. Summing the geometric series over
    repeated internal bounces (each round trip contributes a factor
    ``rho**2 * t**2``) gives the standard incoherent thin-slab formulas:

        T_total = (1 - rho)**2 * t / (1 - rho**2 * t**2)
        R_total = rho + rho * (1 - rho)**2 * t**2 / (1 - rho**2 * t**2)

    "Incoherent" (intensity addition across bounces, no interference term) is
    the right model here: this project has no phase/coherence-length notion at
    this phase, and a cel-scale slab is many wavelengths thick, so interference
    fringes would average out under any real illumination bandwidth anyway.

    Sanity limit used in ``tests/test_transmission.py``: at ``sigma_a = 0``
    (``t = 1``, no absorption), this reduces to the textbook lossless-slab
    result ``R_total = 2*rho/(1+rho)``, ``T_total = (1-rho)/(1+rho)``, and
    ``R_total + T_total == 1`` exactly -- two Fresnel interfaces with nothing
    absorbed between them must pass all the energy they do not reflect.
    """
    rho = normal_incidence_reflectance(eta)
    t = beer_lambert_transmittance(sigma_a_per_m, thickness_m, wavelengths_nm)
    denom = 1.0 - (rho * t) ** 2
    t_total = (1.0 - rho) ** 2 * t / denom
    r_total = rho + rho * (1.0 - rho) ** 2 * t**2 / denom
    return r_total, t_total


# --- Authored spectra -----------------------------------------------------
# Both of these are plausible, hand-picked curves for fixture use -- NOT
# measured acetate/pigment data (that is Phase 6, per the task card and
# docs/CONVENTIONS.md) and NOT fit to reproduce any particular RGB colour
# (the failure mode p1-02 exists to rule out; see the module docstring).

# A near-neutral carrier: flat across the visible range, i.e. a stand-in for
# lightly-tinted cel acetate. Deliberately wavelength-*independent* so the
# f31 thickness-sweep checks isolate path-length behaviour from colour.
# Magnitude chosen (see f31_transmission and probes/transmission_thin_slab_bias.py)
# to pair with metre-scale sweep thicknesses that keep a measured ray-epsilon
# artifact (see below) far below the fixture's Monte Carlo noise floor.
CARRIER_SIGMA_A = SpectralAbsorption(
    wavelengths_nm=np.array([360.0, 830.0]),
    sigma_a_per_m=np.array([2.0, 2.0]),
    name="authored_flat_carrier",
)

# A warm (amber-toward-red) paint: absorbs blue most, red least. Three
# authored control points, piecewise-linear between them.
PAINT_SIGMA_A = SpectralAbsorption(
    wavelengths_nm=np.array([400.0, 550.0, 700.0]),
    sigma_a_per_m=np.array([16.0, 7.0, 1.5]),
    name="authored_warm_paint",
)
