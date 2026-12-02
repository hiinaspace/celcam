"""Analytic Fresnel equations for a smooth dielectric interface.

Written independently of Mitsuba on purpose. Phase 3 needs Fresnel reflectance
at every lens element interface to generate ghost paths, and Phase 6 wants
coating models on top — so this has to be *ours*, testable in isolation, and
verified against the renderer rather than borrowed from it. The
``f10_fresnel_dielectric`` fixture cross-checks this module against
``mi.fresnel``; agreement is evidence about both.

Sign and direction conventions:

* ``cos_theta_i`` is measured against the interface normal and is taken positive
  (callers pass ``abs``).
* ``eta`` is the *relative* index ``n_t / n_i`` — the index on the transmitted
  side over the incident side. Entering glass from air, ``eta ≈ 1.5``.
* Reflectance/transmittance here are **power** (flux) ratios, not amplitude.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def fresnel_amplitudes(
    cos_theta_i: float | FloatArray, eta: float
) -> tuple[FloatArray, FloatArray]:
    """Amplitude reflection coefficients ``(r_s, r_p)``.

    Total internal reflection returns ``(1, 1)`` — full reflection with the phase
    shift discarded, which is correct for unpolarised intensity work and wrong if
    polarisation is ever carried through. The charter defers polarisation, so
    this is a deliberate, documented simplification, not an oversight.
    """
    ci = np.abs(np.asarray(cos_theta_i, dtype=np.float64))
    sin2_t = (1.0 - ci**2) / (eta**2)

    tir = sin2_t >= 1.0
    ct = np.sqrt(np.clip(1.0 - sin2_t, 0.0, None))

    with np.errstate(divide="ignore", invalid="ignore"):
        r_s = (ci - eta * ct) / (ci + eta * ct)
        r_p = (eta * ci - ct) / (eta * ci + ct)

    return np.where(tir, 1.0, r_s), np.where(tir, 1.0, r_p)


def reflectance(cos_theta_i: float | FloatArray, eta: float) -> FloatArray:
    """Unpolarised power reflectance ``R = (|r_s|² + |r_p|²) / 2``."""
    r_s, r_p = fresnel_amplitudes(cos_theta_i, eta)
    return (r_s**2 + r_p**2) / 2.0


def transmittance(cos_theta_i: float | FloatArray, eta: float) -> FloatArray:
    """Unpolarised power transmittance. ``R + T = 1`` at a lossless interface."""
    return 1.0 - reflectance(cos_theta_i, eta)


def brewster_angle(eta: float) -> float:
    """Incidence angle (radians) at which ``r_p`` vanishes: ``arctan(eta)``."""
    return float(np.arctan(eta))


def critical_angle(eta: float) -> float | None:
    """Onset of total internal reflection (radians), or ``None`` if ``eta >= 1``.

    TIR only exists going from denser to rarer, i.e. ``eta < 1``.
    """
    if eta >= 1.0:
        return None
    return float(np.arcsin(eta))


def normal_incidence_reflectance(eta: float) -> float:
    """``((eta - 1) / (eta + 1))²`` — the familiar ~4% for air→glass at n=1.5."""
    return float(((eta - 1.0) / (eta + 1.0)) ** 2)
