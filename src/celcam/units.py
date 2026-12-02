"""Physical units and conversions.

One conversion point for the whole project. No fixture, scene or lens
description may hardcode a conversion factor; import from here instead.

The conventions this module encodes are documented in ``docs/CONVENTIONS.md``
and summarised here:

* **Scene lengths are metres.** Mitsuba is unitless, so this is a convention we
  impose and must not silently break.
* **Lens prescriptions are millimetres**, because that is how every published
  prescription is written. Convert at the boundary with :func:`mm`.
* **Wavelengths are nanometres**, matching Mitsuba's spectral variants.
* **Radiance is W·m⁻²·sr⁻¹·nm⁻¹** and is carried at absolute scale all the way
  to the film plane. Nothing normalises to "1.0 = white" before then; the
  charter's highlight/halation behaviour depends on real energy surviving.
"""

from __future__ import annotations

# --- Spectral band -------------------------------------------------------
# Mitsuba's spectral variants sample uniformly in this range. Film sensitivity
# and reflectance data outside it is silently invisible, so fixtures that care
# about near-UV/IR must say so explicitly.
LAMBDA_MIN_NM = 360.0
LAMBDA_MAX_NM = 830.0

# Reference wavelengths for dispersion work (Fraunhofer lines). A glass's
# nominal refractive index n_d is quoted at LAMBDA_D_NM.
LAMBDA_F_NM = 486.13  # H-beta, blue
LAMBDA_D_NM = 587.56  # He d-line, yellow — n_d reference
LAMBDA_C_NM = 656.27  # H-alpha, red


def mm(millimetres: float) -> float:
    """Millimetres → scene metres. Use for every lens prescription value."""
    return millimetres * 1e-3


def to_mm(metres: float) -> float:
    """Scene metres → millimetres, for reporting against a prescription."""
    return metres * 1e3


def um(micrometres: float) -> float:
    """Micrometres → scene metres. Film grain and emulsion layer scales."""
    return micrometres * 1e-6


def fstop_to_aperture_radius(focal_length_m: float, fstop: float) -> float:
    """Entrance-pupil radius from focal length and f-number.

    f/N is defined as focal length over entrance-pupil *diameter*, so the radius
    is ``f / (2N)``. This is the paraxial definition; a real compound lens's
    working f-number differs, which is exactly the sort of thing Phase 2 has to
    measure rather than assume.
    """
    if fstop <= 0:
        raise ValueError(f"f-number must be positive, got {fstop}")
    return focal_length_m / (2.0 * fstop)
