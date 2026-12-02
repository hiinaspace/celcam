"""Absolute spectral illuminants used by the animation-stand fixtures.

Mitsuba's ``blackbody`` spectrum is an unusual (and useful) boundary in an
otherwise mostly relative renderer: it evaluates Planck radiance in
``W m^-2 sr^-1 nm^-1``.  This module contains an independent numpy evaluation
of the same equation.  It deliberately does not call Mitsuba, so a fixture can
compare a rendered emitter with a prediction that has no shared implementation
path.

The constants below match ``src/spectra/blackbody.cpp`` in the pinned Mitsuba
3.9.1 source.  In particular, the ``1e-9`` converts Planck's per-metre density
to a per-nanometre density; callers must not apply that conversion again.
"""

from __future__ import annotations

from typing import overload

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Match Mitsuba's blackbody.cpp, rather than rounded textbook constants.  This
# keeps the independent prediction honest at the renderer's float precision.
PLANCK_H = 6.62607004e-34  # J s
LIGHT_C = 2.99792458e8  # m s^-1
BOLTZMANN_K = 1.38064852e-23  # J K^-1
WIEN_B = 2.89777196e-3  # m K

LAMBDA_MIN_NM = 360.0
LAMBDA_MAX_NM = 830.0


@overload
def planck_radiance(wavelength_nm: float, temperature_k: float) -> float: ...


@overload
def planck_radiance(wavelength_nm: FloatArray, temperature_k: float) -> FloatArray: ...


def planck_radiance(
    wavelength_nm: float | FloatArray, temperature_k: float
) -> float | FloatArray:
    """Return blackbody spectral radiance in ``W m^-2 sr^-1 nm^-1``.

    ``wavelength_nm`` may be a scalar or a numpy array.  The equation itself
    is defined for positive wavelengths and temperatures; range clamping is a
    property of Mitsuba's configured spectrum and is handled by
    :func:`clamped_planck_radiance` or :func:`integrate_planck_band`, not by
    this general physical evaluator.
    """
    if temperature_k <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature_k}")
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    if np.any(wavelength <= 0.0):
        raise ValueError("wavelength must be positive")

    wavelength_m = wavelength * 1e-9
    exponent = PLANCK_H * LIGHT_C / (wavelength_m * BOLTZMANN_K * temperature_k)
    # Planck's law is per metre; the explicit factor is the nm-density
    # conversion used by Mitsuba's blackbody implementation.
    value = 1e-9 * (2.0 * PLANCK_H * LIGHT_C**2) / (wavelength_m**5 * np.expm1(exponent))
    if np.ndim(value) == 0:
        return float(value)
    return np.asarray(value, dtype=np.float64)


def wien_peak_nm(temperature_k: float) -> float:
    """Return Wien's displacement peak in nanometres for ``temperature_k``."""
    if temperature_k <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature_k}")
    return WIEN_B / temperature_k * 1e9


def clamped_planck_radiance(
    wavelength_nm: float | FloatArray,
    temperature_k: float,
    *,
    wavelength_min_nm: float = LAMBDA_MIN_NM,
    wavelength_max_nm: float = LAMBDA_MAX_NM,
) -> float | FloatArray:
    """Evaluate Planck radiance with Mitsuba-style zero outside a range."""
    if wavelength_min_nm >= wavelength_max_nm:
        raise ValueError("wavelength_min_nm must be below wavelength_max_nm")
    wavelength = np.asarray(wavelength_nm, dtype=np.float64)
    inside = (wavelength >= wavelength_min_nm) & (wavelength <= wavelength_max_nm)
    # Avoid evaluating the physical equation at zero/negative wavelengths in
    # masked arrays; callers can use this helper to reason about configured
    # clamps even when their integration grid includes a wider film band.
    safe_wavelength = np.maximum(wavelength, np.finfo(np.float64).tiny)
    value = np.asarray(planck_radiance(safe_wavelength, temperature_k))
    value = np.where(inside, value, 0.0)
    if np.ndim(value) == 0:
        return float(value)
    return np.asarray(value, dtype=np.float64)


def integrate_planck_band(
    temperature_k: float,
    lo_nm: float,
    hi_nm: float,
    *,
    wavelength_min_nm: float = LAMBDA_MIN_NM,
    wavelength_max_nm: float = LAMBDA_MAX_NM,
    samples: int = 10001,
) -> float:
    """Integrate clamped blackbody radiance over an inclusive flat band.

    The integration limits are clipped to the configured blackbody range,
    which mirrors Mitsuba's zero-valued behaviour and makes truncation explicit
    in callers.  ``samples`` is a numerical quadrature resolution, not a fitted
    renderer scale factor.
    """
    if hi_nm <= lo_nm:
        raise ValueError(f"band must have positive width, got {lo_nm}-{hi_nm} nm")
    if samples < 2:
        raise ValueError(f"samples must be >= 2, got {samples}")
    if wavelength_min_nm >= wavelength_max_nm:
        raise ValueError("wavelength_min_nm must be below wavelength_max_nm")
    lo = max(float(lo_nm), float(wavelength_min_nm))
    hi = min(float(hi_nm), float(wavelength_max_nm))
    if hi <= lo:
        return 0.0
    wavelengths = np.linspace(lo, hi, samples, dtype=np.float64)
    values = np.asarray(planck_radiance(wavelengths, temperature_k), dtype=np.float64)
    return float(np.trapezoid(values, wavelengths))


# A descriptive alias used by fixture code and by callers thinking in terms of
# the film's response integral rather than the blackbody source itself.
planck_band_radiance = integrate_planck_band
