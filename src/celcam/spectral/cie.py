"""Independent CIE 1931 / D65 integration -- the ground truth p1-01 grades against.

Card ``p1-01`` requires the round-trip check to compare the J&H lift against
"an independently computed CIE integral... in our own code", specifically *not*
a Mitsuba spectrum-to-RGB conversion, because that would share code with the
coefficient table the lift is being graded against and could pass even if both
were wrong.

**Table source.** The CIE 1931 2-degree standard observer (X-bar, Y-bar, Z-bar)
and the CIE D65 relative spectral power distribution, both tabulated at 95
points from 360-830nm in 5nm steps, are Mitsuba's own compiled-in copies
(``/work/mirrors/mitsuba3/include/mitsuba/core/spectrum.h``), reached through
the Python bindings ``mi.cie1931_xyz`` / ``mi.cie_d65``. Card ``p1-01``
explicitly allows this: "using Mitsuba's tables is fine, but the integration
must be ours." Linear interpolation between those 95 samples happens inside
Mitsuba's C++ -- that is table lookup, not integration. Everything downstream
of the lookup -- the quadrature and the XYZ -> linear sRGB matrix -- is
implemented directly in this file, and nothing here calls a Mitsuba
spectrum-to-XYZ/RGB conversion routine (no ``spectrum_to_xyz``, no
``xyz_to_srgb``).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from celcam.units import LAMBDA_MAX_NM, LAMBDA_MIN_NM

FloatArray = NDArray[np.float64]

# Quadrature grid density for the round-trip check. Measured convergence
# (docs/tasks/p1-01, commit message): trapezoidal quadrature against these
# tables has *already* converged well before this density -- the white-point
# round-trip residual is 1.62e-4 at 471 samples (1nm spacing) and 1.75e-4 at
# 1881 (0.25nm), a 1.3e-5 shift from a 4x denser grid. The residual above that
# floor is float32 precision in the coefficient table and in Mitsuba's CIE
# table lookups (both are float32 internally), not quadrature error. 1881 is
# kept anyway for headroom, and costs nothing now that evaluation is pure
# numpy (see lift.SpectralReflectance.__call__).
DEFAULT_GRID_SAMPLES = 1881


def wavelength_grid(n: int = DEFAULT_GRID_SAMPLES) -> FloatArray:
    """A dense, evenly spaced wavelength grid spanning the renderer's range."""
    return np.linspace(LAMBDA_MIN_NM, LAMBDA_MAX_NM, n)


# Standard CIE XYZ (D65 whitepoint) -> linear sRGB matrix, IEC 61966-2-1 /
# Rec. 709 primaries -- the same widely published constants as e.g. Lindbloom's
# reference tables. Hardcoded here rather than calling ``mi.xyz_to_srgb`` (which
# holds the identical numbers): the point of this module is to not share a code
# path with the renderer's own conversion, even where the underlying constant
# is a public standard rather than anything specific to the J&H fit.
XYZ_TO_LINEAR_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def cie_observer_and_illuminant(
    wavelengths_nm: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """(X-bar, Y-bar, Z-bar, D65) at the given wavelengths, from Mitsuba's tables.

    One Dr.Jit call each for the whole grid -- cheap and meant to be called
    once per grid, not once per colour (see the performance note on
    :func:`reflectance_to_linear_srgb`).
    """
    import mitsuba as mi

    wl = mi.Float(np.asarray(wavelengths_nm, dtype=np.float32))
    # ty: the stub types both functions as taking drjit.auto.ad.Float, but the
    # runtime accepts (and this project pins) mitsuba.Float for the configured
    # variant -- same stub/runtime gap as fresnel.py's mi.fresnel call.
    xyz = np.asarray(mi.cie1931_xyz(wl), dtype=np.float64)  # ty: ignore[invalid-argument-type]
    d65 = np.asarray(mi.cie_d65(wl), dtype=np.float64)  # ty: ignore[invalid-argument-type]
    return xyz[0], xyz[1], xyz[2], d65


def reflectance_to_linear_srgb(
    reflectance: FloatArray, wavelengths_nm: FloatArray
) -> FloatArray:
    """Integrate a reflectance under D65 through the CIE observer -> linear sRGB.

    Trapezoidal quadrature, implemented directly here -- see the module
    docstring for why this may not delegate to any Mitsuba conversion routine.
    Normalised so a perfect reflector (reflectance == 1 at every wavelength)
    maps to Y = 1, i.e. to sRGB white: the physically meaningful statement
    "this pigment reflects everything" should round-trip to white, and this is
    also how rgb2spec's own optimiser ties reflectance=1 to RGB=(1,1,1)
    (``rgb2spec_opt.cpp``'s ``xyz_whitepoint`` is exactly the reflectance=1
    integral, and its ``cie_lab`` residual is computed relative to it).
    """
    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    xbar, ybar, zbar, d65 = cie_observer_and_illuminant(wl)
    r = np.asarray(reflectance, dtype=np.float64)

    norm = np.trapezoid(ybar * d65, wl)
    xyz = (
        np.array(
            [
                np.trapezoid(r * xbar * d65, wl),
                np.trapezoid(r * ybar * d65, wl),
                np.trapezoid(r * zbar * d65, wl),
            ]
        )
        / norm
    )
    return XYZ_TO_LINEAR_SRGB @ xyz
