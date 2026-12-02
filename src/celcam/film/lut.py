"""A trilinear LUT over the per-pixel half of the film chain.

The chain splits cleanly into three kinds of stage, and only one of them is a
per-pixel function of its input:

- **halation** is spatial -- a pixel's output depends on its neighbours;
- **grain** is stochastic -- the same input gives a different output each draw;
- everything after them, from ``reconstruct_spectral_density`` through the
  printer and the viewing endpoint, is a *pure function of three numbers*, the
  three negative layer densities, evaluated identically at every pixel.

That last part measures 380 of a 469 ms chain at 512x384, and it is expensive
for a reason that has nothing to do with its arithmetic: it lifts each pixel
into 81 wavelengths, streams several (h, w, 81) float64 arrays -- 127 MB apiece
-- through elementwise operations, and reduces back to three numbers. The
measured parallel speedup peaks at 1.7x on 16 cores because the bottleneck is
memory bandwidth, not compute, and extra cores do not buy bandwidth.

A LUT collapses exactly that. The map is R^3 -> R^3, so a modest grid covers it,
and the 81-wavelength excursion happens once at build time over the grid instead
of once per pixel per frame.

**This is an approximation and the only honest way to use it is to bound it.**
:func:`measure_lut_error` runs both paths over a real exposure field and returns
the residual in 8-bit code values; the p22 card records the number. Nothing here
changes the exact path, which stays the reference and stays the default.

Why *density* and not exposure is the LUT axis: grain perturbs layer density,
between development and reconstruction. Keying on exposure would put the LUT
upstream of grain and force it to absorb a stochastic stage, which no LUT can
do. Keying on density leaves develop and grain exact and cheap, and captures the
whole of the expensive part.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from celcam.film.negative import NegativeImage, reconstruct_spectral_density
from celcam.film.print import PrinterLight, PrintPipeline
from celcam.film.scan import scan_spectral_density
from celcam.film.stock import FilmStock

FloatArray = NDArray[np.float64]

Endpoint = Literal["d65_scan", "k75p_projector"]

# Grain is a Poisson-binomial draw around the developed density, so it can carry
# a pixel slightly past the H-D curve's own maximum. The grid is extended rather
# than the excess clamped, because clamping would silently flatten exactly the
# highlight grain the model exists to produce. 1.15 covers the measured
# excursion with margin; `apply` reports how much still lands outside.
DENSITY_HEADROOM = 1.15

# 96 is measured, not chosen for roundness. Residual against the exact path on a
# real clip frame's densities, in 8-bit code values at the run's own preview
# scale:
#
#   size   build s   max cv   p99.9    rms cv
#     16      0.01    9.767   6.055    1.0066
#     32      0.04    2.062   1.458    0.2285
#     48      0.13    1.337   0.635    0.1060
#     64      0.31    0.942   0.362    0.0643
#     96      1.06    0.368   0.166    0.0380
#
# The residual keeps falling at roughly the second-order rate trilinear
# interpolation predicts -- doubling 32 to 64 divides RMS by 3.6, against the 4
# an O(h^2) scheme would give -- so it is *not* dominated by the kinks in the
# print stock's piecewise-linear H-D curve, which was the standing worry. It is
# ordinary interpolation error and it buys down with resolution.
#
# 96 is the point where the worst pixel in the frame lands at 0.368 code values,
# comfortably inside one 8-bit step, for a 21 MB table and a one-off second of
# build. Going further buys nothing a reviewer could see.
DEFAULT_LUT_SIZE = 96

# Build in blocks so the 81-wavelength intermediate stays bounded regardless of
# grid size: a 64^3 grid at 81 wavelengths in float64 would be a 170 MB array,
# and the printer holds several at once.
_BUILD_BLOCK = 32768


@dataclass(frozen=True)
class DensityToDisplayLUT:
    """Layer density -> display-linear sRGB, sampled on a regular grid.

    ``grid`` is indexed ``[red, green, blue, channel]`` over layer density from
    ``lower`` to ``upper`` inclusive.

    Interpolation is trilinear, and it stays trilinear on evidence rather than on
    the argument that first suggested it. The underlying map is C0 but not C1 --
    the print stock's H-D curve is a piecewise-linear table -- so the expectation
    was that the residual would stall at the kinks and a finer grid would stop
    helping. Measured, it does not: the error keeps falling at trilinear's own
    O(h^2) rate through 96 samples per axis. Trilinear is kept because it is
    sufficient and cheap at the size that measurement selected, not because
    higher order was ruled out.
    """

    grid: FloatArray
    lower: FloatArray
    upper: FloatArray
    endpoint: Endpoint
    chromatic_adaptation: bool

    def __post_init__(self) -> None:
        if self.grid.ndim != 4 or self.grid.shape[3] != 3:
            raise ValueError(f"expected an (N, N, N, 3) grid, got {self.grid.shape}")
        if len({self.grid.shape[0], self.grid.shape[1], self.grid.shape[2]}) != 1:
            raise ValueError(f"expected a cubic grid, got {self.grid.shape[:3]}")
        if self.grid.shape[0] < 2:
            raise ValueError("a LUT needs at least two samples per axis")
        if np.any(self.upper <= self.lower):
            raise ValueError("each axis needs a positive density span")

    @property
    def size(self) -> int:
        return int(self.grid.shape[0])

    def apply(self, density: FloatArray) -> FloatArray:
        """Trilinearly interpolate ``(..., 3)`` layer densities to linear sRGB."""
        density = np.asarray(density, dtype=np.float64)
        if density.shape[-1] != 3:
            raise ValueError(f"expected three layer densities, got {density.shape}")
        n = self.size
        flat = density.reshape(-1, 3)
        # Clamped to the grid rather than extrapolated: outside the sampled box
        # the map is not merely unsampled, it is off the H-D curve entirely, and
        # a linear extrapolation there would invent film behaviour.
        coords = (flat - self.lower) / (self.upper - self.lower) * (n - 1)
        coords = np.clip(coords, 0.0, n - 1)
        base = np.floor(coords).astype(np.intp)
        np.minimum(base, n - 2, out=base)
        frac = coords - base

        strides = (n * n, n, 1)
        offset = base[:, 0] * strides[0] + base[:, 1] * strides[1] + base[:, 2] * strides[2]
        table = self.grid.reshape(-1, 3)
        fr, fg, fb = frac[:, 0:1], frac[:, 1:2], frac[:, 2:3]

        # Interpolate along blue, then green, then red, so each stage halves the
        # number of live corners instead of forming all eight products at once.
        c00 = table[offset] * (1.0 - fb) + table[offset + 1] * fb
        c01 = table[offset + strides[1]] * (1.0 - fb) + table[offset + strides[1] + 1] * fb
        c10 = table[offset + strides[0]] * (1.0 - fb) + table[offset + strides[0] + 1] * fb
        c11 = (
            table[offset + strides[0] + strides[1]] * (1.0 - fb)
            + table[offset + strides[0] + strides[1] + 1] * fb
        )
        c0 = c00 * (1.0 - fg) + c01 * fg
        c1 = c10 * (1.0 - fg) + c11 * fg
        return (c0 * (1.0 - fr) + c1 * fr).reshape(*density.shape[:-1], 3)

    def fraction_outside(self, density: FloatArray) -> float:
        """Fraction of samples the clamp in :meth:`apply` actually moved.

        Report it rather than assume it is zero: a nonzero value means the grid
        bounds, not the interpolation, are setting the error.
        """
        density = np.asarray(density, dtype=np.float64)
        outside = np.any((density < self.lower) | (density > self.upper), axis=-1)
        return float(np.mean(outside))


def exact_density_to_display(
    density: FloatArray,
    negative_stock: FilmStock,
    print_stock: FilmStock,
    light: PrinterLight,
    *,
    endpoint: Endpoint,
    chromatic_adaptation: bool,
) -> FloatArray:
    """The reference path the LUT approximates, as one function.

    Written out here so the LUT is built from, and measured against, exactly the
    composition the benchmarks run -- rather than a re-derivation of it that
    could drift.

    Accepts any ``(..., 3)`` shape. The pipeline stages insist on ``(h, w, 3)``
    because that is what an image is, so a flat list of grid points is reshaped
    into a single row and back; this is presentation, not a second code path.
    """
    density = np.asarray(density, dtype=np.float64)
    if density.shape[-1] != 3:
        raise ValueError(f"expected three layer densities, got {density.shape}")
    original_shape = density.shape
    if density.ndim != 3:
        density = density.reshape(1, -1, 3)
    negative = NegativeImage(
        layer_exposure=np.zeros_like(density),
        layer_density=density,
        spectral_density=reconstruct_spectral_density(density, negative_stock),
        wavelengths_nm=negative_stock.wavelengths_nm,
    )
    printed = PrintPipeline(print_stock, light).process(negative)
    display = scan_spectral_density(
        printed.spectral_density,
        printed.wavelengths_nm,
        endpoint=endpoint,
        chromatic_adaptation=chromatic_adaptation,
    ).linear_srgb
    return display.reshape(original_shape)


def density_bounds(negative_stock: FilmStock) -> tuple[FloatArray, FloatArray]:
    """The layer-density range ``develop_layers`` can produce, plus grain headroom.

    ``develop_layers`` subtracts each curve's minimum and clamps at the table
    endpoints, so its output spans zero to the curve's own peak-to-trough.
    """
    curves = negative_stock.density_curves
    span = np.max(curves, axis=0) - np.min(curves, axis=0)
    return np.zeros(3, dtype=np.float64), np.asarray(span, dtype=np.float64) * DENSITY_HEADROOM


def build_density_lut(
    negative_stock: FilmStock,
    print_stock: FilmStock,
    light: PrinterLight,
    *,
    endpoint: Endpoint,
    chromatic_adaptation: bool,
    size: int = DEFAULT_LUT_SIZE,
) -> DensityToDisplayLUT:
    """Evaluate the exact path on a regular density grid."""
    if size < 2:
        raise ValueError("a LUT needs at least two samples per axis")
    lower, upper = density_bounds(negative_stock)
    axes = [np.linspace(lower[c], upper[c], size) for c in range(3)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    out = np.empty((mesh.shape[0], 3), dtype=np.float64)
    for start in range(0, mesh.shape[0], _BUILD_BLOCK):
        block = mesh[start : start + _BUILD_BLOCK]
        out[start : start + _BUILD_BLOCK] = exact_density_to_display(
            block,
            negative_stock,
            print_stock,
            light,
            endpoint=endpoint,
            chromatic_adaptation=chromatic_adaptation,
        )
    return DensityToDisplayLUT(
        grid=out.reshape(size, size, size, 3),
        lower=lower,
        upper=upper,
        endpoint=endpoint,
        chromatic_adaptation=chromatic_adaptation,
    )


def measure_lut_error(
    lut: DensityToDisplayLUT,
    density: FloatArray,
    negative_stock: FilmStock,
    print_stock: FilmStock,
    light: PrinterLight,
    *,
    display_scale: float,
) -> dict[str, float]:
    """Residual against the exact path, in 8-bit display code values.

    Code values rather than linear units because that is the space the residual
    has to be judged in: a linear error of 1e-3 is invisible in a highlight and
    obvious in a toe, and the preview transform is what decides which.
    ``display_scale`` is the run's own preview scale, so the number reported is
    the error a reviewer could actually see.
    """
    exact = exact_density_to_display(
        density,
        negative_stock,
        print_stock,
        light,
        endpoint=lut.endpoint,
        chromatic_adaptation=lut.chromatic_adaptation,
    )
    approx = lut.apply(density)

    def code_values(linear: FloatArray) -> FloatArray:
        v = np.clip(linear / display_scale, 0.0, 1.0)
        return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055) * 255.0

    exact_cv, approx_cv = code_values(exact), code_values(approx)
    delta = approx_cv - exact_cv
    return {
        # The decisive number: how many pixels the approximation actually moves
        # once quantised to the 8-bit output. Everything else is a bound on it.
        "fraction_of_pixels_differing_8bit": float(
            np.mean(np.round(approx_cv) != np.round(exact_cv))
        ),
        "max_abs_code_values": float(np.max(np.abs(delta))),
        "rms_code_values": float(np.sqrt(np.mean(delta**2))),
        "p999_abs_code_values": float(np.percentile(np.abs(delta), 99.9)),
        "fraction_outside_grid": lut.fraction_outside(density),
        "max_abs_linear": float(np.max(np.abs(approx - exact))),
    }
