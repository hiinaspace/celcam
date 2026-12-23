"""The flat digital composite of the same artwork: the comparator, not the product.

This is what a digital ink-and-paint pipeline would deliver for the same cels:
straight-alpha 'over' of each cel on the background in sRGB, plus an additive
Gaussian glow for each T-light area in the gel colour. It is **not** a photograph,
carries no lens, no film, no Fresnel loss, and no shadows, and every output is
labelled ``DIGITAL COMPARATOR`` so it cannot be mistaken for a photographed frame.

Because cel coverage is binary, 'over' with straight alpha is exact and does not
depend on whether it is done in sRGB or linear light. The downsample to the render
width is an exact area average in linear light (the kindest honest comparator).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.scene.cel_import import ImportedCel, parse_hex_colour, srgb_decode
from celcam.scene.matte_sequence import area_resample
from celcam.shot.spec import GelDecl

LABEL = "DIGITAL COMPARATOR (flat composite, not a photograph)"
GLOW_SIGMA_FRACTION = 0.012  # Gaussian sigma as a fraction of the output width
GLOW_GAIN = 0.6  # additive halo energy relative to the hole fill

FloatArray = NDArray[np.float64]


def gel_display_rgb(gel: GelDecl) -> FloatArray:
    """The gel's colour as a linear-sRGB triple with max channel 1."""
    if gel.srgb is not None:
        return srgb_decode(np.array(parse_hex_colour(gel.srgb), dtype=np.float64) / 255.0)
    from celcam.spectral.cie import XYZ_TO_LINEAR_SRGB, cie_observer_and_illuminant

    wl = np.arange(380.0, 780.0 + 1e-9, 5.0)
    xbar, ybar, zbar, d65 = cie_observer_and_illuminant(wl)
    assert gel.wavelengths_nm is not None and gel.transmission is not None
    t = np.interp(wl, gel.wavelengths_nm, gel.transmission, left=0.0, right=0.0)
    norm = np.trapezoid(d65 * ybar, wl)
    xyz = np.array([np.trapezoid(t * d65 * c, wl) / norm for c in (xbar, ybar, zbar)])
    rgb = np.maximum(XYZ_TO_LINEAR_SRGB @ xyz, 0.0)
    return rgb / max(float(rgb.max()), 1e-12)


def gaussian_blur(field: FloatArray, sigma_px: float) -> FloatArray:
    """Separable Gaussian blur with edge replication (no scipy dependency)."""
    if sigma_px <= 0:
        return field.copy()
    radius = max(1, int(np.ceil(4.0 * sigma_px)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_px) ** 2)
    kernel /= kernel.sum()
    out = field
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        length = out.shape[axis]
        for i, w in enumerate(kernel):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + length)
            acc = acc + w * padded[tuple(sl)]
        out = acc
    return out


@dataclass(frozen=True)
class GlowPass:
    """One T-light glow. ``sigma_px`` is the pass's measured blur in output pixels.

    The photographed pass is defocused and/or diffused, so its thin features are
    smeared; a comparator that keeps the sign sharp and adds a fixed halo shows
    different *artwork* (found in R2/R3: ring-and-glass sign vs a pink blob around
    dark gaps). ``sigma_px`` >= :data:`SOFT_SIGMA_PX` makes the comparator blur the
    same mask by the same amount instead.
    """

    open_mask: NDArray[Any]  # authoring resolution, True (or 1.0) = glows
    gel: GelDecl
    sigma_px: float = 0.0


#: Below this blur (output px) a pass is drawn sharp with the generic halo.
SOFT_SIGMA_PX = 0.75


def fit_blur_sigma_px(sharp: FloatArray, blurred: FloatArray, max_sigma_px: float) -> float:
    """Gaussian sigma (px) that best maps unit-mass ``sharp`` onto ``blurred``.

    Least squares on unit-mass images, FFT blur (zero-padded by half the sigma
    range). Used to measure a photographed T-light pass's effective softness so the
    digital comparator can apply the same blur to the same mask.
    """
    pad = int(np.ceil(max_sigma_px * 3))
    a = np.pad(sharp / max(sharp.sum(), 1e-30), pad)
    b = np.pad(blurred / max(blurred.sum(), 1e-30), pad)
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])[None, :]
    f2 = fx**2 + fy**2

    # Parseval: sum((irfft2(fa*g) - b)**2) == sum(w * |fa*g - fb|**2) / N over the
    # half spectrum, where w counts each bin and its Hermitian twin. g is real, so
    # the error is  sum(P g^2) - 2 sum(Q g) + R  with spectra-only constants; every
    # evaluation is then one exp and two dot products instead of an inverse FFT.
    n = a.shape[0] * a.shape[1]
    w = np.full(fx.shape, 2.0)
    w[0, 0] = 1.0
    if a.shape[1] % 2 == 0:
        w[0, -1] = 1.0
    wt = np.broadcast_to(w, f2.shape)
    p_ = (wt * (fa.real**2 + fa.imag**2) / n).ravel()
    q_ = (wt * (fa * fb.conj()).real / n).ravel()
    r_ = float((wt * (fb.real**2 + fb.imag**2) / n).sum())
    f2_ = f2.ravel() if f2.shape == wt.shape else np.broadcast_to(f2, wt.shape).ravel()

    def error(sigma: float) -> float:
        g = np.exp(-2.0 * np.pi**2 * sigma**2 * f2_)
        return float(p_ @ (g * g) - 2.0 * (q_ @ g) + r_)

    grid = np.linspace(0.0, max_sigma_px, 41)
    errors = [error(float(g)) for g in grid]
    i = int(np.argmin(errors))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    for _ in range(20):  # golden-section refinement
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if error(m1) < error(m2):
            hi = m2
        else:
            lo = m1
    return float(0.5 * (lo + hi))


def flat_composite(
    background_srgb8: NDArray[np.uint8],
    cels: list[ImportedCel],
    glows: list[GlowPass],
    *,
    width: int,
    height: int,
) -> tuple[FloatArray, FloatArray]:
    """Return ``(linear_rgb, srgb_float)`` of the digital comparator, ``(h, w, 3)``."""
    base = background_srgb8[..., :3].astype(np.float64) / 255.0
    for cel in cels:  # bottom to top, straight alpha 'over' with binary alpha
        base = np.where(
            cel.coverage[..., None], cel.surface_srgb().astype(np.float64) / 255.0, base
        )
    linear_full = srgb_decode(base)
    linear = np.stack(
        [area_resample(linear_full[..., c], height=height, width=width) for c in range(3)],
        axis=-1,
    )
    sigma = GLOW_SIGMA_FRACTION * width
    for glow in glows:
        m = area_resample(glow.open_mask.astype(np.float64), height=height, width=width)
        colour = gel_display_rgb(glow.gel)
        if glow.sigma_px >= SOFT_SIGMA_PX:
            # A diffused/defocused pass: the same mask blurred by the measured sigma,
            # peak-normalised (a digital soft glow reaches the gel colour at its peak;
            # this is a display convention, not a photometric match).
            soft = gaussian_blur(m, glow.sigma_px)
            layer = soft / max(float(soft.max()), 1e-12)
        else:
            layer = m + GLOW_GAIN * gaussian_blur(m, sigma)
        linear = linear + colour[None, None, :] * layer[..., None]
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055
    )
    return linear, srgb
