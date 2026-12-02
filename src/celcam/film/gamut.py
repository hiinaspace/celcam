"""Display-gamut handling at the sRGB write: a declared ``clip`` or ``compress``.

The scan endpoint (``scan_spectral_density``) returns *unclipped* linear sRGB; film
dyes saturate well outside the sRGB triangle, so channels go negative (blue skies:
R < 0). The 8-bit write used to clamp silently, which also hides any red halation in
dark areas. The choice is now declared.

* ``clip`` (default): per-channel clamp to [0, 1]. Existing outputs are bit-identical.
* ``compress``: constant-luminance chroma reduction. For each pixel with a negative
  channel, move the colour along the straight line to the achromatic point
  ``(Y, Y, Y)`` (Y = Rec.709 luminance of the linear value, so Y is preserved) by the
  smallest amount that makes every channel >= 0:
  ``rgb' = Y + t (rgb - Y)``, ``t = Y / (Y - min(rgb))`` for ``min(rgb) < 0``.
  Hue is preserved (the line is in linear sRGB, so it is the straight-chroma-
  reduction mapping, not a perceptual one). This is the same idea as the per-pixel
  "desaturate until in gamut, hold luminance" gamut mappings and the achromatic-axis
  compression of ACES RGC (AMPAS TB-2020-001) but without that transform's smooth
  knee and per-channel thresholds: it is a hard, minimal projection. Pixels with
  ``Y <= 0`` go to black. Only the low side is mapped: values above 1 (T-light cores,
  clipped highlights) are still clamped by both modes, because desaturating them would
  change the highlight colour the windows tests look at.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

DisplayGamut = Literal["clip", "compress"]
DISPLAY_GAMUTS: tuple[str, ...] = ("clip", "compress")
#: ``celcam shot`` fails when a channel's silently clamped (negative) fraction exceeds this.
MAX_LOW_CLIP_FRACTION = 0.01

FloatArray = NDArray[np.float64]
_REC709_Y = np.array([0.2126, 0.7152, 0.0722])


def compress_chroma(linear: FloatArray) -> FloatArray:
    """Constant-luminance chroma reduction of negative channels (see module doc)."""
    rgb = np.asarray(linear, dtype=np.float64)
    y = rgb @ _REC709_Y
    low = rgb.min(axis=-1)
    neg = low < 0.0
    denom = np.where(neg, y - low, 1.0)
    t = np.where(neg, np.where(y > 0.0, y / np.maximum(denom, 1e-300), 0.0), 1.0)
    out = y[..., None] + t[..., None] * (rgb - y[..., None])
    # t was chosen so the minimum channel is exactly 0 up to rounding.
    return np.where(neg[..., None], np.maximum(out, 0.0), rgb)


def clip_stats(linear: FloatArray) -> dict[str, dict[str, float]]:
    """Fraction of pixels clamped by the display write, per channel (R, G, B)."""
    rgb = np.asarray(linear)
    return {
        "low_below_0": {c: float(np.mean(rgb[..., i] < 0.0)) for i, c in enumerate("RGB")},
        "high_above_1": {c: float(np.mean(rgb[..., i] > 1.0)) for i, c in enumerate("RGB")},
    }


def gamut_map(linear: FloatArray, display_gamut: DisplayGamut) -> FloatArray:
    if display_gamut == "clip":
        return np.asarray(linear, dtype=np.float64)
    if display_gamut == "compress":
        return compress_chroma(linear)
    raise ValueError(
        f"unknown display_gamut {display_gamut!r}; expected one of {DISPLAY_GAMUTS}"
    )


def srgb8(linear: FloatArray, display_gamut: DisplayGamut = "clip") -> NDArray[np.uint8]:
    """IEC 61966-2-1 encode to 8 bits after the declared gamut mapping, then clamp."""
    v = np.clip(gamut_map(linear, display_gamut), 0.0, 1.0)
    enc = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(enc * 255.0), 0, 255).astype(np.uint8)


def gamut_report(linear: FloatArray, display_gamut: DisplayGamut) -> dict[str, object]:
    """metrics.json block: mode, clamped fractions before and after the mapping."""
    before = clip_stats(linear)
    after = clip_stats(gamut_map(linear, display_gamut))
    worst_low = max(after["low_below_0"].values())
    return {
        "display_gamut": display_gamut,
        "clipped_fraction_before_mapping": before,
        "clipped_fraction_after_mapping": after,
        "max_low_clip_fraction_threshold": MAX_LOW_CLIP_FRACTION,
        "low_clip_within_bound": worst_low <= MAX_LOW_CLIP_FRACTION,
    }
