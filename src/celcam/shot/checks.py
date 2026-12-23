"""Smoke gates for a rendered shot: simple, stated thresholds, no fitted tolerances.

These are *smoke* checks (does the frame show the things the shot declares?), not
physics claims. Each threshold was fixed before the first render of the hero shot
and is a plain structural bound; none was tuned to make a render pass.

* ``t_light_brighter``: mean print luminance over each T-light area (film pixels
  where the area-resampled mask covers >= 50%) is more than
  ``T_LIGHT_MIN_RATIO`` x the median print luminance of the matte background
  (film pixels no cel and no T-mask touches). A T-light is a photographed light
  source; if it is not at least this much brighter than the painted background
  something is wrong with the pass (wrong sign, mask lost, ratio mis-scaled).
* ``ink_edge_contrast``: Michelson contrast between print luminance on ink pixels
  (area-resampled ink coverage >= 0.4) and on nearby clean paint pixels (within
  ``RING_PX`` of ink, paint coverage >= 0.95, no ink) is at least
  ``INK_MIN_CONTRAST``. The line must survive the lens, the emulsion and the print.
* ``finite``: every exposure plate and the print are finite, exposures >= 0.
* ``clip_fraction``: at most ``MAX_CLIP_FRACTION`` of print pixels exceed the
  display white (linear sRGB > 1 in any channel). T-light cores legitimately
  clip, so this is a loose bound on a blown-out frame, not on the glow itself.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.scene.cel_import import ImportedCel
from celcam.scene.matte_sequence import area_resample

T_LIGHT_MIN_RATIO = 2.0
INK_MIN_CONTRAST = 0.15
MAX_CLIP_FRACTION = 0.05
RING_PX = 3
FloatArray = NDArray[np.float64]


def luminance(rgb: FloatArray) -> FloatArray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _dilate(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    out = mask.copy()
    padded = np.pad(mask, radius)
    h, w = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out |= padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
    return out


def _film_cov(cov: NDArray[np.bool_], width: int, height: int) -> FloatArray:
    return area_resample(cov.astype(np.float64), height=height, width=width)


def run_checks(
    *,
    final_linear: FloatArray,
    main_only_linear: FloatArray,
    exposures: dict[str, FloatArray],
    cels: dict[str, ImportedCel],
    t_masks: dict[str, NDArray[Any]],
    width: int,
    height: int,
) -> tuple[dict[str, bool], dict[str, object]]:
    y = luminance(final_linear)
    values: dict[str, object] = {}
    checks: dict[str, bool] = {}

    # Matte background: untouched by any cel or T-mask, away from the frame edge.
    touched = np.zeros((height, width), dtype=bool)
    for cel in cels.values():
        touched |= _film_cov(cel.coverage, width, height) > 0.0
    for mask in t_masks.values():
        touched |= _dilate(_film_cov(mask, width, height) > 0.0, RING_PX)
    interior = np.zeros((height, width), dtype=bool)
    iy, ix = max(1, int(height * 0.05)), max(1, int(width * 0.05))
    interior[iy:-iy, ix:-ix] = True
    background = ~touched & interior
    bg_median = float(np.median(y[background])) if background.any() else float("nan")
    values["matte_background_median_luminance"] = bg_median
    values["matte_background_pixels"] = int(background.sum())

    ratios: dict[str, float] = {}
    for name, mask in t_masks.items():
        region = _film_cov(mask, width, height) >= 0.5
        if not region.any() or not np.isfinite(bg_median) or bg_median <= 0:
            ratios[name] = float("nan")
            continue
        ratios[name] = float(np.mean(y[region]) / bg_median)
    values["t_light_to_background_luminance_ratio"] = ratios
    values["t_light_min_ratio_threshold"] = T_LIGHT_MIN_RATIO
    checks["t_light_brighter_than_background"] = (
        bool(ratios) and all(np.isfinite(r) and r > T_LIGHT_MIN_RATIO for r in ratios.values())
    ) or not t_masks

    # Ink line survival.
    ink = np.zeros((height, width), dtype=np.float64)
    paint = np.zeros((height, width), dtype=np.float64)
    for cel in cels.values():
        ink = np.maximum(ink, _film_cov(cel.ink_coverage, width, height))
        paint = np.maximum(
            paint, _film_cov(cel.paint_coverage & ~cel.ink_coverage, width, height)
        )
    ink_px = ink >= 0.4
    ring = _dilate(ink_px, RING_PX) & ~_dilate(ink_px, 1) & (paint >= 0.95) & (ink < 0.02)
    if ink_px.any() and ring.any():
        yi, yp = float(np.mean(y[ink_px])), float(np.mean(y[ring]))
        contrast = (yp - yi) / max(yp + yi, 1e-12)
    else:
        yi = yp = contrast = float("nan")
    values["ink_pixels"] = int(ink_px.sum())
    values["ink_ring_pixels"] = int(ring.sum())
    values["ink_mean_luminance"] = yi
    values["paint_ring_mean_luminance"] = yp
    values["ink_edge_michelson_contrast"] = contrast
    values["ink_min_contrast_threshold"] = INK_MIN_CONTRAST
    checks["ink_line_survives"] = bool(np.isfinite(contrast) and contrast >= INK_MIN_CONTRAST)

    # Finiteness and clipping.
    finite = all(
        bool(np.all(np.isfinite(a)) and np.all(a >= 0.0)) for a in exposures.values()
    ) and bool(np.all(np.isfinite(final_linear)) and np.all(np.isfinite(main_only_linear)))
    checks["finite_and_nonnegative"] = finite
    clip = float(np.mean(np.any(final_linear > 1.0, axis=-1)))
    values["clip_fraction_above_white"] = clip
    values["clip_fraction_threshold"] = MAX_CLIP_FRACTION
    checks["clip_fraction_within_bound"] = clip <= MAX_CLIP_FRACTION
    values["print_luminance_percentiles_1_50_99"] = [
        float(np.percentile(y, p)) for p in (1, 50, 99)
    ]
    return checks, values
