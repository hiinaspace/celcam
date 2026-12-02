"""R7 probe: does the frame-relative T-light mapping (celcam.shot.tframe) predict the film?

Renders a T-light pass of one small bright spot (a 0.3 %-of-width open disc, everything
else holdout) through the night_street geometry on both formats, and measures the
per-axis RMS radius of the spot's image from second moments:

* sheet series: no defocus, Beckmann alpha in (0.004, 0.008, 0.016); sheet-only sigma is
  the measured sigma minus the no-sheet baseline (lens + spot + pixel) in quadrature,
  against ``tframe.sheet_sigma_um``;
* defocus series: no sheet, film offsets of 1 and 2 mm; the uniform blur disc has
  per-axis sigma = c / 4, so measured c = 4 sigma (baseline removed in quadrature),
  against ``tframe.blur_diameter_um``.

Usage: ``python probes/r7_frame_relative.py [--width 512] [--spp 256]``. CPU is fine.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from celcam.determinism import DEFAULT_VARIANT, configure, env_thread_override
from celcam.film import load_vision3_500t
from celcam.optics.film_format import film_format
from celcam.shot import load_shot
from celcam.shot.run import Timings, _default_render, render_layers
from celcam.shot.scene import solve_geometry, stack_z, t_scene, write_opacity_png
from celcam.shot.spec import DiffusionDecl, GelDecl, TPass
from celcam.shot.tframe import blur_diameter_um, sheet_sigma_um

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sprint/r7/probe"
SPOT_RADIUS_FRAC = 0.003


def spot_mask(height: int, width: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    r = SPOT_RADIUS_FRAC * width
    return (xx - width / 2 + 0.5) ** 2 + (yy - height / 2 + 0.5) ** 2 <= r * r


def second_moment_sigma_px(img: np.ndarray, window_px: float) -> float:
    """Per-axis RMS radius of ``img`` about its centroid inside a square window."""
    h, w = img.shape
    cy, cx = np.unravel_index(int(np.argmax(img)), img.shape)
    half = int(np.ceil(window_px))
    y0, y1, x0, x1 = (
        max(cy - half, 0),
        min(cy + half + 1, h),
        max(cx - half, 0),
        min(cx + half + 1, w),
    )
    sub = img[y0:y1, x0:x1]
    total = sub.sum()
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mx, my = (sub * xx).sum() / total, (sub * yy).sum() / total
    var = ((sub * ((xx - mx) ** 2 + (yy - my) ** 2)).sum() / total) / 2.0
    return float(np.sqrt(max(var - 1.0 / 12.0, 0.0)))  # remove the pixel footprint


def measure(loaded, fmt, width, spp, tp, diffusion, seed):
    height = fmt.height_px(width)
    spec = loaded.spec
    geom = solve_geometry(spec, fmt, width, height, stack_z(spec)[spec.lens.focus_layer])
    sheet_hw = (geom.field_w_m / 2.0, geom.field_w_m / 2.0 * height / width)
    png = write_opacity_png(spot_mask(height, width), OUT / "spot_opacity.png")
    bands = load_vision3_500t().bands()
    scene = t_scene(
        spec,
        geom,
        bands,
        tp.model_copy(update={"diffusion": diffusion}),
        opacity_png=png,
        spp=spp,
        seed=seed,
        sheet_hw=sheet_hw,
        name="probe",
    )
    t0 = time.perf_counter()
    raw = render_layers(scene, spp, seed, _default_render, Timings({}), "probe")
    sigma_px = second_moment_sigma_px(raw[..., 1], 0.12 * width)
    return geom, sigma_px, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--formats", default="academy_35,standard_16")
    args = ap.parse_args()
    configure(DEFAULT_VARIANT, thread_count=env_thread_override())
    OUT.mkdir(parents=True, exist_ok=True)
    base = TPass(name="probe", mask="x.png", gel=GelDecl(srgb="#ffffff"), exposure_ratio=1.0)
    results = []
    for name in args.formats.split(","):
        fmt = film_format(name)
        loaded = load_shot(ROOT / "shots/night_street.toml", format_override=name)
        geom, s0, sec = measure(loaded, fmt, args.width, args.spp, base, None, 1)
        pitch = geom.pitch_um
        base_um = s0 * pitch
        print(name, "baseline sigma um", base_um, f"({sec:.0f}s)", flush=True)
        for alpha in (0.004, 0.008, 0.016):
            d = DiffusionDecl(alpha=alpha)
            _, s, _ = measure(loaded, fmt, args.width, args.spp, base, d, 2)
            meas = float(np.sqrt(max((s * pitch) ** 2 - base_um**2, 0.0)))
            pred = sheet_sigma_um(d, alpha, geom)
            results.append(
                dict(
                    format=name,
                    kind="sheet",
                    alpha=alpha,
                    predicted_um=pred,
                    measured_um=meas,
                    ratio=meas / pred,
                    pitch_um=pitch,
                )
            )
            print(results[-1], flush=True)
        for delta in (1.0, 2.0):
            tp = base.model_copy(update={"defocus_mm": delta})
            _, s, _ = measure(loaded, fmt, args.width, args.spp, tp, None, 3)
            meas = 4.0 * float(np.sqrt(max((s * pitch) ** 2 - base_um**2, 0.0)))
            pred = blur_diameter_um(delta, geom)
            results.append(
                dict(
                    format=name,
                    kind="defocus",
                    defocus_mm=delta,
                    predicted_um=pred,
                    measured_um=meas,
                    ratio=meas / pred,
                    pitch_um=pitch,
                )
            )
            print(results[-1], flush=True)
    (OUT / "frame_relative.json").write_text(
        json.dumps({"width": args.width, "spp": args.spp, "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
