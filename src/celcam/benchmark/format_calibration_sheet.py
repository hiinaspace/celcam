"""Contact sheet for ``celcam calibrate``: the target, 1:1 crops, and the numbers.

Diagnostic only, never a gate. The numbers drawn here are the ones in
``metrics.json``; the sheet exists so a reviewer can see *what* was measured
(which marks, which edge, which patch, which point) without opening the JSON.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from celcam.film import HalationSpec, load_vision3_500t
from celcam.film.negative import GrainSpec, apply_grain, apply_halation, develop_layers
from celcam.review.tinyfont import CELL_H, draw_text
from celcam.scene.artwork import srgb_encode

if TYPE_CHECKING:
    from celcam.benchmark.format_calibration import Geometry

MAX_CROP = 360
LAYERS = ("red", "green", "blue")
GAP = 16
BG = (0.12, 0.12, 0.12)
BOX_COLOURS = {
    "ruler": (1.0, 0.8, 0.2),
    "edge": (0.3, 0.8, 1.0),
    "patch": (0.5, 1.0, 0.4),
    "point": (1.0, 0.4, 0.4),
}


def _write_png(linear_rgb: np.ndarray, path: Path) -> Path:
    import mitsuba as mi

    encoded = np.clip(np.round(srgb_encode(np.clip(linear_rgb, 0.0, 1.0)) * 255), 0, 255)
    bitmap = mi.Bitmap(
        np.ascontiguousarray(encoded.astype(np.uint8)), pixel_format=mi.Bitmap.PixelFormat.RGB
    )
    bitmap.write(str(path))
    return path


def _grey(image: np.ndarray) -> np.ndarray:
    return np.repeat(np.clip(image, 0.0, 1.0)[..., None], 3, axis=2)


def _centre_crop(image: np.ndarray, size: int = MAX_CROP) -> np.ndarray:
    h, w = image.shape[:2]
    y0, x0 = max(0, (h - size) // 2), max(0, (w - size) // 2)
    return image[y0 : y0 + size, x0 : x0 + size]


def _outline(canvas: np.ndarray, rows: slice, cols: slice, colour: tuple, scale: float) -> None:
    y0, y1 = int(rows.start * scale), max(int(rows.stop * scale) - 1, int(rows.start * scale))
    x0, x1 = int(cols.start * scale), max(int(cols.stop * scale) - 1, int(cols.start * scale))
    canvas[y0, x0 : x1 + 1] = colour
    canvas[y1, x0 : x1 + 1] = colour
    canvas[y0 : y1 + 1, x0] = colour
    canvas[y0 : y1 + 1, x1] = colour


def _plot_mtf(curves: dict[str, tuple[np.ndarray, np.ndarray]], pitch_um: float) -> np.ndarray:
    h, w = 220, 360
    plot = np.full((h, w, 3), 0.05)
    fmax = 1.0 * 1000.0 / pitch_um  # 1 cycle/px, in cycles/mm
    plot[h - 20, 20:] = 0.5
    plot[:, 20] = 0.5
    half = int((h - 20) * 0.5)
    plot[h - 20 - half, 20:] = 0.25
    nyq_x = 20 + int((w - 21) * 0.5)
    plot[:, nyq_x] = 0.25
    for (name, (freq, mtf)), colour in zip(
        curves.items(), ((0.3, 0.8, 1.0), (1.0, 0.6, 0.2)), strict=False
    ):
        f_mm = freq * 1000.0 / pitch_um
        for f, m in zip(f_mm, mtf, strict=True):
            if not np.isfinite(m) or f > fmax:
                continue
            x = 20 + int((w - 21) * f / fmax)
            y = h - 20 - int((h - 21) * np.clip(m, 0.0, 1.05) / 1.05)
            plot[max(0, y - 1) : y + 1, x] = colour
        draw_text(plot, name, w - 120, 6 + 20 * (0 if name == "lens" else 1), colour, 2)
    draw_text(plot, f"0 - {fmax:.0f} CYC/MM", 24, h - 16, (0.8, 0.8, 0.8), 1)
    draw_text(plot, "NYQ", nyq_x + 3, 4, (0.6, 0.6, 0.6), 1)
    return plot


def write_contact_sheet(
    path: Path,
    exposure: np.ndarray,
    geo: Geometry,
    payload: dict[str, Any],
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
) -> Path:
    from celcam.benchmark.format_calibration import (
        METER_PATCH,
        REFERENCE_CHANNEL,
        d1_exposure,
        edge_region,
        patch_region,
        point_region,
        ruler_region,
    )

    green = exposure[..., REFERENCE_CHANNEL]
    norm = float(np.percentile(green, 99.5)) or 1.0
    full_w = 1100
    scale = min(1.0, full_w / geo.width)
    step = max(1, round(1.0 / scale))
    preview = _grey(np.sqrt(np.maximum(green[::step, ::step], 0.0) / norm))
    pscale = preview.shape[1] / geo.width
    regions = {
        "ruler": ruler_region(geo),
        "edge": edge_region(geo),
        "patch": patch_region(geo, METER_PATCH),
        "point": point_region(geo),
    }
    for name, (rows, cols) in regions.items():
        _outline(preview, rows, cols, BOX_COLOURS[name], pscale)

    # 1:1 crops.
    pitch = geo.pitch_um
    spec = HalationSpec()
    ruler = _grey(green[regions["ruler"]] / norm)
    edge_lens = _grey(green[regions["edge"]] / norm)
    edge_film = _grey(apply_halation(exposure[regions["edge"]], pitch, spec)[..., 1] / norm)
    stock = load_vision3_500t()
    meter = float(np.mean(green[regions["patch"]]))
    patch_exposure = exposure[regions["patch"]] * d1_exposure(stock, REFERENCE_CHANNEL) / meter
    clean = develop_layers(patch_exposure, stock)
    grainy = apply_grain(clean, stock, pitch, GrainSpec(), np.random.default_rng(0))
    dev = grainy[..., 1] - clean[..., 1]
    patch = _grey(0.5 + dev / (8.0 * max(float(np.std(dev)), 1e-9)))
    point_film = apply_halation(exposure[regions["point"]], pitch, spec)[..., 0]
    point = _grey((np.log10(np.maximum(point_film / point_film.max(), 1e-6)) + 6.0) / 6.0)
    crops = [
        ("RULER 1:1", _centre_crop(ruler, MAX_CROP * 2)),
        ("EDGE LENS 1:1", _centre_crop(edge_lens)),
        ("EDGE AFTER NEG 1:1", _centre_crop(edge_film)),
        ("GRAIN G D=1 1:1 +-4SD", _centre_crop(patch)),
        ("POINT R LOG10 6 DEC 1:1", _centre_crop(point)),
    ]

    r, e_l, e_f = payload["ruler"], payload["edge_lens"], payload["edge_after_negative"]
    g = payload["grain"][METER_PATCH]["layers"]
    hp = payload["halation_point"]
    fmt = payload["format"]
    lens = payload["lens"]
    lines = [
        f"{fmt['name']}  GATE {fmt['gate_mm'][0]:.2f} X {fmt['gate_mm'][1]:.2f} MM  "
        f"RENDER {geo.width} X {geo.height}  SPP {payload['render']['spp']}"
        f" X {payload['render'].get('passes', 1)}",
        f"PITCH DECLARED {r['declared_pitch_um']:.3f} UM  RULER {r['measured_pitch_um']:.3f} UM"
        f"  ({100 * r['pitch_error']:+.2f}%)  {r['marks_found']} MARKS",
        f"MTF50 LENS {e_l['mtf50_pixel_corrected_cyc_per_mm']:.1f} CYC/MM  AFTER NEG "
        f"{e_f['mtf50_pixel_corrected_cyc_per_mm']:.1f}  (RAW {e_l['mtf50_cyc_per_mm']:.1f} / "
        f"{e_f['mtf50_cyc_per_mm']:.1f})  NYQ {e_l['nyquist_cyc_per_mm']:.1f}  "
        f"EDGE {e_l['angle_deg']:.2f} DEG",
        "GRAIN 48UM SELWYN X1000 R/G/B "
        + " / ".join(f"{g[c]['selwyn_48um_x1000']:.2f}" for c in LAYERS)
        + "  AT D "
        + " / ".join(f"{g[c]['net_density']:.2f}" for c in LAYERS),
        f"HALO R50 {hp['r50_um']:.1f} UM  R90 {hp['r90_um']:.1f} UM  "
        f"({hp['r50_um'] / pitch:.2f}"
        f" / {hp['r90_um'] / pitch:.2f} PX)  HALO OUTSIDE CENTRE PX "
        f"{100 * hp['halo_outside_centre_pixel']:.2f}%  OF {100 * hp['halo_fraction']:.2f}%",
        f"LENS EFL {lens['efl_mm']:.2f} MM  M {lens['transverse_magnification']:.5f}"
        f"  HFOV FULL {lens['horizontal_fov_deg']:.2f} DEG  FIELD "
        f"{lens['object_field_mm'][0]:.0f} X {lens['object_field_mm'][1]:.0f} MM",
    ]
    text_h = len(lines) * (CELL_H * 2 + 6) + GAP
    crop_h = max(c.shape[0] for _, c in crops) + CELL_H * 2 + 8
    crops_w = [c.shape[1] for _, c in crops]
    mtf_plot = _plot_mtf(curves, pitch)
    width = max(preview.shape[1] + GAP + mtf_plot.shape[1], crops_w[0])
    advances = [max(c.shape[1], len(label) * 12) for label, c in crops[1:]]
    row2_w = sum(advances) + GAP * (len(crops) - 1)
    width = max(width, row2_w) + 2 * GAP
    height = (
        GAP
        + text_h
        + max(preview.shape[0], mtf_plot.shape[0])
        + GAP
        + crops[0][1].shape[0]
        + CELL_H * 2
        + 8
        + GAP
        + crop_h
        + GAP
    )
    canvas = np.empty((height, width, 3))
    canvas[:] = BG
    y = GAP
    for line in lines:
        draw_text(canvas, line, GAP, y, (0.95, 0.95, 0.95), 2)
        y += CELL_H * 2 + 6
    y += GAP // 2
    canvas[y : y + preview.shape[0], GAP : GAP + preview.shape[1]] = preview
    x = GAP + preview.shape[1] + GAP
    canvas[y : y + mtf_plot.shape[0], x : x + mtf_plot.shape[1]] = mtf_plot
    draw_text(canvas, "MTF PIXEL-CORRECTED", x, y + mtf_plot.shape[0] + 4, (0.8, 0.8, 0.8), 2)
    y += max(preview.shape[0], mtf_plot.shape[0] + CELL_H * 2 + 8) + GAP
    label, crop = crops[0]
    draw_text(canvas, label, GAP, y, BOX_COLOURS["ruler"], 2)
    y += CELL_H * 2 + 8
    canvas[y : y + crop.shape[0], GAP : GAP + crop.shape[1]] = crop
    y += crop.shape[0] + GAP
    x = GAP
    keys = ("edge", "edge", "patch", "point")
    for (label, crop), key, advance in zip(crops[1:], keys, advances, strict=True):
        draw_text(canvas, label, x, y, BOX_COLOURS[key], 2)
        top = y + CELL_H * 2 + 8
        canvas[top : top + crop.shape[0], x : x + crop.shape[1]] = crop
        x += advance + GAP
    return _write_png(canvas, path)
