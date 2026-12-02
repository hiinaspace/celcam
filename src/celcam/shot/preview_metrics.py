"""Error of a ``celcam preview`` against a traced ``celcam shot`` run of the same shot.

Print level (both 8-bit sRGB ``print_k75p.png``): mean/p95 CIEDE2000 and SSIM on luma.
Plate level (needs the tracer's ``negative_exposure_*.exr``): per-plate, per-layer ratio
of mean exposure (preview / traced). Glow level: for each T pass, a Gaussian blur sigma
fitted to the open mask (preview and traced) and the log10 ratio of the pass's green
exposure in rings at growing distance from the open mask.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.imageio import read_exr
from celcam.scene.cel_import import read_png, write_png_rgba
from celcam.shot import comparator
from celcam.shot.preview import FloatArray, box_downsample
from celcam.shot.refilm import pass_names
from celcam.shot.run import load_assets
from celcam.shot.spec import LoadedShot

_M_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
RING_RADII_PX = (2, 4, 8, 16, 32, 64)


def srgb8_to_linear(img: NDArray[np.uint8]) -> FloatArray:
    v = img[..., :3].astype(np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb8_to_lab(img: NDArray[np.uint8]) -> FloatArray:
    xyz = (srgb8_to_linear(img) @ _M_SRGB_TO_XYZ.T) / _WHITE_D65
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    return np.stack(
        [
            116.0 * f[..., 1] - 16.0,
            500.0 * (f[..., 0] - f[..., 1]),
            200.0 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def ciede2000(lab1: FloatArray, lab2: FloatArray) -> FloatArray:
    """CIEDE2000 (Sharma, Wu, Dalal 2005), per pixel, kL = kC = kH = 1."""
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar7 = ((c1 + c2) / 2.0) ** 7
    g = 0.5 * (1.0 - np.sqrt(cbar7 / (cbar7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dlp = l2 - l1
    dcp = c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0.0, dh)
    dhp = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh) / 2.0)
    lbar = (l1 + l2) / 2.0
    cbar = (c1p + c2p) / 2.0
    hsum = h1p + h2p
    hbar = np.where(
        c1p * c2p == 0,
        hsum,
        np.where(
            np.abs(h1p - h2p) <= 180,
            hsum / 2.0,
            np.where(hsum < 360, (hsum + 360) / 2.0, (hsum - 360) / 2.0),
        ),
    )
    t = (
        1
        - 0.17 * np.cos(np.radians(hbar - 30))
        + 0.24 * np.cos(np.radians(2 * hbar))
        + 0.32 * np.cos(np.radians(3 * hbar + 6))
        - 0.20 * np.cos(np.radians(4 * hbar - 63))
    )
    dtheta = 30 * np.exp(-(((hbar - 275) / 25) ** 2))
    rc = 2 * np.sqrt(cbar**7 / (cbar**7 + 25.0**7))
    sl = 1 + 0.015 * (lbar - 50) ** 2 / np.sqrt(20 + (lbar - 50) ** 2)
    sc = 1 + 0.045 * cbar
    sh = 1 + 0.015 * cbar * t
    rt = -np.sin(np.radians(2 * dtheta)) * rc
    return np.sqrt(
        (dlp / sl) ** 2 + (dcp / sc) ** 2 + (dhp / sh) ** 2 + rt * (dcp / sc) * (dhp / sh)
    )


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> FloatArray:
    x = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-0.5 * (x / sigma) ** 2)
    return g / g.sum()


def _filter_valid(a: FloatArray, g: FloatArray) -> FloatArray:
    win = np.lib.stride_tricks.sliding_window_view(a, g.size, axis=0) @ g
    return np.lib.stride_tricks.sliding_window_view(win, g.size, axis=1) @ g


def luma(img: NDArray[np.uint8]) -> FloatArray:
    """Rec. 709 luma of the gamma-encoded sRGB bytes, in [0, 1]."""
    return (img[..., :3].astype(np.float64) / 255.0) @ np.array([0.2126, 0.7152, 0.0722])


def ssim(x: FloatArray, y: FloatArray) -> float:
    """Mean SSIM (Wang 2004; 11x11 Gaussian window sigma 1.5, K1 0.01, K2 0.03, range 1)."""
    g = _gaussian_window()
    c1, c2 = 0.01**2, 0.03**2
    mx, my = _filter_valid(x, g), _filter_valid(y, g)
    sxx = _filter_valid(x * x, g) - mx * mx
    syy = _filter_valid(y * y, g) - my * my
    sxy = _filter_valid(x * y, g) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s.mean())


def print_metrics(preview_png: Path, traced_png: Path, grid: int = 4) -> dict[str, Any]:
    a = read_png(preview_png)[..., :3]
    b = read_png(traced_png)[..., :3]
    if a.shape != b.shape:
        raise ValueError(f"print sizes differ: preview {a.shape}, traced {b.shape}")
    de = ciede2000(srgb8_to_lab(a), srgb8_to_lab(b))
    h, w = de.shape
    cells = []
    for gy in range(grid):
        for gx in range(grid):
            sl = (
                slice(gy * h // grid, (gy + 1) * h // grid),
                slice(gx * w // grid, (gx + 1) * w // grid),
            )
            cells.append(
                {
                    "row": gy,
                    "col": gx,
                    "mean_de2000": float(de[sl].mean()),
                    "mean_L_preview": float(srgb8_to_lab(a[sl])[..., 0].mean()),
                    "mean_L_traced": float(srgb8_to_lab(b[sl])[..., 0].mean()),
                }
            )
    cells.sort(key=lambda c: -c["mean_de2000"])
    la, lb = srgb8_to_lab(a), srgb8_to_lab(b)
    return {
        "mean_de2000": float(de.mean()),
        "median_de2000": float(np.median(de)),
        "p95_de2000": float(np.percentile(de, 95)),
        "ssim_luma": ssim(luma(a), luma(b)),
        "mean_L_preview": float(la[..., 0].mean()),
        "mean_L_traced": float(lb[..., 0].mean()),
        "mean_ab_preview": [float(la[..., 1].mean()), float(la[..., 2].mean())],
        "mean_ab_traced": [float(lb[..., 1].mean()), float(lb[..., 2].mean())],
        "worst_cells_4x4": cells[:3],
        "de_map": de,
    }


def _dilate(mask: NDArray[np.bool_], octagon_phase: int) -> NDArray[np.bool_]:
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    if octagon_phase:
        out[1:, 1:] |= mask[:-1, :-1]
        out[1:, :-1] |= mask[:-1, 1:]
        out[:-1, 1:] |= mask[1:, :-1]
        out[:-1, :-1] |= mask[1:, 1:]
    return out


def ring_means(plate: FloatArray, open_mask: NDArray[np.bool_]) -> dict[int, float]:
    """Mean of ``plate`` in rings ``(r/2, r]`` px outside ``open_mask`` (octagonal distance)."""
    ring_means_out: dict[int, float] = {}
    reach = max(RING_RADII_PX)
    cur = open_mask.copy()
    prev_r = 0
    dist_masks: dict[int, NDArray[np.bool_]] = {}
    for step in range(1, reach + 1):
        nxt = _dilate(cur, step % 2)
        dist_masks[step] = nxt & ~cur  # pixels first reached at this step
        cur = nxt
        prev_r = step
    del prev_r
    for r in RING_RADII_PX:
        sel = np.zeros_like(open_mask)
        for step in range(max(r // 2, 1), r + 1):
            sel |= dist_masks[step]
        ring_means_out[r] = float(plate[sel].mean()) if sel.any() else float("nan")
    return ring_means_out


def plate_metrics(
    loaded: LoadedShot,
    preview_plates: dict[str, FloatArray],
    traced_dir: Path,
) -> dict[str, Any]:
    traced_metrics = json.loads((traced_dir / "metrics.json").read_text())
    names = pass_names(traced_metrics)
    height, width = preview_plates["main"].shape[:2]
    masks = load_assets(loaded)["masks"]
    out: dict[str, Any] = {}
    for name in names:
        path = traced_dir / f"negative_exposure_{name}.exr"
        if not path.exists():
            continue
        traced = read_exr(path).data.astype(np.float64)
        pre = preview_plates[name]
        entry: dict[str, Any] = {
            "mean_ratio_per_layer": (pre.mean(axis=(0, 1)) / traced.mean(axis=(0, 1))).tolist(),
            "mean_ratio_all": float(pre.mean() / traced.mean()),
            "mean_preview": float(pre.mean()),
            "mean_traced": float(traced.mean()),
        }
        if name != "main" and name in masks:
            sharp = box_downsample(masks[name][0].astype(np.float32), height, width).astype(
                np.float64
            )
            cap = 0.06 * width
            entry["fit_sigma_px_preview"] = comparator.fit_blur_sigma_px(
                sharp, pre[..., 1], cap
            )
            entry["fit_sigma_px_traced"] = comparator.fit_blur_sigma_px(
                sharp, traced[..., 1], cap
            )
            open_px = sharp > 0.5
            if open_px.any():
                rp = ring_means(pre[..., 1], open_px)
                rt = ring_means(traced[..., 1], open_px)
                entry["ring_log10_ratio"] = {
                    str(r): float(np.log10(rp[r] / rt[r])) if rt[r] > 0 and rp[r] > 0 else None
                    for r in RING_RADII_PX
                }
        else:
            # Shading check: ratio along a horizontal mid-line, left/centre/right thirds.
            third = width // 3
            row = slice(height // 2 - 8, height // 2 + 8)
            entry["midline_ratio_L_C_R"] = [
                float(
                    pre[row, i * third : (i + 1) * third].mean()
                    / traced[row, i * third : (i + 1) * third].mean()
                )
                for i in range(3)
            ]
            c = (slice(height // 4, 3 * height // 4), slice(width // 4, 3 * width // 4))
            entry["corner_over_centre_ratio"] = float(
                (pre[:48, :48].mean() / pre[c].mean())
                / (traced[:48, :48].mean() / traced[c].mean())
            )
        out[name] = entry
    return out


def compare_to_traced(
    loaded: LoadedShot,
    preview_dir: Path,
    preview_plates: dict[str, FloatArray],
    traced_dir: Path,
) -> dict[str, Any]:
    """All metrics in one dict; writes compare.json and a deltaE map in ``preview_dir``."""
    traced_dir = Path(traced_dir)
    result: dict[str, Any] = {"traced_dir": str(traced_dir)}
    pm = print_metrics(preview_dir / "print_k75p.png", traced_dir / "print_k75p.png")
    de = pm.pop("de_map")
    write_png_rgba(
        np.repeat(
            np.clip(np.rint(de / 10.0 * 255.0), 0, 255).astype(np.uint8)[..., None], 3, axis=2
        ),
        preview_dir / "deltaE_0_to_10.png",
    )
    result["print"] = pm
    if (traced_dir / "metrics.json").exists():
        result["plates"] = plate_metrics(loaded, preview_plates, traced_dir)
    (preview_dir / "compare.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def side_by_side(left_png: Path, right_png: Path, out_png: Path, width: int = 1600) -> Path:
    """``left | right`` at ``width`` px total, each half area-resampled in linear light."""
    half = width // 2
    halves = []
    for p in (left_png, right_png):
        img = read_png(p)[..., :3]
        h = round(img.shape[0] * half / img.shape[1])
        lin = srgb8_to_linear(img)
        small = np.stack([box_downsample(lin[..., c], h, half) for c in range(3)], axis=-1)
        enc = np.where(
            small <= 0.0031308,
            12.92 * small,
            1.055 * np.power(np.maximum(small, 0), 1 / 2.4) - 0.055,
        )
        halves.append(np.clip(np.rint(enc * 255.0), 0, 255).astype(np.uint8))
    return write_png_rgba(np.concatenate(halves, axis=1), out_png)
