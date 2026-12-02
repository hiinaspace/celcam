"""Perspective checks for a generated background, so it isn't only judged by eye.

usage: perspective_check.py <image> [--layout layout.png] [--out overlay.png]
1. Vanishing-point consistency (any image): straight segments (probabilistic Hough on Canny edges) that are neither
   near-horizontal nor near-vertical are treated as receding lines. A single vanishing point is fitted to them by
   robust least squares (perpendicular distance, Huber-style reweighting). Reported: the median angle between each
   segment and the direction from the segment's midpoint to the fitted VP (deg), and the share of segments within
   2 deg. One-point alley perspective should give a small median (< ~1.5 deg) with most segments inside 2 deg.
2. Layout fidelity (when a 3D blockout of the same camera exists): chamfer distance, i.e. for each blockout edge pixel
   (Freestyle lines, dark on the layout render), the distance in px to the nearest painted edge pixel. Reported as
   median and 90th percentile at 1536 px width; plus the same with the blockout's own VP.
Also writes an overlay (segments coloured by angular error, fitted VP marked) for a human to glance at.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.feature import canny
from skimage.transform import probabilistic_hough_line

a = sys.argv[1:]
img_p = Path(a[0]); lay_p = Path(a[a.index("--layout") + 1]) if "--layout" in a else None
out_p = Path(a[a.index("--out") + 1]) if "--out" in a else img_p.with_name(img_p.stem + "_persp.png")
im = Image.open(img_p).convert("L").resize((1536, 1024)); g = np.asarray(im).astype(float) / 255
edges = canny(g, sigma=2.0, low_threshold=0.05, high_threshold=0.15)
segs = probabilistic_hough_line(edges, threshold=10, line_length=60, line_gap=3, rng=0)
rec = []
for (x0, y0), (x1, y1) in segs:
    ang = np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 180
    if min(ang, 180 - ang) < 6 or abs(ang - 90) < 6:
        continue  # horizontals and verticals don't recede in one-point perspective
    rec.append((x0, y0, x1, y1))
rec = np.array(rec, float)
def fit_vp(S, w=None):
    # line i: n_i . p = c_i  (unit normal); minimise sum w (n.p - c)^2
    d = S[:, 2:] - S[:, :2]; n = np.stack([-d[:, 1], d[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    c = (n * S[:, :2]).sum(1); w = np.ones(len(S)) if w is None else w
    A = (n * w[:, None]).T @ n; b = (n * w[:, None]).T @ c
    return np.linalg.solve(A, b), n, c
def ang_err(S, vp):
    mid = (S[:, :2] + S[:, 2:]) / 2; d = S[:, 2:] - S[:, :2]; t = vp - mid
    cosv = np.abs((d * t).sum(1)) / (np.linalg.norm(d, axis=1) * np.linalg.norm(t, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosv, -1, 1)))
res = {"segments_total": len(segs), "receding": int(len(rec))}
if len(rec) >= 4:
    w = np.linalg.norm(rec[:, 2:] - rec[:, :2], axis=1)
    for _ in range(10):
        vp, n, c = fit_vp(rec, w)
        r = np.abs((n * vp).sum(1) - c); s = np.median(r) + 1e-6
        w = np.linalg.norm(rec[:, 2:] - rec[:, :2], axis=1) / np.maximum(1, r / (2 * s))
    e = ang_err(rec, vp)
    res.update({"vp_fit_px": [round(float(vp[0]), 1), round(float(vp[1]), 1)], "median_angle_err_deg": round(float(np.median(e)), 2),
                "share_within_2deg": round(float((e < 2).mean()), 3)})
    if lay_p is not None:
        meta = lay_p.with_suffix(".json")
        if meta.exists():
            m = json.loads(meta.read_text()); lvp = np.array([m["vp_far"][0] * 1536, (1 - m["vp_far"][1]) * 1024])
            e2 = ang_err(rec, lvp)
            res.update({"layout_vp_px": [round(float(lvp[0]), 1), round(float(lvp[1]), 1)], "median_angle_err_vs_layout_vp_deg": round(float(np.median(e2)), 2),
                        "vp_offset_px": round(float(np.linalg.norm(vp - lvp)), 1)})
if lay_p is not None:
    L = np.asarray(Image.open(lay_p).convert("L").resize((1536, 1024))).astype(float) / 255
    lay_edges = canny(L, sigma=1.5, low_threshold=0.05, high_threshold=0.2)
    dt = ndimage.distance_transform_edt(~edges)
    dd = dt[lay_edges]
    res.update({"chamfer_median_px": round(float(np.median(dd)), 2), "chamfer_p90_px": round(float(np.percentile(dd, 90)), 2)})
ov = Image.open(img_p).convert("RGB").resize((1536, 1024)); d = ImageDraw.Draw(ov)
if len(rec):
    e = ang_err(rec, np.array(res.get("vp_fit_px", [768, 512])))
    for (x0, y0, x1, y1), ee in zip(rec, e):
        col = (60, 255, 60) if ee < 2 else (255, 200, 0) if ee < 5 else (255, 40, 40)
        d.line([(x0, y0), (x1, y1)], fill=col, width=3)
    if "vp_fit_px" in res:
        x, y = res["vp_fit_px"]; d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(255, 0, 255), width=4)
ov.save(out_p)
print(json.dumps(res))
