#!/usr/bin/env python3
"""odiff_like: perceptual image diff with the same algorithm as the review page.

Usage: python3 -I odiff_like.py A.png B.png OUT.png [--threshold 0.1] [--include-aa] [--stats OUT.json]

Algorithm follows pixelmatch (https://github.com/mapbox/pixelmatch, ISC licence,
(c) 2019 Mapbox): YIQ colour delta, max delta = 35215*t^2, antialiasing
detection (Vysniauskas 2009). Output: differing pixels red, ignored antialiased
pixels yellow, everything else a faded greyscale (10%) of A. Vectorised numpy;
the antialiasing check runs only on flagged pixels. Same-size images only.
"""
import argparse, json, sys
import numpy as np
from PIL import Image

MAXD = 35215.0

def load(path):
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64)

def blend_white(img):
    a = img[..., 3:4] / 255.0
    return 255 + (img[..., :3] - 255) * a

def yiq(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (r * 0.29889531 + g * 0.58662247 + b * 0.11448223,
            r * 0.59597799 - g * 0.2741761 - b * 0.32180189,
            r * 0.21147017 - g * 0.52261711 + b * 0.31114694)

def delta_map(A, B):
    """Signed colour delta (negative when A is brighter), 0 for identical RGBA."""
    y1, i1, q1 = yiq(blend_white(A)); y2, i2, q2 = yiq(blend_white(B))
    d = 0.5053 * (y1 - y2) ** 2 + 0.299 * (i1 - i2) ** 2 + 0.1957 * (q1 - q2) ** 2
    d = np.where(y1 > y2, -d, d)
    same = np.all(A == B, axis=-1)
    return np.where(same, 0.0, d)

def _many_siblings(img, x, y):
    h, w = img.shape[:2]
    x0, x2, y0, y2 = max(x - 1, 0), min(x + 1, w - 1), max(y - 1, 0), min(y + 1, h - 1)
    z = 1 if (x in (x0, x2) or y in (y0, y2)) else 0
    for xx in range(x0, x2 + 1):
        for yy in range(y0, y2 + 1):
            if xx == x and yy == y:
                continue
            if np.array_equal(img[y, x], img[yy, xx]):
                z += 1
                if z > 2:
                    return True
    return False

def antialiased(img, x, y, img2, ylum):
    h, w = img.shape[:2]
    x0, x2, y0, y2 = max(x - 1, 0), min(x + 1, w - 1), max(y - 1, 0), min(y + 1, h - 1)
    z = 1 if (x in (x0, x2) or y in (y0, y2)) else 0
    mn = mx = 0.0; mnp = mxp = (0, 0)
    for xx in range(x0, x2 + 1):
        for yy in range(y0, y2 + 1):
            if xx == x and yy == y:
                continue
            d = ylum[y, x] - ylum[yy, xx]
            if d == 0:
                z += 1
                if z > 2:
                    return False
            elif d < mn:
                mn, mnp = d, (xx, yy)
            elif d > mx:
                mx, mxp = d, (xx, yy)
    if mn == 0 or mx == 0:
        return False
    return ((_many_siblings(img, *mnp) and _many_siblings(img2, *mnp)) or
            (_many_siblings(img, *mxp) and _many_siblings(img2, *mxp)))

def luma(img):
    return yiq(blend_white(img))[0]

def diff(A, B, t=0.1, ignore_aa=True):
    h, w = A.shape[:2]
    delta = delta_map(A, B)
    flagged = np.abs(delta) > MAXD * t * t
    out = np.empty((h, w, 4), dtype=np.uint8); out[..., 3] = 255
    g = 255 + (luma(A) - 255) * 0.1
    out[..., 0] = out[..., 1] = out[..., 2] = np.clip(np.round(g), 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(flagged)
    yA, yB = luma(A), luma(B)
    count = aa_n = 0
    for y, x in zip(ys, xs):
        if ignore_aa and (antialiased(A, x, y, B, yA) or antialiased(B, x, y, A, yB)):
            aa_n += 1; out[y, x, :3] = (255, 255, 0)
        else:
            count += 1; out[y, x, :3] = (255, 0, 0)
    stats = {"width": w, "height": h, "threshold": t, "ignore_aa": ignore_aa,
             "diff_pixels": count, "diff_percent": round(100.0 * count / (w * h), 4),
             "aa_ignored_pixels": aa_n, "max_delta": round(float(np.sqrt(np.abs(delta).max() / MAXD)), 4)}
    return out, stats

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--include-aa", action="store_true", help="count antialiased pixels as differences (default: ignore them)")
    ap.add_argument("--stats", help="JSON stats path (default: OUT with .json)")
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    if A.shape != B.shape:
        print(f"error: diff needs same-size images: A is {A.shape[1]}x{A.shape[0]}, B is {B.shape[1]}x{B.shape[0]}", file=sys.stderr)
        return 2
    out, stats = diff(A, B, a.threshold, not a.include_aa)
    Image.fromarray(out, "RGBA").convert("RGB").save(a.out)
    stats.update({"a": a.a, "b": a.b, "diff_image": a.out})
    sp = a.stats or (a.out.rsplit(".", 1)[0] + ".json")
    with open(sp, "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats))
    return 0

if __name__ == "__main__":
    sys.exit(main())
