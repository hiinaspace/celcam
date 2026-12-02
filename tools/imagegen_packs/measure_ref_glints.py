"""Measure the reference sun-glint shimmer (GIF frames) as a radial/angular density profile.

usage: measure_ref_glints.py <frames dir with *.png>   -> prints the profile used by island_r4_motion.py
Glint = pixel brighter than the per-pixel min-over-frames water luminance (9 px median) by > 0.12,
outside the island (largest non-water region of the median frame). Distances are from the shore.
The reference GIF itself is not committed (copyright); fetch it from Are.na block 14685005.
"""
import glob, sys
import numpy as np
from PIL import Image
from scipy import ndimage

F = [np.asarray(Image.open(f).convert("RGB")).astype(float) / 255 for f in sorted(glob.glob(sys.argv[1] + "/*.png"))]
H, W, _ = F[0].shape; med = np.median(F, axis=0); r, b = med[..., 0], med[..., 2]
water = (b > 0.6) & (b - r > 0.25)
lbl, n = ndimage.label(ndimage.binary_opening(~water, iterations=2))
isl = ndimage.binary_fill_holes(lbl == 1 + int(np.argmax(ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1)))))
req = np.sqrt(isl.sum() / np.pi); cy, cx = ndimage.center_of_mass(isl); dist = ndimage.distance_transform_edt(~isl)
yy, xx = np.mgrid[0:H, 0:W]; ang = np.degrees(np.arctan2(-(yy - cy), xx - cx)) % 360
bgl = ndimage.median_filter(np.min([f.mean(-1) for f in F], 0), 9)
masks = np.array([((f.mean(-1) - bgl) > 0.12) & ~isl for f in F])
print(f"{len(F)} frames {W}x{H}, island r_eq {req:.1f} px")
print("angle hist (30 deg bins ccw from east):", np.histogram(ang[masks.any(0)], bins=12, range=(0, 360))[0].tolist())
sel = ((ang < 50) | (ang > 330)) & ~isl  # the occupied crescent only
for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45), (45, 60)]:
    m = sel & (dist >= lo) & (dist < hi); print(f"  dist {lo}-{hi} px: lit fraction {masks[:, m].mean():.3f}")
bl = []
for m in masks:
    l, k = ndimage.label(m); bl += list(ndimage.sum(m, l, range(1, k + 1)))
print("blob area px pct 50/90/99", np.percentile(bl, [50, 90, 99]).round(1))
print("persistence t->t+1 %.2f" % np.mean([(masks[i] & masks[i + 1]).sum() / max(masks[i].sum(), 1) for i in range(len(F) - 1)]))
