"""Animate rooftop_stars' T-lights: moving car lights on the highway, blinking aircraft beacons.

usage: rooftop_motion.py <rooftop_stars dir> <out shot dir> [n_drawings]
Writes into one shot dir (shared assets, so the main plate caches): background with the car dots
painted out, the cels, per-drawing masks t_<set>_dNN.png and rooftop_motion_dNN.toml.
Anime is shot one still exposure per frame (no motion blur); drawings are on 2s at 24 fps.
"""
import json, re, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

src = Path(sys.argv[1]); out = Path(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 36
out.mkdir(parents=True, exist_ok=True); shot = src / "shot"; rng = np.random.default_rng(3)
P0, P1 = np.array([320.0, 1912.0]), np.array([2600.0, 1512.0])  # highway near (left) -> far (right), shot px
axis = P1 - P0; L = float(np.hypot(*axis)); ux = axis / L; nrm = np.array([-ux[1], ux[0]])
masks = {nm: np.asarray(Image.open(shot / f"t_{nm}.png")) > 127 for nm in ("white_points", "red_points")}
H, W = masks["white_points"].shape
objs = []
for nm, m in masks.items():
    lbl, n = ndimage.label(m)
    for i, sl in enumerate(ndimage.find_objects(lbl), 1):
        mm = lbl[sl] == i; ys, xs = np.nonzero(mm); cx, cy = xs.mean() + sl[1].start, ys.mean() + sl[0].start
        rel = np.array([cx, cy]) - P0; u = float(rel @ ux) / L; dist = abs(float(rel @ nrm))
        kind = "car" if (dist < 45 and -0.02 < u < 1.02) else ("beacon" if nm == "red_points" else "static")
        objs.append({"set": nm, "sl": sl, "mm": mm, "u": u, "kind": kind})
cars = [o for o in objs if o["kind"] == "car"]
print({k: sum(o["kind"] == k for o in objs) for k in ("car", "beacon", "static")})
# paint the cars out of the background (they move on the T-light pass now)
bg = np.asarray(Image.open(shot / "background.png").convert("RGB")).astype(np.float64)
hole = np.zeros((H, W), bool)
for o in cars:
    hole[o["sl"]] |= o["mm"]
hole = ndimage.binary_dilation(hole, iterations=10)
yy, xx = np.mgrid[0:H, 0:W]; ru = ((xx - P0[0]) * ux[0] + (yy - P0[1]) * ux[1]) / L
rd = (xx - P0[0]) * nrm[0] + (yy - P0[1]) * nrm[1]
hole |= (np.abs(rd) < 40) & (ru > -0.03) & (ru < 1.03)  # the deck's painted traffic goes too
filled = bg.copy()
known = (~hole).astype(np.float64)  # normalized-convolution fill: smooth deck colour from around the band
for sig in (12, 30, 80):
    den = ndimage.gaussian_filter(known, sig)
    num = np.stack([ndimage.gaussian_filter(bg[..., c] * known, sig) for c in range(3)], -1)
    est = num / np.maximum(den, 1e-6)[..., None]
    todo = hole & (den > 1e-3); filled[todo] = est[todo]; hole = hole & ~todo
Image.fromarray(filled.round().astype(np.uint8)).save(out / "background.png")
for f in shot.iterdir():
    if f.suffix == ".png" and not f.name.startswith(("t_", "background")):
        shutil.copy(f, out / f.name)
# motion: headlights (white) approach = toward near end (-u); tail lights (red) recede (+u)
speed = 0.016  # fraction of highway length per drawing at the near end (perspective-slowed far away)
phase = {id(o): rng.uniform(0, 1) for o in objs}
blink_period, on_frac = 18, 0.45  # drawings (1.5 s on 2s at 24 fps)
toml_src = (shot / "rooftop_stars.toml").read_text()
for d in range(N):
    m_out = {nm: np.zeros((H, W), bool) for nm in masks}
    for o in objs:
        sl, mm = o["sl"], o["mm"]
        if o["kind"] == "beacon" and ((d / blink_period + phase[id(o)]) % 1.0) > on_frac:
            continue
        dy = dx = 0.0
        if o["kind"] == "car":
            sgn = -1.0 if o["set"] == "white_points" else 1.0; u = o["u"]
            for _ in range(d):  # integrate perspective-slowed speed, wrapping along the road
                u += sgn * speed * (1.0 - 0.6 * min(max(u, 0.0), 1.0)); u = u % 1.0
            dx, dy = (u - o["u"]) * axis
        y0, x0 = sl[0].start + round(dy), sl[1].start + round(dx)
        ys, xs = np.nonzero(mm); ys = ys + y0; xs = xs + x0; ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        m_out[o["set"]][ys[ok], xs[ok]] = True
    for nm, m in m_out.items():
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"t_{nm}_d{d:02d}.png")
    t = re.sub(r'mask = "t_(\w+)\.png"', lambda mt: f'mask = "t_{mt.group(1)}_d{d:02d}.png"', toml_src)
    t = t.replace('name = "rooftop_stars"', 'name = "rooftop_motion"', 1)
    (out / f"rooftop_motion_d{d:02d}.toml").write_text(t)
json.dump({"drawings": N, "fps": 24, "on": 2, "speed": speed, "blink_period_drawings": blink_period}, open(out / "motion.json", "w"))
print("wrote", N, "drawings")
