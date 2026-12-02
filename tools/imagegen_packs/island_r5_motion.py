"""Round 5 island motion: surf loop + a round sun-glitter patch of pinhole glints, the brightest as cross-screen stars.

Changes from round 4 (S, 2026-11-05): the glitter envelope is a roughly circular patch around the
specular point just off the sunlit shore (not an oblong shore crescent); glints are drawn as small
pinholes (radius 0.4x the calibrated size, 1.5-4 shot px) so that the brightest, on their own T-pass
through the cross screen, diffract into stars; the rest get a slight defocus (bokeh-ish core). The
house is painted into the background, so the only cel is the surf.
Round 4 notes follow.

usage: island_r4_motion.py <scene dir> <out shot dir> [n_drawings] [--sun-deg A]
<scene dir> holds pack/ (bg, cels, surf_sheet.png) and shot/ (to_shot output).

Glint field (S, 2026-11-05: r3 glints "way too scattered/thin"). Measured from the reference GIF
(Are.na block 14685005, 500x376, 11 frames; tools/measure_ref_glints.py), in island-radius units so
it transfers to any island size:
  * sector: the sunlit crescent only (reference: ~80 deg wide); full weight within 30 deg of the sun
    azimuth, cosine taper to 0 at 55 deg
  * radial: lit fraction per frame = 0.30 * exp(-(d / (0.15 r_eq))^2) at distance d from the shore,
    cut at 0.35 r_eq   (reference, inside the crescent: 0.276 / 0.234 / 0.193 / 0.071 / 0.020 / 0.005
    at 0-5/5-10/10-20/20-30/30-45/45-60 px, r_eq 131 px)
  * glint size: lognormal area, median 0.5 px at 500 px width (scaled to the shot; half the reference
    blob radius, since video blur widens sub-pixel glints), 90th/50th = 4
    (the reference blob 90th pct, 19 px, is mostly overlapping glints)
  * flicker: per-point sin law with integer rates over the loop (exact loop); persistence of lit
    pixels drawing-to-drawing is reported and should be near the reference's 0.84
Sun direction: from --sun-deg, else from the bright low-saturation water pixels in finished.png.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

argv = sys.argv[1:]; sun_arg = None
if "--sun-deg" in argv:
    i = argv.index("--sun-deg"); sun_arg = float(argv[i + 1]); del argv[i:i + 2]
src = Path(argv[0]); out = Path(argv[1]); N = int(argv[2]) if len(argv) > 2 else 48
out.mkdir(parents=True, exist_ok=True); pack = src / "pack"; shot = src / "shot"; tools = Path(__file__).parent
rng = np.random.default_rng(23)
PATCH_R, PATCH_OFF = (float(x) for x in __import__('os').environ.get('GLINT_PATCH', '0.45,0.12').split(','))
RATIOS = [float(x) for x in __import__('os').environ.get('GLINT_RATIOS', '30,90,600').split(',')]
DEFOCUS = float(__import__('os').environ.get('GLINT_DEFOCUS', '0.0015'))  # patch radius and centre offset beyond the shore, in island radii
scene = json.loads((pack / "manifest.json").read_text())["scene"]
SW, SH = 4096, 2986

# ---- surf panels -> registered RGBA cels (same method as round 3)
reg = {}
if (pack / "surf_sheet.png").exists():
    sheet = np.asarray(Image.open(pack / "surf_sheet.png").convert("RGB")).astype(np.int32)
    Hs, Ws = sheet.shape[:2]; ph, pw = Hs // 2, Ws // 3
    panels, alphas = [], []
    for k in range(6):
        p = sheet[(k // 3) * ph:(k // 3 + 1) * ph, (k % 3) * pw:(k % 3 + 1) * pw]
        r, g, b = p[..., 0], p[..., 1], p[..., 2]
        key = ndimage.binary_dilation((r - g > 30) & (b - g > 30))
        a = ndimage.binary_opening(~key, iterations=1)
        a[:3] = a[-3:] = False; a[:, :3] = a[:, -3:] = False
        panels.append(p); alphas.append(a)
    ys, xs = np.nonzero(np.any(alphas, axis=0)); py0, py1, px0, px1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # Register to the background painting's own waterline: the generated cel_surf and bg disagree on
    # where the shore is (bg is an edit of finished and drifts).
    pb = np.asarray(Image.open(pack / "bg.png").convert("RGB")).astype(float) / 255
    pw_ = (pb[..., 2] > 0.35) & (pb[..., 2] - pb[..., 0] > 0.15)
    pl, pn = ndimage.label(ndimage.binary_opening(~pw_, iterations=3))
    pisl = ndimage.binary_fill_holes(pl == 1 + int(np.argmax(ndimage.sum(np.ones_like(pl), pl, range(1, pn + 1)))))
    # Polar warp: the ring's median radius (union over panels) is mapped to the waterline angle by angle,
    # radius scaled by R_island(theta) / R_ring(theta), so the foam straddles the shore.
    def radius_profile(mask, cy0, cx0, nb=360, q=None):
        yy_, xx_ = np.nonzero(mask); th = np.arctan2(yy_ - cy0, xx_ - cx0); rr_ = np.hypot(yy_ - cy0, xx_ - cx0)
        k = ((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb; prof = np.zeros(nb)
        if q is None:
            np.maximum.at(prof, k, rr_)
        else:
            for bi in range(nb):
                v = rr_[k == bi]
                if len(v):
                    prof[bi] = np.percentile(v, q)
        good = prof > 0; idx_ = np.arange(nb); prof = np.interp(idx_, idx_[good], prof[good], period=nb)
        return ndimage.uniform_filter1d(prof, 7, mode="wrap")
    union = np.any(alphas, axis=0); ucy, ucx = ndimage.center_of_mass(union)
    icy, icx = ndimage.center_of_mass(pisl)
    Rr = radius_profile(union, ucy, ucx, q=50); Ri = radius_profile(pisl, icy, icx)  # ring's median radius -> waterline
    PH, PW = pisl.shape; Ty, Tx = np.mgrid[0:PH, 0:PW]
    th = np.arctan2(Ty - icy, Tx - icx); kk = ((th + np.pi) / (2 * np.pi) * 360).astype(int) % 360
    rho = np.hypot(Ty - icy, Tx - icx) / Ri[kk]
    sy = np.clip(np.round(ucy + rho * Rr[kk] * np.sin(th)), 0, ph - 1).astype(int)
    sx = np.clip(np.round(ucx + rho * Rr[kk] * np.cos(th)), 0, pw - 1).astype(int)
    sand = (pb[..., 0] > 0.6) & (pb[..., 1] > 0.5) & (pb[..., 0] > pb[..., 2])
    surf_ok = ndimage.binary_opening(pw_ | sand, iterations=2)
    reg = {"method": "polar warp, ring median radius -> bg waterline", "ring_centre": [round(ucx, 1), round(ucy, 1)], "island_centre": [round(icx, 1), round(icy, 1)]}
    for k, (p, a) in enumerate(zip(panels, alphas)):
        rgba = np.dstack([p.astype(np.uint8), (a * 255).astype(np.uint8)])[sy, sx]
        rgba[..., 3] *= ((rho < 1.12) & surf_ok).astype(np.uint8)  # foam only over water or sand, never over foliage
        canvas = Image.fromarray(rgba, "RGBA")
        vd = src.parent / f"_{scene}_surf{k}"; (vd / "pack").mkdir(parents=True, exist_ok=True)
        for f in pack.iterdir():
            dst = vd / "pack" / f.name
            if f.name != "cel_surf.png" and not dst.exists():
                dst.symlink_to(f.resolve())
        canvas.save(vd / "pack" / "cel_surf.png")
        subprocess.run([sys.executable, str(tools / "to_shot.py"), str(vd)], check=True, capture_output=True)
        for nm in ("surf_ink", "surf_paint"):
            shutil.copy(vd / "shot" / f"{nm}.png", out / f"{nm}_s{k}.png")
        mt = re.search(r'name = "surf"\n.*?\[layers\.palette\]\n(.*?)\n\n', (vd / "shot" / f"{scene}.toml").read_text(), re.S)
        reg[f"palette_s{k}"] = mt.group(1)
        canvas.save(out / f"surf_cel_s{k}_preview.png")

for f in shot.iterdir():
    if f.suffix == ".png" and not f.name.startswith(("t_", "surf_")):
        shutil.copy(f, out / f.name)

# ---- island geometry in shot px
bg = np.asarray(Image.open(shot / "background.png").convert("RGB")).astype(float) / 255
r, g, b = bg[..., 0], bg[..., 1], bg[..., 2]
water = (b > 0.35) & (b - r > 0.15)  # includes the turquoise shallows
lbl, n = ndimage.label(ndimage.binary_opening(~water, iterations=4))
isl = ndimage.binary_fill_holes(lbl == 1 + int(np.argmax(ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1)))))
req = float(np.sqrt(isl.sum() / np.pi)); cy, cx = ndimage.center_of_mass(isl)
dist = ndimage.distance_transform_edt(~isl)
Y0, X0 = np.mgrid[0:SH, 0:SW]; ang = np.degrees(np.arctan2(-(Y0 - cy), X0 - cx))
if sun_arg is None:
    fin = Image.open(pack / "finished.png").convert("RGB")
    cw = round(1024 * SW / SH); x0 = (1536 - cw) // 2
    fa = np.asarray(fin.crop((x0, 0, x0 + cw, 1024)).resize((SW // 4, SH // 4))).astype(float) / 255
    bright = (fa.mean(-1) > 0.8) & (fa.max(-1) - fa.min(-1) < 0.25) & ~isl[::4, ::4][: fa.shape[0], : fa.shape[1]]
    vy, vx = np.nonzero(bright)
    sun = float(np.degrees(np.arctan2(-(vy * 4 - cy).mean(), (vx * 4 - cx).mean()))) if len(vx) > 50 else 20.0
else:
    sun = sun_arg
dth = np.radians((ang - sun + 180) % 360 - 180)
ad = np.abs(dth); wa = np.where(ad < np.radians(30), 1.0, np.clip(np.cos((ad - np.radians(30)) / np.radians(25) * np.pi / 2), 0, 1)) * (ad < np.radians(55))
# Round 5: round glitter patch centred just off the sunlit shore; density 0.30 at the centre, Gaussian falloff
Rp = PATCH_R * req; spc = np.radians(sun)
pcy, pcx = cy - (req + PATCH_OFF * req) * np.sin(spc), cx + (req + PATCH_OFF * req) * np.cos(spc)
dc = np.hypot(Y0 - pcy, X0 - pcx)
cover = 0.30 * np.exp(-(dc / (0.55 * Rp)) ** 2) * (dc <= 1.3 * Rp) * water * ~isl  # target lit fraction per frame

# ---- glint population
s = SW / 500.0  # reference px -> shot px
mu, sig = np.log(0.5 * s * s), np.log(4.0) / 1.2816  # half the reference blob radius: the GIF's video blur widens sub-pixel glints  # single-glint spread; the reference 90th pct (19 px) is mostly overlapping glints
def areas(k):
    return np.clip(np.exp(rng.normal(mu, sig, k)), np.pi * 1.5**2, np.pi * 12.0**2)
phase_law = lambda ph, rt, d: np.clip((np.sin(ph + rt * 2 * np.pi * d / N) + 0.35) / 1.35, 0, 1) ** 1.4
duty = float(np.mean(phase_law(rng.uniform(0, 2 * np.pi, 20000), 3, np.arange(20000) % N) > 0.12))
target_area = float(cover.sum()); mean_area = float(areas(20000).mean())
def place(k, seed):
    rg = np.random.default_rng(seed)
    idx = np.searchsorted(cdf, rg.random(k)); y, x = np.unravel_index(idx, cover.shape)
    return y + rg.random(k), x + rg.random(k), np.sqrt(np.clip(np.exp(rg.normal(mu, sig, k)), np.pi * 1.5**2, np.pi * 12.0**2) / np.pi)
cdf = np.cumsum(cover.ravel()); cdf /= cdf[-1]
yy, xx = np.mgrid[0:SH, 0:SW]
bys, bxs = np.nonzero(cover > 0); BY0, BY1, BX0, BX1 = bys.min(), bys.max() + 1, bxs.min(), bxs.max() + 1
def lit_of(y, x, rr):  # full-res raster inside the band's bounding box, for calibration
    m = np.zeros((BY1 - BY0, BX1 - BX0), bool); Y, X = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    for yi, xi, ri in zip(y - BY0, x - BX0, rr):
        y0, y1, x0, x1 = max(int(yi - ri - 1), 0), int(yi + ri + 2), max(int(xi - ri - 1), 0), int(xi + ri + 2)
        if y0 < y1 and x0 < x1:
            m[y0:y1, x0:x1] |= (Y[y0:y1, x0:x1] - yi) ** 2 + (X[y0:y1, x0:x1] - xi) ** 2 <= ri * ri
    return m
band_c = cover[BY0:BY1, BX0:BX1]; band_w = band_c > 0
target_lit = float(band_c.sum())
n_pts = int(target_area / (mean_area * duty))
for it in range(5):  # calibrate the count so drawing-0 lit area in the band matches the measured coverage
    y, x, rr = place(n_pts, 99)
    on0 = np.random.default_rng(5).random(n_pts) < duty
    got = float((lit_of(y[on0], x[on0], rr[on0]) & band_w).sum())
    n_pts = int(n_pts * min(max(target_lit / max(got, 1), 0.5), 3.0))
n_pts = int(n_pts * float(__import__('os').environ.get('GLINT_COUNT_MULT', '2.5')))  # pinholes light less area; keep the visual density
py, px, rad = place(n_pts, 99)
phase = rng.uniform(0, 2 * np.pi, n_pts); rate = rng.choice([-4, -3, -2, 2, 3, 4], n_pts); hot = rng.random(n_pts) < float(__import__('os').environ.get('GLINT_HOT_FRAC', '0.08'))
bins = {"glint_lo": (0.0, 0.45, RATIOS[0]), "glint_mid": (0.45, 1.2, RATIOS[1]), "glint_star": (1.2, 99.0, RATIOS[2])}
STAR_FILTER = '[{ kind = "cross_screen", line_pitch_mm = 2.0, groove_width_um = 15.0, orientations_deg = [45.0, 135.0] }]'
rad = np.clip(0.4 * rad, 1.5, 4.0)  # pinholes; the calibrated (round-4) size set the count
toml_src = (shot / f"{scene}.toml").read_text()
tp_match = re.search(r'\[\[t_passes\]\]\n.*?(?=\n\[\[|\Z)', toml_src, re.S)
tp = tp_match.group(0) if tp_match else ""
tmpl = ('[[t_passes]]\nname = "{nm}"\nmask = "{mask}"\ngel = {{ srgb = "#FFFDF2" }}\n'
        'exposure_ratio = {ratio}\ndefocus_frame = 0.0')
def disc_mask(sel):
    m = np.zeros((SH, SW), bool)
    for i in sel:
        rr = rad[i]; y0, y1 = int(py[i] - rr - 1), int(py[i] + rr + 2); x0, x1 = int(px[i] - rr - 1), int(px[i] + rr + 2)
        y0, x0 = max(y0, 0), max(x0, 0)
        if y0 >= y1 or x0 >= x1:
            continue
        m[y0:y1, x0:x1] |= (yy[y0:y1, x0:x1] - py[i]) ** 2 + (xx[y0:y1, x0:x1] - px[i]) ** 2 <= rr * rr
    return m & water & ~isl
counts, lit_prev, persist, lit_frac = [], None, [], []
band = cover > 0.01
for d in range(N):
    f = phase_law(phase, rate, d); v = f * np.where(hot, 3.0, 1.0); on = f > 0.12
    blocks, c, lit = [], {}, np.zeros((SH, SW), bool)
    for nm, (lo, hi, ratio) in bins.items():
        sel = np.nonzero(on & (v >= lo) & (v < hi))[0]; c[nm] = len(sel)
        m = disc_mask(sel); lit |= m
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"t_{nm}_d{d:02d}.png")
        blk = tmpl.format(nm=nm, mask=f"t_{nm}_d{d:02d}.png", ratio=ratio)
        if nm == "glint_star":
            blk += "\nfront_filters = " + STAR_FILTER
        else:
            blk = blk.replace("defocus_frame = 0.0", f"defocus_frame = {DEFOCUS}")
        blocks.append(blk)
    counts.append(c); lit_frac.append(float(lit[band].mean()))
    if lit_prev is not None:
        persist.append(float((lit & lit_prev).sum() / max(lit_prev.sum(), 1)))
    lit_prev = lit
    k = d // 2 % 6
    t = (toml_src.replace(tp, "\n\n".join(blocks)) if tp else toml_src.rstrip() + "\n\n" + "\n\n".join(blocks) + "\n")
    if reg:
        t = t.replace('ink = "surf_ink.png"', f'ink = "surf_ink_s{k}.png"').replace('paint_id = "surf_paint.png"', f'paint_id = "surf_paint_s{k}.png"')
        t = re.sub(r'(name = "surf"\n.*?\[layers\.palette\]\n)(.*?)(\n\n)', lambda mt: mt.group(1) + reg[f"palette_s{k}"] + mt.group(3), t, count=1, flags=re.S)
    t = t.replace(f'name = "{scene}"', f'name = "{scene}_motion"', 1)
    (out / f"{scene}_motion_d{d:02d}.toml").write_text(t)
# radial profile achieved (drawing 0), same bins as the reference measurement, in reference px
lit0 = np.zeros((SH, SW), bool)
for nm in bins:
    lit0 |= np.asarray(Image.open(out / f"t_{nm}_d00.png")) > 127
sector = (wa > 0.99) & water & ~isl
prof = {}
for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45), (45, 60)]:
    m = sector & (dist >= lo * s * req / (130.6 * s)) & (dist < hi * s * req / (130.6 * s))
    prof[f"{lo}-{hi}"] = round(float(lit0[m].mean()), 3) if m.any() else None
stats = {"drawings": N, "fps": 24, "on": 2, "surf_hold_drawings": 2, "sun_deg": round(sun, 1), "patch": {"r_frac": PATCH_R, "offset_frac": PATCH_OFF, "centre_px": [round(pcx), round(pcy)]}, "ratios": RATIOS, "defocus_frame": DEFOCUS, "r_eq_px": round(req, 1),
         "points": n_pts, "duty": round(duty, 3), "persistence_mean": round(float(np.mean(persist)), 3),
         "lit_frac_band_mean": round(float(np.mean(lit_frac)), 4), "radial_profile_d00_ref_units": prof,
         "reference_profile": {"0-5": 0.276, "5-10": 0.234, "10-20": 0.193, "20-30": 0.071, "30-45": 0.020, "45-60": 0.005},
         "bins": bins, "counts": counts, "registration": {k: v for k, v in reg.items() if not k.startswith("palette")}}
json.dump(stats, open(out / "motion.json", "w"), indent=1)
print(json.dumps({k: stats[k] for k in ("sun_deg", "r_eq_px", "points", "duty", "persistence_mean", "lit_frac_band_mean", "radial_profile_d00_ref_units")}))
