"""Sunset ocean-highway car: a seamless 48-frame (2 s) driving loop as a rostrum camera would shoot it.

usage: car_loop.py <car2 dir> <strip png> <out shot dir>
Layers, bottom to top:
  background  bg_calm.png (calm sea, sky, road; static: distant sea and sky don't move in a follow pan)
  strip       guardrail + verge overlay cel, a 768-px tile of the generated strip (best-matching seam),
              repeat-panned on 1s toward screen right at 140 shot px/frame (1/8 post spacing; r1's 280
              strobed at 6 Hz); 48 frames = 3 tile lengths, so the loop is exact
  shadow      the car's cast shadow, split off the car cel (static: it stays on the road)
  body        the car, on 2s: 3 wheel drawings (rims rotated 24 deg CCW per drawing, i.e. a forward
              5-spoke cycle that avoids the wagon-wheel stall a true rolling speed would give) x a
              4-drawing body bounce (0, -6, 0, -3 shot px = 1, 0.5 SD lines); 24 drawings, period 12
T-light passes (second exposures through black art):
  sun         the sun disc, slightly defocused
  glint_*     pinholes along the sun path (envelope widening toward the camera), modulated by a
              すだれ引き (slatted blind pulled across the light box): slat period 96 px, pulled 4 px/frame
              (2 periods per loop), so glints flicker in travelling bands; brightest 15% through the cross
              screen as stars. Pinholes are masked off the car and the strip. r2: the brightest 5% are stars
              (round pinholes); the rest are 3:1 horizontal slits, read as reflections on a distant sea.
Each frame gets its own [shot] seed (fresh grain). Writes car_loop_fNN.toml and assets into <out>.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab
from sklearn.cluster import KMeans

src, strip_png, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True); tools = Path(__file__).parent
SW, SH = 4096, 2986; PX = SW / round(1024 * SW / SH)  # pack px -> shot px (2.9153)
NF = 48; STEP = 140; TILE_PACK = (195, 963)  # 768 px tile, seam diff 3.8 (interior neighbour ~4.1)
rng = np.random.default_rng(31)
hexc = lambda c: "#%02x%02x%02x" % tuple(int(round(v)) for v in c)

# ---- 1. car cel -> shadow + 3 wheel drawings, converted by to_shot (one run, shared quantizer)
pack = src / "pack"; work = src / "car_loop_pack"; (work / "pack").mkdir(parents=True, exist_ok=True)
car = np.asarray(Image.open(pack / "cel_car.png").convert("RGBA")).copy()
A = car[..., 3] > 127; lum = car[..., :3].astype(float).mean(-1)
yy, xx = np.mgrid[0:car.shape[0], 0:car.shape[1]]
shadow = A & (yy >= 864) & (lum < 70)
shadow = ndimage.binary_opening(shadow, iterations=1)
sh_img = car.copy(); sh_img[~shadow, 3] = 0
body = car.copy(); body[shadow, 3] = 0
Image.fromarray(sh_img).save(work / "pack" / "cel_shadow.png")
WHEELS = [(488, 809), (1125, 807)]; RIM = 60
for w in range(3):
    b = Image.fromarray(body.copy())
    for cx, cy in WHEELS:
        box = (cx - RIM - 4, cy - RIM - 4, cx + RIM + 4, cy + RIM + 4)
        crop = b.crop(box); rot = crop.rotate(24 * w, resample=Image.Resampling.NEAREST, center=(RIM + 4, RIM + 4))
        m = Image.new("L", crop.size, 0); mm = np.zeros((crop.size[1], crop.size[0]), np.uint8)
        Y, X = np.mgrid[0:crop.size[1], 0:crop.size[0]]; mm[(Y - RIM - 4) ** 2 + (X - RIM - 4) ** 2 <= RIM * RIM] = 255
        m = Image.fromarray(mm); b.paste(rot, box[:2], m)
    b.save(work / "pack" / f"cel_body{w}.png")
for f in ("finished.png",):
    shutil.copy(pack / f, work / "pack" / f)
shutil.copy(pack / "bg_calm.png", work / "pack" / "bg.png")
json.dump({"scene": "car_loop", "cels": ["cel_shadow.png", "cel_body0.png", "cel_body1.png", "cel_body2.png"], "tlight": {}},
          open(work / "pack" / "manifest.json", "w"))
cfg_p = tools / "scene_cfg.json"; cfg = json.loads(cfg_p.read_text())
cfg["car_loop"] = {"focus": "body0", "bias": 1.0, "note": "follow pan: strip repeat-panned on 1s, car on 2s (wheels x bounce), sun + すだれ-modulated pinhole glints", "tpass": {"gel": "#fff0d0", "ratio": 16.0}}
cfg_p.write_text(json.dumps(cfg, indent=1))
subprocess.run([sys.executable, str(tools / "to_shot.py"), str(work)], check=True, capture_output=True)
conv = work / "shot"; base_toml = (conv / "car_loop.toml").read_text()
pal = {m.group(1): m.group(2) for m in re.finditer(r'name = "(\w+)"\nink = .*?\[layers\.palette\]\n(.*?)\n\n', base_toml + "\n\n", re.S)}
shutil.copy(conv / "background.png", out / "background.png")
for nm in ("shadow", "body0", "body1", "body2"):
    for k in ("ink", "paint"):
        shutil.copy(conv / f"{nm}_{k}.png", out / f"{nm}_{k}.png")
head = base_toml.split("[[layers]]")[0].replace('focus_layer = "body0"', 'focus_layer = "body"')

# ---- 2. strip tile -> shot-scale quantized long cel (ink + paint ids), quantized once
S = np.asarray(Image.open(strip_png).convert("RGB"))[:, TILE_PACK[0]:TILE_PACK[1]]
TW = int(round((TILE_PACK[1] - TILE_PACK[0]) * PX / 4)) * 4  # 2240
tile = np.asarray(Image.fromarray(S).resize((TW, SH), Image.Resampling.LANCZOS)).astype(np.int32)
r_, g_, b_ = tile[..., 0], tile[..., 1], tile[..., 2]
cov = ~ndimage.binary_dilation((r_ - g_ > 30) & (b_ - g_ > 30), iterations=2)
cov[: int(560 * SH / 1024)] = False  # nothing above the rail band
lab = rgb2lab(tile[cov].astype(float) / 255)
dark_c = (lab[:, 0] < 25) & (np.hypot(lab[:, 1], lab[:, 2]) < 20)
dark = np.zeros(cov.shape, bool); dark[cov] = dark_c
thick = ndimage.binary_opening(dark, structure=ndimage.generate_binary_structure(2, 1), iterations=4)
ink_m = dark & ~thick
paint = np.zeros(cov.shape, np.uint8); sel = cov & ~ink_m
sub = rgb2lab(tile[sel].astype(float) / 255)
km = KMeans(n_clusters=8, n_init=4, random_state=0).fit(sub[np.random.default_rng(0).choice(len(sub), min(len(sub), 60000), replace=False)])
lbl = km.predict(sub); paint[sel] = lbl + 1
strip_pal = {str(i + 1): hexc(np.median(tile[sel][lbl == i], axis=0)) for i in range(8)}
long_ink = np.tile(ink_m, (1, 4)); long_paint = np.tile(paint, (1, 4))
assert (NF * STEP) % TW == 0, "pan must loop"

# ---- 3. sun + sea geometry from the calm background (shot px)
bg = np.asarray(Image.open(out / "background.png").convert("RGB")).astype(float) / 255
rowv = bg[:, :, 2].mean(1); horizon = int(np.argmax(np.abs(np.diff(ndimage.uniform_filter1d(rowv, 9)))[SH // 5: SH // 2]) + SH // 5)
sun = (bg[..., 0] > 0.95) & (bg[..., 1] > 0.55) & (bg[..., 2] < 0.45) & (np.arange(SH)[:, None] < horizon + 4)
lab_s, ns = ndimage.label(sun); big = 1 + int(np.argmax(ndimage.sum(sun, lab_s, range(1, ns + 1)))); sun = ndimage.binary_fill_holes(lab_s == big)
sys_, sxs = np.nonzero(sun); sun_rad = (sxs.max() - sxs.min()) / 2.0  # the disc's lower half is painted darker:
scx = (sxs.max() + sxs.min()) / 2.0; scy = sys_.min() + sun_rad               # fit a circle from the width and top
sun = ((Y0s := np.mgrid[0:SH, 0:SW])[0] - scy) ** 2 + (Y0s[1] - scx) ** 2 <= sun_rad * sun_rad
sun &= np.arange(SH)[:, None] <= horizon
strip_top = int(600 * SH / 1024)
Image.fromarray((sun * 255).astype(np.uint8)).save(out / "t_sun.png")

# ---- 4. glint pinholes along the sun path
Y0, X0 = np.mgrid[0:SH, 0:SW]
t = np.clip((Y0 - horizon) / max(strip_top - horizon, 1), 0, 1)
width = sun_rad * (0.35 + 1.6 * t)
car_any = np.zeros((SH, SW), bool)
for nm in ("body0", "shadow"):
    p = np.asarray(Image.open(out / f"{nm}_paint.png")) > 0; ik = np.asarray(Image.open(out / f"{nm}_ink.png"))[..., 3] > 0
    car_any |= ndimage.binary_dilation(p | ik, iterations=12)
cover = 0.22 * np.exp(-((X0 - scx) / width) ** 2) * (1.0 - 0.45 * t) * (Y0 > horizon + 3) * (Y0 < strip_top) * ~car_any
NPTS = 900
cdf = np.cumsum(cover.ravel()); cdf /= cdf[-1]
idx = np.searchsorted(cdf, rng.random(NPTS)); py, px = np.unravel_index(idx, cover.shape)
py = py + rng.random(NPTS); px = px + rng.random(NPTS)
tt = np.clip((py - horizon) / (strip_top - horizon), 0, 1)
rad = np.clip((1.2 + 2.2 * tt) * np.exp(rng.normal(0, 0.3, NPTS)), 1.0, 5.0)  # perspective: smaller near the horizon
bright = np.exp(rng.normal(0, 0.6, NPTS)); star = bright > np.quantile(bright, 0.95)
lvl = np.where(star, 2, np.where(bright > np.median(bright), 1, 0))
# すだれ: slat pattern in y, random slat widths within a 96 px period, ~50% open; pulled down 4 px/frame
L, V = 96, 4; srng = np.random.default_rng(96); edges = np.sort(srng.uniform(0, L, 8)); slat = np.zeros(L, bool)
for a0, a1 in zip(edges[0::2], edges[1::2]):
    slat[int(a0):int(a1)] = True
if slat.mean() < 0.5:
    slat = ~slat
assert (NF * V) % L == 0
def disc_masks(on):
    ms = [np.zeros((SH, SW), bool) for _ in range(3)]
    for i in np.nonzero(on)[0]:
        rr = rad[i]; ax = rr * (1.0 if lvl[i] == 2 else ASPECT)  # grazing reflections: horizontal streaks; stars stay round pinholes
        y0, y1 = max(int(py[i] - rr - 1), 0), int(py[i] + rr + 2); x0, x1 = max(int(px[i] - ax - 1), 0), int(px[i] + ax + 2)
        ms[lvl[i]][y0:y1, x0:x1] |= ((Y0[y0:y1, x0:x1] - py[i]) / rr) ** 2 + ((X0[y0:y1, x0:x1] - px[i]) / ax) ** 2 <= 1.0
    return ms
ASPECT = 3.0
STAR = '[{ kind = "cross_screen", line_pitch_mm = 2.0, groove_width_um = 15.0, orientations_deg = [45.0, 135.0] }]'
RATIOS = (20.0, 60.0, 6000.0)

# ---- 5. per-frame assets + TOML
BOUNCE = [0, -6, 0, -3]; persist = []; prev = None; lit_counts = []
for f in range(NF):
    d = f // 2; w = d % 3; bo = BOUNCE[d % 4]
    off = (f * STEP) % TW
    x0 = TW - off  # strip slides right: window starts further left in the tiled cel each frame
    win_ink = long_ink[:, x0:x0 + SW]; win_paint = long_paint[:, x0:x0 + SW]
    ink_rgba = np.zeros((SH, SW, 4), np.uint8); ink_rgba[win_ink] = (12, 10, 14, 255)
    Image.fromarray(ink_rgba).save(out / f"strip_ink_f{f:02d}.png"); Image.fromarray(win_paint, mode="L").save(out / f"strip_paint_f{f:02d}.png")
    for k in ("ink", "paint"):
        im = np.asarray(Image.open(out / f"body{w}_{k}.png")); sh = np.zeros_like(im)
        if bo < 0:
            sh[:bo] = im[-bo:]
        else:
            sh[:] = im
        Image.fromarray(sh).save(out / f"body_{k}_f{f:02d}.png")
    on = slat[((py - V * f) % L).astype(int)]
    ms = disc_masks(on); lit_counts.append(int(on.sum()))
    if prev is not None:
        persist.append(float((on & prev).sum() / max(prev.sum(), 1)))
    prev = on
    for j, nm in enumerate(("glint_lo", "glint_mid", "glint_star")):
        Image.fromarray((ms[j] * 255).astype(np.uint8)).save(out / f"t_{nm}_f{f:02d}.png")
    def layer(name, ink, paint, palette):
        return f'[[layers]]\nkind = "cel"\nname = "{name}"\nink = "{ink}"\npaint_id = "{paint}"\ngauge_mm = 0.125\n[layers.palette]\n{palette}\n'
    spal = "\n".join(f'"{k}" = "{v}"' for k, v in strip_pal.items())
    layers = ['[[layers]]\nkind = "background"\nname = "background"\nimage = "background.png"\n',
              layer("strip", f"strip_ink_f{f:02d}.png", f"strip_paint_f{f:02d}.png", spal),
              layer("shadow", "shadow_ink.png", "shadow_paint.png", pal["shadow"]),
              layer("body", f"body_ink_f{f:02d}.png", f"body_paint_f{f:02d}.png", pal[f"body{w}"])]
    tps = ['[[t_passes]]\nname = "sun"\nmask = "t_sun.png"\ngel = { srgb = "#ffb060" }\nexposure_ratio = 1.5\ndefocus_frame = 0.004\n']
    for j, nm in enumerate(("glint_lo", "glint_mid", "glint_star")):
        tp = f'[[t_passes]]\nname = "{nm}"\nmask = "t_{nm}_f{f:02d}.png"\ngel = {{ srgb = "#fff0d0" }}\nexposure_ratio = {RATIOS[j]}\n'
        tp += ("defocus_frame = 0.0\nfront_filters = " + STAR + "\n") if nm == "glint_star" else "defocus_frame = 0.0008\n"
        tps.append(tp)
    toml = re.sub(r"seed = \d+", f"seed = {1000 + f}", head).replace('name = "car_loop"', f'name = "car_loop_f{f:02d}"', 1)
    (out / f"car_loop_f{f:02d}.toml").write_text(toml + "\n".join(layers) + "\n" + "\n".join(tps))
stats = {"frames": NF, "fps": 24, "pan_step_shot_px": STEP, "tile_shot_px": TW, "tile_pack": TILE_PACK, "bounce_shot_px": BOUNCE,
         "wheel_deg_per_drawing": 24, "horizon_px": horizon, "sun_centre": [round(scx), round(scy)], "sun_r": round(sun_rad, 1),
         "glints": NPTS, "stars": int(star.sum()), "sudare": {"period_px": L, "pull_px_per_frame": V, "open_frac": round(float(slat.mean()), 2)},
         "glint_persistence": round(float(np.mean(persist)), 3), "lit_per_frame": [min(lit_counts), max(lit_counts)], "ratios": RATIOS}
json.dump(stats, open(out / "car_loop.json", "w"), indent=1); print(json.dumps({k: stats[k] for k in ("horizon_px", "sun_centre", "sun_r", "stars", "sudare", "glint_persistence", "lit_per_frame")}))
