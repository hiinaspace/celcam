"""Mono-eye dangerous-light loop: a held, rotoscoped mech-head cel; the mono-eye sweeping in its visor slit on 2s;
its light thrown onto the armour and gantry; a pinhole + cross-screen glint as it crosses the camera axis.

usage: monoeye_loop.py <blender dir> <held_cel.png> <bg.png> <out shot dir> [variant json]

Period construction (research: reports/cel-camera-sim-monoeye/report.md):
  BG            painted hangar (imagegen repaint of the Blender far set), held
  held cel      mech head/shoulders + near gantry: ONE drawing (imagegen retrace of the Blender layout), held all shot.
                The eye's thrown light is painted onto it as 照り返し (ヌリ): per eye drawing, the paint ids inside the
                lit area switch to two lit tones. The lit area comes from the Blender light pass and is snapped to the
                drawing's own paint regions, so it follows the drawing's lines (as a painter's 色トレス would).
  eye cel       mono-eye + housing, 11 drawings (Blender, same scene/camera), on 2s; 6 hold / 18 sweep / 6 hold / 18 back
T-light passes (second exposures through black art), all from the same Blender scene:
  eye_core      lens aperture per drawing, orange-red gel, diffused; ratio ramps up as the eye turns toward camera
  glint         pinhole at the lens centre through the cross screen (クロス透過光), only near the camera axis
  spill         colour light super through the snapped lit area (Okui: light "reflected onto certain portions")
Each frame has its own seed (fresh grain); seeds stay < 4000.
"""
import json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab
from sklearn.cluster import KMeans

bd, held_png, bg_png, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
V = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv) > 5 else {}
out.mkdir(parents=True, exist_ok=True)
SW, SH = 4096, 2986; CW = round(1024 * SW / SH); X0 = (1536 - CW) // 2
hexc = lambda c: "#%02x%02x%02x" % tuple(int(round(v)) for v in c)
info = json.loads((bd / "info.json").read_text())

def prep(path, mode="RGBA", resample=Image.Resampling.LANCZOS):
    im = Image.open(path).convert(mode)
    if im.size != (1536, 1024):
        im = im.resize((1536, 1024), Image.Resampling.LANCZOS)
    return np.asarray(im.crop((X0, 0, X0 + CW, 1024)).resize((SW, SH), resample))

# ---- background
NG = V.get("night_gain", 1.0)
Image.fromarray(np.clip(prep(bg_png, "RGB").astype(float) * V.get("bg_gain", NG), 0, 255).astype(np.uint8)).save(out / "background.png")

# ---- held cel: key magenta, split ink / paint (to_shot conventions), quantise paint
h = prep(held_png, "RGB").astype(np.int32)
mag = (h[..., 0] - h[..., 1] > 60) & (h[..., 2] - h[..., 1] > 60)
cov = ~ndimage.binary_dilation(mag, iterations=2)
cov = ndimage.binary_opening(cov, iterations=2)
lab = rgb2lab(h[cov].astype(float) / 255)
dark_c = (lab[:, 0] < V.get("ink_L", 22)) & (np.hypot(lab[:, 1], lab[:, 2]) < 20)
dark = np.zeros(cov.shape, bool); dark[cov] = dark_c
thick = ndimage.binary_opening(dark, structure=ndimage.generate_binary_structure(2, 1), iterations=4)
ink = dark & ~thick
sel = cov & ~ink
sub = rgb2lab(h[sel].astype(float) / 255)
K = V.get("colours", 8)
km = KMeans(n_clusters=K, n_init=4, random_state=0).fit(sub[np.random.default_rng(0).choice(len(sub), min(len(sub), 80000), replace=False)])
lbl = km.predict(sub); paint = np.zeros(cov.shape, np.uint8); paint[sel] = lbl + 1
# fold isolated specks (< 40 px) into the surrounding paint: a painter fills areas, not pixels
small = np.zeros(paint.shape, bool)
for i in range(1, K + 1):
    lab_i, n = ndimage.label(paint == i)
    sizes = np.bincount(lab_i.ravel(), minlength=n + 1); sizes[0] = 1 << 30
    small |= sizes[lab_i] < 40
small &= paint > 0
# nearest non-small paint pixel wins
iy, ix = ndimage.distance_transform_edt(small, return_indices=True)[1]
paint[small] = paint[iy[small], ix[small]]
base = {i: np.median(h[paint == i], axis=0) * NG for i in range(1, K + 1) if (paint == i).any()}
EYE = np.array(V.get("eye_rgb", [255, 96, 48]), float)
LUM = lambda c: float(np.dot(c, [0.2126, 0.7152, 0.0722]))
LMAX = None
def lit(c, s):  # 照り返し tone: the paint seen under the eye's red-orange light
    if V.get("one_ramp"):   # one orange ramp for every paint: value from the plate, hue from the eye
        return np.clip(EYE * s * (0.55 + 0.45 * LUM(c) / LMAX), 0, 255)
    return np.clip(c * (1 - s) + (c * 0.35 + EYE * 0.75) * s, 0, 255)
BANDS = V.get("bands", [0.45, 0.8])  # mix strength of the weak / strong lit tones
LMAX = max(LUM(c) for c in base.values())
pal = {}
for i, c in base.items():
    pal[i] = hexc(c); pal[i + K] = hexc(lit(c, BANDS[0])); pal[i + 2 * K] = hexc(lit(c, BANDS[1]))
pal_s = "\n".join(f'"{k}" = "{v}"' for k, v in sorted(pal.items()))
ink_rgba = np.zeros((SH, SW, 4), np.uint8); ink_rgba[ink] = (12, 10, 14, 255)
Image.fromarray(ink_rgba).save(out / "held_ink.png")
regions = []  # (mask, paint id) connected paint areas of the drawing
for i in base:
    lab_i, n = ndimage.label(paint == i)
    for sl_i, sl in enumerate(ndimage.find_objects(lab_i), start=1):
        regions.append((i, sl, lab_i[sl] == sl_i))

# ---- registration check: Blender ink vs rotoscope ink (distance transform)
bink = prep(bd / "held_ink.png", "RGBA"); bink = (bink[..., 0] < 128) & (bink[..., 3] > 128)
dt = ndimage.distance_transform_edt(~bink)
reg = {"roto_ink_to_blender_ink_px_median": float(np.median(dt[ink])), "p90": float(np.percentile(dt[ink], 90))}
# silhouette agreement
bflat = prep(bd / "held_flat.png", "RGBA")[..., 3] > 128
reg["silhouette_iou"] = float((bflat & cov).sum() / (bflat | cov).sum())
print("registration", reg, flush=True)

# ---- timeline: k index per frame (6 hold L / 18 sweep on 2s / 6 hold R / 18 back)
tags = sorted(info["thetas"], key=lambda t: info["thetas"][t]["theta"])
assert len(tags) == 11
seq = [0] * 6 + [k for k in range(1, 10) for _ in (0, 1)] + [10] * 6 + [k for k in range(9, 0, -1) for _ in (0, 1)]
assert len(seq) == 48

c0, c1 = V.get("glint_cos", [0.955, 0.99])
gfun = lambda cs: float(np.clip((cs - c0) / (c1 - c0), 0, 1)) ** 2
# ---- per eye drawing: eye cel, core mask, glint pinhole, 照り返し bands
ecol = {}
stats = {"registration": reg, "drawings": {}}
for k, tag in enumerate(tags):
    ti = info["thetas"][tag]
    ef = prep(bd / f"{tag}_eye_flat.png", "RGBA"); ei = prep(bd / f"{tag}_eye_ink.png", "RGBA")
    ea = ef[..., 3] > 128
    e_ink = ea & (ei[..., 0] < 128)
    core = prep(bd / f"{tag}_core.png", "RGBA"); core = (core[..., 0] > 128) & (core[..., 3] > 128)
    # keep the biggest lens blob (drop stray emissive slivers)
    cl, n = ndimage.label(core)
    if n > 1:
        core = cl == 1 + int(np.argmax(ndimage.sum(core, cl, range(1, n + 1))))
    # eye paint: housing (night grey) / lens (orange); two ids
    epaint = np.zeros((SH, SW), np.uint8); epaint[ea & ~e_ink] = 1; epaint[core & ~e_ink] = 2
    eink = np.zeros((SH, SW, 4), np.uint8); eink[e_ink] = (12, 10, 14, 255)
    Image.fromarray(eink).save(out / f"eye_ink_d{k:02d}.png"); Image.fromarray(epaint, mode="L").save(out / f"eye_paint_d{k:02d}.png")
    Image.fromarray((core * 255).astype(np.uint8)).save(out / f"t_core_d{k:02d}.png")
    ys, xs = np.nonzero(core); cy, cx = ys.mean(), xs.mean(); r = V.get("pinhole_px", 9)
    Y, X = np.ogrid[:SH, :SW]; pin = (Y - cy) ** 2 + (X - cx) ** 2 <= r * r
    Image.fromarray((pin * 255).astype(np.uint8)).save(out / f"t_pin_d{k:02d}.png")
    # thrown light: Blender light pass, blurred a touch, snapped to paint regions
    li = prep(bd / f"{tag}_light.png", "RGBA").astype(float) / 255; li = li[..., 0] * li[..., 3]
    li = ndimage.gaussian_filter(li, 6)
    T = V.get("light_thr", [0.10, 0.38])
    band = (li > T[0]).astype(np.uint8) + (li > T[1])
    band[~sel] = 0
    snapped = np.zeros_like(band)
    for i, sl, m in regions:
        b = band[sl][m]
        if m.sum() < 400:   # small areas take their majority band whole
            snapped[sl][m] = np.bincount(b, minlength=3).argmax()
            continue
        for lev in (1, 2):
            f = (b >= lev).mean()
            if V.get("plane_snap"):   # whole plates only: each painted area is lit or not, as a cel painter would
                if f > V.get("plate_frac", 0.5):
                    snapped[sl][m] = np.maximum(snapped[sl][m], lev)
                continue
            if f > 0.85:
                snapped[sl][m] = np.maximum(snapped[sl][m], lev)
            elif f > 0.15:   # partly lit plate: keep the drawn boundary, smoothed like a 色トレス line
                part = np.zeros(m.shape, bool); part[m] = b >= lev
                part = ndimage.binary_closing(ndimage.binary_opening(part, iterations=6), iterations=6) & m
                cur = snapped[sl]; cur[part] = np.maximum(cur[part], lev); snapped[sl] = cur
    gk = gfun(ti["cos_to_cam"]); wr = V.get("wash_r", 0)
    wc = V.get("wash_cos")   # [half, full]: wash level by angle to the camera axis, symmetric about it
    lev = (2 if ti["cos_to_cam"] > wc[1] else 1 if ti["cos_to_cam"] > wc[0] else 0) if wc else (2 if gk > 0.6 else 1 if gk > 0.2 else 0)
    if wr and lev:   # ピカッ: on the crossing drawings the flash washes the face plates around the eye
        for i, sl, m in regions:
            yy, xx = np.nonzero(m); my, mx = yy.mean() + sl[0].start, xx.mean() + sl[1].start
            if (my - cy) ** 2 + (mx - cx) ** 2 < wr * wr and 200 < m.sum() < V.get("wash_max_px", 120000) \
                    and sl[0].start > cy - wr and sl[0].stop < cy + wr and sl[1].start > cx - 1.6 * wr and sl[1].stop < cx + 1.6 * wr:
                snapped[sl][m] = np.maximum(snapped[sl][m], lev)
    pid = paint.copy().astype(np.int32)
    pid[snapped == 1] += K; pid[snapped == 2] += 2 * K; pid[paint == 0] = 0
    Image.fromarray(pid.astype(np.uint8), mode="L").save(out / f"held_paint_d{k:02d}.png")
    spill = snapped > 0
    Image.fromarray((spill * 255).astype(np.uint8)).save(out / f"t_spill_d{k:02d}.png")
    Image.fromarray(((snapped == 2) * 255).astype(np.uint8)).save(out / f"t_spill2_d{k:02d}.png")
    stats["drawings"][k] = {"tag": tag, "theta": ti["theta"], "cos_to_cam": round(ti["cos_to_cam"], 4),
                            "lit_frac": round(float(spill.mean()), 4), "core_px": int(core.sum())}
epal = f'"1" = "{V.get("housing", "#4a5068")}"\n"2" = "{V.get("lens", "#ff6a30")}"'

# ---- shot TOMLs
head = f'''# Mono-eye dangerous-light loop (cel-camera-sim). Layers and masks from one Blender scene of the game mech
# (p3.godot.glb, game-default meshes); held cel and bg retraced by imagegen. Palettes are declared, not measured.
[shot]
name = "monoeye"
description = "Mono-eye sweep in darkness; thrown light painted (照り返し) + colour super; pinhole/cross glint on axis."
asset_root = "."
seed = 7
[film]
format = "academy_35"
grain = true
halation = true
[stock]
id = "kodak_vision3_500t"
stand_in_for = "period EI 100T tungsten negative"
[lens]
f_number = 5.6
focus_layer = "held"
focus_offset_mm = 0.0
[stand]
field_width_mm = 304.8
exposure_bias_stops = {V.get("bias", 0.0)}
[stand.lamps]
temperature_k = 3200.0
angle_deg = 35.0
height_m = 1.2
[stand.platen]
ior = 1.52
thickness_mm = 6.0
gap_mm = 0.2

'''
STAR = '[{ kind = "cross_screen", line_pitch_mm = %s, groove_width_um = %s, orientations_deg = [45.0, 135.0] }]' % (V.get("star_pitch_mm", 2.0), V.get("star_groove_um", 15.0))
frames = []
for f in range(48):
    k = seq[f]; ti = info["thetas"][tags[k]]; cs = ti["cos_to_cam"]
    g = gfun(cs)   # 0 off-axis .. 1 on the camera axis
    sb = 1 + V.get("spill_boost", 0.0) * g
    core_ratio = V.get("core_ratio", 40.0) * (1 + V.get("core_boost", 6.0) * g)
    layers = ['[[layers]]\nkind = "background"\nname = "background"\nimage = "background.png"\n',
              f'[[layers]]\nkind = "cel"\nname = "held"\nink = "held_ink.png"\npaint_id = "held_paint_d{k:02d}.png"\ngauge_mm = 0.125\n[layers.palette]\n{pal_s}\n',
              f'[[layers]]\nkind = "cel"\nname = "eye"\nink = "eye_ink_d{k:02d}.png"\npaint_id = "eye_paint_d{k:02d}.png"\ngauge_mm = 0.125\n[layers.palette]\n{epal}\n']
    tps = [f'[[t_passes]]\nname = "eye_core"\nmask = "t_core_d{k:02d}.png"\ngel = {{ srgb = "{V.get("core_gel", "#ff5a28")}" }}\nexposure_ratio = {core_ratio:.2f}\ndefocus_frame = {V.get("core_defocus", 0.0012)}\n'
           f'[t_passes.diffusion]\nspread_frame = {V.get("core_spread", 0.004) * (1 + V.get("spread_g", 1.5) * g):.5f}\ndistance_mm = 30.0\n',
           f'[[t_passes]]\nname = "spill"\nmask = "t_spill_d{k:02d}.png"\ngel = {{ srgb = "{V.get("spill_gel", "#ff6a3a")}" }}\nexposure_ratio = {V.get("spill_ratio", 0.35) * sb:.3f}\ndefocus_frame = {V.get("spill_defocus", 0.0025)}\n',
           f'[[t_passes]]\nname = "spill_hot"\nmask = "t_spill2_d{k:02d}.png"\ngel = {{ srgb = "{V.get("spill_gel", "#ff6a3a")}" }}\nexposure_ratio = {V.get("spill2_ratio", 0.5) * sb:.3f}\ndefocus_frame = {V.get("spill_defocus", 0.0025)}\n']
    if g > 0:
        tps.append(f'[[t_passes]]\nname = "glint"\nmask = "t_pin_d{k:02d}.png"\ngel = {{ srgb = "#fff2e0" }}\nexposure_ratio = {V.get("glint_ratio", 6000.0) * g:.1f}\ndefocus_frame = 0.0\nfront_filters = {STAR}\n')
    t = head.replace("seed = 7", f"seed = {V.get('seed0', 2100) + f}").replace('name = "monoeye"', f'name = "monoeye_f{f:02d}"', 1)
    (out / f"monoeye_f{f:02d}.toml").write_text(t + "\n".join(layers) + "\n" + "\n".join(tps))
    frames.append({"f": f, "k": k, "glint": round(g, 3), "core_ratio": round(core_ratio, 1)})
stats["frames"] = frames; stats["variant"] = V
json.dump(stats, open(out / "monoeye.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({"registration": reg, "lit": [d["lit_frac"] for d in stats["drawings"].values()], "glint_frames": [x["f"] for x in frames if x["glint"] > 0]}))
