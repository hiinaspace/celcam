"""Mono-eye loop v6: half-speed sweep (96 frames, 21 eye drawings on 2s), top key + cold rim tones, airbrushed eye
light, separate-cel construction with registration jitter.

usage: monoeye_v6.py <blender dir r2> <held cel png> <bg png> <out shot dir> <variant json>

tones (variant "tones"):
  "mattes"   the held drawing is FLAT (one tone per part, imagegen retrace); 影 and the rim highlight come from the
             Blender rig as separate matte cels laid over it, each with its own registration jitter
  "painted"  the held drawing has the tones painted on it (imagegen retrace of the toned guide)
eye light on the armour (variant "spill"):
  "airbrush" ブラシ on the cel: the Blender light pass quantised into fine paint steps (one orange ramp), plus a
             colour light super through the lit matte shot out of focus (soft falloff, photographic)
jitter: cel levels shift by whole 4K pixels when the platen is lifted to swap the eye drawing (every 2 frames);
        each level independently; the background and held cels stay put during holds.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab
from sklearn.cluster import KMeans

bd, held_png, bg_png, out, vj = map(Path, sys.argv[1:6])
V = json.loads(vj.read_text())
out.mkdir(parents=True, exist_ok=True)
SW, SH = 4096, 2986; CW = round(1024 * SW / SH); X0 = (1536 - CW) // 2
hexc = lambda c: "#%02x%02x%02x" % tuple(int(round(v)) for v in np.clip(c, 0, 255))
info = json.loads((bd / "info.json").read_text())
tags = sorted(info["thetas"], key=lambda t: info["thetas"][t]["theta"]); NK = len(tags)

def prep(path, mode="RGBA", resample=Image.Resampling.LANCZOS):
    im = Image.open(path).convert(mode) if not isinstance(path, Image.Image) else path
    if im.size != (1536, 1024):
        im = im.resize((1536, 1024), Image.Resampling.LANCZOS)
    return np.asarray(im.crop((X0, 0, X0 + CW, 1024)).resize((SW, SH), resample))
def prep_f(arr):  # float 1536x1024 field -> shot res
    return prep(Image.fromarray(arr.astype(np.float32), mode="F"), "F", Image.Resampling.BILINEAR)
def shift(a, dy, dx):
    return np.roll(np.roll(a, dy, 0), dx, 1)

NG = V.get("night_gain", 0.75)
Image.fromarray(np.clip(prep(bg_png, "RGB").astype(float) * V.get("bg_gain", NG), 0, 255).astype(np.uint8)).save(out / "background.png")

# ---- held drawing: key magenta, ink / paint split, quantise
h = prep(held_png, "RGB").astype(np.int32)
NRNG = np.random.default_rng(V.get("noise_seed", 11))
def lowfreq(scale, amp=1.0):   # smooth noise field fixed to the held drawing
    n = ndimage.gaussian_filter(NRNG.normal(0, 1, (SH // 8, SW // 8)), scale / 8)
    n = n / (n.std() + 1e-9) * amp
    return np.asarray(Image.fromarray(n.astype(np.float32), mode="F").resize((SW, SH), Image.Resampling.BILINEAR))
if V.get("wobble_px", 0):   # a tracer's hand: the whole drawing drifts by a few px over long wavelengths
    wy, wx = lowfreq(V.get("wobble_scale", 220), V["wobble_px"]), lowfreq(V.get("wobble_scale", 220), V["wobble_px"])
    Y, X = np.mgrid[0:SH, 0:SW]
    h = h[np.clip(np.round(Y + wy).astype(int), 0, SH - 1), np.clip(np.round(X + wx).astype(int), 0, SW - 1)]
mag = (h[..., 0] - h[..., 1] > 60) & (h[..., 2] - h[..., 1] > 60)
cov = ndimage.binary_opening(~ndimage.binary_dilation(mag, iterations=2), iterations=2)
lab = rgb2lab(h[cov].astype(float) / 255)
dark = np.zeros(cov.shape, bool); dark[cov] = (lab[:, 0] < V.get("ink_L", 22)) & (np.hypot(lab[:, 1], lab[:, 2]) < 20)
thick = ndimage.binary_opening(dark, structure=ndimage.generate_binary_structure(2, 1), iterations=4)
ink = dark & ~thick
if V.get("ink_min_px", 0):   # retrace speckle read as ink dots: drop tiny ink islands (real lines are long)
    il, n = ndimage.label(ink, structure=np.ones((3, 3)))
    isz = np.bincount(il.ravel(), minlength=n + 1); isz[0] = 1 << 30
    ink &= isz[il] >= V["ink_min_px"]
if V.get("sil_px", 0):   # heavier outer silhouette line (brush/pen pressure), lighter inner lines
    sil = ink & ndimage.binary_dilation(~cov, iterations=8)
    ink |= ndimage.binary_dilation(sil, iterations=V["sil_px"]) & cov
if V.get("ink_dilate", 0):
    ink = ndimage.binary_dilation(ink, iterations=V["ink_dilate"]) & cov
sel = cov & ~ink
K = V.get("colours", 8)
sub = rgb2lab(h[sel].astype(float) / 255)
km = KMeans(n_clusters=K, n_init=4, random_state=0).fit(sub[np.random.default_rng(0).choice(len(sub), min(len(sub), 80000), replace=False)])
paint = np.zeros(cov.shape, np.uint8); paint[sel] = km.predict(sub) + 1
small = np.zeros(paint.shape, bool)
for i in range(1, K + 1):
    l, n = ndimage.label(paint == i); sz = np.bincount(l.ravel(), minlength=n + 1); sz[0] = 1 << 30; small |= sz[l] < V.get("speck_px", 40)
small &= paint > 0
iy, ix = ndimage.distance_transform_edt(small, return_indices=True)[1]; paint[small] = paint[iy[small], ix[small]]
base = {i: np.median(h[paint == i], axis=0) * NG for i in range(1, K + 1)}
# plates: connected paint areas bounded by lines (the airbrush stencil stops at their edges)
plates = np.zeros(paint.shape, np.int32); npl = 0
for i in range(1, K + 1):
    l, n = ndimage.label(paint == i); plates[l > 0] = l[l > 0] + npl; npl += n
pl_idx = np.arange(1, npl + 1)
_yy, _xx = np.mgrid[0:SH:4, 0:SW:4]
pl_cy = np.concatenate([[0], ndimage.mean(_yy, plates[::4, ::4], pl_idx)]); pl_cx = np.concatenate([[0], ndimage.mean(_xx, plates[::4, ::4], pl_idx)])
density = 1.0 + lowfreq(V.get("density_scale", 90), V.get("density_amp", 0.0))  # uneven airbrush density

# ---- tone mattes from the Blender rig (mattes mode); 0 = 影, 1 = normal, 2 = rim highlight
def rig(n):
    r = np.asarray(Image.open(bd / f"rig_{n}.png").convert("RGBA")).astype(float) / 255; v = r[..., 0] * r[..., 3]
    A = np.asarray(Image.open(bd / "held_flat.png").convert("RGBA"))[..., 3] > 128
    return v / np.percentile(v[(v > 0.02) & A], 95)
TONES = V.get("tones", "mattes")
if TONES == "mattes":
    top = prep_f(rig("top")); rim = prep_f(rig("rim"))
    def drawable(m, it):   # simplified, hard-edged shapes a painter would cut
        return ndimage.binary_opening(ndimage.binary_closing(m, iterations=it), iterations=it)
    kage = drawable((top <= V.get("kage_thr", 0.18)) & cov, 10)
    hil = drawable((rim > V.get("rim_thr", 0.35)) & cov, 6) & ~kage
    Image.fromarray((kage * 255).astype(np.uint8)).save(out / "matte_kage.png")
    Image.fromarray((hil * 255).astype(np.uint8)).save(out / "matte_rim.png")
else:
    kage = np.zeros(cov.shape, bool); hil = np.zeros(cov.shape, bool)

# ---- palette: id = i + K * (tone * NS + step), tone 0 normal / 1 影 / 2 rim, step 0..NS-1 of the eye's airbrush
NS = V.get("airbrush_steps", 10)
EYE = np.array(V.get("eye_rgb", [255, 96, 48]), float)
LUM = lambda c: float(np.dot(c, [0.2126, 0.7152, 0.0722])); LMAX = max(LUM(c) for c in base.values())
def tone_col(c, t):
    if t == 1: return c * V.get("kage_gain", 0.55)
    if t == 2: return np.clip(c * 1.1 + np.array(V.get("rim_add", [20, 32, 52])), 0, 255)
    return c
pal = {}
for i, c in base.items():
    for t in range(3):
        ct = tone_col(c, t); lit_c = EYE * 0.9 * (0.55 + 0.45 * LUM(c) / LMAX)
        for s in range(NS):
            a = (s / (NS - 1)) * V.get("airbrush_max", 0.9)
            pal[i + K * (t * NS + s)] = hexc(ct * (1 - a) + lit_c * a)
assert max(pal) < 256
pal_s = "\n".join(f'"{k}" = "{v}"' for k, v in sorted(pal.items()))

# ---- timeline: 10 hold / 38 sweep (19 drawings on 2s) / 10 hold / 38 back = 96
seq = [0] * 10 + [k for k in range(1, NK - 1) for _ in (0, 1)] + [NK - 1] * 10 + [k for k in range(NK - 2, 0, -1) for _ in (0, 1)]
NF = len(seq); assert NF == 96, NF
c0, c1 = V.get("glint_cos", [0.955, 0.99]); gfun = lambda cs: float(np.clip((cs - c0) / (c1 - c0), 0, 1)) ** 2

# jitter: new offsets whenever the platen lifts (eye drawing changes); levels independent
rng = np.random.default_rng(V.get("jitter_seed", 5)); J = V.get("jitter_px", 0)
lev_names = ["held", "kage", "rim", "eye"]
offs = {n: [] for n in lev_names}; cur = {n: (0, 0) for n in lev_names}
for f in range(NF):
    if f == 0 or seq[f] != seq[f - 1]:
        for n in lev_names:
            cur[n] = tuple(int(v) for v in np.round(rng.normal(0, J, 2))) if J else (0, 0)
    for n in lev_names:
        offs[n].append(cur[n])
# make the loop seamless: the last frames' offsets equal the first hold's
# (frames after the last swap continue into frame 0's hold)
last_swap = max(f for f in range(1, NF) if seq[f] != seq[f - 1])
for n in lev_names:
    for f in range(last_swap, NF):
        offs[n][f] = offs[n][0]

# crossing flash level by angle from the camera axis (symmetric entry/exit): theta* = parabola peak of cos_to_cam
_th = np.array([info["thetas"][t]["theta"] for t in tags]); _cs = np.array([info["thetas"][t]["cos_to_cam"] for t in tags])
_i = int(np.argmax(_cs)); _i = min(max(_i, 1), NK - 2)
_a, _b, _c = np.polyfit(_th[_i - 1:_i + 2], _cs[_i - 1:_i + 2], 2); TH_STAR = -_b / (2 * _a)
def wash_level(ti):
    if V.get("wash_deg"):
        dd = abs(ti["theta"] - TH_STAR); w = V["wash_deg"]
        return 1.0 if dd < w[0] else 0.5 if dd < w[1] else 0.0
    cs = ti["cos_to_cam"]; wc = V.get("wash_cos", [0.94, 0.98])
    return 1.0 if cs > wc[1] else 0.5 if cs > wc[0] else 0.0
print("theta*", round(float(TH_STAR), 2), "levels", [wash_level(info["thetas"][t]) for t in tags])
VAL = np.zeros(paint.shape, np.float32)
for i, c in base.items():
    VAL[paint == i] = LUM(c) / LMAX
# ---- per eye drawing assets
dcache = {}
def drawing(k):
    if k in dcache: return dcache[k]
    tag = tags[k]; ti = info["thetas"][tag]
    ef = prep(bd / f"{tag}_eye_flat.png"); ei = prep(bd / f"{tag}_eye_ink.png")
    ea = ef[..., 3] > 128; e_ink = ea & (ei[..., 0] < 128)
    co = prep(bd / f"{tag}_core.png"); core = (co[..., 0] > 128) & (co[..., 3] > 128)
    cl, n = ndimage.label(core)
    if n > 1: core = cl == 1 + int(np.argmax(ndimage.sum(core, cl, range(1, n + 1))))
    if V.get("core_rough", 0):   # a hand-cut aperture: slightly irregular edge
        rough = lowfreq(18, 1.0) > -0.3
        core = (core | (ndimage.binary_dilation(core, iterations=V["core_rough"]) & rough)) & ea
    li = np.asarray(Image.open(bd / f"{tag}_light.png").convert("RGBA")).astype(float) / 255
    li = prep_f(li[..., 0] * li[..., 3])
    s = np.clip((ndimage.gaussian_filter(li, 16) - V.get("ab_floor", 0.04)) / V.get("ab_range", 0.5), 0, 1) ** V.get("ab_gamma", 1.3)
    ys0, xs0 = np.nonzero(core); ecy, ecx = ys0.mean(), xs0.mean()
    wl = wash_level(ti)
    if V.get("stencil_thr") is not None:   # airbrush cut by a stencil: lit plates keep their spray, it stops at plate edges
        pm = np.concatenate([[0], ndimage.mean(li, plates, pl_idx)])
        keep = pm > V["stencil_thr"]
        if wl and V.get("wash_r", 0):   # crossing: the spray reaches the cheeks and brow around the eye
            near = (pl_cy - ecy) ** 2 + (pl_cx - ecx) ** 2 < V["wash_r"] ** 2
            keep |= near
        keep[0] = False
        st = keep[plates]
        if wl and V.get("wash_r", 0):
            Y, X = np.ogrid[:SH, :SW]
            rad = np.exp(-((Y - ecy) ** 2 + (X - ecx) ** 2) / (2 * (V["wash_r"] * 0.55) ** 2))
            if V.get("wash_plates"):   # flash shaped by plates: lit-facing plates take it fully, others weakly; 影 paint stays darker
                face = np.clip(pm / V.get("wash_face_ref", 0.25), 0, 1)
                fpx = (V.get("wash_floor", 0.3) + (1 - V.get("wash_floor", 0.3)) * face)[plates]
                rad = rad * fpx * (0.45 + 0.55 * VAL)
            s = np.maximum(s, wl * V.get("wash_amt", 0.9) * rad)
        s = s * st * density
        s = np.clip(s, 0, 1)
    step = np.round(s * (NS - 1)).astype(int)
    lit = s > V.get("super_thr", 0.25)
    dcache[k] = dict(ti=ti, ea=ea, e_ink=e_ink, core=core, step=step, lit=lit, wl=wl)
    return dcache[k]

epal = f'"1" = "{V.get("housing", "#3c4258")}"\n"2" = "{V.get("lens", "#ff6a30")}"'
head = open(Path(__file__).parent / "v6_head.toml").read().replace("@BIAS@", str(V.get("bias", -0.4)))
STAR = '[{ kind = "cross_screen", line_pitch_mm = %s, groove_width_um = %s, orientations_deg = [45.0, 135.0] }]' % (V.get("star_pitch_mm", 1.0), V.get("star_groove_um", 15.0))
written = {}
def save_once(name, arr, mode=None):
    if name not in written:
        (Image.fromarray(arr, mode=mode) if mode else Image.fromarray(arr)).save(out / name); written[name] = 1
frames = []
for f in range(NF):
    k = seq[f]; d = drawing(k); g = gfun(d["ti"]["cos_to_cam"])
    oh, ok_, orim, oe = offs["held"][f], offs["kage"][f], offs["rim"][f], offs["eye"][f]
    key = (k, oh, ok_, orim, oe)
    # paint ids on the held drawing: tone mattes (with their own jitter) + airbrushed eye light (follows the light)
    p = shift(paint.astype(np.int32), *oh); cv = shift(sel, *oh)
    t = np.zeros(p.shape, np.int32)
    t[shift(kage, *ok_) & cv] = 1; t[shift(hil, *orim) & cv] = 2
    pid = np.where(p > 0, p + K * (t * NS + d["step"]), 0)
    tag = f"k{k:02d}_h{oh[0]}{oh[1]}_m{ok_[0]}{ok_[1]}{orim[0]}{orim[1]}"
    save_once(f"held_paint_{tag}.png", pid.astype(np.uint8), "L")
    ink_rgba = np.zeros((SH, SW, 4), np.uint8); ink_rgba[shift(ink, *oh)] = (12, 10, 14, 255)
    save_once(f"held_ink_h{oh[0]}{oh[1]}.png", ink_rgba)
    etag = f"k{k:02d}_e{oe[0]}{oe[1]}"
    ep = np.zeros((SH, SW), np.uint8); ep[d["ea"] & ~d["e_ink"]] = 1; ep[d["core"] & ~d["e_ink"]] = 2
    ei_ = np.zeros((SH, SW, 4), np.uint8); ei_[d["e_ink"]] = (12, 10, 14, 255)
    save_once(f"eye_paint_{etag}.png", shift(ep, *oe), "L"); save_once(f"eye_ink_{etag}.png", shift(ei_, *oe))
    save_once(f"t_core_{etag}.png", (shift(d["core"], *oe) * 255).astype(np.uint8))
    save_once(f"t_lit_k{k:02d}.png", (d["lit"] * 255).astype(np.uint8))
    ys, xs = np.nonzero(d["core"]); r = V.get("pinhole_px", 6)
    Y, X = np.ogrid[:SH, :SW]; pin = (Y - ys.mean() - oe[0]) ** 2 + (X - xs.mean() - oe[1]) ** 2 <= r * r
    save_once(f"t_pin_{etag}.png", (pin * 255).astype(np.uint8))
    core_ratio = V.get("core_ratio", 8.0) * (1 + V.get("core_boost", 12.0) * g) * (V.get("hit_boost", 1.0) if d["wl"] >= 1.0 else 1.0)
    layers = ['[[layers]]\nkind = "background"\nname = "background"\nimage = "background.png"\n',
              f'[[layers]]\nkind = "cel"\nname = "held"\nink = "held_ink_h{oh[0]}{oh[1]}.png"\npaint_id = "held_paint_{tag}.png"\ngauge_mm = 0.125\n[layers.palette]\n{pal_s}\n',
              f'[[layers]]\nkind = "cel"\nname = "eye"\nink = "eye_ink_{etag}.png"\npaint_id = "eye_paint_{etag}.png"\ngauge_mm = 0.125\n[layers.palette]\n{epal}\n']
    tps = [f'[[t_passes]]\nname = "eye_core"\nmask = "t_core_{etag}.png"\ngel = {{ srgb = "{V.get("core_gel", "#ff5a28")}" }}\nexposure_ratio = {core_ratio:.2f}\ndefocus_frame = {V.get("core_defocus", 0.0012)}\n'
           f'[t_passes.diffusion]\nspread_frame = {V.get("core_spread", 0.0045) * (1 + V.get("spread_g", 1.0) * g):.5f}\ndistance_mm = 30.0\n',
           f'[[t_passes]]\nname = "light_super"\nmask = "t_lit_k{k:02d}.png"\ngel = {{ srgb = "{V.get("spill_gel", "#ff6a3a")}" }}\nexposure_ratio = {V.get("super_ratio", 0.3) * (1 + V.get("spill_boost", 2.0) * g):.3f}\ndefocus_frame = {V.get("super_defocus", 0.008)}\n']
    if g > 0 and V.get("glint", True):
        tps.append(f'[[t_passes]]\nname = "glint"\nmask = "t_pin_{etag}.png"\ngel = {{ srgb = "#fff2e0" }}\nexposure_ratio = {V.get("glint_ratio", 120000.0) * g:.1f}\ndefocus_frame = 0.0\nfront_filters = {STAR}\n')
    tt = head.replace("@SEED@", str(V.get("seed0", 2400) + f)).replace("@NAME@", f"monoeye6_f{f:02d}")
    (out / f"monoeye_f{f:02d}.toml").write_text(tt + "\n".join(layers) + "\n" + "\n".join(tps))
    frames.append({"f": f, "k": k, "g": round(g, 3), "offs": {n: offs[n][f] for n in lev_names}})
json.dump({"variant": V, "frames": frames, "files": len(written)}, open(out / "monoeye.json", "w"), indent=1, ensure_ascii=False)
print("frames", NF, "assets", len(written), "glint", [x["f"] for x in frames if x["g"] > 0])
