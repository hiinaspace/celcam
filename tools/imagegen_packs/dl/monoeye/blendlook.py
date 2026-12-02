"""Blender-only cel previews (no film chain) for choosing lighting rig x thrown-light style x sweep speed.

Tones on the held drawing come from the light-rig passes (each light rendered alone on white), quantised into cel
tone levels; the eye's thrown light from the per-drawing light pass, painted three ways:
  plate     each painted area (paint colour x tone, bounded by lines) lit whole or not  (round C)
  graded    pixelwise bands, smoothed into drawn shapes (色トレス boundaries inside a plate)
  airbrush  continuous falloff (ブラシ on the cel)
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("r2")
X0, CW = 65, 1405
def L(n):
    a = np.asarray(Image.open(D / n).convert("RGBA")).astype(float) / 255
    return a[:, X0:X0 + CW]
info = json.loads((D / "info.json").read_text())
TAGS = sorted(info["thetas"], key=lambda t: info["thetas"][t]["theta"])
hf, hi = L("held_flat.png"), L("held_ink.png"); bf = L("bg_flat.png")
A = hf[..., 3] > 0.5; INK = (hi[..., 0] < 0.5) & (hi[..., 3] > 0.5)
def rig(name, bg=False):
    r = L(f"{'rigbg' if bg else 'rig'}_{name}.png"); v = r[..., 0] * r[..., 3]
    ref = np.percentile(v[(v > 0.02) & (A if not bg else True)], 95) if (v > 0.02).any() else 1
    return np.clip(v / max(ref, 1e-6), 0, 1.5)
R = {n: rig(n) for n in ("top", "rembrandt", "rim", "fill")}
RB = {n: rig(n, True) for n in ("top", "rembrandt", "rim", "fill")}
NIGHT = np.array([0.42, 0.47, 0.70])
EYE = np.array([1.0, 0.38, 0.18])

# tone level per pixel: 0 = 2影, 1 = 影, 2 = normal, 3 = highlight
def tones(kind, R):
    t = np.zeros(R["top"].shape, int)
    if kind == "top2":            # current: one top key, normal / 影
        t[:] = 1; t[R["top"] > 0.18] = 2
    elif kind == "rembrandt3":    # hard side key from camera-left: normal / 影 / 2影 (form turns into deep shadow)
        k = R["rembrandt"]; t[:] = 0; t[k > 0.15] = 1; t[k > 0.55] = 2
    elif kind == "top2_rim":      # top key normal / 影 + cold back-rim highlight on the edges
        t[:] = 1; t[R["top"] > 0.18] = 2; t[R["rim"] > 0.35] = 3
    elif kind == "key_fill4":     # side key + cold front fill: 2影 / 影 / normal / highlight
        v = R["rembrandt"] + 0.35 * R["fill"]; t[:] = 0; t[v > 0.2] = 1; t[v > 0.55] = 2; t[v > 1.0] = 3
    return t
TONE_GAIN = np.array([0.22, 0.42, 0.72, 1.0])
def tone_rgb(base, t):
    c = base * NIGHT * TONE_GAIN[t][..., None]
    hl = t == 3
    c[hl] = np.clip(base[hl] * NIGHT * 1.05 + np.array([0.08, 0.12, 0.2]), 0, 1)
    return c

def regions(lbl):
    """connected areas of equal label, split by ink lines"""
    out = np.zeros(lbl.shape, int); n0 = 0
    for v in np.unique(lbl[lbl >= 0]):
        l, n = ndimage.label((lbl == v) & ~INK)
        out[l > 0] = l[l > 0] + n0; n0 += n
    return out, n0

def frame(k, lighting, spill, glow=1.0):
    tag = TAGS[k]; ti = info["thetas"][tag]
    base = hf[..., :3]
    t = tones(lighting, R)
    col = tone_rgb(base, t)
    img = np.zeros(col.shape) + [0.02, 0.02, 0.035]
    tb = tones(lighting, RB); bgc = tone_rgb(bf[..., :3], tb) * 0.75
    img = np.where(bf[..., 3:] > 0.5, bgc, img)
    img = np.where(A[..., None], col, img)
    li = L(f"{tag}_light.png"); li = li[..., 0] * li[..., 3]; li = ndimage.gaussian_filter(li, 2)
    val = np.clip(base @ [0.2126, 0.7152, 0.0722] / 0.6, 0, 1)
    lit_c = lambda s: EYE[None, None] * s * (0.55 + 0.45 * val[..., None])
    if spill == "airbrush":
        s = np.clip((ndimage.gaussian_filter(li, 6) - 0.04) / 0.5, 0, 1) ** 0.8
        s = (s * A)[..., None]
        img = img * (1 - 0.85 * s) + lit_c(0.9) * s
    else:
        if spill == "plate":
            pl = (base * 15).astype(int); key = pl[..., 0] * 400 + pl[..., 1] * 20 + pl[..., 2] + 10000 * t
            key[~A] = -1
            rg, n = regions(key)
            m = ndimage.mean(li, rg, np.arange(1, n + 1)); m = np.concatenate([[0], m])
            band = np.digitize(m[rg], [0.12, 0.38])
        else:  # graded: pixel bands, closed/opened into drawable shapes
            g = ndimage.gaussian_filter(li, 5)
            band = np.zeros(li.shape, int)
            for lev, thr in ((1, 0.08), (2, 0.3), (3, 0.6)):
                m = ndimage.binary_opening(ndimage.binary_closing(g > thr, iterations=4), iterations=4)
                band[m] = lev
        band[~A] = 0
        S = np.array([0, 0.5, 0.75, 1.0])
        for lev in (1, 2, 3):
            m = band == lev
            img[m] = lit_c(S[lev])[m]
    img[INK & A] = [0.03, 0.03, 0.05]
    # eye cel + core
    ef, ei, co = L(f"{tag}_eye_flat.png"), L(f"{tag}_eye_ink.png"), L(f"{tag}_core.png")
    ea = ef[..., 3] > 0.5
    img[ea] = ef[..., :3][ea] * NIGHT * 0.8
    img[ea & (ei[..., 0] < 0.5)] = [0.03, 0.03, 0.05]
    core = (co[..., 0] > 0.5) & (co[..., 3] > 0.5)
    img[core] = [1.0, 0.75, 0.55]
    # quick glow stand-in for the T-light pass (the cel renderer does this physically)
    c = float(np.clip((ti["cos_to_cam"] - 0.9) / 0.085, 0, 1))
    gl = ndimage.gaussian_filter(core.astype(float), 10) * 1.6 + ndimage.gaussian_filter(core.astype(float), 40) * (1.5 + 6 * c ** 2)
    img = img + gl[..., None] * np.array([1.0, 0.45, 0.2]) * glow
    if c > 0.8:   # star stand-in
        ys, xs = np.nonzero(core); cy, cx = ys.mean(), xs.mean(); Ln = int(120 * c)
        for d in (1, -1):
            for i in range(-Ln, Ln):
                for yy, xx in ((cy + i, cx + d * i),):
                    if 0 <= yy < img.shape[0] and 0 <= xx < img.shape[1]:
                        img[int(yy), int(xx)] += (1 - abs(i) / Ln) * 0.9
    return np.clip(img, 0, 1)

def save(a, p, w=None):
    im = Image.fromarray((a * 255).astype(np.uint8))
    if w: im = im.resize((w, round(im.height * w / im.width)), Image.Resampling.LANCZOS)
    im.save(p)

if __name__ == "__main__":
    mode = sys.argv[2]
    out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    LIGHT = ["top2", "rembrandt3", "top2_rim", "key_fill4"]; SPILL = ["plate", "graded", "airbrush"]
    if mode == "grid":
        k = int(sys.argv[4]); W = 560
        tiles = [[np.asarray(Image.fromarray((frame(k, l, s) * 255).astype(np.uint8)).resize((W, round(1024 * W / CW)))) for s in SPILL] for l in LIGHT]
        G = np.concatenate([np.concatenate(r, 1) for r in tiles], 0)
        Image.fromarray(G).save(out / f"grid_k{k:02d}.png")
    elif mode == "loop":
        light, spill, nf = sys.argv[4], sys.argv[5], int(sys.argv[6])
        if nf == 48:   # 11 drawings (every 2nd of the 21) on 2s: 6 hold / 18 / 6 / 18 (round C timing)
            ks = [0] * 6 + [2 * k for k in range(1, 10) for _ in (0, 1)] + [20] * 6 + [2 * k for k in range(9, 0, -1) for _ in (0, 1)]
        else:          # 96: all 21 drawings on 2s, half speed, holds 12 frames
            ks = [0] * 10 + [k for k in range(1, 20) for _ in (0, 1)] + [20] * 10 + [k for k in range(19, 0, -1) for _ in (0, 1)]
            assert len(ks) == 96
        cache = {}
        d = out / f"loop_{light}_{spill}_{nf}"; d.mkdir(exist_ok=True)
        for f, k in enumerate(ks):
            if k not in cache:
                cache[k] = frame(k, light, spill)
            save(cache[k], d / f"f{f:03d}.png", 702)
        print(d, len(ks))
