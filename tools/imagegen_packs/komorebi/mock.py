"""Quick 2D mockups of komorebi shadow-motion techniques (no rendering): darken the unshadowed pass-A print through
a moving shadow mask, the way the double exposure would (shadowed areas keep ~40% of the light, in linear).

usage: mock.py <A_print.png> <cel_shadow.png> <out dir>
T1 slide      the whole shadow cel slides on its own pegbar (shot on 1s, eased back and forth)
T2 parallax   clusters split across two shadow cels at different heights, sliding by different amounts/phase (on 2s)
T3 clusters   each leaf cluster shifts rigidly on its own (as if redrawn per drawing), no warping (on 3s)
T4 flicker    shadow held still; individual sun patches brighten and dim (light-adding pass), on 2s
T5 = T2 + T4
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

A = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(float) / 255
H, W = A.shape[:2]; out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
lin = np.where(A <= 0.04045, A / 12.92, ((A + 0.055) / 1.055) ** 2.4)
cw = round(1024 * 4096 / 2986); X0 = (1536 - cw) // 2
sh = np.asarray(Image.open(sys.argv[2]).convert("RGBA"))[..., 3] > 127
sh = np.asarray(Image.fromarray(sh.astype(np.uint8) * 255).crop((X0, 0, X0 + cw, 1024)).resize((W, H), Image.Resampling.NEAREST)) > 127
lbl, n = ndimage.label(sh); rng = np.random.default_rng(5)
hull = ndimage.binary_closing(sh, iterations=12) | sh
plbl, pn = ndimage.label(hull & ~sh)  # sun patches = gaps inside the shadow's extent
NF = 48; K = 0.4  # shadow keeps 40% of the light
def shift(m, dx, dy):
    return ndimage.shift(m.astype(float), (dy, dx), order=1, mode="constant") > 0.5
def frame(mask, patch_gain=None):
    soft = ndimage.gaussian_filter(mask.astype(float), 1.0)  # slight penumbra from the cel's height
    f = 1 - (1 - K) * soft
    if patch_gain is not None:
        f = f * patch_gain
    img = lin * f[..., None]
    return Image.fromarray((np.clip(np.where(img <= 0.0031308, img * 12.92, 1.055 * np.clip(img, 0, None) ** (1 / 2.4) - 0.055), 0, 1) * 255).astype(np.uint8))
sets = rng.random(n + 1) < 0.5
phase = rng.uniform(0, 2 * np.pi, n + 1); amp = rng.uniform(1.5, 4.0, n + 1)
pphase = rng.uniform(0, 2 * np.pi, pn + 1)
def T(name, f):
    t = 2 * np.pi * f / NF
    if name == "T1":
        return frame(shift(sh, 6 * np.sin(t), 2.5 * np.sin(2 * t)))
    if name in ("T2", "T5"):
        d = (f // 2) * 2; td = 2 * np.pi * d / NF
        a = np.isin(lbl, np.nonzero(sets)[0]) & sh; b = sh & ~a
        m = shift(a, 5 * np.sin(td), 2 * np.sin(td)) | shift(b, -3 * np.sin(td + 1.2), 1.5 * np.sin(td + 1.2))
        gain = None
        if name == "T5":
            g = 1 + 0.35 * np.clip(np.sin(pphase * 3 + 2 * td * np.array([1, 2, 3])[np.arange(pn + 1) % 3]), 0, 1); g[0] = 1.0
            gain = g[plbl]
        return frame(m, gain)
    if name == "T3":
        d = (f // 3) * 3; td = 2 * np.pi * d / NF
        m = np.zeros_like(sh)
        for i in range(1, n + 1):
            comp = lbl == i
            if comp.sum() < 4:
                m |= comp; continue
            dx = amp[i] * np.sin(td + phase[i]); dy = 0.5 * amp[i] * np.sin(2 * td + phase[i])
            ys, xs = np.nonzero(comp); ys = np.clip(np.round(ys + dy).astype(int), 0, H - 1); xs = np.clip(np.round(xs + dx).astype(int), 0, W - 1)
            m[ys, xs] = True
        return frame(m)
    if name == "T4":
        d = (f // 2) * 2; td = 2 * np.pi * d / NF
        g = 1 + 0.35 * np.clip(np.sin(pphase + 2 * td * (1 + (np.arange(pn + 1) % 3))), 0, 1); g[0] = 1.0
        return frame(sh, g[plbl])
for name in (__import__("os").environ.get("MOCK_ONLY") and () or ("T1", "T2", "T3", "T4", "T5")):
    frames = [T(name, f).resize((800, round(800 * H / W)), Image.Resampling.LANCZOS) for f in range(NF)]
    frames[0].save(out / f"{name}.webp", save_all=True, append_images=frames[1:], duration=42, loop=0, quality=72, method=4)
    print(name, (out / f"{name}.webp").stat().st_size // 1024, "KB")


# --- T6/T7: the shadow cel plus a mirrored copy on a second level, each swaying slowly and out of phase (on 2s);
# each layer passes 55% of the light, so overlaps go darker (~30%). T6 adds the patch flicker (light-adding pass on
# the gaps of BOTH layers), T7 is the pair alone.
mir = sh[:, ::-1]
def two_layer(f, flicker):
    d = (f // 2) * 2; td = 2 * np.pi * d / NF
    a = shift(sh, 3.0 * np.sin(td), 1.2 * np.sin(td + 0.7))
    b = shift(mir, -2.2 * np.sin(td + 2.1), 1.5 * np.sin(2 * td + 0.3))
    fa = 1 - 0.45 * ndimage.gaussian_filter(a.astype(float), 1.0)
    fb = 1 - 0.45 * ndimage.gaussian_filter(b.astype(float), 1.4)
    f_all = fa * fb
    if flicker:
        gaps = ~(a | b) & ndimage.binary_dilation(sh | mir, iterations=6)
        gl, gn = ndimage.label(gaps); gph = np.random.default_rng(9).uniform(0, 2 * np.pi, gn + 1)
        rate = 2 + (np.arange(gn + 1) % 4)
        g = 1 + 0.35 * np.clip(np.sin(gph + rate * td), 0, 1); g[0] = 1.0
        f_all = f_all * g[gl]
    img = lin * f_all[..., None]
    return Image.fromarray((np.clip(np.where(img <= 0.0031308, img * 12.92, 1.055 * np.clip(img, 0, None) ** (1 / 2.4) - 0.055), 0, 1) * 255).astype(np.uint8))
for name, fl in (("T6", True), ("T7", False)):
    frames = [two_layer(f, fl).resize((800, round(800 * H / W)), Image.Resampling.LANCZOS) for f in range(NF)]
    frames[0].save(out / f"{name}.webp", save_all=True, append_images=frames[1:], duration=42, loop=0, quality=72, method=4)
    print(name, (out / f"{name}.webp").stat().st_size // 1024, "KB")
