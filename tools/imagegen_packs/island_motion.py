"""Animate island_house: surf cel cycling through the imagegen sprite sheet, sun glints scintillating.

usage: island_motion.py <island_house dir> <out shot dir> [n_drawings]
Surf: surf_sheet.png (3x2 panels, magenta key) is keyed, registered to cel_surf.png by the panels'
union bounding box (so the lapping motion between panels is kept), converted with to_shot per panel,
and held 2 drawings each (6 panels = 12 drawings = 1 s on 2s at 24 fps).
Glints: fixed support (the pack's tlight dots), each point's radiance follows
clip((sin(phase + rate*2*pi*d/N) + 0.35)/1.35)^1.4 with integer rates, so the clip loops exactly
(the phase-21 scintillation law). Radiance is binned into three T-passes (lo/mid/hi exposure
ratio); 8% of points are hot (x3). Anime is shot one still exposure per frame: no motion blur.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

src = Path(sys.argv[1]); out = Path(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 48
out.mkdir(parents=True, exist_ok=True); pack = src / "pack"; shot = src / "shot"; tools = Path(__file__).parent
rng = np.random.default_rng(11)

# ---- surf panels -> registered RGBA cels at pack resolution
sheet = np.asarray(Image.open(pack / "surf_sheet.png").convert("RGB")).astype(np.int32)
Hs, Ws = sheet.shape[:2]; ph, pw = Hs // 2, Ws // 3
panels, alphas = [], []
for k in range(6):
    p = sheet[(k // 3) * ph:(k // 3 + 1) * ph, (k % 3) * pw:(k % 3 + 1) * pw]
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    key = ndimage.binary_dilation((r - g > 30) & (b - g > 30))  # magenta, its anti-aliased spill, one px despill
    a = ndimage.binary_opening(~key, iterations=1)
    a[:3] = a[-3:] = False; a[:, :3] = a[:, -3:] = False
    panels.append(p); alphas.append(a)
union = np.any(alphas, axis=0); ys, xs = np.nonzero(union)
py0, py1, px0, px1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
tgt = np.asarray(Image.open(pack / "cel_surf.png").convert("RGBA"))[..., 3] > 127
ys, xs = np.nonzero(tgt); ty0, ty1, tx0, tx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
reg = {"panel_union_bbox": [int(px0), int(py0), int(px1), int(py1)], "target_bbox": [int(tx0), int(ty0), int(tx1), int(ty1)]}
PH, PW = tgt.shape
for k, (p, a) in enumerate(zip(panels, alphas)):
    rgba = np.dstack([p.clip(0, 255).astype(np.uint8), (a * 255).astype(np.uint8)])[py0:py1, px0:px1]
    im = Image.fromarray(rgba, "RGBA").resize((tx1 - tx0, ty1 - ty0), Image.Resampling.NEAREST)
    canvas = Image.new("RGBA", (PW, PH), (0, 0, 0, 0)); canvas.paste(im, (tx0, ty0))
    vd = src.parent / f"_island_surf{k}"; (vd / "pack").mkdir(parents=True, exist_ok=True)
    for f in pack.iterdir():
        dst = vd / "pack" / f.name
        if f.name == "cel_surf.png":
            continue
        if not dst.exists():
            dst.symlink_to(f.resolve())
    canvas.save(vd / "pack" / "cel_surf.png")
    subprocess.run([sys.executable, str(tools / "to_shot.py"), str(vd)], check=True, capture_output=True)
    for nm in ("surf_ink", "surf_paint"):
        shutil.copy(vd / "shot" / f"{nm}.png", out / f"{nm}_s{k}.png")
    toml_k = (vd / "shot" / "island_house.toml").read_text()
    m = re.search(r'name = "surf"\n.*?\[layers\.palette\]\n(.*?)\n\n', toml_k, re.S)
    reg[f"palette_s{k}"] = m.group(1)
    canvas.convert("RGBA").save(out / f"surf_cel_s{k}_preview.png")

# ---- static assets
for f in shot.iterdir():
    if f.suffix == ".png" and not f.name.startswith(("t_", "surf_")):
        shutil.copy(f, out / f.name)

# ---- glints
m = np.asarray(Image.open(shot / "t_sun_glints.png")) > 127
lbl0, n = ndimage.label(m)
# Sun glints are near-point sources: shrink each painted dot to a small disc at its centroid
# (r = max(1.5, 0.45*r_eq) shot px; hot points 0.6*r_eq) and raise the exposure ratios to suit.
cy, cx = np.array(ndimage.center_of_mass(m, lbl0, range(1, n + 1))).T
req = np.sqrt(np.bincount(lbl0.ravel())[1:] / np.pi)
yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]; lbl = np.zeros_like(lbl0)
phase = rng.uniform(0, 2 * np.pi, n); rate = rng.choice([-4, -3, -2, 2, 3, 4, 6], n)
hot = rng.random(n) < 0.08
for i in range(n):
    r = max(1.5, (0.6 if hot[i] else 0.45) * req[i]); y0, y1 = int(cy[i] - r - 1), int(cy[i] + r + 2); x0, x1 = int(cx[i] - r - 1), int(cx[i] + r + 2)
    disc = (yy[y0:y1, x0:x1] - cy[i]) ** 2 + (xx[y0:y1, x0:x1] - cx[i]) ** 2 <= r * r
    lbl[y0:y1, x0:x1][disc] = i + 1
bins = {"glint_lo": (0.0, 0.45, 12.0), "glint_mid": (0.45, 1.2, 40.0), "glint_hi": (1.2, 99.0, 120.0)}
toml_src = (shot / "island_house.toml").read_text()
tp = re.search(r'\[\[t_passes\]\]\nname = "sun_glints".*?(?=\n\[\[|\Z)', toml_src, re.S).group(0)
counts = []
for d in range(N):
    f = np.clip((np.sin(phase + rate * 2 * np.pi * d / N) + 0.35) / 1.35, 0, 1) ** 1.4
    v = f * np.where(hot, 3.0, 1.0); on = f > 0.12
    c = {}
    blocks = []
    for nm, (lo, hi, ratio) in bins.items():
        sel = np.nonzero(on & (v >= lo) & (v < hi))[0] + 1; c[nm] = len(sel)
        Image.fromarray((np.isin(lbl, sel) * 255).astype(np.uint8)).save(out / f"t_{nm}_d{d:02d}.png")
        b = tp.replace('name = "sun_glints"', f'name = "{nm}"').replace('mask = "t_sun_glints.png"', f'mask = "t_{nm}_d{d:02d}.png"')
        blocks.append(re.sub(r"exposure_ratio = [\d.]+", f"exposure_ratio = {ratio}", b))
    counts.append(c)
    s = d // 2 % 6
    t = toml_src.replace(tp, "\n\n".join(blocks))
    t = t.replace('ink = "surf_ink.png"', f'ink = "surf_ink_s{s}.png"').replace('paint_id = "surf_paint.png"', f'paint_id = "surf_paint_s{s}.png"')
    t = re.sub(r'(name = "surf"\n.*?\[layers\.palette\]\n)(.*?)(\n\n)', lambda mt: mt.group(1) + reg[f"palette_s{s}"] + mt.group(3), t, count=1, flags=re.S)
    t = t.replace('name = "island_house"', 'name = "island_motion"', 1)
    (out / f"island_motion_d{d:02d}.toml").write_text(t)
json.dump({"drawings": N, "fps": 24, "on": 2, "surf_hold_drawings": 2, "glints": int(n), "hot": int(hot.sum()),
           "bins": bins, "counts": counts, "registration": {k: v for k, v in reg.items() if not k.startswith("palette")}},
          open(out / "motion.json", "w"), indent=1)
print("glints", n, "hot", int(hot.sum()), "drawings", N, "counts d0", counts[0])
