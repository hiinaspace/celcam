"""Turn an imagegen sprite sheet into a looping preview (animated webp) and a contact strip.

usage: cycle_preview.py SHEET COLS ROWS OUT_STEM [--bg IMG] [--ref-cel CEL] [--under CEL ...] [--over CEL ...]
                        [--fps 12] [--width 800] [--pingpong] [--no-key] [--full]
- Panels are keyed off flat magenta (r-g>30 & b-g>30, +1 px despill).
- --ref-cel: register the union bbox of all keyed panels to that cel's alpha bbox (sheet panels that hold
  the whole framing scaled down); the cel itself is then NOT drawn. Without it, each panel is centred on
  the background at a size that fills ~80% of the frame height.
- --full: each panel is the whole frame (stretched to the background's size).
- --under/--over: static cels drawn below/above the animated layer (RGBA, full frame).
Writes OUT_STEM.webp (animated, loops forever), OUT_STEM_strip.webp (all drawings side by side) and
OUT_STEM.json (registration, panel count, key coverage per panel).
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

a = sys.argv[1:]
def opt(name, default=None, many=False):
    vals = [a[i + 1] for i, x in enumerate(a) if x == name]
    return vals if many else (vals[-1] if vals else default)
sheet, cols, rows, stem = a[0], int(a[1]), int(a[2]), Path(a[3])
fps = float(opt("--fps", 12)); width = int(opt("--width", 800)); pingpong = "--pingpong" in a; nokey = "--no-key" in a
S = np.asarray(Image.open(sheet).convert("RGB")).astype(np.int32); H, W = S.shape[:2]; ph, pw = H // rows, W // cols
panels = []
for k in range(cols * rows):
    p = S[(k // cols) * ph:(k // cols + 1) * ph, (k % cols) * pw:(k % cols + 1) * pw]
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    alpha = np.ones(p.shape[:2], bool) if nokey else ~ndimage.binary_dilation((r - g > 30) & (b - g > 30))
    alpha[:2] = alpha[-2:] = False; alpha[:, :2] = alpha[:, -2:] = False
    panels.append(np.dstack([p.astype(np.uint8), (alpha * 255).astype(np.uint8)]))
bgp = opt("--bg")
base = Image.open(bgp).convert("RGBA") if bgp else Image.new("RGBA", (1536, 1024), (200, 200, 205, 255))
FW, FH = base.size
under = [Image.open(c).convert("RGBA").resize((FW, FH)) for c in opt("--under", many=True)]
over = [Image.open(c).convert("RGBA").resize((FW, FH)) for c in opt("--over", many=True)]
ref = opt("--ref-cel"); info = {"sheet": sheet, "grid": [cols, rows], "panel_px": [pw, ph],
                                "coverage": [round(float((p[..., 3] > 0).mean()), 4) for p in panels]}
union = np.any([p[..., 3] > 0 for p in panels], axis=0); ys, xs = np.nonzero(union)
uy0, uy1, ux0, ux1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
if "--full" in a:
    uy0, uy1, ux0, ux1 = 0, ph, 0, pw; ty0, ty1, tx0, tx1 = 0, FH, 0, FW
elif ref:
    ra = np.asarray(Image.open(ref).convert("RGBA").resize((FW, FH)))[..., 3] > 127
    ys, xs = np.nonzero(ra); ty0, ty1, tx0, tx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
else:
    s = 0.8 * FH / (uy1 - uy0); h, w = round((uy1 - uy0) * s), round((ux1 - ux0) * s)
    ty0, tx0 = (FH - h) // 2, (FW - w) // 2; ty1, tx1 = ty0 + h, tx0 + w
info["registration"] = {"panel_union_bbox": [int(ux0), int(uy0), int(ux1), int(uy1)], "target_bbox": [int(tx0), int(ty0), int(tx1), int(ty1)]}
frames = []
for p in panels:
    im = Image.fromarray(p[uy0:uy1, ux0:ux1], "RGBA").resize((tx1 - tx0, ty1 - ty0), Image.Resampling.LANCZOS)
    layer = Image.new("RGBA", (FW, FH), (0, 0, 0, 0)); layer.paste(im, (tx0, ty0))
    f = base.copy()
    for c in under: f.alpha_composite(c)
    f.alpha_composite(layer)
    for c in over: f.alpha_composite(c)
    frames.append(f.convert("RGB").resize((width, round(width * FH / FW)), Image.Resampling.LANCZOS))
seq = frames + (frames[-2:0:-1] if pingpong else [])
stem.parent.mkdir(parents=True, exist_ok=True)
seq[0].save(stem.with_suffix(".webp"), save_all=True, append_images=seq[1:], duration=round(1000 / fps), loop=0, quality=70, method=6)
tw = 1600 // len(frames); th = round(tw * FH / FW)
strip = Image.new("RGB", (tw * len(frames), th))
for i, f in enumerate(frames):
    strip.paste(f.resize((tw, th), Image.Resampling.LANCZOS), (i * tw, 0))
strip.save(stem.parent / (stem.name + "_strip.webp"), quality=82)
info.update({"frames": len(seq), "fps": fps, "pingpong": pingpong, "bytes": stem.with_suffix(".webp").stat().st_size})
json.dump(info, open(stem.with_suffix(".json"), "w"), indent=1)
print(stem.name, info["frames"], "frames", info["bytes"] // 1024, "KB", "coverage", info["coverage"])
