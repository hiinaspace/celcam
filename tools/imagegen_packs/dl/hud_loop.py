"""HUD dangerous-light loop from one generated frame + a real wireframe turntable. No cels: all glow is T-light.

usage: hud_loop.py <hud dir> <wire dir> <out shot dir> [frames=48]
- Glowing lines = pixels in the screen whose green excess is high (finished.png). The background (bezel + dark CRT
  glass) is finished.png with those lines inpainted by a normalized-convolution fill of the surrounding glass.
- T-light masks: static vector lines (frames, glyphs, graphs, radar ring) minus the centre panel's generated mech;
  the mech panel shows our turntable wireframe (12 drawings, each held 4 frames = one turn per 2 s); the radar gets
  a rotating sweep line (one turn per loop); the bezel lamps are their own passes; one glyph block blinks on 2s.
- Glow: the vector pass is overexposed (ratio 60) with a diffusion sheet, as a CRT shot on film blooms.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

hud, wire, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); NF = int(sys.argv[4]) if len(sys.argv) > 4 else 48
out.mkdir(parents=True, exist_ok=True)
SW, SH = 4096, 2986; cw = round(1024 * SW / SH); X0 = (1536 - cw) // 2
fin = np.asarray(Image.open(hud / "pack" / "finished.png").convert("RGB")).astype(float) / 255
r, g, b = fin[..., 0], fin[..., 1], fin[..., 2]
H, W = r.shape
yy, xx = np.mgrid[0:H, 0:W]
screen = (xx > 200) & (xx < 1340) & (yy > 120) & (yy < 900)
green = (g - np.maximum(r, b) > 0.18) & (g > 0.45)
lines = ndimage.binary_dilation(green & screen, iterations=1)
lamps = ((r > 0.75) & (g > 0.45) & (b < 0.45) | (g > 0.55) & (g - r > 0.2) & (g - b > 0.1)) & ~screen
lamps = ndimage.binary_opening(lamps, iterations=1)
lamp_lbl, nl = ndimage.label(lamps)
amber = np.zeros_like(lamps); grn = np.zeros_like(lamps)
for i in range(1, nl + 1):
    m = lamp_lbl == i
    if m.sum() < 30:
        continue
    (amber if r[m].mean() > g[m].mean() else grn)[m] = True
halo = (g - np.maximum(r, b) > 0.05) & screen  # the generated frame paints a soft glow around every line
hole = ndimage.binary_dilation(lines | halo, iterations=4) | ndimage.binary_dilation(amber | grn, iterations=6)
bg = fin.copy(); known = (~hole).astype(float)
for sig in (4, 12, 40):
    den = ndimage.gaussian_filter(known, sig); num = np.stack([ndimage.gaussian_filter(fin[..., c] * known, sig) for c in range(3)], -1)
    todo = hole & (den > 1e-3); bg[todo] = (num / np.maximum(den, 1e-6)[..., None])[todo]; hole &= ~todo
# centre panel: remove the generated mech (keep the grid floor below y=690 and the bracket frame)
panel = (xx > 540) & (xx < 1000) & (yy > 140) & (yy < 690)
feet = (xx > 600) & (xx < 940) & (yy >= 690) & (yy < 805)
static = lines & ~panel & ~feet
# floor grid: redraw procedurally (the generated mech's feet overlap it): rows at the generated row heights,
# rays from a vanishing point through the generated bottom-edge columns
gbox = (xx > 495) & (xx < 1025) & (yy >= 690) & (yy < 860)
static &= ~gbox
rowsum = (lines & gbox).sum(1); rows = [y for y in range(690, 860) if rowsum[y] > 0.6 * 530 and rowsum[y] >= rowsum[max(y - 1, 0)] and rowsum[y] >= rowsum[y + 1]]
gim = Image.new("L", (W, H), 0); gd = ImageDraw.Draw(gim); vp = (762.0, 560.0)
yb = max(rows) if rows else 850
for y in rows:
    gd.line([(500, y), (1020, y)], fill=255, width=2)
for xbot in np.linspace(505, 1015, 11):
    t0 = (min(rows) - vp[1]) / (yb - vp[1]) if rows else 0.5
    gd.line([(vp[0] + (xbot - vp[0]) * t0, min(rows) if rows else 700), (xbot, yb)], fill=255, width=2)
static |= np.asarray(gim) > 127
# radar
rc = np.array([1168.0, 289.0]); rr = 112.0
sweep_region = ((xx - rc[0]) ** 2 + (yy - rc[1]) ** 2 < (rr - 4) ** 2)
static &= ~(sweep_region & ndimage.binary_dilation(green & (g > 0.6), iterations=0) & ((xx - rc[0]) ** 2 + (yy - rc[1]) ** 2 > 16 ** 2) & ~((np.abs(xx - rc[0]) < 3) | (np.abs(yy - rc[1]) < 3)))
blink = (xx > 250) & (xx < 440) & (yy > 750) & (yy < 840)
def to_shot(a, mode="L"):
    im = Image.fromarray((a * 255).astype(np.uint8) if a.dtype == bool else (np.clip(a, 0, 1) * 255).astype(np.uint8), mode)
    return im.crop((X0, 0, X0 + cw, 1024)).resize((SW, SH), Image.Resampling.NEAREST if mode == "L" else Image.Resampling.LANCZOS)
to_shot(bg, "RGB").save(out / "background.png")
to_shot(amber).save(out / "t_lamp_amber.png"); to_shot(grn).save(out / "t_lamp_green.png")
wires = [np.asarray(Image.open(wire / f"wire_{k:02d}.png").convert("L")) > 127 for k in range(12)]
ys, xs = np.nonzero(np.any(wires, axis=0)); wy0, wy1, wx0, wx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
ty0, ty1 = 190, 760; th = ty1 - ty0; tw = int(round((wx1 - wx0) * th / (wy1 - wy0))); tx0 = 770 - tw // 2
head = '''# HUD dangerous-light loop: generated CRT frame split into bg + T-light; real mech wireframe turntable; radar sweep.
[shot]
name = "hud_fNN"
description = "Imagegen HUD + procedural T-light loop (wireframe turntable, radar sweep)."
asset_root = "."
seed = SEED
[film]
format = "academy_35"
grain = true
halation = true
[stock]
id = "kodak_vision3_500t"
stand_in_for = "period EI 100T tungsten negative"
[lens]
f_number = 5.6
focus_layer = "background"
focus_offset_mm = 0.0
[stand]
field_width_mm = 304.8
exposure_bias_stops = 0.0
[stand.lamps]
temperature_k = 3200.0
angle_deg = 35.0
height_m = 1.2
[stand.platen]
ior = 1.52
thickness_mm = 6.0
gap_mm = 0.2

[[layers]]
kind = "background"
name = "background"
image = "background.png"
'''
def tp(name, mask, gel, ratio, defocus=0.0, diffusion=None):
    s = f'\n[[t_passes]]\nname = "{name}"\nmask = "{mask}"\ngel = {{ srgb = "{gel}" }}\nexposure_ratio = {ratio}\ndefocus_frame = {defocus}\n'
    if diffusion:
        s += f"[t_passes.diffusion]\nspread_frame = {diffusion}\ndistance_mm = 30.0\n"
    return s
for f in range(NF):
    k = (f // 4) % 12
    vec = static.copy()
    wim = Image.fromarray((wires[k][wy0:wy1, wx0:wx1] * 255).astype(np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
    wa = np.asarray(wim) > 90
    wire_m = np.zeros_like(vec); wire_m[ty0:ty1, tx0:tx0 + tw] = wa  # own pass: dense lines need less exposure
    ang = 2 * np.pi * f / NF
    im = Image.fromarray((vec * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for da, wdt in ((0.0, 4), (-0.06, 2), (-0.12, 1)):  # sweep line with a short painted trail
        e = rc + rr * 0.97 * np.array([np.cos(ang + da), np.sin(ang + da)])
        d.line([tuple(rc), tuple(e)], fill=255, width=wdt)
    vec = np.asarray(im) > 127
    if (f // 2) % 4 == 3:
        vec = vec & ~blink
    to_shot(vec).save(out / f"t_vector_f{f:02d}.png"); to_shot(wire_m).save(out / f"t_wire_f{f:02d}.png")
    toml = head.replace("hud_fNN", f"hud_f{f:02d}").replace("SEED", str(2000 + f))
    toml += tp("vector", f"t_vector_f{f:02d}.png", "#70ffc8", 60.0, 0.0008, 0.0015)
    toml += tp("wire", f"t_wire_f{f:02d}.png", "#70ffc8", 12.0, 0.0004, 0.0006)
    toml += tp("lamp_amber", "t_lamp_amber.png", "#ffa040", 30.0, 0.002)
    toml += tp("lamp_green", "t_lamp_green.png", "#60ff90", 30.0, 0.002)
    (out / f"hud_f{f:02d}.toml").write_text(toml)
json.dump({"frames": NF, "wire_drawings": 12, "hold": 4, "radar_turn_frames": NF, "lines_px": int(lines.sum()), "lamps": [int(amber.sum()), int(grn.sum())]},
          open(out / "hud_loop.json", "w"), indent=1)
Image.fromarray((np.clip(bg, 0, 1) * 255).astype(np.uint8)).save(out / "_bg_preview.png")
print("ok", NF, "frames; lamps amber/green px", int(amber.sum()), int(grn.sum()))
