"""Dappled sunlight (木漏れ日) on the girl: 48-frame loop, built the way the stand did it.

usage: komorebi_loop.py <komorebi dir> <out shot dir>
Pass A (per frame): background + girl cel + foreground leaves (raised multiplane level, defocused by the lens),
  T-light: stream glints (pinhole/stroke mask modulated by a すだれ blind pulled across the light box) and sun pinholes
  through the leaves (cross screen).
Pass B (per shadow drawing): the same stand with the black dappled-shadow cel on its own level over the girl.
The driver mixes the main exposures as ダブラシ / 半露光: main = (1-w) A + w B (w ~0.55), so shadowed areas get
~45% exposure and keep their colour (アニメーション撮影技法: black shadow cel shot at about half exposure, plus a
pass without it). Shadow motion: 4 drawings (small smooth warps of the generated shadow cel, as if the leaves
shifted), cycled 0-1-2-1 on 3s (12 frames per sway, 4 sways per loop).
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
tools = Path(__file__).resolve().parents[1] / "tools"; NF = 48
SW, SH = 4096, 2986; cw = round(1024 * SW / SH); X0 = (1536 - cw) // 2
rng = np.random.default_rng(7)
pack = src / "pack"
def to_shot(a):
    return Image.fromarray((a * 255).astype(np.uint8)).crop((X0, 0, X0 + cw, 1024)).resize((SW, SH), Image.Resampling.NEAREST)
def load_mask(p):
    a = np.asarray(Image.open(p).convert("RGBA")).astype(float)
    return (a[..., :3].mean(-1) * a[..., 3] / 255) > 127
# 4 shadow drawings: smooth random warps (amplitude ~6 px at pack res) of the generated shadow cel
sh = np.asarray(Image.open(pack / "cel_shadow.png").convert("RGBA"))
H, W = sh.shape[:2]; yy, xx = np.mgrid[0:H, 0:W].astype(float)
work = src / "_conv"; (work / "pack").mkdir(parents=True, exist_ok=True)
shadow_names = []
for k in range(4):
    if k == 0:
        warped = sh
    else:
        dx = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 40); dy = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 40)
        dx *= 6.0 * k / 3 / (dx.std() + 1e-9); dy *= 4.0 * k / 3 / (dy.std() + 1e-9)
        warped = np.stack([ndimage.map_coordinates(sh[..., c], [yy + dy, xx + dx], order=0, mode="nearest") for c in range(4)], -1)
    Image.fromarray(warped.astype(np.uint8), "RGBA").save(work / "pack" / f"cel_shadow{k}.png"); shadow_names.append(f"cel_shadow{k}.png")
for f in ("bg.png", "finished.png", "cel_girl.png", "cel_leaves.png"):
    shutil.copy(pack / f, work / "pack" / f)
json.dump({"scene": "komorebi", "cels": ["cel_girl.png", *shadow_names, "cel_leaves.png"], "tlight": {}}, open(work / "pack" / "manifest.json", "w"))
cfg_p = tools / "scene_cfg.json"; cfg = json.loads(cfg_p.read_text())
cfg["komorebi"] = {"focus": "girl", "bias": 1.0, "f_number": 5.6, "elevation_mm": {"leaves": 120}, "note": "dappled sunlight: shadow cel by double exposure (ダブラシ), raised foreground leaves, stream glints, sun sparkle", "tpass": {"gel": "#ffffff", "ratio": 16.0}}
cfg_p.write_text(json.dumps(cfg, indent=1))
subprocess.run([sys.executable, str(tools / "to_shot.py"), str(work)], check=True, capture_output=True)
conv = work / "shot"
for f in conv.iterdir():
    if f.suffix == ".png":
        shutil.copy(f, out / f.name)
full = (conv / "komorebi.toml").read_text()
head = full.split("[[layers]]")[0]
blocks = {re.search(r'name = "(\w+)"', "[[layers]]" + b).group(1): "[[layers]]" + b for b in full.split("[[layers]]")[1:]}
bgL, girlL, leavesL = blocks["background"], blocks["girl"], blocks["leaves"]
# T-light: stream glints through a すだれ (slat period 40 px pack, pulled 2 px/frame: 48*2 = 96 ... use 48 -> 2 periods)
water = load_mask(pack / "tlight_water.png")
# Black art must stay black under every cel above the light box: cut the masks wherever the girl or the
# foreground leaves cover them (a real matte is drawn knowing the cels). Margin of 6 px for the cel ink.
def cov(name):
    return ndimage.binary_dilation(np.asarray(Image.open(pack / name).convert("RGBA"))[..., 3] > 40, iterations=6)
leaves_cov, girl_cov = cov("cel_leaves.png"), cov("cel_girl.png")
water &= ~(leaves_cov | girl_cov)
# Sun sparkle: the generated mask put its points along the frame edge, so place them procedurally instead: small
# pinholes in the gaps just outside the leaf sprays' edges (where direct sun would peek through), never on a cel.
edge_ring = ndimage.binary_dilation(leaves_cov, iterations=10) & ~leaves_cov & ~girl_cov
ys, xs = np.nonzero(edge_ring); pick = np.random.default_rng(11).choice(len(ys), size=min(9, len(ys)), replace=False)
sun = np.zeros(leaves_cov.shape, bool)
for y0, x0 in zip(ys[pick], xs[pick]):
    sun[max(y0 - 2, 0):y0 + 3, max(x0 - 2, 0):x0 + 3] = True
to_shot(sun).save(out / "t_sun.png")
L, V = 48, 2; edges = np.sort(np.random.default_rng(3).uniform(0, L, 8)); slat = np.zeros(L, bool)
for e0, e1 in zip(edges[0::2], edges[1::2]):
    slat[int(e0):int(e1)] = True
if slat.mean() < 0.5:
    slat = ~slat
Y = np.mgrid[0:H, 0:W][0]
STAR = '[{ kind = "cross_screen", line_pitch_mm = 2.0, groove_width_um = 15.0, orientations_deg = [45.0, 135.0] }]'
seq = [0, 1, 2, 1]
for f in range(NF):
    to_shot(water & slat[((Y - V * f) % L).astype(int)]).save(out / f"t_water_f{f:02d}.png")
    t = re.sub(r"seed = \d+", f"seed = {700 + f}", head).replace('name = "komorebi"', f'name = "komorebi_A_f{f:02d}"', 1)
    t += bgL + girlL + leavesL
    t += (f'\n[[t_passes]]\nname = "water"\nmask = "t_water_f{f:02d}.png"\ngel = {{ srgb = "#fffbe8" }}\nexposure_ratio = 30.0\ndefocus_frame = 0.0008\n'
          )  # no sun pass: the camera looks down, away from the sun (S, 2026-11-06)
    (out / f"komorebi_A_f{f:02d}.toml").write_text(t)
for d in range(4):
    t = re.sub(r"seed = \d+", f"seed = {800 + d}", head).replace('name = "komorebi"', f'name = "komorebi_B_d{d}"', 1)
    t += bgL + girlL + blocks[f"shadow{d}"].replace(f'name = "shadow{d}"', 'name = "shadow"') + leavesL
    (out / f"komorebi_B_d{d}.toml").write_text(t)
json.dump({"frames": NF, "shadow_drawing_per_frame": [seq[(f // 3) % 4] for f in range(NF)], "w": 0.55, "slat_open": float(slat.mean())}, open(out / "loop.json", "w"), indent=1)
print("ok; layers:", list(blocks))
