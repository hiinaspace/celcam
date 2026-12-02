"""Komorebi round 2: two unique leaf-shadow cels (face kept clear) on two raised levels, half-speed sway, 96 frames.

usage: komorebi2_loop.py <komorebi dir> <komorebi2 dir> <out shot dir>
Passes per frame f (drawing d = f // 2, on 2s):
  A(f)   background + girl + foreground leaves (120 mm), T-light stream glints (すだれ, period 48 px, 2 px/frame)
  B1(d)  + shadow layer 1 (6 mm up), B2(d) + shadow layer 2 (20 mm up, softer from the lens), B12(d) + both
main = 0.16 A + 0.24 B1 + 0.24 B2 + 0.36 B12  ->  open 1.00, one layer 0.40, both 0.16 (ダブラシ with two cels)
Sway (pack px): L1 (3.0 sin t, 1.2 sin(t+0.7)), L2 (-2.2 sin(t+2.1), 1.5 sin(2t+0.3)), t = 2 pi d*2 / 96.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

k1, k2, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
tools = Path(__file__).resolve().parents[1] / "tools"; NF = 96; ND = NF // 2
SW, SH = 4096, 2986; cw = round(1024 * SW / SH); X0 = (1536 - cw) // 2; PX = SW / cw
pack = k1 / "pack"; work = k2 / "_conv"; (work / "pack").mkdir(parents=True, exist_ok=True)
face = np.asarray(Image.open(k1 / "face_clear.png")) > 127
for i in (1, 2):
    a = np.asarray(Image.open(k2 / "pack" / f"shadow_layer{i}.png").convert("RGBA")).copy()
    m = a[..., 3] > 127
    target = {1: 0.45, 2: 0.40}[i]  # thin the generated layers (~65% coverage) so ~1/3 of the frame is open sun
    while m.mean() > target:
        m = ndimage.binary_erosion(m, iterations=1)
    a[..., 3] = np.where(m & ~face, 255, 0); a[..., :3] = 0
    print(f"layer {i} coverage", round(float(m.mean()), 3))
    Image.fromarray(a, "RGBA").save(work / "pack" / f"cel_sl{i}.png")
for f in ("bg.png", "finished.png", "cel_girl.png", "cel_leaves.png"):
    shutil.copy(pack / f, work / "pack" / f)
json.dump({"scene": "komorebi2", "cels": ["cel_girl.png", "cel_sl1.png", "cel_sl2.png", "cel_leaves.png"], "tlight": {}}, open(work / "pack" / "manifest.json", "w"))
cfg_p = tools / "scene_cfg.json"; cfg = json.loads(cfg_p.read_text())
cfg["komorebi2"] = {"focus": "girl", "bias": 1.0, "f_number": 5.6, "elevation_mm": {"sl2": 3, "leaves": 120}, "note": "two-cel ダブラシ komorebi, half-speed sway", "tpass": {"gel": "#ffffff", "ratio": 16.0}}
cfg_p.write_text(json.dumps(cfg, indent=1))
subprocess.run([sys.executable, str(tools / "to_shot.py"), str(work)], check=True, capture_output=True)
conv = work / "shot"
for f in conv.iterdir():
    if f.suffix == ".png" and not f.name.startswith(("sl1_", "sl2_")):
        shutil.copy(f, out / f.name)
full = (conv / "komorebi2.toml").read_text(); head = full.split("[[layers]]")[0]
blocks = {re.search(r'name = "(\w+)"', "[[layers]]" + b).group(1): "[[layers]]" + b for b in full.split("[[layers]]")[1:]}
ink = {i: np.asarray(Image.open(conv / f"sl{i}_ink.png")) for i in (1, 2)}
paint = {i: np.asarray(Image.open(conv / f"sl{i}_paint.png")) for i in (1, 2)}
def shifted(arr, dx, dy):
    sx, sy = int(round(dx * PX)), int(round(dy * PX)); o = np.zeros_like(arr)
    ys = slice(max(sy, 0), arr.shape[0] + min(sy, 0)); yd = slice(max(-sy, 0), arr.shape[0] + min(-sy, 0))
    xs = slice(max(sx, 0), arr.shape[1] + min(sx, 0)); xd = slice(max(-sx, 0), arr.shape[1] + min(-sx, 0))
    o[ys, xs] = arr[yd, xd]; return o
for d in range(ND):
    t = 2 * np.pi * (2 * d) / NF
    off = {1: (3.0 * np.sin(t), 1.2 * np.sin(t + 0.7)), 2: (-2.2 * np.sin(t + 2.1), 1.5 * np.sin(2 * t + 0.3))}
    for i in (1, 2):
        Image.fromarray(shifted(ink[i], *off[i])).save(out / f"sl{i}_ink_d{d:02d}.png")
        Image.fromarray(shifted(paint[i], *off[i])).save(out / f"sl{i}_paint_d{d:02d}.png")
    def lay(i):
        return blocks[f"sl{i}"].replace(f'"sl{i}_ink.png"', f'"sl{i}_ink_d{d:02d}.png"').replace(f'"sl{i}_paint.png"', f'"sl{i}_paint_d{d:02d}.png"')
    for tag, ls in (("B1", [1]), ("B2", [2]), ("B12", [1, 2])):
        tt = re.sub(r"seed = \d+", f"seed = {900 + d}", head).replace('name = "komorebi2"', f'name = "komorebi2_{tag}_d{d:02d}"', 1)
        tt += blocks["background"] + blocks["girl"] + "".join(lay(i) for i in ls) + blocks["leaves"]
        (out / f"komorebi2_{tag}_d{d:02d}.toml").write_text(tt)
# pass A per frame: water glints through the blind (mask cut under cels as before)
water = (np.asarray(Image.open(pack / "tlight_water.png").convert("RGBA")).astype(float)[..., :3].mean(-1) * np.asarray(Image.open(pack / "tlight_water.png").convert("RGBA"))[..., 3] / 255) > 127
cov = lambda n: ndimage.binary_dilation(np.asarray(Image.open(pack / n).convert("RGBA"))[..., 3] > 40, iterations=6)
water &= ~(cov("cel_leaves.png") | cov("cel_girl.png"))
L, V = 48, 2; edges = np.sort(np.random.default_rng(3).uniform(0, L, 8)); slat = np.zeros(L, bool)
for e0, e1 in zip(edges[0::2], edges[1::2]):
    slat[int(e0):int(e1)] = True
if slat.mean() < 0.5:
    slat = ~slat
Y = np.mgrid[0:water.shape[0], 0:water.shape[1]][0]
for f in range(NF):
    m = water & slat[((Y - V * f) % L).astype(int)]
    Image.fromarray((m * 255).astype(np.uint8)).crop((X0, 0, X0 + cw, 1024)).resize((SW, SH), Image.Resampling.NEAREST).save(out / f"t_water_f{f:02d}.png")
    tt = re.sub(r"seed = \d+", f"seed = {1000 + f}", head).replace('name = "komorebi2"', f'name = "komorebi2_A_f{f:02d}"', 1)
    tt += blocks["background"] + blocks["girl"] + blocks["leaves"]
    tt += f'\n[[t_passes]]\nname = "water"\nmask = "t_water_f{f:02d}.png"\ngel = {{ srgb = "#fffbe8" }}\nexposure_ratio = 30.0\ndefocus_frame = 0.0008\n'
    (out / f"komorebi2_A_f{f:02d}.toml").write_text(tt)
json.dump({"frames": NF, "drawings": ND, "weights": {"A": 0.16, "B1": 0.24, "B2": 0.24, "B12": 0.36}, "transmission_per_layer": 0.4}, open(out / "loop.json", "w"), indent=1)
print("ok", list(blocks))
