"""Mech heat-hawk dangerous-light loop: Blender toon+Freestyle drawings (rotoscoped from the game model) as cels,
the hawk's orange edge and the armour's orange stripes as transmitted light (cut from each drawing's own paint).

usage: mech_loop.py <drawings dir d00..d11.png> <work dir> <out shot dir> [frames=48]
12 drawings on 2s = 24 frames per swing; 48 frames = 2 swings. Background: a procedural dark deck (painted-look
plates and seams; placeholder until an imagegen hangar-floor painting).
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

dr, work, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); NF = int(sys.argv[4]) if len(sys.argv) > 4 else 48
tools = Path(__file__).resolve().parents[1] / "tools"
out.mkdir(parents=True, exist_ok=True); SW, SH = 4096, 2986; cw = round(1024 * SW / SH); X0 = (1536 - cw) // 2
rng = np.random.default_rng(5)
# deck background at pack resolution
H, W = 1024, 1536; yy, xx = np.mgrid[0:H, 0:W]
base = np.array([0.16, 0.18, 0.23]); vign = 1 - 0.45 * (((xx - 520) / 1100) ** 2 + ((yy - 420) / 900) ** 2)
bg = base[None, None] * vign[..., None] + 0.015 * ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 6)[..., None]
plates = ((xx + 0.35 * yy) % 230 < 3) | ((yy - 0.2 * xx) % 170 < 3)
bg[plates] *= 0.6
Image.fromarray((np.clip(bg, 0, 1) * 255).astype(np.uint8)).save(work / "deck.png")
cfg_p = tools / "scene_cfg.json"; cfg = json.loads(cfg_p.read_text())
cfg["mech_hawk"] = {"focus": "mech", "bias": 0.5, "note": "Blender rotoscope drawings on 2s; heat-hawk edge + armour stripes as T-light", "tpass": {"gel": "#ff6020", "ratio": 16.0}}
cfg_p.write_text(json.dumps(cfg, indent=1))
masks = []
for k in range(12):
    d = Image.open(dr / f"d{k:02d}.png").convert("RGBA"); a = np.asarray(d).astype(float)
    r, g, b, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    orange = (al > 128) & (r > 170) & (g > 60) & (g < 170) & (b < 90) & (r - b > 110)
    masks.append(ndimage.binary_opening(orange, iterations=1))
    pd = work / f"_d{k:02d}"; (pd / "pack").mkdir(parents=True, exist_ok=True)
    d.save(pd / "pack" / "cel_mech.png"); shutil.copy(work / "deck.png", pd / "pack" / "bg.png"); shutil.copy(work / "deck.png", pd / "pack" / "finished.png")
    json.dump({"scene": "mech_hawk", "cels": ["cel_mech.png"], "tlight": {}}, open(pd / "pack" / "manifest.json", "w"))
    subprocess.run([sys.executable, str(tools / "to_shot.py"), str(pd)], check=True, capture_output=True)
    for nm in ("mech_ink.png", "mech_paint.png"):
        shutil.copy(pd / "shot" / nm, out / nm.replace(".png", f"_d{k:02d}.png"))
    if k == 0:
        shutil.copy(pd / "shot" / "background.png", out / "background.png")
        head = (pd / "shot" / "mech_hawk.toml").read_text().split("[[layers]]")[0]
    pal = re.search(r'\[layers\.palette\]\n(.*?)\n\n', (pd / "shot" / "mech_hawk.toml").read_text() + "\n\n", re.S).group(1)
    (out / f"_palette_d{k:02d}.txt").write_text(pal)
    m = Image.fromarray((masks[k] * 255).astype(np.uint8)).crop((X0, 0, X0 + cw, 1024)).resize((SW, SH), Image.Resampling.NEAREST)
    m.save(out / f"t_glow_d{k:02d}.png")
for f in range(NF):
    k = (f // 2) % 12
    pal = (out / f"_palette_d{k:02d}.txt").read_text()
    t = re.sub(r"seed = \d+", f"seed = {3000 + f}", head).replace('name = "mech_hawk"', f'name = "mech_hawk_f{f:02d}"', 1)
    t += ('[[layers]]\nkind = "background"\nname = "background"\nimage = "background.png"\n\n'
          f'[[layers]]\nkind = "cel"\nname = "mech"\nink = "mech_ink_d{k:02d}.png"\npaint_id = "mech_paint_d{k:02d}.png"\ngauge_mm = 0.125\n[layers.palette]\n{pal}\n\n'
          f'[[t_passes]]\nname = "glow"\nmask = "t_glow_d{k:02d}.png"\ngel = {{ srgb = "#ff6020" }}\nexposure_ratio = 40.0\ndefocus_frame = 0.0015\n'
          '[t_passes.diffusion]\nspread_frame = 0.003\ndistance_mm = 30.0\n')
    (out / f"mech_hawk_f{f:02d}.toml").write_text(t)
print("glow px per drawing", [int(m.sum()) for m in masks])
