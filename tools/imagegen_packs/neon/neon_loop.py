"""Neon alley signs: a 48-frame (2 s) dangerous-light loop. Every glow is transmitted light; no cels.

usage: neon_loop.py <neon dir> <out shot dir>
Each sign is shot as the period recipe describes (Animation Obsessive, "Dangerous Light"): a sharp matte pass
through a gel, plus a second pass of the same matte out of focus through a frosted diffusion sheet. Motion:
  A (BAR, pink)    steady with a per-frame buzz (+-8% exposure) and a two-frame dip to 35%
  B (glass, cyan)  off, stutters on (irregular on/off, on 1s), holds on; the loop cuts it back off
  C (arrow, amber) chase: its 5 tube segments light cumulatively left to right on 2s, then all off; 4 cycles
  windows          steady
Exposure varies per frame through each frame's own TOML (exposure_ratio), as a stand would vary the exposure.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
tools = Path(__file__).resolve().parents[1] / "tools"; NF = 48
SW, SH = 4096, 2986; cw = round(1024 * SW / SH); X0 = (1536 - cw) // 2
rng = np.random.default_rng(42)
pack = src / "pack"; man = json.loads((pack / "manifest.json").read_text())
def load_mask(p):
    a = np.asarray(Image.open(p).convert("RGBA")).astype(float)
    return (a[..., :3].mean(-1) * a[..., 3] / 255) > 127
def to_shot(a):
    return Image.fromarray((a * 255).astype(np.uint8)).crop((X0, 0, X0 + cw, 1024)).resize((SW, SH), Image.Resampling.NEAREST)
# background through the shared converter (no cels)
work = src / "_conv"; (work / "pack").mkdir(parents=True, exist_ok=True)
for f in ("bg.png", "finished.png"):
    shutil.copy(pack / f, work / "pack" / f)
json.dump({"scene": "neon_alley_v2", "cels": [], "tlight": {}}, open(work / "pack" / "manifest.json", "w"))
cfg_p = tools / "scene_cfg.json"; cfg = json.loads(cfg_p.read_text())
cfg["neon_alley_v2"] = {"focus": "background", "bias": 0.5, "note": "neon signs flicker/buzz/stutter; sharp + out-of-focus diffused passes per sign", "tpass": {"gel": "#ffffff", "ratio": 16.0}}
cfg_p.write_text(json.dumps(cfg, indent=1))
subprocess.run([sys.executable, str(tools / "to_shot.py"), str(work)], check=True, capture_output=True)
shutil.copy(work / "shot" / "background.png", out / "background.png")
head = (work / "shot" / "neon_alley_v2.toml").read_text()
gels = man["tlight"]
gen = {k: load_mask(pack / f"tlight_{k}.png") for k in ("A", "B", "C", "windows")}
# Registered by construction: the generated masks only LOCATE each sign; the mask itself is cut from the background
# painting's own unlit tubes (pale glass lines on dark boards) inside that neighbourhood, so it sits exactly on the
# painted tubes. Windows: the painted (dark) window rectangles near the generated window mask.
bgp = np.asarray(Image.open(pack / "bg.png").convert("RGB")).astype(float) / 255
lum = bgp.mean(-1); local = ndimage.uniform_filter(lum, 25)
masks = {}
for k in ("A", "B", "C"):
    near = ndimage.binary_dilation(gen[k], iterations=22)
    tube = near & (lum > local + 0.12) & (lum > 0.45)
    masks[k] = ndimage.binary_opening(tube, iterations=1) | (tube & ndimage.binary_dilation(gen[k], iterations=2))
win_lbl, wn = ndimage.label(ndimage.binary_dilation(gen["windows"], iterations=6) & (lum < local - 0.02))
masks["windows"] = gen["windows"] & ndimage.binary_dilation(win_lbl > 0, iterations=4)
for k in ("A", "B", "windows"):
    to_shot(masks[k]).save(out / f"t_{k}.png")
# arrow segments, left to right
lbl, n = ndimage.label(ndimage.binary_closing(masks["C"], iterations=1))
order = np.argsort([ndimage.center_of_mass(lbl == i)[1] for i in range(1, n + 1)]) + 1
segs = [lbl == i for i in order]
stats = {"arrow_segments": int(n), "mask_px": {k: int(v.sum()) for k, v in masks.items()}}
# per-frame schedules
buzz = 1.0 + 0.08 * rng.standard_normal(NF); buzz[[9, 22, 40]] = (0.6, 0.75, 0.55); buzz[30:32] = (0.04, 0.12)  # uneven sags + a near-off dropout
stutter = [0] * 8 + [1, 0, 0, 1, 1, 0, 1, 0, 1, 1] + [1] * 30
C_states = []
for f in range(NF):
    d = (f // 2) % 6  # 6 drawings per chase cycle on 2s: 1..5 segments lit, then all off
    C_states.append(d + 1 if d < 5 else 0)
for s in range(6):
    m = np.zeros_like(masks["C"])
    for j in range(min(s, len(segs))):
        m |= segs[j]
    to_shot(m).save(out / f"t_C_{s}.png")
def passes(name, mask, gel, ratio):
    """Sharp matte pass + the same matte out of focus through a frosted sheet (the period recipe)."""
    if ratio <= 0:
        return ""
    sharp = f'\n[[t_passes]]\nname = "{name}"\nmask = "{mask}"\ngel = {{ srgb = "{gel}" }}\nexposure_ratio = {ratio:.3f}\ndefocus_frame = 0.0006\n'
    soft = (f'\n[[t_passes]]\nname = "{name}_soft"\nmask = "{mask}"\ngel = {{ srgb = "{gel}" }}\nexposure_ratio = {SOFT_K * ratio:.3f}\n'
            f'defocus_frame = {SOFT_DEFOCUS}\n[t_passes.diffusion]\nspread_frame = {SOFT_SPREAD}\ndistance_mm = 30.0\n')
    return sharp + soft
SOFT_K, SOFT_DEFOCUS, SOFT_SPREAD = (float(x) for x in __import__('os').environ.get('NEON_SOFT', '3.0,0.045,0.03').split(','))
BASE = {"A": 60.0, "B": 60.0, "C": 90.0, "windows": 8.0}
for f in range(NF):
    t = re.sub(r"seed = \d+", f"seed = {600 + f}", head).replace('name = "neon_alley_v2"', f'name = "neon_alley_v2_f{f:02d}"', 1)
    t += passes("A", "t_A.png", gels["A"], BASE["A"] * buzz[f])
    t += passes("B", "t_B.png", gels["B"], BASE["B"] * stutter[f])
    if C_states[f]:
        t += passes("C", f"t_C_{C_states[f]}.png", gels["C"], BASE["C"])
    t += f'\n[[t_passes]]\nname = "windows"\nmask = "t_windows.png"\ngel = {{ srgb = "{gels["windows"]}" }}\nexposure_ratio = {BASE["windows"]}\ndefocus_frame = 0.001\n'
    (out / f"neon_f{f:02d}.toml").write_text(t)
stats.update({"buzz": [round(float(x), 3) for x in buzz], "stutter": stutter, "C_states": C_states})
json.dump(stats, open(out / "loop.json", "w"), indent=1); print({k: stats[k] for k in ("arrow_segments", "mask_px")})
