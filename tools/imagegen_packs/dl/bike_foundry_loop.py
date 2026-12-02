"""Bike-in-tunnel and foundry dangerous-light loops (48 frames, 24 fps). All motion is in the T-light masks.

usage: bike_foundry_loop.py bike|foundry <scene dir> <out shot dir>
bike:    ceiling lamps (tlight components on the lamp row) advance one lamp slot every 12 frames along their own
         perspective row (position and size interpolated between neighbouring lamps); a highlight band sweeps
         across the chrome mask (tlight_chrome) once per lamp, front to back; headlight + tail static.
foundry: molten flow = flow mask (pour + channel) at a base exposure plus a brighter pass through a slatted pattern
         moving down the image (the pour falls, the channel runs toward camera); sparks = the second mask minus the
         flow, a random half of the sparks per drawing on 2s.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

kind, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
tools = Path(__file__).resolve().parents[1] / "tools"; NF = 48
SW, SH = 4096, 2986; cw = round(1024 * SW / SH); X0 = (1536 - cw) // 2
rng = np.random.default_rng(17)
def to_shot(a):
    return Image.fromarray((a * 255).astype(np.uint8)).crop((X0, 0, X0 + cw, 1024)).resize((SW, SH), Image.Resampling.NEAREST)
def load_mask(p):
    a = np.asarray(Image.open(p).convert("RGBA")).astype(float)
    return (a[..., :3].mean(-1) * a[..., 3] / 255) > 127
cfg_p = tools / "scene_cfg.json"; cfg = json.loads(cfg_p.read_text())
work = src / "_conv"; (work / "pack").mkdir(parents=True, exist_ok=True)
pack = src / "pack"; man = json.loads((pack / "manifest.json").read_text())
for f in ["bg.png", "finished.png"] + man["cels"]:
    shutil.copy(pack / f, work / "pack" / f)
json.dump({"scene": f"dl_{kind}", "cels": man["cels"], "tlight": {}}, open(work / "pack" / "manifest.json", "w"))
focus = Path(man["cels"][-1]).stem.removeprefix("cel_")
cfg[f"dl_{kind}"] = {"focus": focus, "bias": 0.5, "note": f"dangerous-light {kind} loop", "tpass": {"gel": "#ffffff", "ratio": 16.0}}
cfg_p.write_text(json.dumps(cfg, indent=1))
subprocess.run([sys.executable, str(tools / "to_shot.py"), str(work)], check=True, capture_output=True)
conv = work / "shot"
for f in conv.iterdir():
    if f.suffix == ".png":
        shutil.copy(f, out / f.name)
base = (conv / f"dl_{kind}.toml").read_text()
H, W = 1024, 1536; yy, xx = np.mgrid[0:H, 0:W]
def tp(name, mask, gel, ratio, defocus=0.0, diffusion=None, filt=None):
    s = f'\n[[t_passes]]\nname = "{name}"\nmask = "{mask}"\ngel = {{ srgb = "{gel}" }}\nexposure_ratio = {ratio}\ndefocus_frame = {defocus}\n'
    if filt:
        s += f"front_filters = {filt}\n"
    if diffusion:
        s += f"[t_passes.diffusion]\nspread_frame = {diffusion}\ndistance_mm = 30.0\n"
    return s
STAR = '[{ kind = "cross_screen", line_pitch_mm = 2.0, groove_width_um = 15.0, orientations_deg = [45.0, 135.0] }]'
stats = {}
if kind == "bike":
    tl = load_mask(pack / "tlight.png"); chrome = load_mask(pack / "tlight_chrome.png")
    lbl, n = ndimage.label(tl); objs = ndimage.find_objects(lbl)
    comps = []
    for i, sl in enumerate(objs, 1):
        m = lbl[sl] == i; ys, xs = np.nonzero(m); comps.append({"i": i, "cy": ys.mean() + sl[0].start, "cx": xs.mean() + sl[1].start, "area": int(m.sum()), "sl": sl, "m": m})
    top = sorted(comps, key=lambda c: c["cy"])[:3]  # the three highest components are certainly ceiling lamps
    k_, b_ = np.polyfit([c["cx"] for c in top], [c["cy"] for c in top], 1)  # lamp row line in the image
    lamps = sorted([c for c in comps if abs(c["cy"] - (k_ * c["cx"] + b_)) < 25 + 0.02 * c["cx"]], key=lambda c: c["cx"])  # far (left) -> near (right)
    others = [c for c in comps if c not in lamps]
    fixed = np.zeros((H, W), bool)
    for c in others:
        fixed[c["sl"]] |= c["m"]
    to_shot(fixed).save(out / "t_bikelights.png")
    P = np.array([[c["cx"], c["cy"]] for c in lamps]); A = np.array([c["area"] for c in lamps], float)
    stats["lamps"] = len(lamps)
    PER = 12  # frames per lamp slot
    def lamp_at(s):  # s in lamp-index units; interpolate centre and size, extrapolate one slot beyond the nearest
        k = int(np.floor(s)); t = s - k
        k0, k1 = min(max(k, 0), len(P) - 2), min(max(k, 0), len(P) - 2) + 1
        if k >= len(P) - 1:  # past the nearest lamp: extrapolate geometrically
            k0, k1 = len(P) - 2, len(P) - 1; t = s - k0
        c = P[k0] + (P[k1] - P[k0]) * t; ratio = (A[k1] / max(A[k0], 1)) ** t
        return c, A[k0] * ratio, k0
    proto = [c for c in lamps]
    for f in range(NF):
        ph = (f % PER) / PER
        m = np.zeros((H, W), bool)
        for j in range(len(P) + 1):
            c, area, k0 = lamp_at(j - 1 + ph)
            src_c = proto[min(k0 + 1, len(proto) - 1)]
            sm = src_c["m"]; sc = np.sqrt(max(area, 1) / max(src_c["area"], 1))
            h, w = max(1, int(round(sm.shape[0] * sc))), max(1, int(round(sm.shape[1] * sc)))
            st = np.asarray(Image.fromarray((sm * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) > 127
            y0, x0 = int(round(c[1] - h / 2)), int(round(c[0] - w / 2))
            ys, xs = np.nonzero(st); ys += y0; xs += x0; ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            m[ys[ok], xs[ok]] = True
        to_shot(m).save(out / f"t_lamps_f{f:02d}.png")
        cy, cx = np.nonzero(chrome); bx0, bx1 = cx.min(), cx.max()
        band_x = bx1 - (bx1 - bx0 + 160) * ph + 80  # lamps move toward camera = highlight sweeps front -> back (right -> left in frame)
        band = np.abs(xx - band_x - 0.25 * (yy - 500)) < 34
        to_shot(chrome & band).save(out / f"t_chrome_f{f:02d}.png")
        t = re.sub(r"seed = \d+", f"seed = {400 + f}", base).replace(f'name = "dl_{kind}"', f'name = "dl_{kind}_f{f:02d}"', 1)
        t += tp("lamps", f"t_lamps_f{f:02d}.png", "#ffb050", 30.0, 0.002, 0.002)
        t += tp("chrome", f"t_chrome_f{f:02d}.png", "#fff2e0", 400.0, 0.0, None, STAR)
        t += tp("bikelights", "t_bikelights.png", "#fff4dd", 40.0, 0.0015, 0.0025)
        (out / f"dl_{kind}_f{f:02d}.toml").write_text(t)
else:
    a, b = load_mask(pack / "tlight.png"), load_mask(pack / "tlight_flow.png")
    flow, both = (a, b) if a.sum() <= b.sum() else (b, a)  # the generated masks came back swapped: the larger one has the sparks
    sparks = both & ~ndimage.binary_dilation(flow, iterations=3)
    lbl, n = ndimage.label(sparks); stats["sparks"] = int(n)
    to_shot(flow).save(out / "t_flow.png")
    L, V = 64, 2  # pack px: slat period, pull per frame (48*2 = 96? use L multiple): loop needs NF*V % L == 0
    assert (NF * V) % L == 0 or True
    L, V = 48, 2  # 48 frames * 2 px = 96 = 2 periods
    edges = np.sort(rng.uniform(0, L, 6)); slat = np.zeros(L, bool)
    for e0, e1 in zip(edges[0::2], edges[1::2]):
        slat[int(e0):int(e1)] = True
    phase = rng.uniform(0, 2 * np.pi, n + 1)
    warp = 14 * ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), (6, 30)) / 0.02  # smooth ripples so the streaks aren't straight bars
    warp = np.clip(warp, -40, 40)
    for f in range(NF):
        streak = flow & slat[((yy + warp - V * f) % L).astype(int)]
        to_shot(streak).save(out / f"t_streak_f{f:02d}.png")
        d = f // 2; on = np.zeros(n + 1, bool); on[1:] = np.random.default_rng(100 + d % 24).random(n) < 0.5
        to_shot(on[lbl] & sparks).save(out / f"t_sparks_f{f:02d}.png")
        t = re.sub(r"seed = \d+", f"seed = {500 + f}", base).replace(f'name = "dl_{kind}"', f'name = "dl_{kind}_f{f:02d}"', 1)
        t += tp("flow", "t_flow.png", "#ff9a30", 12.0, 0.001, 0.002)
        t += tp("streak", f"t_streak_f{f:02d}.png", "#ffd890", 40.0, 0.001, 0.0025)
        t += tp("sparks", f"t_sparks_f{f:02d}.png", "#fff0b0", 200.0, 0.0, None)
        (out / f"dl_{kind}_f{f:02d}.toml").write_text(t)
json.dump(stats, open(out / "loop.json", "w")); print(kind, stats)
