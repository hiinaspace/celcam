"""Convert an imagegen pack into a celcam shot (assets + TOML).

usage: to_shot.py <scene_dir>  -> <scene_dir>/shot/{assets..., <scene>.toml}
Cels: alpha cut at 0.5 (binary coverage, as the importer requires); dark low-chroma pixels -> ink;
the rest k-means quantised (Lab) into <= 8 declared paint colours. The shadow cel, when present, is
multiplied into the background painting (the sim has no partial-exposure shadow pass). Assets are
centre-cropped to the 1.3717 Academy aspect and upscaled to 4096 x 2986.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from sklearn.cluster import KMeans

W, H = 4096, 2986
d = Path(sys.argv[1]); pack = d / "pack"; out = d / "shot"; out.mkdir(exist_ok=True)
man = json.loads((pack / "manifest.json").read_text()); scene = man["scene"]
cfg = json.loads((Path(__file__).parent / "scene_cfg.json").read_text())[scene]

def prep(name, mode):
    im = Image.open(pack / name).convert(mode)
    if im.size != (1536, 1024): im = im.resize((1536, 1024), Image.Resampling.LANCZOS)
    cw = round(1024 * W / H); x0 = (1536 - cw) // 2
    return im.crop((x0, 0, x0 + cw, 1024)).resize((W, H), Image.Resampling.LANCZOS)

bg = np.asarray(prep("bg.png", "RGB")).astype(np.float64) / 255
if (pack / "shadow.png").exists():
    s = np.asarray(prep("shadow.png", "RGBA")).astype(np.float64) / 255
    bg = bg * (1 - s[..., 3:]) + bg * s[..., :3] * s[..., 3:]
Image.fromarray((bg * 255).round().astype(np.uint8)).save(out / "background.png")

hexc = lambda c: "#%02x%02x%02x" % tuple(int(round(v)) for v in c)
layers = ['[[layers]]\nkind = "background"\nname = "background"\nimage = "background.png"\n']
stats = {}
for cel in man["cels"]:
    name = Path(cel).stem.removeprefix("cel_")
    a = np.asarray(prep(cel, "RGBA")); cov = a[..., 3] >= 128; rgb = a[..., :3]
    lab = rgb2lab(rgb[cov] / 255.0)
    dark_c = (lab[:, 0] < 25) & (np.hypot(lab[:, 1], lab[:, 2]) < 20)
    from scipy import ndimage
    dark = np.zeros(H * W, bool); dark[np.flatnonzero(cov.ravel())[dark_c]] = True; dark = dark.reshape(H, W)
    thick = ndimage.binary_opening(dark, structure=ndimage.generate_binary_structure(2, 1), iterations=4)
    ink_sel = (dark & ~thick)[cov]  # ink = thin dark strokes; thick dark areas stay paint
    ink = np.zeros((H, W, 4), np.uint8); idx = np.flatnonzero(cov.ravel())
    ink_px = idx[ink_sel]; ink.reshape(-1, 4)[ink_px] = (12, 10, 14, 255)
    paint_px = idx[~ink_sel]; paint = np.zeros(H * W, np.uint8); pal = {}
    if paint_px.size:
        sub = lab[~ink_sel]; rng = np.random.default_rng(0)
        samp = sub[rng.choice(len(sub), min(len(sub), 60000), replace=False)]
        k = min(8, len(np.unique(samp.round(), axis=0)))
        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(samp)
        lbl = km.predict(sub); paint[paint_px] = lbl + 1
        src = rgb.reshape(-1, 3)[paint_px]
        for i in range(k):
            pal[str(i + 1)] = hexc(np.median(src[lbl == i], axis=0))
    Image.fromarray(ink).save(out / f"{name}_ink.png")
    Image.fromarray(paint.reshape(H, W), mode="L").save(out / f"{name}_paint.png")
    stats[name] = {"coverage": float(cov.mean()), "ink_frac_of_cel": float(ink_sel.mean()), "colours": len(pal)}
    pl = "\n".join(f'"{k}" = "{v}"' for k, v in pal.items())
    elev = cfg.get("elevation_mm", {}).get(name)
    layers.append(f'[[layers]]\nkind = "cel"\nname = "{name}"\nink = "{name}_ink.png"\npaint_id = "{name}_paint.png"\ngauge_mm = 0.125\n' + (f"elevation_mm = {elev}\n" if elev else "") + f'[layers.palette]\n{pl}\n')

tp = []
if (pack / "tlight.png").exists():
    from scipy import ndimage
    tl = np.asarray(prep("tlight.png", "RGBA")).astype(np.float64); t = tl[..., :3].mean(-1) * tl[..., 3] / 255 >= 128  # transparent = black
    fin = np.asarray(prep("finished.png", "RGB")).astype(np.float64) / 255
    names = list(man["tlight"]); cols = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in man["tlight"].values()])
    clab = rgb2lab(cols[None])[0]
    if "glints" in cfg:  # extra sun speckles: brightest finished pixels in the upper frame, not on a cel
        g = cfg["glints"]; lum = fin @ [0.2126, 0.7152, 0.0722]
        on_cel = np.zeros((H, W), bool)
        for cel in man["cels"]:
            on_cel |= np.asarray(prep(cel, "RGBA"))[..., 3] >= 128
        cand = ~on_cel; cand[int(H * g["ymax_frac"]):] = False
        thr = np.percentile(lum[cand], g["pct"]); extra = cand & (lum >= thr)
        extra = ndimage.binary_opening(extra, iterations=2)
        t = t | extra; stats["glints_added_frac"] = float(extra.mean())
    lbl, n = ndimage.label(ndimage.binary_dilation(t, iterations=6)); lbl = lbl * t
    assign = np.full(n + 1, -1)
    for i, sl in enumerate(ndimage.find_objects(lbl), start=1):
        if sl is None: continue
        m = lbl[sl] == i; c = rgb2lab(np.median(fin[sl][m], axis=0)[None, None])[0, 0]
        # hue/chroma match; lightness is saturated at the source so weight it down
        assign[i] = int(np.argmin(((clab[:, 1:] - c[1:]) ** 2).sum(1) + 0.1 * (clab[:, 0] - c[0]) ** 2))
    p = cfg["tpass"]; fl = p.get("front_filters", ""); per = {}
    for k, nm in enumerate(names):
        mk = assign[lbl] == k
        mk &= lbl > 0
        if not mk.any(): continue
        nb = cfg.get("bands", {}).get(nm, 1)
        base = p.get("ratio_by", {}).get(nm, p["ratio"])
        if nb > 1:  # graded light: split by finished-frame linear luminance; gel = band's own colour
            lin = np.where(fin <= 0.04045, fin / 12.92, ((fin + 0.055) / 1.055) ** 2.4)
            ylin = lin @ [0.2126, 0.7152, 0.0722]; edges = np.quantile(ylin[mk], np.linspace(0, 1, nb + 1))
            bl = np.digitize(ylin, edges[1:-1]); ymax = max(float(np.median(ylin[mk & (bl == b)])) for b in range(nb))
            for b in range(nb):
                mb = mk & (bl == b)
                if not mb.any(): continue
                c = np.median(lin[mb], axis=0); c = c / max(c.max(), 1e-6)
                c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
                bn = f"{nm}_b{b}"; r = round(base * float(np.median(ylin[mb])) / ymax, 3)
                Image.fromarray((mb * 255).astype(np.uint8)).save(out / f"t_{bn}.png"); per[bn] = float(mb.mean())
                tp.append(f'[[t_passes]]\nname = "{bn}"\nmask = "t_{bn}.png"\ngel = {{ srgb = "{hexc(c * 255)}" }}\nexposure_ratio = {r}\n'
                          f'defocus_frame = {p.get("defocus_by", {}).get(nm, p.get("defocus_frame", 0.0))}\n' + (f"front_filters = {fl}\n" if fl else ""))
            continue
        Image.fromarray((mk * 255).astype(np.uint8)).save(out / f"t_{nm}.png"); per[nm] = float(mk.mean())
        tp.append(f'[[t_passes]]\nname = "{nm}"\nmask = "t_{nm}.png"\ngel = {{ srgb = "{man["tlight"][nm]}" }}\nexposure_ratio = {p.get("ratio_by", {}).get(nm, p["ratio"])}\n'
                  f'defocus_frame = {p.get("defocus_by", {}).get(nm, p.get("defocus_frame", 0.0))}\n' + (f"front_filters = {fl}\n" if fl else ""))
    stats["tlight_open_frac"] = per
lens_ff = cfg.get("lens_front_filters", "")
toml = f'''# Imagegen test pack "{scene}" (gpt-image via Codex, 2026-11-03). Artwork is generated, palettes are
# k-means of the generated cels: declared, not measured. Camera note: {cfg["note"]}
[shot]
name = "{scene}"
description = "Imagegen test pack {scene}; reference shot is generated, not ground truth."
asset_root = "."
seed = 7
[film]
format = "academy_35"
grain = true
halation = true
[stock]
id = "kodak_vision3_500t"
stand_in_for = "period EI 100T tungsten negative"
[lens]
f_number = {cfg.get("f_number", 5.6)}
focus_layer = "{cfg["focus"]}"
focus_offset_mm = 0.0
{("front_filters = " + lens_ff) if lens_ff else ""}
[stand]
field_width_mm = 304.8
exposure_bias_stops = {cfg["bias"]}
[stand.lamps]
temperature_k = 3200.0
angle_deg = 35.0
height_m = 1.2
[stand.platen]
ior = 1.52
thickness_mm = 6.0
gap_mm = 0.2

''' + "\n".join(layers) + "\n" + "\n".join(tp)
(out / f"{scene}.toml").write_text(toml)
(out / "convert_stats.json").write_text(json.dumps(stats, indent=1)); print(json.dumps(stats))
