"""Composite a pack's bg + shadow + cels back and compare with finished.png.

usage: check_pack.py <pack_dir>   (writes composite.png, diff.png, check.json next to the pack)
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity
from skimage.transform import resize

pack = Path(sys.argv[1]); out = pack.parent
man = json.loads((pack / "manifest.json").read_text())
def load(name, mode="RGBA"):
    return np.asarray(Image.open(pack / name).convert(mode)).astype(np.float64) / 255.0
fin = load("finished.png", "RGB"); H, W = fin.shape[:2]
res = {"scene": man.get("scene"), "size": [W, H], "layers": {}}
def fit(a):
    if a.shape[:2] != (H, W):
        res.setdefault("resized", []).append(a.shape[:2]); a = resize(a, (H, W, a.shape[2]), order=1)
    return a
comp = fit(load("bg.png", "RGB"))
stack = (["shadow.png"] if (pack / "shadow.png").exists() else []) + list(man["cels"])
fin_lab = rgb2lab(fin)
for name in stack:
    raw = Image.open(pack / name); has_alpha = raw.mode in ("RGBA", "LA") or "transparency" in raw.info
    c = fit(load(name)); a = c[..., 3:4]
    cov = float((a > 0.5).mean()); soft = float(((a > 0.02) & (a < 0.98)).mean())
    comp = comp * (1 - a) + c[..., :3] * a
    m = a[..., 0] > 0.5
    # registration proxy: colour error of the cel against finished inside its own coverage
    de_in = float(deltaE_ciede2000(rgb2lab(c[..., :3])[m], fin_lab[m]).mean()) if m.any() else None
    res["layers"][name] = {"has_alpha": bool(has_alpha), "coverage": round(cov, 4), "soft_alpha_frac": round(soft, 4),
                           "dE_vs_finished_inside": None if de_in is None else round(de_in, 2)}
de = deltaE_ciede2000(rgb2lab(comp), fin_lab)
small = lambda x: resize(x, (H // 4, W // 4), anti_aliasing=True)
lum = lambda x: x @ [0.2126, 0.7152, 0.0722]
res["mean_dE"] = round(float(de.mean()), 2)
res["frac_dE_gt_20"] = round(float((de > 20).mean()), 4)
res["ssim_quarter_res"] = round(float(structural_similarity(small(lum(comp)), small(lum(fin)), data_range=1.0)), 3)
if (pack / "tlight.png").exists():
    tl = load("tlight.png"); t = fit(tl)[..., :3].mean(-1) * fit(tl)[..., 3]; w = t > 0.5  # transparent = black
    res["tlight"] = {"open_frac": round(float(w.mean()), 5), "grey_frac": round(float(((t > 0.1) & (t < 0.9)).mean()), 4),
                     "finished_luma_at_open": round(float(lum(fin)[w].mean()), 3) if w.any() else None,
                     "finished_luma_overall": round(float(lum(fin).mean()), 3)}
# verdict: rough self-consistency, not ground truth
ok_layers = all(l["has_alpha"] and 0.002 < l["coverage"] < 0.9 for l in res["layers"].values())
res["verdict"] = "PASS" if ok_layers and res["mean_dE"] < 12 and res["ssim_quarter_res"] > 0.5 else "FLAG"
Image.fromarray((np.clip(comp, 0, 1) * 255).astype(np.uint8)).save(out / "composite.png")
Image.fromarray((np.clip(de / 40, 0, 1) * 255).astype(np.uint8)).save(out / "diff.png")
(out / "check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
