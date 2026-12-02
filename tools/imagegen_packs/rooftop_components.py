"""List T-light components of rooftop_stars (shot space) with centroid, area and finished-frame colour; write an overlay."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
d = Path(sys.argv[1]); out = Path(sys.argv[2])
fin = Image.open(d / "pack/finished.png").convert("RGB"); cw = round(1024 * 4096 / 2986); x0 = (1536 - cw) // 2
fin = np.asarray(fin.crop((x0, 0, x0 + cw, 1024)).resize((4096, 2986), Image.Resampling.LANCZOS))
comps = []
for nm in ("white_points", "red_points"):
    m = np.asarray(Image.open(d / f"shot/t_{nm}.png")) > 127
    lbl, n = ndimage.label(m)
    for i, sl in enumerate(ndimage.find_objects(lbl), 1):
        mm = lbl[sl] == i; ys, xs = np.nonzero(mm)
        comps.append({"set": nm, "id": i, "cx": float(xs.mean() + sl[1].start), "cy": float(ys.mean() + sl[0].start), "area": int(mm.sum()),
                      "rgb": [int(v) for v in np.median(fin[sl][mm], axis=0)]})
json.dump(comps, open(out / "components.json", "w"), indent=0)
ov = Image.fromarray(fin).resize((1024, 746)); dr = ImageDraw.Draw(ov)
for c in comps:
    x, y = c["cx"] / 4, c["cy"] / 4; col = (0, 255, 0) if c["set"] == "white_points" else (255, 0, 255)
    dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=col)
ov.save(out / "components_overlay.jpg", quality=85)
ys = np.array([c["cy"] for c in comps]); print(len(comps), "components; cy pct", np.percentile(ys, [5, 50, 95]).round())
