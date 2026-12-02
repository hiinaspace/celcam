"""Repeat-pan preview: tile one post spacing of a guardrail cel and slide it a fixed step per drawing.

usage: repeat_pan.py <pack dir> <out stem> [n_drawings=6] [steps_per_period=6]
The car drives toward screen left, so the rail slides right. One period is cut between the first two
posts of cel_guardrail.png (posts found as alpha columns below the rail). Loops exactly after
steps_per_period drawings. Writes <stem>.webp (12 fps) and <stem>.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

pack = Path(sys.argv[1]); stem = Path(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 6
cel = np.asarray(Image.open(pack / "cel_guardrail.png").convert("RGBA")); A = cel[..., 3] > 127
H, W = A.shape; rail = np.nonzero(A.mean(1) > 0.6)[0]; y0, y1 = rail.min(), rail.max()
col = A[y1 + 10:y1 + 40].mean(0) > 0.5; lbl, n = ndimage.label(col)
posts = sorted(float(np.mean(np.nonzero(lbl == i)[0])) for i in range(1, n + 1))
period = int(round(posts[1] - posts[0])); x0 = int(round(posts[0] - period / 2))
tile = cel[:, x0:x0 + period]
strip = np.concatenate([tile] * (W // period + 3), axis=1)
bg = Image.open(pack / "bg.png").convert("RGBA"); car = Image.open(pack / "cel_car.png").convert("RGBA")
frames = []
for d in range(N):
    off = int(round((d % steps) * period / steps))
    sl = strip[:, period - off: period - off + W]
    f = bg.copy(); f.alpha_composite(Image.fromarray(np.ascontiguousarray(sl), "RGBA")); f.alpha_composite(car)
    frames.append(f.convert("RGB").resize((800, round(800 * H / W)), Image.Resampling.LANCZOS))
frames[0].save(stem.with_suffix(".webp"), save_all=True, append_images=frames[1:], duration=83, loop=0, quality=70, method=6)
json.dump({"posts_px": posts, "period_px": period, "drawings": N, "steps_per_period": steps, "fps": 12}, open(stem.with_suffix(".json"), "w"))
print("period", period, "posts", [round(p) for p in posts])
