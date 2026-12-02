"""Per-pack 2x2 review still: generated finished | sim rebuild ; decomposition | composite-back.

usage: sheet.py <scene_dir> <out.webp>
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

d = Path(sys.argv[1]); pack = d / "pack"; man = json.loads((pack / "manifest.json").read_text())
PW, PH = 800, 533
try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
except OSError:
    font = ImageFont.load_default()
def fit(im):
    im = im.convert("RGB"); r = min(PW / im.width, PH / im.height)
    im = im.resize((round(im.width * r), round(im.height * r)), Image.Resampling.LANCZOS)
    c = Image.new("RGB", (PW, PH), (24, 24, 24)); c.paste(im, ((PW - im.width) // 2, (PH - im.height) // 2)); return c
def checker(size, n=16):
    c = Image.new("RGBA", size, (90, 90, 90, 255)); dr = ImageDraw.Draw(c)
    for y in range(0, size[1], n):
        for x in range(0, size[0], n):
            if (x // n + y // n) % 2: dr.rectangle([x, y, x + n - 1, y + n - 1], fill=(130, 130, 130, 255))
    return c
def decomp():
    tiles = [Image.open(pack / "bg.png").convert("RGBA")]
    for f in (["shadow.png"] if (pack / "shadow.png").exists() else []) + man["cels"]:
        im = Image.open(pack / f).convert("RGBA"); c = checker(im.size); c.alpha_composite(im); tiles.append(c)
    tl = Image.open(pack / "tlight.png").convert("RGBA"); k = Image.new("RGBA", tl.size, (0, 0, 0, 255)); k.alpha_composite(tl); tiles.append(k)
    n = len(tiles); cols = 2 if n <= 4 else 3; rows = (n + cols - 1) // cols
    tw, th = PW // cols, PH // rows; c = Image.new("RGB", (PW, PH), (24, 24, 24))
    for i, t in enumerate(tiles):
        t = t.convert("RGB"); r = min(tw / t.width, th / t.height)
        t = t.resize((round(t.width * r) - 4, round(t.height * r) - 4)); c.paste(t, ((i % cols) * tw + 2, (i // cols) * th + 2))
    return c
sim = d / "sim" / "print_k75p.png"
chk = json.loads((d / "check.json").read_text())
panels = [(fit(Image.open(pack / "finished.png")), "imagegen finished shot (reference, not ground truth)"),
          (fit(Image.open(sim)) if sim.exists() else Image.new("RGB", (PW, PH), (40, 0, 0)), "celcam rebuild from the cels (500T > 2383 > K75P)"),
          (decomp(), "decomposition: BG, cels, T-light mask"),
          (fit(Image.open(d / "composite.png")), f"cels composited back: mean dE {chk['mean_dE']}, SSIM {chk['ssim_quarter_res']}")]
S = Image.new("RGB", (2 * PW, 2 * PH + 44), (16, 16, 16)); dr = ImageDraw.Draw(S)
dr.text((10, 2 * PH + 10), man["scene"], fill=(240, 240, 240), font=font)
for i, (p, label) in enumerate(panels):
    x, y = (i % 2) * PW, (i // 2) * PH; S.paste(p, (x, y))
    dr.rectangle([x, y, x + dr.textlength(label, font=font) + 12, y + 28], fill=(0, 0, 0)); dr.text((x + 6, y + 3), label, fill=(255, 255, 255), font=font)
S.save(sys.argv[2], quality=78, method=6)
print(sys.argv[2], (Path(sys.argv[2]).stat().st_size) // 1024, "KB")
