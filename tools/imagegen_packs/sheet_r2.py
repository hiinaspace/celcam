"""Round-2 review still: imagegen reference | r2 rebuild ; r1 rebuild | zoom r1 vs r2 on what changed.

usage: sheet_r2.py <scene_dir> <r1_print.png> <r2_print.png> <zoom x0,y0,x1,y1 as frame fractions> <what changed> <out>
"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

d = Path(sys.argv[1]); r1 = Image.open(sys.argv[2]).convert("RGB"); r2 = Image.open(sys.argv[3]).convert("RGB")
zx0, zy0, zx1, zy1 = (float(v) for v in sys.argv[4].split(",")); what = sys.argv[5]; out = sys.argv[6]
PW, PH = 800, 583
try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
except OSError:
    font = ImageFont.load_default()
def fit(im):
    r = min(PW / im.width, PH / im.height); im = im.resize((round(im.width * r), round(im.height * r)), Image.Resampling.LANCZOS)
    c = Image.new("RGB", (PW, PH), (24, 24, 24)); c.paste(im, ((PW - im.width) // 2, (PH - im.height) // 2)); return c
fin = Image.open(d / "pack/finished.png").convert("RGB"); cw = round(1024 * 4096 / 2986); x0 = (1536 - cw) // 2
fin = fin.crop((x0, 0, x0 + cw, 1024))  # same 1.37 framing as the sim
def zoom(im):
    w, h = im.size; return im.crop((round(zx0 * w), round(zy0 * h), round(zx1 * w), round(zy1 * h)))
z1, z2 = zoom(r1), zoom(r2); zw = PW // 2
z = Image.new("RGB", (PW, PH), (24, 24, 24))
for i, im in enumerate((z1, z2)):
    r = min(zw / im.width, PH / im.height); im = im.resize((round(im.width * r) - 4, round(im.height * r) - 4), Image.Resampling.LANCZOS)
    z.paste(im, (i * zw + 2, (PH - im.height) // 2))
panels = [(fit(fin), "imagegen reference (cropped to the 1.37 gate)"), (fit(r2), "round 2 rebuild"),
          (fit(r1), "round 1 rebuild"), (z, "zoom: round 1 | round 2")]
S = Image.new("RGB", (2 * PW, 2 * PH + 44), (16, 16, 16)); dr = ImageDraw.Draw(S)
dr.text((10, 2 * PH + 10), f"{d.name}: {what}", fill=(240, 240, 240), font=font)
for i, (p, label) in enumerate(panels):
    x, y = (i % 2) * PW, (i // 2) * PH; S.paste(p, (x, y))
    dr.rectangle([x, y, x + dr.textlength(label, font=font) + 12, y + 28], fill=(0, 0, 0)); dr.text((x + 6, y + 3), label, fill=(255, 255, 255), font=font)
S.save(out, quality=78, method=6); print(out, Path(out).stat().st_size // 1024, "KB")
