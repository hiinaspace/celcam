"""Packet v3: add the R7 items and questions to the live manifest.

usage: python3 add_r7.py <live manifest.json> <src dir with r7 PNGs> <out packet dir>
Source PNGs are named ladder_<fmt>_s<v>.png and filt_<fmt>_<variant>.png.
Writes <out>/manifest.json and <out>/img/r7_* (new files only).
"""

import json
import os
import sys

from PIL import Image

LIVE, SRC, OUT = sys.argv[1:4]
os.makedirs(f"{OUT}/img", exist_ok=True)
m = json.load(open(LIVE))
m["items"] = [it for it in m["items"] if not it["id"].startswith("r7_")]
m["questions"] = [q for q in m["questions"] if not q["id"].startswith("q9") and q["id"] not in {"q10", "q11", "q12"}]
PITCH = {"academy_35": 10.72, "standard_16": 5.01}
CROP = 384
# Centre of each crop as a fraction of the frame (frame-relative, so both formats match).
REG = {
    "neon_sign": ("Neon sign", (0.869, 0.321)),
    "headlight": ("Headlight", (0.527, 0.562)),
    "sparkle_lamp": ("Street-lamp sparkle", None),
    "sky_wall": ("Sky and wall (fog veil)", (0.300, 0.140)),
    "sparkle_sky": ("Sky sparkle (star filter)", (0.1171, 0.0534)),
}
SPARKLE_CENTRE = json.loads(os.environ.get("SPARKLE_CENTRE", "[0.62, 0.09]"))
REG["sparkle_lamp"] = ("Street-lamp sparkle", tuple(SPARKLE_CENTRE))


def add_item(item_id, title, caption, variants, regions, default_ab):
    vs, crops = [], {r: {} for r in regions}
    boxes = {}
    for key, label, src, fmt, notes in variants:
        im = Image.open(src).convert("RGB")
        dst = f"img/{item_id}_{key}.jpg"
        im.save(f"{OUT}/{dst}", quality=92, subsampling=0)
        w, h = im.size
        vs.append(dict(key=key, label=label, src=dst, w=w, h=h, pitch_um=PITCH[fmt], format=fmt, notes=notes))
        for r in regions:
            cx, cy = REG[r][1]
            x0 = int(min(max(round(cx * w - CROP / 2), 0), w - CROP))
            y0 = int(min(max(round(cy * h - CROP / 2), 0), h - CROP))
            cd = f"img/{item_id}_{key}_{r}.png"
            im.crop((x0, y0, x0 + CROP, y0 + CROP)).save(f"{OUT}/{cd}")
            crops[r][key] = cd
            boxes.setdefault(r, dict(x=x0, y=y0, w=CROP, h=CROP))
    m["items"].append(
        dict(
            id=item_id,
            title=title,
            caption=caption,
            variants=vs,
            crops=[dict(region=r, label=REG[r][0], variants=crops[r], bbox=boxes[r]) for r in regions],
            default_ab=default_ab,
        )
    )


L = lambda f, s: f"{SRC}/ladder_{f}_s{s}.png"  # noqa: E731
F = lambda f, v: f"{SRC}/filt_{f}_{v}.png"  # noqa: E731
LAD = "neon defocus and diffusion declared as a fraction of the frame; s = 1 reproduces the R3 35 mm neon"
add_item(
    "r7_neon_ladder",
    "R7 · Neon softening ladder (both gauges)",
    "The neon T光 pass at three strengths, declared relative to the frame so one setting gives the same look on both gauges. "
    "s = 1 is the previous 35 mm neon (the R3 look). On 16 mm, s = 1 is already half the previous 16 mm blur, which was about s = 2 relative to its frame and is not a rung here. "
    "Main, headlight and windows plates are identical across rungs (cached). Dye-cloud grain, 2383 print MTF, same grain pattern.",
    [
        ("a025", "35 mm · neon s 0.25", L("academy_35", "0.25"), "academy_35", LAD),
        ("a05", "35 mm · neon s 0.5", L("academy_35", "0.5"), "academy_35", LAD),
        ("a1", "35 mm · neon s 1 (R3 look)", L("academy_35", "1"), "academy_35", LAD),
        ("s025", "16 mm · neon s 0.25", L("standard_16", "0.25"), "standard_16", LAD),
        ("s05", "16 mm · neon s 0.5", L("standard_16", "0.5"), "standard_16", LAD),
        ("s1", "16 mm · neon s 1 (half the R3 16 mm blur)", L("standard_16", "1"), "standard_16", LAD),
    ],
    ["neon_sign", "headlight"],
    ["s05", "s1"],
)
for fmt, gauge in [("academy_35", "35 mm"), ("standard_16", "16 mm")]:
    vars_ = [
        ("base", f"{gauge} · neon s 0.5, no lens filter", F(fmt, "base"), fmt, "the ladder's s 0.5 rung"),
        ("fog1", f"{gauge} · fog filter 1", F(fmt, "fog1"), fmt, "lens-front scattering sheet, optical depth 0.15 (prior), HG g 0.98: 86% unscattered"),
        ("fog2", f"{gauge} · fog filter 2", F(fmt, "fog2"), fmt, "optical depth 0.4 (prior): 67% unscattered"),
    ]
    if fmt == "academy_35":
        vars_.append(("cross15", f"{gauge} · cross screen 15 µm on the T光 passes, no point sources", F(fmt, "cross15"), fmt,
                      "4-point, 2 mm line pitch. These passes have no point sources, so no star is expected: it shows the screen is not a bloom"))
    if os.path.exists(F(fmt, "sparkles_base")):
        vars_.append(("sp", f"{gauge} · + T光 sparkle pinholes, no filter", F(fmt, "sparkles_base"), fmt,
                      "a punched black card, back-lit at a declared ratio of 8000; a separate render, so compare it only with the other sparkle variants"))
        if fmt == "standard_16":
            vars_.append(("sp_c50", f"{gauge} · sparkles + cross screen 50 µm", F(fmt, "sparkles_cross50"), fmt,
                          "same lens and filter as 35 mm, so the star has the same length in mm: 2× longer relative to the frame and about 2 stops fainter. Nearly invisible; a 16 mm operator would over-expose the sparkles more"))
        else:
            vars_ += [
                ("sp_c15", f"{gauge} · sparkles + cross screen 15 µm", F(fmt, "sparkles_cross15"), fmt, "4-point, 2 mm pitch, on the T光 passes"),
                ("sp_c50", f"{gauge} · sparkles + cross screen 50 µm", F(fmt, "sparkles_cross50"), fmt, "4-point, 2 mm pitch; wider grooves throw shorter, brighter streaks"),
            ]
        if fmt == "academy_35" and os.path.exists(F(fmt, "sparkles_cross15_6pt")):
            vars_.append(("sp_c15_6", f"{gauge} · sparkles + 6-point cross screen 15 µm", F(fmt, "sparkles_cross15_6pt"), fmt, "three line orientations"))
    if fmt == "academy_35":
        vars_ += [
            ("nx05", "35 mm · neon exposure ×0.5", F(fmt, "neonx0.5"), fmt, "multiple exposure: neon T光 ratio 16 (declared 32)"),
            ("nx2", "35 mm · neon exposure ×2", F(fmt, "neonx2"), fmt, "neon T光 ratio 64"),
        ]
    regions = ["neon_sign", "headlight", "sky_wall"] + (["sparkle_sky", "sparkle_lamp"] if os.path.exists(F(fmt, "sparkles_base")) else [])
    add_item(
        f"r7_filters_{fmt}",
        f"R7 · Lens filters and exposure, {gauge}",
        "Period lens-front filters, applied as physical point-spread functions to each exposure before development (thin element at the lens; "
        "fog checked against a Mitsuba render, cross screen against grating theory). Strengths are unsourced priors. Filters are absolute (mm on the film, same lens on both gauges), not frame-relative; the T光 softening is. "
        "Opaque-groove model: real star filters with V-grooves may throw longer streaks. Same grain pattern in every variant except the sparkle set, which is its own render.",
        vars_,
        regions,
        ["base", "fog1"],
    )
qs = [
    dict(id="q9", item="r7_neon_ladder",
         text="16 mm: does the neon at s 0.5 read as a better period T光 glow than at s 1? (Swap to a1 for the 35 mm R3 look you commented on.)",
         compare=dict(item="r7_neon_ladder", a="s05", b="s1", region="neon_sign", zoom="fit")),
    dict(id="q10", item="r7_neon_ladder",
         text="At the same frame-relative setting (s 0.5), do the 35 mm and 16 mm neon glows read as the same effect relative to the picture?",
         compare=dict(item="r7_neon_ladder", a="a05", b="s05", region="neon_sign", zoom="fit")),
    dict(id="q11", item="r7_filters_academy_35",
         text="Does fog filter 1 read as a period fog filter on the lens rather than a digital bloom? (Second look: the sky-and-wall crop at 1:1.)",
         compare=dict(item="r7_filters_academy_35", a="base", b="fog1", zoom="fit")),
]
if any(it["id"] == "r7_filters_academy_35" and any(v["key"] == "sp_c15" for v in it["variants"]) for it in m["items"]):
    qs.append(dict(id="q12", item="r7_filters_academy_35",
                   text="Do the sparkle highlights with the cross screen read as a period star filter (not a drawn or digital sparkle)?",
                   compare=dict(item="r7_filters_academy_35", a="sp", b="sp_c15", region="sparkle_sky", zoom="1:1")))
m["questions"] += qs
json.dump(m, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)
new = sorted(os.listdir(f"{OUT}/img"))
tot = sum(os.path.getsize(f"{OUT}/img/{f}") for f in new)
print("new files", len(new), "MB %.1f" % (tot / 1e6))
