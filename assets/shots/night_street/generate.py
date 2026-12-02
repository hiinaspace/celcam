#!/usr/bin/env python3
"""Author the 'night street' hero shot: SVG sources -> PNG layers for ``celcam shot``.

Run from the repository root::

    nix develop -c uv run python assets/shots/night_street/generate.py [--width 1536]

Needs the ``resvg`` binary (in the dev shell). It writes, next to this file:

* ``*.svg``        the sources (this script is their only author)
* ``background.png``            painted board, 8-bit sRGB RGB (soft gradients dithered +-1 code)
* ``<cel>_ink.png``             RGBA, straight alpha, binary coverage, colour-trace lines
* ``<cel>_paint.png``           RGBA paint-ID map (R=G=B=ID, alpha binary)
* ``t_<name>.png``              T-light masks (white = glows), binary, full field

Everything with a coverage contract is rendered with ``shape-rendering="crispEdges"``
so there is no antialiasing to threshold: the importer is run on the result and
fails the build if any alpha is soft.

The art is deliberately simple: flat paint, a line, a few airbrushed gradients on
the background painting. The T-light holes (headlight lens, three upstairs windows,
the neon sign) are painted *black* in the artwork, which is what keeps the first
exposure from exposing them, and the masks are the same shapes choked by 2 px.

Authoring aspect is 1536 x 1121 (1.370), which frames both STANDARD_16 (1.3695) and
ACADEMY_35 (1.3714) to within half a film pixel only up to ~768 px. Past that the two
gates need their own raster height, so ``generate.py`` writes one raster set per format:
``./`` (standard_16, 4096 x 2990) and ``./academy_35/`` (4096 x 2986). Both are 2x the
largest hero render (2048 px); ``--width`` rasterises another size. Every coordinate
below is in 1536-wide SVG units and is scaled.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 1536, 1121  # SVG coordinate grid; every coordinate below is in these units
RASTER_WIDTH = 4096  # committed rasters: 2x the largest hero render (2048 px wide)
CHOKE = 2  # px: T masks are the black holes shrunk by this much

# --------------------------------------------------------------------------------------
# T-light holes. Each is (kind, params); `hole(...)` draws it, `mask(...)` draws it choked.
# --------------------------------------------------------------------------------------
HEADLIGHT = ("circle", (798, 638, 27))
WINDOWS = [("rect", (x, 402, 90, 92)) for x in (600, 760, 920)]
NEON = [
    ("ring", (1220, 312, 240, 98, 22, 13)),  # rounded-rect outline: x, y, w, h, radius, stroke
    (
        "poly",
        (
            (1296, 338),
            (1384, 338),
            (1340, 376),
            (1340, 392),
            (1362, 392),
            (1362, 398),
            (1318, 398),
            (1318, 392),
            (1340, 392),
            (1340, 376),
        ),
    ),  # a cocktail glass
]


def svg_shape(shape, fill: str, choke: int = 0, stroke_only: str | None = None) -> str:
    kind, p = shape
    if kind == "circle":
        x, y, r = p
        return f'<circle cx="{x}" cy="{y}" r="{r - choke}" fill="{fill}"/>'
    if kind == "rect":
        x, y, w, h = p
        return (
            f'<rect x="{x + choke}" y="{y + choke}" width="{w - 2 * choke}" '
            f'height="{h - 2 * choke}" fill="{fill}"/>'
        )
    if kind == "ring":
        x, y, w, h, rad, sw = p
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="none" '
            f'stroke="{fill}" stroke-width="{sw - 2 * choke}"/>'
        )
    if kind == "poly":
        pts = " ".join(f"{a},{b}" for a, b in p)
        return f'<polygon points="{pts}" fill="{fill}"/>'
    raise ValueError(kind)


def svg_doc(body: str, bg: str | None = None, crisp: bool = True) -> str:
    rendering = ' shape-rendering="crispEdges"' if crisp else ""
    back = f'<rect width="{W}" height="{H}" fill="{bg}"/>' if bg else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}"{rendering}>{back}{body}</svg>\n'
    )


# --------------------------------------------------------------------------------------
# Background painting (gouache-like flat areas + a few airbrushed gradients). AA allowed.
# --------------------------------------------------------------------------------------
BLACK_PAINT = "#050505"


def background_svg() -> str:
    defs = """
<defs>
  <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#1f3a8c"/><stop offset="0.55" stop-color="#3a3aa0"/>
    <stop offset="0.85" stop-color="#8a4a9c"/><stop offset="1" stop-color="#d46c7c"/>
  </linearGradient>
  <linearGradient id="shopglow" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#fae6ae"/><stop offset="1" stop-color="#e0b068"/>
  </linearGradient>
  <radialGradient id="spill" cx="0.5" cy="0.5" r="0.5">
    <stop offset="0" stop-color="#d8b26a" stop-opacity="0.55"/>
    <stop offset="1" stop-color="#d8b26a" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="road" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#3e3852"/><stop offset="1" stop-color="#221e30"/>
  </linearGradient>
</defs>"""
    parts = [defs, f'<rect width="{W}" height="620" fill="url(#sky)"/>']
    # far skyline
    parts.append(
        '<polygon fill="#2c2a6a" points="0,330 0,520 1536,520 1536,300 1480,300 1480,262 '
        "1420,262 1420,330 1350,330 1350,210 1290,210 1290,300 1130,300 1130,250 1060,250 "
        "1060,330 700,330 700,280 640,280 640,360 420,360 420,300 360,300 360,350 180,350 "
        '180,290 110,290 110,330"/>'
    )
    for x, y in (
        (130, 310),
        (150, 310),
        (380, 322),
        (1070, 270),
        (1300, 232),
        (1320, 232),
        (1440, 282),
        (680, 300),
        (1100, 275),
    ):
        parts.append(f'<rect x="{x}" y="{y}" width="12" height="14" fill="#cfa955"/>')
    # left building
    parts.append('<rect x="0" y="230" width="520" height="560" fill="#56497a"/>')
    parts.append('<rect x="0" y="230" width="520" height="560" fill="#46396a" opacity="0"/>')
    parts.append('<rect x="440" y="230" width="80" height="560" fill="#463b68"/>')
    for r in range(4):
        for c in range(3):
            x, y = 50 + c * 135, 290 + r * 120
            lit = (r, c) in ((0, 1), (2, 0), (3, 2))
            parts.append(
                f'<rect x="{x}" y="{y}" width="80" height="70" '
                f'fill="{"#f2cc6a" if lit else "#231d3c"}"/>'
            )
    parts.append('<rect x="0" y="228" width="520" height="14" fill="#6a5d90"/>')
    # central shop building
    parts.append('<rect x="520" y="330" width="630" height="450" fill="#6b5266"/>')
    parts.append('<rect x="520" y="330" width="630" height="14" fill="#8a7390"/>')
    parts.append('<rect x="1100" y="330" width="50" height="450" fill="#573f55"/>')
    # shop sign band
    parts.append('<rect x="560" y="505" width="540" height="46" fill="#34263f"/>')
    for i in range(7):
        parts.append(
            f'<rect x="{585 + i * 74}" y="517" width="44" height="22" fill="#f4e4b4"/>'
        )
    # awning
    for i in range(9):
        col = "#d4504a" if i % 2 == 0 else "#f4e8c4"
        x0 = 540 + i * 62
        parts.append(
            f'<polygon fill="{col}" points="{x0},560 {x0 + 62},560 {x0 + 66},612 {x0 - 4},612"/>'
        )
    # shop window (painted lit interior, airbrushed) and door
    parts.append('<rect x="560" y="622" width="380" height="140" fill="url(#shopglow)"/>')
    parts.append('<rect x="960" y="622" width="110" height="158" fill="#432f46"/>')
    parts.append('<rect x="976" y="640" width="78" height="140" fill="#d8aa62"/>')
    for i, (sx, sh) in enumerate(((590, 70), (680, 54), (770, 80), (860, 60))):
        parts.append(f'<rect x="{sx}" y="{762 - sh}" width="64" height="{sh}" fill="#5a3f44"/>')
    parts.append('<rect x="560" y="760" width="520" height="22" fill="#3a2c3c"/>')
    # upstairs windows frames (T-light holes are painted black inside)
    for _k, (x, y, w, h) in WINDOWS:
        parts.append(
            f'<rect x="{x - 8}" y="{y - 8}" width="{w + 16}" height="{h + 16}" fill="#38283e"/>'
        )
    # right building + neon sign board
    parts.append('<rect x="1150" y="150" width="386" height="640" fill="#544c78"/>')
    parts.append('<rect x="1150" y="150" width="386" height="12" fill="#7a7098"/>')
    parts.append('<rect x="1196" y="282" width="288" height="152" rx="14" fill="#221c33"/>')
    for r in range(3):
        for c in range(2):
            x, y = 1190 + c * 160, 480 + r * 90
            parts.append(f'<rect x="{x}" y="{y}" width="110" height="64" fill="#2a2244"/>')
    parts.append('<rect x="1330" y="660" width="60" height="30" fill="#f0c864"/>')
    # sidewalk, curb, road, airbrushed light spill
    parts.append('<rect x="0" y="780" width="1536" height="64" fill="#615773"/>')
    parts.append('<rect x="0" y="840" width="1536" height="10" fill="#837a99"/>')
    parts.append(f'<rect x="0" y="850" width="{W}" height="{H - 850}" fill="url(#road)"/>')
    parts.append('<ellipse cx="760" cy="880" rx="420" ry="46" fill="url(#spill)"/>')
    parts.append('<ellipse cx="1330" cy="868" rx="260" ry="30" fill="#4a3a78" opacity="0.18"/>')
    for x in (120, 520, 980):
        parts.append(
            f'<polygon fill="#aca6bc" points="{x},1030 {x + 190},1030 {x + 205},1048 {x - 15},1048"/>'
        )
    # T-light holes on the background: painted black. (The headlight hole is on the
    # scooter cel, not here.)
    for hole in [*WINDOWS, *NEON]:
        parts.append(svg_shape(hole, BLACK_PAINT))
    return svg_doc("".join(parts), crisp=False)


# --------------------------------------------------------------------------------------
# Cels. Each shape is (paint_id, svg_path_d, ink_colour_or_None); ink strokes follow.
# --------------------------------------------------------------------------------------
CEL_PALETTES = {
    "scooter": {
        "1": "#d63a34",  # body red
        "2": "#6e1f33",  # body shadow tone (kage-iro)
        "3": "#1d1b25",  # rubber
        "5": "#a9aab8",  # chrome
        "6": "#5c5d72",  # chrome shadow tone
        "7": "#2a2530",  # seat
        "9": "#e0352a",  # tail light
        "11": "#050505",  # headlight lens: black, the T-light hole
    },
    "lamp_post": {
        "1": "#3e5d54",  # post
        "2": "#24362f",  # post shadow tone
        "3": "#2a3340",  # hood
        "5": "#f1e4aa",  # painted lamp glass
        "6": "#b09f62",  # lamp glass shadow tone
    },
}

INK_DARK_RED = "#3a1020"
INK_BLACK = "#0b0a10"
INK_TEAL = "#102a2a"
INK_SLATE = "#1f2a3c"


def circle_d(cx, cy, r):
    return f"M {cx - r} {cy} a {r} {r} 0 1 0 {2 * r} 0 a {r} {r} 0 1 0 {-2 * r} 0 Z"


def scooter_shapes():
    """(id, d, ink) back to front; ink=None means no outline for that fill."""
    s = []
    # wheels first (body covers their tops)
    s.append((3, circle_d(800, 975, 72), INK_BLACK))
    s.append((3, circle_d(1250, 975, 76), INK_BLACK))
    s.append((5, circle_d(800, 975, 34), INK_BLACK))
    s.append((6, "M 800 975 m -34 0 a 34 34 0 0 0 68 0 a 20 20 0 0 1 -68 0 Z", None))
    s.append((5, circle_d(1250, 975, 36), INK_BLACK))
    s.append((6, "M 1250 975 m -36 0 a 36 36 0 0 0 72 0 a 21 21 0 0 1 -72 0 Z", None))
    s.append((3, circle_d(800, 975, 11), None))
    s.append((3, circle_d(1250, 975, 11), None))
    # rear body (+ shadow tone underneath)
    body = "M 1070 905 C 1060 800 1085 715 1160 700 C 1240 688 1330 720 1352 830 C 1362 880 1352 915 1340 935 L 1180 935 L 1100 925 Z"
    s.append((1, body, INK_DARK_RED))
    s.append(
        (
            2,
            "M 1085 880 C 1150 908 1262 902 1352 862 C 1358 892 1352 918 1340 935 L 1180 935 L 1100 925 Z",
            None,
        )
    )
    # floorboard
    s.append((1, "M 925 880 L 1090 880 L 1090 925 L 925 925 Z", INK_DARK_RED))
    s.append((2, "M 925 910 L 1090 910 L 1090 925 L 925 925 Z", None))
    # leg shield
    shield = "M 850 640 C 838 700 832 790 856 905 L 935 905 C 925 810 925 720 925 650 Z"
    s.append((1, shield, INK_DARK_RED))
    s.append(
        (2, "M 843 820 C 848 858 852 884 856 905 L 935 905 C 933 880 931 850 931 820 Z", None)
    )
    # front fender
    s.append(
        (
            1,
            "M 715 965 C 715 900 765 878 815 880 C 860 882 890 915 892 945 L 872 945 C 868 922 845 905 812 904 C 778 903 745 922 742 965 Z",
            INK_DARK_RED,
        )
    )
    s.append(
        (
            2,
            "M 742 965 C 745 922 778 903 812 904 C 845 905 868 922 872 945 L 866 945 C 860 930 838 912 812 912 C 785 911 756 928 752 965 Z",
            None,
        )
    )
    # seat
    s.append(
        (
            7,
            "M 1000 706 C 1060 690 1180 676 1262 700 C 1275 705 1272 722 1255 724 L 1010 735 C 995 735 990 715 1000 706 Z",
            INK_BLACK,
        )
    )
    # handlebar stem + grip
    s.append((6, "M 868 640 L 884 640 L 912 592 L 898 586 Z", INK_SLATE))
    s.append((3, "M 880 586 C 895 574 925 578 940 590 C 930 602 900 600 880 586 Z", INK_BLACK))
    # headlight housing (chrome) and the lens (black = T-light hole)
    s.append((5, circle_d(806, 640, 42), INK_SLATE))
    s.append((6, "M 806 640 m -42 0 a 42 42 0 0 0 84 0 a 36 36 0 0 1 -84 0 Z", None))
    s.append((11, circle_d(798, 638, 27), INK_BLACK))
    # tail light
    s.append((9, "M 1334 785 L 1354 785 L 1354 832 L 1334 832 Z", INK_DARK_RED))
    return s


def windscreen_ink() -> list[str]:
    """Clear plexi screen: an ink outline and two glare strokes, no paint inside."""
    return [
        f'<path d="M 868 612 C 866 570 880 520 905 470 L 930 482 C 915 530 910 575 915 612 Z" '
        f'fill="none" stroke="{INK_SLATE}" stroke-width="5" stroke-linejoin="round"/>',
        f'<path d="M 892 590 L 904 520" fill="none" stroke="{INK_SLATE}" stroke-width="5"/>',
        f'<path d="M 906 596 L 914 560" fill="none" stroke="{INK_SLATE}" stroke-width="5"/>',
    ]


def lamp_post_shapes():
    s = []
    # post (in front of the scooter's rear body), with kage-iro stripe on the shadow side
    s.append((1, "M 1148 120 L 1176 120 L 1176 1121 L 1148 1121 Z", INK_TEAL))
    s.append((2, "M 1166 120 L 1176 120 L 1176 1121 L 1166 1121 Z", None))
    s.append((2, "M 1148 540 L 1176 540 L 1176 556 L 1148 556 Z", None))
    # base flange
    s.append((3, "M 1128 1040 L 1196 1040 L 1204 1121 L 1120 1121 Z", INK_TEAL))
    # arm curving left over the shop
    s.append(
        (
            1,
            "M 1148 170 C 1148 110 1090 84 960 84 L 960 106 C 1070 106 1126 130 1148 190 Z",
            INK_TEAL,
        )
    )
    s.append(
        (
            2,
            "M 1148 190 C 1126 130 1070 106 960 106 L 960 112 C 1062 112 1118 136 1148 206 Z",
            None,
        )
    )
    # lamp head: hood + painted glass underneath
    s.append(
        (
            3,
            "M 880 70 L 1000 70 C 1016 70 1024 84 1018 96 L 870 96 C 864 84 868 70 880 70 Z",
            INK_BLACK,
        )
    )
    s.append((5, "M 884 96 L 1004 96 L 996 124 L 892 124 Z", INK_BLACK))
    s.append((6, "M 892 116 L 996 116 L 996 124 L 892 124 Z", None))
    return s


def cel_svgs(shapes, extra_ink: list[str] | None = None):
    ids = []
    inks = []
    for pid, d, ink in shapes:
        ids.append(f'<path d="{d}" fill="rgb({pid},{pid},{pid})"/>')
        if ink is not None:
            inks.append(
                f'<path d="{d}" fill="none" stroke="{ink}" stroke-width="5" stroke-linejoin="round"/>'
            )
    inks.extend(extra_ink or [])
    return svg_doc("".join(ids)), svg_doc("".join(inks))


def t_mask_svg(shapes) -> str:
    body = "".join(svg_shape(s, "#ffffff", choke=CHOKE) for s in shapes)
    return svg_doc(body, bg="#000000")


# --------------------------------------------------------------------------------------
def rasterise(svg: Path, png: Path, width: int) -> None:
    exe = shutil.which("resvg")
    if exe is None:
        sys.exit("resvg not found; run inside `nix develop` (flake.nix provides it)")
    subprocess.run([exe, "-w", str(width), str(svg), str(png)], check=True)


def dither_background(png: Path, seed: int = 11) -> None:
    """+-1 code triangular dither: breaks 8-bit contours in the dark sky/road gradients."""
    from celcam.scene.cel_import import read_png, write_png_rgba

    img = read_png(png)[..., :3].astype(np.int16)
    rng = np.random.default_rng(seed)
    noise = rng.integers(-1, 2, size=img.shape[:2], dtype=np.int16)
    out = np.clip(img + noise[..., None], 0, 255).astype(np.uint8)
    write_png_rgba(out, png)


def build(fmt_name: str, out_dir: Path, width: int, dither: bool) -> None:
    """Rasterise every layer for one film format into ``out_dir``.

    The raster height is ``2 * height_px(2048)`` of the format (at the default width), so
    the art frames that gate's aspect to within half a film pixel at render widths up
    to ``width / 2``. The SVG is scaled non-uniformly (<0.2%) to land on that height.
    """
    from celcam.optics.film_format import film_format

    fmt = film_format(fmt_name)
    height = round(fmt.height_px(width // 2) * 2)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: dict[str, str] = {"background": background_svg()}
    for name, shapes, extra in (
        ("scooter", scooter_shapes(), windscreen_ink()),
        ("lamp_post", lamp_post_shapes(), None),
    ):
        paint, ink = cel_svgs(shapes, extra)
        jobs[f"{name}_paint"] = paint
        jobs[f"{name}_ink"] = ink
    jobs["t_headlight"] = t_mask_svg([HEADLIGHT])
    jobs["t_windows"] = t_mask_svg(WINDOWS)
    jobs["t_neon"] = t_mask_svg(NEON)

    for stem, svg_text in jobs.items():
        head = f'width="{W}" height="{H}" viewBox="0 0 {W} {H}"'
        assert head in svg_text
        svg_text = svg_text.replace(
            head,
            f'width="{width}" height="{height}" viewBox="0 0 {W} {H}" '
            'preserveAspectRatio="none"',
            1,
        )
        svg = out_dir / f"{stem}.svg"
        svg.write_text(svg_text, encoding="utf-8")
        png = out_dir / f"{stem}.png"
        rasterise(svg, png, width)
        if stem == "background" and dither:
            dither_background(png)
        print(f"{fmt_name}/{stem}: {png.stat().st_size / 1024:.0f} KiB")

    # Fail the build if the artwork breaks the cel contract.
    from celcam.scene.cel_import import import_cel, read_binary_mask

    for name in ("scooter", "lamp_post"):
        cel = import_cel(
            name,
            out_dir / f"{name}_ink.png",
            out_dir / f"{name}_paint.png",
            {int(k): v for k, v in CEL_PALETTES[name].items()},
        )
        assert cel.shape == (height, width), (cel.shape, height, width)
        print(f"{fmt_name}/{name}: coverage {cel.coverage.mean():.3f}, shape {cel.shape}, ok")
    for stem in ("t_headlight", "t_windows", "t_neon"):
        _mask, _info = read_binary_mask(out_dir / f"{stem}.png")
        print(f"{fmt_name}/{stem}: open fraction {_mask.mean():.4f}, ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=RASTER_WIDTH)
    ap.add_argument("--no-dither", action="store_true")
    args = ap.parse_args()
    build("standard_16", HERE, args.width, not args.no_dither)
    build("academy_35", HERE / "academy_35", args.width, not args.no_dither)


if __name__ == "__main__":
    main()
