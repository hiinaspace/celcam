"""T-light sparkle masks: pinholes punched in a black card (R7).

``python assets/shots/night_street/make_sparkles.py`` writes ``t_sparkles.png`` next to
each format's committed rasters (``.`` and ``academy_35/``), deterministically, with no
random numbers. Positions are in the generator's 1536 x 1121 SVG grid (see
``generate.py``); each pinhole is a hard-edged disc of diameter 0.15 % of the frame width
(6.1 px at 4096, a 0.5 mm punch on a 12-field cel).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from celcam.scene.cel_import import read_png, write_png_rgba

HERE = Path(__file__).resolve().parent
W, H = 1536, 1121
DIAMETER_FRACTION = 0.0015

PINHOLES: dict[str, tuple[float, float]] = {
    "lamp_bulb": (944.0, 110.0),  # the painted lamp glass under the hood
    "glint_headlight_rim": (779.0, 613.0),  # chrome ring of the scooter headlight
    "glint_handlebar_grip": (912.0, 583.0),
    "glint_handlebar_stem": (884.0, 587.0),
    "sky_1": (180.0, 60.0),
    "sky_2": (380.0, 140.0),
    "sky_3": (640.0, 70.0),
    "sky_4": (1400.0, 90.0),
}


def sparkle_mask(height: int, width: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    r = DIAMETER_FRACTION * width / 2.0
    mask = np.zeros((height, width), bool)
    for x, y in PINHOLES.values():
        cx, cy = x * width / W, y * height / H
        mask |= (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r
    return mask


def main() -> None:
    for folder in (HERE, HERE / "academy_35"):
        height, width = read_png(folder / "t_neon.png").shape[:2]
        mask = sparkle_mask(height, width)
        rgb = np.repeat((mask[..., None] * 255).astype(np.uint8), 3, axis=-1)
        write_png_rgba(rgb, folder / "t_sparkles.png")
        print(folder.name, (height, width), f"open px {int(mask.sum())}")


if __name__ == "__main__":
    main()
