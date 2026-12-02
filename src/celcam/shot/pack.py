"""Owner pack for a set of hero renders: fixed 1:1 crops and a pins.json.

Each variant directory (one ``celcam shot`` output) is cropped at the same native-pixel
boxes, for the print, the main-only print and the digital comparator, so the four named
regions can be flipped between variants at 1:1.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from celcam.scene.cel_import import read_png, write_png_rgba

CROP_PX = 384
#: Named regions, as (x, y) fractions of the frame: the crop is centred there.
REGIONS: dict[str, tuple[float, float]] = {
    "headlight": (0.527, 0.562),
    "neon_sign": (0.869, 0.321),
    "scooter_ink_line": (0.576, 0.670),
    "dark_wall_sky_grain": (0.300, 0.140),
}
SOURCES = {
    "": "print_k75p.png",
    "_main_only": "print_k75p_main_only.png",
    "_comparator": "DIGITAL_COMPARATOR_flat_composite.png",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_box(width: int, height: int, region: str) -> tuple[int, int, int, int]:
    cx, cy = REGIONS[region]
    x0 = int(np.clip(round(cx * width - CROP_PX / 2), 0, width - CROP_PX))
    y0 = int(np.clip(round(cy * height - CROP_PX / 2), 0, height - CROP_PX))
    return x0, y0, x0 + CROP_PX, y0 + CROP_PX


def make_pack(root: Path, variants: list[str]) -> dict[str, Any]:
    crops = root / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    pins: dict[str, Any] = {"crop_px": CROP_PX, "regions": {}, "variants": {}}
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    pins["commit"] = git
    pins["worktree_dirty"] = dirty
    for variant in variants:
        d = root / variant
        metrics = json.loads((d / "metrics.json").read_text())
        render = metrics["render"]
        outputs: dict[str, str] = {}
        for suffix, name in SOURCES.items():
            image = read_png(d / name)[..., :3]
            h, w = image.shape[:2]
            for region in REGIONS:
                x0, y0, x1, y1 = crop_box(w, h, region)
                pins["regions"][region] = {
                    "x_fraction": REGIONS[region][0],
                    "y_fraction": REGIONS[region][1],
                }
                out = write_png_rgba(
                    np.ascontiguousarray(image[y0:y1, x0:x1]),
                    crops / f"{region}_{variant}{suffix}.png",
                )
                outputs[f"crops/{region}_{variant}{suffix}.png"] = sha256(out)
                pins["variants"].setdefault(variant, {}).setdefault("crop_boxes", {})[
                    region
                ] = [
                    x0,
                    y0,
                    x1,
                    y1,
                ]
        for name in (*SOURCES.values(), "metrics.json", "print_k75p_linear.exr"):
            outputs[f"{variant}/{name}"] = sha256(d / name)
        pins["variants"][variant].update(
            spec_hash=metrics["spec_hash"],
            spec_file_sha256=metrics["spec_file_sha256"],
            art_sha256=metrics["source_image_sha256"],
            format=metrics["format"]["name"],
            width=render["width"],
            height=render["height"],
            film_pitch_um=render["film_pitch_um"],
            spp=render["spp"],
            seed=render["seed"],
            variant=render["variant"],
            outputs=outputs,
            checks=metrics["checks"],
            timings_s=metrics["timings_s"],
        )
    (root / "pins.json").write_text(json.dumps(pins, indent=2) + "\n")
    return pins
