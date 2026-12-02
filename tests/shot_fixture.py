"""Helpers shared by the shot tests: build tiny shots in a temp dir and render raw layers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from celcam.film import load_vision3_500t
from celcam.optics.film_format import STANDARD_16
from celcam.render import render
from celcam.scene.cel_import import write_png_rgba
from celcam.shot.run import Timings, load_assets, render_layers
from celcam.shot.scene import main_scene, solve_geometry, stack_z
from celcam.shot.spec import LoadedShot, ShotSpec

AUTH_W, AUTH_H = 1536, 1121


def f_marker(shape=(AUTH_H, AUTH_W), cx=0.62, cy=0.38, scale=1.0) -> np.ndarray:
    """An asymmetric F (stem + long top arm + short middle arm), authoring pixels."""
    h, w = shape
    m = np.zeros(shape, dtype=bool)
    x0, y0 = int(cx * w), int(cy * h)
    stem_w, stem_h = int(70 * scale), int(400 * scale)
    m[y0 - stem_h // 2 : y0 + stem_h // 2, x0 - stem_w // 2 : x0 + stem_w // 2] = True
    top = y0 - stem_h // 2
    m[top : top + int(70 * scale), x0 - stem_w // 2 : x0 - stem_w // 2 + int(280 * scale)] = (
        True
    )
    mid = y0 - int(20 * scale)
    m[mid : mid + int(70 * scale), x0 - stem_w // 2 : x0 - stem_w // 2 + int(190 * scale)] = (
        True
    )
    return m


def write_cel(tmp: Path, name: str, coverage: np.ndarray, srgb=(10, 10, 10)) -> None:
    ink = np.zeros((*coverage.shape, 4), dtype=np.uint8)
    ids = np.zeros((*coverage.shape, 4), dtype=np.uint8)
    ids[coverage, 0] = ids[coverage, 1] = ids[coverage, 2] = 1
    ids[coverage, 3] = 255
    write_png_rgba(ink, tmp / f"{name}_ink.png")
    write_png_rgba(ids, tmp / f"{name}_paint.png")


def make_loaded(tmp: Path, cels: dict[str, np.ndarray], bg_srgb=(150, 150, 150)) -> LoadedShot:
    bg = np.empty((AUTH_H, AUTH_W, 3), dtype=np.uint8)
    bg[...] = bg_srgb
    write_png_rgba(bg, tmp / "bg.png")
    layers: list[dict] = [{"kind": "background", "name": "bg", "image": "bg.png"}]
    for name, cov in cels.items():
        write_cel(tmp, name, cov)
        layers.append(
            {
                "kind": "cel",
                "name": name,
                "ink": f"{name}_ink.png",
                "paint_id": f"{name}_paint.png",
                "palette": {"1": "#0a0a0a"},
            }
        )
    spec = ShotSpec.model_validate(
        {
            "name": "fixture",
            "film": {"format": "standard_16", "grain": False, "halation": False},
            "stock": {"id": "kodak_vision3_500t", "stand_in_for": "test"},
            "lens": {"f_number": 5.6, "focus_layer": layers[-1]["name"]},
            "stand": {"field_width_mm": 304.8},
            "layers": layers,
        }
    )
    return LoadedShot(spec=spec, spec_path="-", spec_file_sha256="-", asset_dir=str(tmp))


def render_raw(
    loaded: LoadedShot, tmp: Path, *, width: int, spp: int, seed: int = 0, render_fn=render
):
    spec = loaded.spec
    assets = load_assets(loaded)
    fmt = STANDARD_16
    height = fmt.height_px(width)
    zs = stack_z(spec)
    geom = solve_geometry(spec, fmt, width, height, zs[spec.lens.focus_layer])
    sheet = (geom.field_w_m / 2, geom.field_w_m / 2 * AUTH_H / AUTH_W)
    scene = main_scene(
        spec,
        geom,
        load_vision3_500t().bands(),
        background_png=loaded.asset("bg.png"),
        cels=assets["cels"],
        asset_dir=tmp / "work",
        spp=spp,
        seed=seed,
        sheet_hw=sheet,
    )
    return render_layers(scene, spp, seed, render_fn, Timings({}), "main")
