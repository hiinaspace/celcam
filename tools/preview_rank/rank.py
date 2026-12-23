"""Does the draft preview put shots, and settings of one shot, in the same order as the trace?

  nix develop -c uv run python tools/preview_rank/rank.py TRACE_DIR OUT [--jobs 2]

CELCAM_RANK_SHOTS is the directory that the paths in shots.json start from. TRACE_DIR holds
seed0/ and seed1/ from trace_refs.py. Each print is reduced to the numbers a person would
compare shots by. For every pair, the two trace seeds say how far apart the pair must be
before the tracer itself can order it; the draft has to agree on every such pair. A coarse
grid of colours is compared as well, to catch artwork in the wrong place.

* across shots: the reference shots against each other, as declared;
* within a shot: a ladder of transmitted-light and overall exposure settings. The traced
  ladder rescales the traced plates, which is exact (film exposure is linear in each light).

The measures were fixed before any result was looked at, except the threshold for "burn".
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MEASURES = {
    "burn": "share of the frame within 3 L* of the print's own white, log10",
    "glow": "share that is bright and coloured (L* > 60, C* > 20), log10",
    "level": "mean L*",
    "black": "5th-percentile L*",
    "contrast": "L* p99 minus median",
    "colour": "95th-percentile C*",
    "texture": "L* detail finer than 1/256 of the width, median over midtone tiles",
}
#: L* of clear 2383 print in the K75P projector, the brightest any print can be. (The first run
#: used L* > 95, which no print reaches, so "burn" ordered nothing.)
PRINT_WHITE = 94.55
T_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
STOPS = (-1.0, -0.5, 0.5, 1.0)
#: Smallest difference worth ordering, whatever the seed noise: below this nobody sees it.
JND = {"burn": 0.05, "glow": 0.05, "level": 0.5, "black": 0.5, "contrast": 1.0, "colour": 1.0,
       "texture": 0.1}  # fmt: skip


def measures(srgb: np.ndarray, common: int = 512) -> dict[str, float]:
    """Look measures of an sRGB8 print, on a common 512 px grid."""
    from celcam.shot.preview import box_downsample
    from celcam.shot.preview_metrics import srgb8_to_lab, srgb8_to_linear

    if srgb.shape[1] != common:
        h = round(srgb.shape[0] * common / srgb.shape[1])
        lin = np.clip(box_downsample(srgb8_to_linear(srgb).astype(np.float32), h, common), 0, 1)
        srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
        srgb = np.rint(srgb * 255).astype(np.uint8)
    lab = srgb8_to_lab(srgb)
    light, chroma = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    floor = 1.0 / light.size
    h, w = (light.shape[0] // 16) * 16, (light.shape[1] // 16) * 16
    fine = light[:h, :w] - _smooth(light)[:h, :w]
    tiles = fine.reshape(h // 16, 16, w // 16, 16).std(axis=(1, 3))
    mid = light[:h, :w].reshape(h // 16, 16, w // 16, 16).mean(axis=(1, 3))
    sel = (mid > 15) & (mid < 85)
    return {
        "burn": float(np.log10((light > PRINT_WHITE - 3).mean() + floor)),
        "glow": float(np.log10(((light > 60) & (chroma > 20)).mean() + floor)),
        "level": float(light.mean()),
        "black": float(np.percentile(light, 5)),
        "contrast": float(np.percentile(light, 99) - np.median(light)),
        "colour": float(np.percentile(chroma, 95)),
        "texture": float(np.median(tiles[sel])) if sel.sum() > 8 else float("nan"),
    }


def layout_grid(srgb: np.ndarray, columns: int = 32) -> list:
    """The print as a coarse grid of Lab colours: what is where, without fine detail."""
    from celcam.shot.preview import box_downsample
    from celcam.shot.preview_metrics import srgb8_to_lab

    rows = round(srgb.shape[0] * columns / srgb.shape[1])
    lab = srgb8_to_lab(srgb).astype(np.float32)
    return box_downsample(lab, rows, columns).round(2).tolist()


def layout_error(a: list, b: list) -> tuple[float, float]:
    """(95th percentile, worst) Lab distance of grid cells, once the overall offset is out.

    Whole-frame measures cannot see artwork in the wrong place: a raised layer drawn too
    small once passed every one of them.
    """
    d = np.asarray(a) - np.asarray(b)
    e = np.linalg.norm(d - np.median(d, axis=(0, 1)), axis=-1)
    return float(np.percentile(e, 95)), float(e.max())


def _smooth(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1, mode="edge")
    h, w = a.shape
    return np.mean([p[i : i + h, j : j + w] for i in range(3) for j in range(3)], axis=0)


def _loaded(toml: str):
    from celcam.shot.spec import load_shot

    return load_shot(Path(toml))


def job(args: tuple) -> list[dict]:
    """Every setting of one shot from one source ('draft' or a trace directory)."""
    name, toml, source, width, settings = args
    from celcam.cli import _setup

    _setup("llvm_ad_spectral")
    from celcam.film.gamut import srgb8
    from celcam.imageio import read_exr
    from celcam.shot import draft

    loaded = _loaded(toml)
    plates, geom = draft.draft_plates(loaded, width)
    seed = loaded.spec.seed
    if source != "draft":
        d = Path(source)
        seed = json.loads((d / "metrics.json").read_text())["render"]["seed"]
        plates = {
            k: read_exr(d / f"negative_exposure_{k}.exr").data.astype(np.float64)
            for k in plates
        }
    used = draft.filtered_plates(plates, loaded, geom)
    kind = "draft" if source == "draft" else Path(source).parent.name
    rows = []
    for t_scale, stops in settings:
        total = 2.0**stops * sum(v * (1.0 if k == "main" else t_scale) for k, v in used.items())
        out = srgb8(np.asarray(draft.draft_develop(total, loaded, seed), np.float64), "clip")
        rows.append({"shot": name, "source": kind, "width": width, "t": t_scale, "ev": stops,
                     "m": measures(out)})  # fmt: skip
        if (t_scale, stops) == (1.0, 0.0):
            rows[-1]["grid"] = layout_grid(out)
    return rows


def compare(rows: list[dict], width: int) -> dict:
    """Pairwise order agreement, per measure."""
    table: dict[tuple, dict] = {}
    for r in rows:
        if r["source"] == "draft" and r["width"] != width:
            continue
        table.setdefault((r["shot"], r["t"], r["ev"]), {})[r["source"]] = r["m"]
    result: dict = {"across": {}, "within": {}}
    keys = [k for k, v in table.items() if {"draft", "seed0", "seed1"} <= set(v)]
    groups = {
        "across": [[k for k in keys if k[1:] == (1.0, 0.0)]],
        "within": [[k for k in keys if k[0] == s] for s in sorted({k[0] for k in keys})],
    }
    for scope, sets in groups.items():
        for m in MEASURES:
            ok = decided = 0
            wrong = []
            err = [table[k]["draft"][m] - np.mean([table[k][s][m] for s in ("seed0", "seed1")])
                   for ks in sets for k in ks]  # fmt: skip
            for ks in sets:
                for a, b in combinations(ks, 2):
                    d0 = table[a]["seed0"][m] - table[b]["seed0"][m]
                    d1 = table[a]["seed1"][m] - table[b]["seed1"][m]
                    dd = table[a]["draft"][m] - table[b]["draft"][m]
                    if not np.isfinite([d0, d1, dd]).all():
                        continue
                    if d0 * d1 <= 0 or min(abs(d0), abs(d1)) < JND[m]:
                        continue  # the tracer cannot order this pair
                    decided += 1
                    if dd * d0 > 0:
                        ok += 1
                    else:
                        wrong.append([a, b, round(d0, 3), round(dd, 3)])
            result[scope][m] = {
                "pairs": decided, "agree": ok, "bias": float(np.nanmean(err)),
                "worst": float(np.nanmax(np.abs(err))), "wrong": wrong,
            }  # fmt: skip
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--widths", default="512,1024")
    a = ap.parse_args()
    cfg = json.loads((Path(__file__).parent / "shots.json").read_text())
    root = Path(os.environ["CELCAM_RANK_SHOTS"]).expanduser()
    settings = (
        [(1.0, 0.0)] + [(t, 0.0) for t in T_SCALES if t != 1.0] + [(1.0, e) for e in STOPS]
    )
    jobs = []
    for name, s in cfg["shots"].items():
        toml = str(root / s["toml"])
        for seed in ("seed0", "seed1"):
            jobs.append((name, toml, str(a.trace / seed / name), 1024, settings))
        for w in map(int, a.widths.split(",")):
            jobs.append((name, toml, "draft", w, settings))
    start = time.perf_counter()
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]
    report = {"measures": MEASURES, "jnd": JND, "rows": rows,
              "by_width": {w: compare(rows, int(w)) for w in a.widths.split(",")}}  # fmt: skip
    grids = {(r["shot"], r["source"], r["width"]): r["grid"] for r in rows if "grid" in r}
    report["layout"] = {
        name: {
            "seed1": layout_error(grids[name, "seed1", 1024], grids[name, "seed0", 1024]),
            **{w: layout_error(grids[name, "draft", int(w)], grids[name, "seed0", 1024])
               for w in a.widths.split(",")},
        }
        for name in cfg["shots"]
    }  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rank.json").write_text(json.dumps(report, indent=1))
    print(f"{len(rows)} prints in {time.perf_counter() - start:.0f} s")
    for name, by in report["layout"].items():
        print(f"layout {name:11s}", {k: tuple(round(x, 1) for x in v) for k, v in by.items()})
    for w, rep in report["by_width"].items():
        for scope, by in rep.items():
            for m, v in by.items():
                print(f"{w:>5} {scope:7s} {m:9s} {v['agree']:4d}/{v['pairs']:<4d} "
                      f"bias {v['bias']:+.3f} worst {v['worst']:.3f} "
                      f"{v['wrong'][:2] if v['wrong'] else ''}")  # fmt: skip


if __name__ == "__main__":
    main()
