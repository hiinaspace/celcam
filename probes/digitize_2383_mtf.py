"""Digitise the film MTF plot on page 5 of the Kodak VISION Color Print Film 2383 datasheet.

Same method as ``probes/digitize_5219_mtf.py`` (read its docstring), applied to the raster
``runs/sprint/k2383p-5.png`` (935x1210, page 5 of ``kodak_2383_ti2397.pdf``, "Modulation-
Transfer Function Curves", 3200 K tungsten, ECP-2D, Status A, 35 % modulation target).
Differences from the 5219 page: the plot is smaller (about 111 px per decade in x, 101 in y),
the curves are thin black hairlines over a thin/thick black grid, the plotted curves run
from about 3 to 80 cyc/mm only, and the R/G/B letters sit beside the curve ends and are
masked out before tracing. Ordering: the three curves coincide below ~12 cyc/mm; above it
B is lowest, and above ~25 cyc/mm G is highest (G stays flat to ~65 cyc/mm then falls).

Run: ``uv run python probes/digitize_2383_mtf.py`` (needs mitsuba only for PNG decode).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from celcam.scene.cel_import import read_png

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "runs" / "sprint" / "k2383p-5.png"
OUT = ROOT / "src" / "celcam" / "data" / "kodak_2383_mtf_digitized.json"

PLOT = (118, 448, 585, 840)  # x0, x1, y0, y1 in page pixels, enclosing the plot frame
V_TICKS = (1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 600)  # labelled vertical grid, cyc/mm
H_TICKS = (200, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1)  # labelled horizontal grid, %
TABLE_F = (4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60)
CHANNELS = ("R", "G", "B")
TRACE_Y = (605, 705)
TRACE_X = (168, 337)
# One pixel in y is 1/101.6 of a decade: +-1 px is +-2.3 % relative response.
PX_SIGMA = 1.0


def _centroid(profile: np.ndarray, idx: int, half: int = 2) -> float:
    lo = max(idx - half, 0)
    seg = profile[lo : idx + half + 1]
    return float((seg * np.arange(lo, idx + half + 1)).sum() / seg.sum())


def _grid_lines(dark: np.ndarray, axis: int, count: int) -> list[float]:
    x0, x1, y0, y1 = PLOT
    if axis == 0:  # vertical lines: sum over rows inside the frame
        proj = dark[y0 + 15 : y1 - 13, :].sum(0)
        window = (x0, x1)
    else:
        proj = dark[:, x0 + 20 : x1 - 20].sum(1)
        window = (y0, y1)
    strong = proj > 0.42 * proj[window[0] : window[1]].max()
    idx = [i for i in range(*window) if strong[i]]
    groups = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
    centres = [_centroid(proj, round(np.mean(g))) for g in groups]
    if len(centres) != count:
        raise RuntimeError(f"found {len(centres)} grid lines on axis {axis}, expected {count}")
    return centres


def calibrate(dark: np.ndarray) -> dict[str, Any]:
    vx = _grid_lines(dark, 0, len(V_TICKS))
    hy = _grid_lines(dark, 1, len(H_TICKS))
    fx = np.polyfit(np.log10(V_TICKS), vx, 1)
    fy = np.polyfit(np.log10(H_TICKS), hy, 1)
    rx = np.array(vx) - np.polyval(fx, np.log10(V_TICKS))
    ry = np.array(hy) - np.polyval(fy, np.log10(H_TICKS))
    return {
        "vx": vx,
        "hy": hy,
        "fx": fx,
        "fy": fy,
        "x_resid_px_max": float(np.abs(rx).max()),
        "y_resid_px_max": float(np.abs(ry).max()),
        "x_px_per_decade": float(fx[0]),
        "y_px_per_decade": float(-fy[0]),
    }


def remove_grid(dark: np.ndarray, cal: dict[str, Any]) -> np.ndarray:
    ya, yb = TRACE_Y
    xa, xb = TRACE_X
    vx = [round(v) for v in cal["vx"]]
    hy = [round(v) for v in cal["hy"]]
    col_ok = np.ones(dark.shape[1], bool)
    for g in vx:
        col_ok[g - 2 : g + 3] = False
    row_ok = np.ones(dark.shape[0], bool)
    for g in hy:
        row_ok[g - 2 : g + 3] = False
    rowgrid = np.zeros(dark.shape[0])
    for y in range(ya, yb):
        rowgrid[y] = np.percentile(dark[y, xa:xb][col_ok[xa:xb]], 25)
    colgrid = np.zeros(dark.shape[1])
    for x in range(xa, xb):
        colgrid[x] = np.percentile(dark[ya:yb, x][row_ok[ya:yb]], 25)
    res = np.zeros_like(dark)
    block = dark[ya:yb, xa:xb] - np.maximum(rowgrid[ya:yb, None], colgrid[None, xa:xb])
    res[ya:yb, xa:xb] = np.maximum(block, 0.0)
    return res


def clusters(res: np.ndarray, x: int) -> list[tuple[float, float]]:
    ya, yb = TRACE_Y
    col = res[ya:yb, x]
    ys = np.arange(ya, yb)
    idx = np.nonzero(col > 0.12)[0]
    if not len(idx):
        return []
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    out: list[tuple[float, float]] = []
    for g in groups:
        w = col[g]
        out.append((float((ys[g] * w).sum() / w.sum()), float(w.sum())))
    # A single hairline sometimes splits across one light pixel: re-join neighbours
    # whose combined ink is no more than one stroke's worth (a stroke is ~2 px of ink).
    merged_out: list[tuple[float, float]] = []
    for c, m in out:
        if merged_out and c - merged_out[-1][0] <= 3.0 and merged_out[-1][1] + m <= 2.8:
            c0, m0 = merged_out[-1]
            merged_out[-1] = ((c0 * m0 + c * m) / (m0 + m), m0 + m)
        else:
            merged_out.append((c, m))
    out = merged_out
    return [(c, m) for c, m in out if m >= 0.9]


MERGED_BELOW_CYC_MM = 7.2  # all three curves are one drawn line below this
TRACK_TOL_PX = 8.0  # a pick further than this from a curve's last position is dropped
SINGLE_TOL_PX = 2.5  # with one cluster in a column, layers further than this are hidden


def trace(res: np.ndarray, cal: dict[str, Any]) -> dict[str, list[dict[str, float | str]]]:
    """Trace R/G/B left to right; the curves never cross, so order is G <= R <= B in y.

    Below ``MERGED_BELOW_CYC_MM`` every cluster in a column is averaged into one point
    shared by all three layers. From there on a column with three clusters gives G, R, B in
    order; with two, the split (GR|B or G|RB) closest to the layers' last positions; with one,
    the layers whose last position is within ``SINGLE_TOL_PX`` (the others are hidden under
    it or drawn too lightly to cluster). Layers sharing a cluster are flagged ``merged``.
    """
    fx, fy = cal["fx"], cal["fy"]
    vx = np.array(cal["vx"])
    pts: dict[str, list[dict[str, float | str]]] = {c: [] for c in CHANNELS}

    def add(ch: str, x: int, y: float, note: str) -> None:
        f = 10 ** ((x - fx[1]) / fx[0])
        r = 10 ** ((y - fy[1]) / fy[0])
        pts[ch].append(
            {
                "x_px": x,
                "y_px": round(y, 2),
                "f_cyc_mm": f,
                "response_pct": float(r),
                "note": note,
            }
        )

    last: dict[str, float] | None = None
    for x in range(*TRACE_X):
        if np.abs(vx - x).min() < 1.6:
            continue
        f = 10 ** ((x - fx[1]) / fx[0])
        cl = clusters(res, x)
        if not cl:
            continue
        ys = [c for c, _ in cl]
        if f < MERGED_BELOW_CYC_MM:
            y = float(np.average(ys, weights=[m for _, m in cl]))
            for ch in CHANNELS:
                add(ch, x, y, "merged_RGB")
            last = {ch: y for ch in CHANNELS}
            continue
        if last is None:
            continue
        prev = last
        pick: dict[str, float] = {}
        if len(ys) >= 3:
            pick = dict(zip(("G", "R", "B"), ys[:3], strict=True))  # top to bottom
        elif len(ys) == 2:
            lo, hi = ys
            options = (
                {"G": lo, "R": lo, "B": hi},  # R and G share one drawn line
                {"G": lo, "R": hi, "B": hi},  # R and B share one drawn line
            )
            pick = min(options, key=lambda o: sum(abs(o[ch] - prev[ch]) for ch in CHANNELS))
        else:
            # One drawn line: the layers it still belongs to; the rest are not visible.
            pick = {ch: ys[0] for ch in CHANNELS if abs(ys[0] - last[ch]) <= SINGLE_TOL_PX}
        pick = {ch: y for ch, y in pick.items() if abs(y - last[ch]) <= TRACK_TOL_PX}
        # Order constraint: y_G <= y_R <= y_B; drop a pick that violates it.
        if "R" in pick and "G" in pick and pick["R"] < pick["G"] - 0.5:
            pick.pop("R")
        if "B" in pick and "R" in pick and pick["B"] < pick["R"] - 0.5:
            pick.pop("B")
        for ch, y in pick.items():
            shared = sum(1 for o in pick.values() if abs(o - y) < 0.01) > 1
            add(ch, x, y, "merged" if shared else "single")
            last[ch] = y
    return pts


def local_value(
    points: list[dict[str, float | str]], f0: float
) -> tuple[float, int, bool] | None:
    xs = np.array([np.log10(float(p["f_cyc_mm"])) for p in points])
    ys = np.array([np.log10(float(p["response_pct"])) for p in points])
    half = 4.0 / 111.346  # +-4 px in decades
    sel = np.abs(xs - np.log10(f0)) <= half
    if sel.sum() < 3:
        return None
    _, b = np.polyfit(xs[sel] - np.log10(f0), ys[sel], 1)
    merged = any(
        str(p["note"]).startswith("merged") for p, s in zip(points, sel, strict=True) if s
    )
    return float(10**b), int(sel.sum()), merged


def main() -> None:
    img = read_png(IMAGE)
    gray = img[..., :3].astype(float).mean(-1) if img.ndim == 3 else img.astype(float)
    dark = (255.0 - gray) / 255.0
    cal = calibrate(dark)
    res = remove_grid(dark, cal)
    pts = trace(res, cal)
    table = []
    for f in TABLE_F:
        row: dict[str, Any] = {"f_cyc_per_mm": f}
        for ch in CHANNELS:
            v = local_value(pts[ch], float(f))
            if v is None:
                row[ch] = None
                continue
            val, n, merged = v
            sigma_px = PX_SIGMA * (2.0 if merged else 1.0)
            row[ch] = {
                "response_pct": round(val, 2),
                "n_columns": n,
                "merged_with_other_curve": merged,
                "sigma_pct": round(val * np.log(10) * sigma_px / cal["y_px_per_decade"], 2),
            }
        table.append(row)
    payload = {
        "source": {
            "document": "KODAK VISION Color Print Film 2383 / 3383 technical data, "
            "H-1-2383t (document TI2397), page 5 'Curves', chart "
            "'Modulation-Transfer Function Curves' (F010_0292AC)",
            "pdf": "kodak_2383_ti2397.pdf (Eastman Kodak Company)",
            "page": 5,
            "exposure": "Tungsten 3200 K",
            "process": "ECP-2D",
            "densitometry": "Status A",
            "target": "35% modulation target",
            "raster": "runs/sprint/k2383p-5.png",
            "raster_sha256": hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
            "raster_size_px": [int(img.shape[1]), int(img.shape[0])],
        },
        "method": "pixel tracing of black hairline curves after grid removal; see "
        "probes/digitize_2383_mtf.py module docstring",
        "axes": {
            "x": "spatial frequency, cyc/mm, log, 1..600",
            "y": "response, percent, log, 1..200",
            "x_px_per_decade": round(float(cal["x_px_per_decade"]), 3),
            "y_px_per_decade": round(float(cal["y_px_per_decade"]), 3),
            "calibration_max_residual_px": {
                "x": round(float(cal["x_resid_px_max"]), 3),
                "y": round(float(cal["y_resid_px_max"]), 3),
            },
        },
        "uncertainty": {
            "per_point": "sigma_pct in the table: 1 px in y (= 2.3 % relative response), "
            "2 px where curves share one drawn line",
            "notes": [
                "The plotted curves run from about 2.5 to 80 cyc/mm; the trace stops at "
                "68 cyc/mm because the R/G/B letters and the steep end of the G curve "
                "(which falls into the R curve above ~68 cyc/mm) cannot be separated.",
                "Below ~7 cyc/mm all three curves are one drawn line; the three layers "
                "carry the same value there. R and G stay within a few px up to ~25 cyc/mm.",
                "Curves are above 100 % (about 102 %) near 3 cyc/mm (adjacency); the "
                "fit normalises M(0) = 1 and ignores that overshoot.",
                "The source is a 935x1210 page raster of a hairline plot, ~101 px per "
                "decade in response (smaller than the 5219 page); the true uncertainty "
                "also includes how Kodak drew the smoothed curve.",
            ],
        },
        "table": table,
        "raw_traces": {
            ch: [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}
                for p in pts[ch]
            ]
            for ch in CHANNELS
        },
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(table, indent=None))
    print(
        "calibration residual px", cal["x_resid_px_max"], cal["y_resid_px_max"], file=sys.stderr
    )


if __name__ == "__main__":
    main()
