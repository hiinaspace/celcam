"""Digitise the film MTF plot on page 3 of the Kodak VISION3 500T 5219 datasheet.

The plot is a raster (``runs/sprint/k5219p3-3.png``, 935x1210): black hairline curves
for R, G and B over a black log-log grid, so colour cannot separate them. The method:

1. Axis calibration. Grid lines are located as sub-pixel centroids of the dark-pixel
   projections, and a straight line (pixel vs log10 of the tick value) is fitted
   separately for x and y. The fit residuals are reported.
2. Grid removal. A per-row and per-column background (25th percentile of darkness, i.e.
   the grid line itself, which is uniform along its length) is subtracted.
3. Curve tracing. In each pixel column the surviving dark runs are grouped (a split
   hairline is re-joined), clusters lighter than 0.9 px of ink are dropped, and the
   remaining clusters are centroided. Curves never cross, so top-to-bottom order is
   R, G, B. Where R and G overlap (below ~20 cyc/mm they are within a pixel) the shared
   cluster is assigned to both and flagged ``merged``; where R and G merge between ~22
   and ~29 cyc/mm only B is taken.
4. Local regression. Response at each tabulated frequency is a straight-line fit of
   log10(response) against log10(frequency) over the valid columns within +-4 px.

Run: ``uv run python probes/digitize_5219_mtf.py`` (needs mitsuba only for PNG decode).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from celcam.scene.cel_import import read_png

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "runs" / "sprint" / "k5219p3-3.png"
OUT = ROOT / "src" / "celcam" / "data" / "kodak_5219_mtf_digitized.json"

PLOT = (540, 880, 500, 760)  # x0, x1, y0, y1 in page pixels, enclosing the plot frame
V_TICKS = (1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 600)  # labelled vertical grid, cyc/mm
H_TICKS = (200, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1)  # labelled horizontal grid, %
TABLE_F = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80)
CHANNELS = ("R", "G", "B")
TRACE_Y = (530, 642)
TRACE_X = (596, 768)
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


def calibrate(dark: np.ndarray) -> dict[str, object]:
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


def remove_grid(dark: np.ndarray, cal: dict[str, object]) -> np.ndarray:
    ya, yb = TRACE_Y
    xa, xb = TRACE_X
    vx = [round(v) for v in cal["vx"]]  # type: ignore[union-attr]
    hy = [round(v) for v in cal["hy"]]  # type: ignore[union-attr]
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


def trace(res: np.ndarray, cal: dict[str, object]) -> dict[str, list[dict[str, float | str]]]:
    fx, fy = cal["fx"], cal["fy"]
    vx = np.array(cal["vx"])  # type: ignore[arg-type]
    pts: dict[str, list[dict[str, float | str]]] = {c: [] for c in CHANNELS}

    def add(ch: str, x: int, y: float, note: str) -> None:
        f = 10 ** ((x - fx[1]) / fx[0])  # type: ignore[index]
        r = 10 ** ((y - fy[1]) / fy[0])  # type: ignore[index]
        pts[ch].append(
            {
                "x_px": x,
                "y_px": round(y, 2),
                "f_cyc_mm": f,
                "response_pct": float(r),
                "note": note,
            }
        )

    for x in range(*TRACE_X):
        if np.abs(vx - x).min() < 1.6:
            continue
        f = 10 ** ((x - fx[1]) / fx[0])  # type: ignore[index]
        cl = clusters(res, x)
        if not cl:
            continue
        ys = [c for c, _ in cl]
        if f < 9.7 and len(cl) == 1:
            for ch in CHANNELS:
                add(ch, x, ys[0], "merged_RGB")
        elif f < 20.5 and len(cl) == 2:
            add("R", x, ys[0], "merged_RG")
            add("G", x, ys[0], "merged_RG")
            add("B", x, ys[1], "single")
        elif f < 20.5 and len(cl) == 1:
            for ch in CHANNELS:
                add(ch, x, ys[0], "merged_RGB")
        elif len(cl) == 3:
            for ch, y in zip(CHANNELS, ys, strict=True):
                add(ch, x, y, "single")
        elif len(cl) == 2 and f >= 20.5:
            add("B", x, ys[1], "single")  # R and G merged: lowest curve only
    return pts


def local_value(
    points: list[dict[str, float | str]], f0: float
) -> tuple[float, int, bool] | None:
    xs = np.array([np.log10(float(p["f_cyc_mm"])) for p in points])
    ys = np.array([np.log10(float(p["response_pct"])) for p in points])
    half = 4.0 / 111.247  # +-4 px in decades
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
        row: dict[str, object] = {"f_cyc_per_mm": f}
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
                "sigma_pct": round(val * np.log(10) * sigma_px / cal["y_px_per_decade"], 2),  # type: ignore[operator]
            }
        table.append(row)
    payload = {
        "source": {
            "document": "KODAK VISION3 500T Color Negative Film 5219 / 7219 / SO-219, "
            "datasheet H-1-5219t (publication TI2647 chart "
            "'Modulation-Transfer Function Curves')",
            "pdf": "H-1-5219t.pdf (Eastman Kodak Company)",
            "page": 3,
            "exposure": "3200K Tungsten",
            "process": "ECN-2",
            "densitometry": "Status M",
            "raster": "runs/sprint/k5219p3-3.png",
            "raster_sha256": hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
            "raster_size_px": [int(img.shape[1]), int(img.shape[0])],
        },
        "method": "pixel tracing of black hairline curves after grid removal; see "
        "probes/digitize_5219_mtf.py module docstring",
        "axes": {
            "x": "spatial frequency, cyc/mm, log, 1..600",
            "y": "response, percent, log, 1..200",
            "x_px_per_decade": round(float(cal["x_px_per_decade"]), 3),  # type: ignore[arg-type]
            "y_px_per_decade": round(float(cal["y_px_per_decade"]), 3),  # type: ignore[arg-type]
            "calibration_max_residual_px": {
                "x": round(float(cal["x_resid_px_max"]), 3),  # type: ignore[arg-type]
                "y": round(float(cal["y_resid_px_max"]), 3),  # type: ignore[arg-type]
            },
        },
        "uncertainty": {
            "per_point": "sigma_pct in the table: 1 px in y (= 2.3 % relative response), "
            "2 px where R and G (or all three) share one drawn curve",
            "notes": [
                "The plotted curves end at about 80 cyc/mm; there is no data at 100.",
                "Below ~20 cyc/mm the R and G curves coincide within a pixel, so R and G "
                "carry the same value there. Below ~10 cyc/mm all three coincide.",
                "Curves are above 100 % (about 104-105 %) below ~20 cyc/mm (adjacency).",
                "The source is a 935x1210 page raster of a hairline plot; the true "
                "uncertainty also includes how Kodak drew the smoothed curve.",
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
