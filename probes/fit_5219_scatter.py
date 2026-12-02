"""Fit the film-stage emulsion-scatter kernel per layer to the digitised 5219 MTF.

Model (structural form unchanged): ``scatter = (1-w) G(core) + w G(tail)`` with
``scatter_amount`` = 1; the halation term is held at its default and enters the model
only as the known multiplicative factor ``(1 + s H(f)) / (1 + s)`` (it is a separate
stage that acts on the scattered image, so the two do not entangle: halation is fixed,
the three scatter numbers per layer are free).

Target: digitised response (probes/digitize_5219_mtf.py) at TABLE_F within 5-80 cyc/mm,
clipped at 100 % (the model cannot exceed 100 % at low frequency; the datasheet
curves sit at ~104-106 % there, an adjacency effect). Loss: unweighted sum of squared
differences of ln(response). Optimiser: deterministic nested grid search over
(core, tail, weight), zooming three times; no random numbers, no scipy.

Run: ``uv run python probes/fit_5219_scatter.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from celcam.film.negative import HalationSpec, film_stage_mtf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "celcam" / "data"
F_LO, F_HI = 5.0, 80.0
BOUNDS = {"core": (0.2, 8.0), "tail": (1.0, 40.0), "weight": (0.0, 1.0)}


def mtf_scatter_only(f_cyc_mm: np.ndarray, core: np.ndarray, tail: np.ndarray, w: np.ndarray):
    f = f_cyc_mm[None, None, None, :] / 1000.0
    g = lambda s: np.exp(-2.0 * np.pi**2 * (s[..., None] * f) ** 2)  # noqa: E731
    return (1.0 - w[..., None]) * g(core) + w[..., None] * g(tail)


def fit_layer(f: np.ndarray, target: np.ndarray, halo_factor: np.ndarray):
    lo = {k: v[0] for k, v in BOUNDS.items()}
    hi = {k: v[1] for k, v in BOUNDS.items()}
    n = (48, 64, 51)
    best = (np.inf, None)
    for _round in range(4):
        core = np.linspace(lo["core"], hi["core"], n[0])
        tail = np.linspace(lo["tail"], hi["tail"], n[1])
        w = np.linspace(lo["weight"], hi["weight"], n[2])
        C, T, W = np.meshgrid(core, tail, w, indexing="ij")
        m = mtf_scatter_only(f, C, T, W) * halo_factor
        sse = ((np.log(np.maximum(m, 1e-9)) - np.log(target)) ** 2).sum(-1)
        sse[T <= C] = np.inf  # tail must be the wider Gaussian
        i = np.unravel_index(np.argmin(sse), sse.shape)
        best = (float(sse[i]), (float(C[i]), float(T[i]), float(W[i])))
        step = (
            core[1] - core[0],
            tail[1] - tail[0],
            w[1] - w[0],
        )
        c0 = best[1]
        lo = {
            "core": max(BOUNDS["core"][0], c0[0] - 2 * step[0]),
            "tail": max(BOUNDS["tail"][0], c0[1] - 2 * step[1]),
            "weight": max(0.0, c0[2] - 2 * step[2]),
        }
        hi = {
            "core": min(BOUNDS["core"][1], c0[0] + 2 * step[0]),
            "tail": min(BOUNDS["tail"][1], c0[1] + 2 * step[1]),
            "weight": min(1.0, c0[2] + 2 * step[2]),
        }
    near = float((sse <= best[0] * 1.5 + 1e-12).sum())
    return best, near


def mtf50(spec: HalationSpec, channel: int) -> float:
    f = np.linspace(0.05, 200, 40000)
    m = film_stage_mtf(spec, channel, f)
    i = int(np.nonzero(m < 0.5)[0][0])
    return float(np.interp(0.5, [m[i], m[i - 1]], [f[i], f[i - 1]]))


def main() -> None:
    dig = json.loads((DATA / "kodak_5219_mtf_digitized.json").read_text())
    rows = [r for r in dig["table"] if F_LO <= r["f_cyc_per_mm"] <= F_HI]
    f = np.array([r["f_cyc_per_mm"] for r in rows], dtype=float)
    base = HalationSpec()
    out_fit: dict[str, object] = {}
    resid: dict[str, list[dict[str, float]]] = {}
    mtf50_new: dict[str, float] = {}
    mtf50_old: dict[str, float] = {}
    degeneracy: dict[str, float] = {}
    for ch, name in enumerate("RGB"):
        pct = np.array([r[name]["response_pct"] for r in rows], dtype=float)
        target = np.minimum(pct, 100.0) / 100.0
        spec0 = HalationSpec(
            scatter_amount=0.0,
            scatter_core_um=(1.0,) * 3,
            scatter_tail_um=(1.0,) * 3,
            scatter_tail_weight=(0.0,) * 3,
        )
        halo = film_stage_mtf(
            HalationSpec(
                scatter_amount=0.0,
                halation_strength=base.halation_strength,
                halation_sigma_um=base.halation_sigma_um,
            ),
            ch,
            f,
        )
        del spec0
        (sse, (core, tail, w)), near = fit_layer(f, target, halo)
        out_fit[name] = {
            "core_um": round(core, 4),
            "tail_um": round(tail, 4),
            "tail_weight": round(w, 4),
            "sum_sq_ln_residual": round(sse, 6),
            "rms_ln_residual": round(float(np.sqrt(sse / len(f))), 5),
        }
        degeneracy[name] = near
    from dataclasses import replace

    fitted = replace(
        base,
        scatter_amount=1.0,
        scatter_core_um=tuple(out_fit[c]["core_um"] for c in "RGB"),  # type: ignore[index]
        scatter_tail_um=tuple(out_fit[c]["tail_um"] for c in "RGB"),  # type: ignore[index]
        scatter_tail_weight=tuple(out_fit[c]["tail_weight"] for c in "RGB"),  # type: ignore[index]
    )
    for ch, name in enumerate("RGB"):
        pct = np.array([r[name]["response_pct"] for r in rows], dtype=float)
        sig = np.array([r[name]["sigma_pct"] for r in rows], dtype=float)
        model = film_stage_mtf(fitted, ch, f) * 100.0
        old = film_stage_mtf(base, ch, f) * 100.0
        resid[name] = [
            {
                "f_cyc_per_mm": float(fi),
                "digitised_pct": float(p),
                "sigma_pct": float(s),
                "fit_pct": round(float(m), 2),
                "residual_pct": round(float(m - p), 2),
                "residual_over_sigma": round(float((m - min(p, 100.0)) / s), 2),
                "model_default_pct": round(float(o), 2),
            }
            for fi, p, s, m, o in zip(f, pct, sig, model, old, strict=True)
        ]
        mtf50_new[name] = round(mtf50(fitted, ch), 2)
        mtf50_old[name] = round(mtf50(base, ch), 2)
    # digitised MTF50: absolute 50 % crossing of the datasheet curve (log-linear interp)
    dig50 = {}
    for name in "RGB":
        pts = dig["raw_traces"][name]
        ff = np.array([p["f_cyc_mm"] for p in pts])
        rr = np.array([p["response_pct"] for p in pts])
        order = np.argsort(ff)
        ff, rr = ff[order], rr[order]
        below = np.nonzero(rr < 50.0)[0]
        if len(below):
            sel = slice(max(below[0] - 6, 0), below[0] + 6)
            a, b = np.polyfit(np.log10(rr[sel]), np.log10(ff[sel]), 1)
            dig50[name] = round(float(10 ** (a * np.log10(50.0) + b)), 2)
        else:
            dig50[name] = None
    payload = {
        "profile": "kodak_5219_datasheet_fit",
        "method": "per-layer least squares of ln(response), 3 params (core, tail, tail "
        "weight), "
        f"scatter_amount fixed at 1, {F_LO:g}-{F_HI:g} cyc/mm, target clipped at 100 %, "
        "halation held at HalationSpec() defaults and included as its known MTF factor",
        "optimiser": "nested grid search, 4 zooms; deterministic",
        "digitised_source": "kodak_5219_mtf_digitized.json",
        "fit": out_fit,
        "mtf50_cyc_per_mm": {
            "model_default": mtf50_old,
            "fitted": mtf50_new,
            "datasheet_trace_absolute_50pct": dig50,
        },
        "residuals": resid,
        "grid_cells_within_1.5x_best_sse": degeneracy,
    }
    (DATA / "kodak_5219_scatter_fit.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload[k] for k in ("fit", "mtf50_cyc_per_mm")}, indent=1))
    for name in "RGB":
        print(name)
        for r in resid[name]:
            print(r)


if __name__ == "__main__":
    main()
