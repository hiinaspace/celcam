"""Fit a per-layer print-stock kernel to the digitised 2383 MTF (page 5 datasheet plot).

The kernel family is the film-stage emulsion-scatter form already used for 5219,
``M(f) = (1-w) G(core) + w G(tail)`` (Gaussian MTF ``exp(-2 pi^2 s^2 f^2)``, ``s`` in um,
``f`` in cyc/um), applied by ``apply_halation`` with halation off. The 2383 curve for
green is a plateau (about 80 % from 20 to 60 cyc/mm) rather than a roll-off, so here the
narrow component carries most of the weight: ``core`` is the narrow Gaussian and may go
down to 0.05 um (essentially an all-pass fraction), ``tail`` the wide one.

Target: digitised response (probes/digitize_2383_mtf.py) at TABLE_F within 4-60 cyc/mm,
clipped at 100 %. Loss: unweighted sum of squared differences of ln(response). Optimiser:
deterministic nested grid search over (core, tail, weight), zooming four times; no random
numbers, no scipy. Points with no digitised value are skipped.

Run: ``uv run python probes/fit_2383_mtf.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "celcam" / "data"
F_LO, F_HI = 4.0, 60.0
BOUNDS = {"core": (0.05, 6.0), "tail": (1.0, 40.0), "weight": (0.0, 1.0)}


def mtf(f_cyc_mm: np.ndarray, core: np.ndarray, tail: np.ndarray, w: np.ndarray) -> np.ndarray:
    f = f_cyc_mm / 1000.0
    g = lambda s: np.exp(-2.0 * np.pi**2 * (s[..., None] * f) ** 2)  # noqa: E731
    return (1.0 - w[..., None]) * g(core) + w[..., None] * g(tail)


def fit_layer(
    f: np.ndarray, target: np.ndarray
) -> tuple[float, tuple[float, float, float], float]:
    lo = {k: v[0] for k, v in BOUNDS.items()}
    hi = {k: v[1] for k, v in BOUNDS.items()}
    n = (48, 64, 51)
    best: tuple[float, tuple[float, float, float]] = (np.inf, (0.0, 0.0, 0.0))
    sse = np.zeros(1)
    for _ in range(4):
        core = np.linspace(lo["core"], hi["core"], n[0])
        tail = np.linspace(lo["tail"], hi["tail"], n[1])
        w = np.linspace(lo["weight"], hi["weight"], n[2])
        C, T, W = np.meshgrid(core, tail, w, indexing="ij")
        m = mtf(f, C, T, W)
        sse = ((np.log(np.maximum(m, 1e-9)) - np.log(target)) ** 2).sum(-1)
        sse[T <= C] = np.inf
        i = np.unravel_index(np.argmin(sse), sse.shape)
        best = (float(sse[i]), (float(C[i]), float(T[i]), float(W[i])))
        step = (core[1] - core[0], tail[1] - tail[0], w[1] - w[0])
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
    return best[0], best[1], near


def main() -> None:
    dig = json.loads((DATA / "kodak_2383_mtf_digitized.json").read_text())
    out_fit: dict[str, object] = {}
    resid: dict[str, list[dict[str, float]]] = {}
    degeneracy: dict[str, float] = {}
    for name in "RGB":
        rows = [
            (r["f_cyc_per_mm"], r[name])
            for r in dig["table"]
            if F_LO <= r["f_cyc_per_mm"] <= F_HI and r[name] is not None
        ]
        f = np.array([a for a, _ in rows], dtype=float)
        pct = np.array([b["response_pct"] for _, b in rows], dtype=float)
        sig = np.array([b["sigma_pct"] for _, b in rows], dtype=float)
        sse, (core, tail, w), near = fit_layer(f, np.minimum(pct, 100.0) / 100.0)
        out_fit[name] = {
            "core_um": round(core, 4),
            "tail_um": round(tail, 4),
            "tail_weight": round(w, 4),
            "sum_sq_ln_residual": round(sse, 6),
            "rms_ln_residual": round(float(np.sqrt(sse / len(f))), 5),
        }
        degeneracy[name] = near
        model = mtf(f, np.array([core]), np.array([tail]), np.array([w]))[0] * 100.0
        resid[name] = [
            {
                "f_cyc_per_mm": float(fi),
                "digitised_pct": float(p),
                "sigma_pct": float(s),
                "fit_pct": round(float(m), 2),
                "residual_pct": round(float(m - p), 2),
                "residual_over_sigma": round(float((m - min(p, 100.0)) / s), 2),
            }
            for fi, p, s, m in zip(f, pct, sig, model, strict=True)
        ]
    payload = {
        "profile": "kodak_2383_datasheet",
        "method": "per-layer least squares of ln(response), 3 params (core, tail, tail "
        f"weight), amount fixed at 1, {F_LO:g}-{F_HI:g} cyc/mm, target clipped at 100 %",
        "optimiser": "nested grid search, 4 zooms; deterministic",
        "digitised_source": "kodak_2383_mtf_digitized.json",
        "print_path": "contact_1to1",
        "fit": out_fit,
        "residuals": resid,
        "grid_cells_within_1.5x_best_sse": degeneracy,
    }
    (DATA / "kodak_2383_mtf_fit.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(out_fit, indent=1))
    for name in "RGB":
        print(name)
        for r in resid[name]:
            print(r)


if __name__ == "__main__":
    main()
