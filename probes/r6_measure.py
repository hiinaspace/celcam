"""R6 measurements: A/B grain correlation, lag-1 autocorrelation, Selwyn granularity, and
the full-chain MTF (lens x negative x print). Writes ``runs/sprint/r6/measurements.json``.

Run after ``probes/r6_refilm.py``: ``uv run python probes/r6_measure.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from celcam.benchmark.format_calibration import d1_exposure
from celcam.film import (
    GrainSpec,
    film_stage_mtf,
    halation_spec_for_scatter_profile,
    load_vision3_500t,
    print_stage_mtf,
)
from celcam.film.negative import apply_grain, apply_halation, develop_layers
from celcam.film.print import apply_print_mtf
from celcam.film_measure import (
    highpass,
    highpass_correlation,
    lag1_correlation,
    rms_granularity,
)
from celcam.imageio import read_exr
from celcam.shot.pack import crop_box

ROOT = Path(__file__).resolve().parents[1]
R3, R5, R6 = (ROOT / f"runs/sprint/{n}" for n in ("r3", "r5", "r6"))
PITCH = {"standard_16": 5.010546875, "academy_35": 10.715625}
DATASHEET = "kodak_5219_datasheet_fit"
TILE = 192


def linear(path: Path) -> np.ndarray:
    return read_exr(path / "print_k75p_linear.exr").data.astype(np.float64)


def flat_tile(img: np.ndarray) -> tuple[int, int]:
    """Top-left of the TILE x TILE window with the least low-frequency structure.

    Score = std of the sigma-8 blurred luminance over its mean (edges, gradients and
    headlight glow all score badly), among windows whose mean is not near black.
    """
    y = img.mean(axis=-1)
    low = y - highpass(y, 8.0)
    best, where = np.inf, (0, 0)
    for y0 in range(0, y.shape[0] - TILE, 64):
        for x0 in range(0, y.shape[1] - TILE, 64):
            t = low[y0 : y0 + TILE, x0 : x0 + TILE]
            if t.mean() < 0.02:
                continue
            score = float(t.std() / t.mean())
            if score < best:
                best, where = score, (y0, x0)
    return where


def hp_corr_rgb(a: np.ndarray, b: np.ndarray, box: tuple[int, int, int, int]) -> list[float]:
    x0, y0, x1, y1 = box
    return [
        highpass_correlation(a[y0:y1, x0:x1, c], b[y0:y1, x0:x1, c], margin=16)
        for c in range(3)
    ]


def lag1_hp(img: np.ndarray, box: tuple[int, int, int, int]) -> list[float]:
    x0, y0, x1, y1 = box
    return [
        lag1_correlation(highpass(img[y0:y1, x0:x1, c], 4.0)[16:-16, 16:-16]) for c in range(3)
    ]


def grain_stats(pitch: float, size_um: float = 6000.0) -> dict:
    stock = load_vision3_500t()
    n = round(size_um / pitch)
    exposure = np.broadcast_to(
        np.array([d1_exposure(stock, c) for c in range(3)]), (n, n, 3)
    ).copy()
    clean = develop_layers(exposure, stock)
    out: dict = {}
    for label, spec in (
        ("white", GrainSpec()),
        ("dye_cloud", GrainSpec(structure="dye_cloud")),
    ):
        grainy = apply_grain(clean, stock, pitch, spec, seed=0)
        layers = {}
        for c, name in enumerate("RGB"):
            fluct = grainy[..., c] - clean[..., c]
            g = rms_granularity(grainy[..., c], pitch, reference=clean[..., c])
            layers[name] = {
                "lag1_autocorrelation": round(lag1_correlation(fluct), 4),
                "selwyn_px_law_x1000": round(g.selwyn_x1000, 2),
                "selwyn_acf_x1000": round(g.selwyn_acf_x1000, 2),
                "aperture_48um_x1000": round(g.aperture_x1000, 2),
                "sigma_px_density": round(g.sigma_pixel, 5),
            }
        out[label] = layers
    return out


def grating_mtf(fn, pitch_um: float, freq: float, ch: int) -> float:
    n = 2048
    cycles = max(1, round(freq * n * pitch_um / 1000.0))
    grating = 1.0 + 0.4 * np.cos(2 * np.pi * cycles * np.arange(n) / n)
    image = np.broadcast_to(grating[None, :, None], (96, n, 3)).copy()
    out = fn(image)
    return float(
        np.abs(np.fft.rfft(out[48, :, ch]))[cycles] / np.abs(np.fft.rfft(grating))[cycles]
    )


def chain_mtf() -> dict:
    lens = json.loads((R3 / "calibrate/academy_35/metrics.json").read_text())
    lens_mtf = {int(k): v for k, v in lens["edge_lens"]["mtf_at_cyc_per_mm"].items()}
    pitch = PITCH["academy_35"]
    freqs = (10, 20, 30)
    out: dict = {
        "lens_source": "runs/sprint/r3/calibrate/academy_35/metrics.json edge_lens "
        f"(2048 px, pitch {pitch:.3f} um, luminance edge; same for all layers)",
        "lens": lens_mtf,
        "rows": {},
    }
    for profile in ("model_default", DATASHEET):
        spec = halation_spec_for_scatter_profile(profile)
        for ch, name in enumerate("RGB"):
            for f in freqs:
                neg = float(film_stage_mtf(spec, ch, f))
                neg_disc = grating_mtf(
                    lambda im, sp=spec: apply_halation(im, pitch, sp), pitch, f, ch
                )
                prt = float(print_stage_mtf("kodak_2383_datasheet", ch, f))
                prt_disc = grating_mtf(
                    lambda im: apply_print_mtf(im, pitch, "kodak_2383_datasheet"), pitch, f, ch
                )
                out["rows"][f"{profile}/{name}/{f}"] = {
                    "lens": round(lens_mtf[f], 4),
                    "negative_analytic": round(neg, 4),
                    "negative_discrete": round(neg_disc, 4),
                    "print_analytic": round(prt, 4),
                    "print_discrete": round(prt_disc, 4),
                    "chain_before_analytic": round(lens_mtf[f] * neg, 4),
                    "chain_after_analytic": round(lens_mtf[f] * neg * prt, 4),
                    "chain_before_discrete": round(lens_mtf[f] * neg_disc, 4),
                    "chain_after_discrete": round(lens_mtf[f] * neg_disc * prt_disc, 4),
                }
    return out


def main() -> None:
    result: dict = {}
    a = linear(R6 / "academy_35_crn_white")
    b = linear(R6 / "academy_35_modeldefault_crn_white")
    c = linear(R6 / "academy_35_dyecloud_2383")
    y0, x0 = flat_tile(a)
    boxes = {"auto_flat_tile": (x0, y0, x0 + TILE, y0 + TILE)}
    h, w = a.shape[:2]
    boxes["dark_wall_sky_grain_crop"] = crop_box(w, h, "dark_wall_sky_grain")
    for name, box in boxes.items():
        mean = float(a[box[1] : box[3], box[0] : box[2]].mean())
        r5a = linear(R5 / "academy_35_model_default_compress")
        r5b = linear(R5 / "academy_35_datasheet_mtf_compress")
        result[f"hp_corr_{name}"] = {
            "box_xyxy": list(box),
            "mean_linear": round(mean, 4),
            "i_vs_iii_R6_crn": [round(v, 3) for v in hp_corr_rgb(a, b, box)],
            "i_vs_ii_R6": [round(v, 3) for v in hp_corr_rgb(a, c, box)],
            "R5_pair_before_crn_model_default_vs_datasheet": [
                round(v, 3) for v in hp_corr_rgb(r5a, r5b, box)
            ],
            "lag1_of_highpassed_print_i": [round(v, 3) for v in lag1_hp(a, box)],
            "lag1_of_highpassed_print_ii": [round(v, 3) for v in lag1_hp(c, box)],
        }
    result["grain_flat_D1"] = {f"{k}_{p:.3f}um": grain_stats(p) for k, p in PITCH.items()}
    result["chain_mtf_academy_35"] = chain_mtf()
    (R6 / "measurements.json").write_text(json.dumps(result, indent=1) + "\n")
    print(
        json.dumps({k: v for k, v in result.items() if k != "chain_mtf_academy_35"}, indent=1)
    )


if __name__ == "__main__":
    main()
