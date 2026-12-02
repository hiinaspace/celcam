"""GPU/CPU convergence probe for a shot: how many samples before the T-light effect is clean.

Renders the shot with grain off at several sample counts and seeds, and reports, from the
float prints:

* ``effect``      full print minus main-only print (linear luminance), mean over the
                  seeds at the highest spp; the *glow region* is where it exceeds
                  ``GLOW_FRACTION`` of its 99th percentile.
* ``glow noise``  per-pixel seed-to-seed standard deviation of the print luminance in the
                  glow region, as a fraction of the local effect (p95), and as a fraction
                  of the local print (p95).
* ``dark noise``  RMS over the dark-wall region of the seed-to-seed standard deviation of
                  the print luminance.
* ``grain rms``   RMS of (grain-on print - grain-off print) in the dark-wall region, one
                  render at the same spp and seed, so Monte Carlo noise cancels.

An spp passes when glow noise p95 / effect <= 1/3 **and** dark noise RMS < grain RMS.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.imageio import read_exr
from celcam.scene.cel_import import write_png_rgba
from celcam.shot.spec import LoadedShot

FloatArray = NDArray[np.float64]
GLOW_FRACTION = 0.10
DARK_PERCENTILE = 25.0
DARK_GUARD_PX = 16  # dark wall excludes this much around the glow region
EFFECT_NOISE_LIMIT = 1.0 / 3.0
REC709 = np.array([0.2126, 0.7152, 0.0722])


def luminance(path: str | Path) -> FloatArray:
    return read_exr(path).data.astype(np.float64) @ REC709


def _dilate(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    out = mask.copy()
    for axis in (0, 1):
        acc = out.copy()
        for shift in range(1, radius + 1):
            acc |= np.roll(out, shift, axis) | np.roll(out, -shift, axis)
        out = acc
    return out


def analyse(
    full: dict[int, list[FloatArray]],
    main_only: dict[int, list[FloatArray]],
    grain_diff_rms: dict[int, float],
) -> dict[str, Any]:
    """``full[spp]`` and ``main_only[spp]`` are per-seed luminance images."""
    top = max(full)
    effect_ref = np.mean(full[top], axis=0) - np.mean(main_only[top], axis=0)
    glow = effect_ref > GLOW_FRACTION * float(np.percentile(effect_ref, 99.0))
    dark_pool = np.mean(main_only[top], axis=0) <= np.percentile(
        np.mean(main_only[top], axis=0), DARK_PERCENTILE
    )
    dark = dark_pool & ~_dilate(glow, DARK_GUARD_PX)
    rows: dict[str, Any] = {}
    for spp in sorted(full):
        stack = np.stack(full[spp])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0, ddof=1)
        eff = mean - np.mean(main_only[spp], axis=0)
        local_effect = np.maximum(eff, 1e-12)
        rows[str(spp)] = {
            "effect_mean_glow": float(np.mean(eff[glow])),
            "print_mean_glow": float(np.mean(mean[glow])),
            "glow_noise_over_effect_p95": float(
                np.percentile(std[glow] / local_effect[glow], 95)
            ),
            "glow_noise_over_effect_median_p95noise": float(
                np.percentile(std[glow], 95) / np.median(eff[glow])
            ),
            "glow_noise_over_print_p95": float(np.percentile(std[glow] / mean[glow], 95)),
            "dark_noise_rms": float(np.sqrt(np.mean(std[dark] ** 2))),
            "dark_noise_over_print_p95": float(
                np.percentile(std[dark] / np.maximum(mean[dark], 1e-12), 95)
            ),
            "dark_print_mean": float(np.mean(mean[dark])),
            "grain_rms": grain_diff_rms.get(spp),
        }
        r = rows[str(spp)]
        r["pass_effect"] = r["glow_noise_over_effect_p95"] <= EFFECT_NOISE_LIMIT
        r["pass_dark"] = r["grain_rms"] is not None and r["dark_noise_rms"] < r["grain_rms"]
        r["pass"] = bool(r["pass_effect"] and r["pass_dark"])
    passing = [int(k) for k, v in rows.items() if v["pass"]]
    return {
        "rows": rows,
        "selected_spp": min(passing) if passing else None,
        "glow_pixels": int(glow.sum()),
        "dark_pixels": int(dark.sum()),
        "glow_threshold_fraction_of_p99": GLOW_FRACTION,
        "dark_definition": f"main-only luminance <= p{DARK_PERCENTILE:g}, "
        f"{DARK_GUARD_PX} px clear of the glow region",
        "masks": (glow, dark),
    }


def run_convergence(
    loaded: LoadedShot,
    out_dir: Path,
    *,
    width: int,
    spps: tuple[int, ...],
    seeds: tuple[int, ...],
    variant: str,
    grain_spp: int | None = None,
) -> dict[str, Any]:
    from celcam.shot.run import run_shot

    out_dir = Path(out_dir)
    nograin = loaded.model_copy(
        update={
            "spec": loaded.spec.model_copy(
                update={"film": loaded.spec.film.model_copy(update={"grain": False})}
            )
        }
    )
    withgrain = loaded.model_copy(
        update={
            "spec": loaded.spec.model_copy(
                update={"film": loaded.spec.film.model_copy(update={"grain": True})}
            )
        }
    )
    full: dict[int, list[FloatArray]] = {}
    main_only: dict[int, list[FloatArray]] = {}
    seconds: dict[str, float] = {}
    for spp in spps:
        for seed in seeds:
            d = out_dir / f"spp{spp}" / f"seed{seed}"
            cached = d / "metrics.json"
            if not cached.exists():
                run_shot(nograin, d, width=width, spp=spp, variant=variant, seed=seed)
            seconds[f"{spp}/{seed}"] = json.loads(cached.read_text())["timings_s"]["total_wall"]
            full.setdefault(spp, []).append(luminance(d / "print_k75p_linear.exr"))
            main_only.setdefault(spp, []).append(
                luminance(d / "print_k75p_main_only_linear.exr")
            )
    gspp = grain_spp or min(spps)
    gd = out_dir / f"grain_spp{gspp}_seed{seeds[0]}"
    if not (gd / "metrics.json").exists():
        run_shot(withgrain, gd, width=width, spp=gspp, variant=variant, seed=seeds[0])
    grain_lum = luminance(gd / "print_k75p_linear.exr")
    result = analyse(full, main_only, {})
    glow, dark = result.pop("masks")
    grain_diff = grain_lum - full[gspp][0]
    grain_rms = float(np.sqrt(np.mean(grain_diff[dark] ** 2)))
    result = analyse(full, main_only, {spp: grain_rms for spp in spps})
    glow, dark = result.pop("masks")
    result.update(
        grain_rms_dark=grain_rms,
        grain_render=str(gd),
        grain_spp=gspp,
        width=width,
        seeds=list(seeds),
        spps=list(spps),
        seconds_per_run=seconds,
        spec_hash=loaded.spec.content_hash(),
        criterion="glow noise p95 / local effect <= 1/3 and dark MC noise RMS < grain RMS",
    )
    (out_dir / "convergence.json").write_text(json.dumps(result, indent=2) + "\n")
    _write_sheet(out_dir / "convergence_sheet.png", full, main_only, glow, dark, result)
    return result


def _tm(a: FloatArray, hi: float) -> NDArray[np.uint8]:
    v = np.clip(a / max(hi, 1e-12), 0.0, 1.0) ** (1 / 2.2)
    return np.repeat(np.rint(v * 255).astype(np.uint8)[..., None], 3, axis=-1)


def _write_sheet(path, full, main_only, glow, dark, result) -> None:
    """Rows: spp. Columns: seed 0 glow crop, seed-std map x20 (glow crop), seed-std map x20
    (dark-wall crop). Same tone scale on every row."""
    ys, xs = np.nonzero(glow)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 8
    sl = (slice(max(y0 - pad, 0), y1 + pad), slice(max(x0 - pad, 0), x1 + pad))
    dy, dx = np.nonzero(dark)
    cy, cx = int(np.median(dy)), int(np.median(dx))
    h = sl[0].stop - sl[0].start
    w = sl[1].stop - sl[1].start
    img_h, img_w = dark.shape
    dy0 = int(np.clip(cy - h // 2, 0, img_h - h))
    dx0 = int(np.clip(cx - w // 2, 0, img_w - w))
    dsl = (slice(dy0, dy0 + h), slice(dx0, dx0 + w))
    hi = float(np.percentile(full[max(full)][0][sl], 99.5))
    rows = []
    for spp in sorted(full):
        std = np.stack(full[spp]).std(axis=0, ddof=1)
        rows.append(
            np.concatenate(
                [_tm(full[spp][0][sl], hi), _tm(std[sl] * 20, hi), _tm(std[dsl] * 20, hi)],
                axis=1,
            )
        )
    write_png_rgba(np.concatenate(rows, axis=0), path)
