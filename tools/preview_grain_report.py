"""CPU-only grain audit: uv run tools/preview_grain_report.py SHOT --traced DIR.

No tracing. Profiles warm film stages, fits/validates flat fields on held-out seeds,
and saves unscaled crops. The optional reference must have the matching spec hash.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from celcam.determinism import configure
from celcam.film import GrainSpec, load_vision3_500t
from celcam.film.fast_grain import _FITS, apply_fast_grain, fit_fast_grain, radial_power
from celcam.film.gamut import srgb8
from celcam.film.negative import GrainMode, apply_grain
from celcam.optics.film_format import film_format
from celcam.scene.cel_import import read_png, write_png_rgba
from celcam.shot import load_shot
from celcam.shot.preview import PreviewCalibration, build_plates, film_chain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--traced", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/preview-grain"))
    args = parser.parse_args()
    configure(thread_count=2)
    os.environ.setdefault("CELCAM_FILTER_CACHE", "/tmp/celcam-preview-filter-cache")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    loaded = load_shot(args.shot.resolve())
    stock = load_vision3_500t()
    fmt = film_format(loaded.spec.film.format)
    grain = GrainSpec(structure=loaded.spec.film.grain_structure)
    if not loaded.spec.film.grain:
        parser.error("choose a shot with [film].grain=true for this audit")
    reference = None
    reference_commit = None
    if args.traced:
        metadata = json.loads((args.traced / "metrics.json").read_text())
        if metadata["spec_file_sha256"] != hashlib.sha256(args.shot.read_bytes()).hexdigest():
            parser.error("reference TOML SHA256 differs; find the archived matching shot")
        if metadata["render"]["seed"] != loaded.spec.seed:
            parser.error("reference seed differs")
        if metadata["format"]["name"] != fmt.name:
            parser.error("reference film format differs")
        # Match the actual inputs too: an archived TOML can point at changed images.
        hashes = metadata["source_image_sha256"]
        for layer in loaded.spec.layers:
            expected = hashes[layer.name]
            if isinstance(expected, str):
                paths = [(loaded.asset(layer.image), expected)]
            else:
                paths = [(loaded.asset(getattr(layer, k)), v) for k, v in expected.items()]
            for path, digest in paths:
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    parser.error(f"reference asset changed: {path}")
        for tp in loaded.spec.t_passes:
            path = loaded.asset(tp.mask)
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[f"{tp.name}_mask"]:
                parser.error(f"reference mask changed: {path}")
        reference_commit = metadata["git"]["commit"]
        reference = read_png(args.traced / "print_k75p.png")[..., :3]
    profiles, costs, fidelity = [], [], []
    crops = {}
    for width in [384, 1024]:
        built = build_plates(loaded, width, PreviewCalibration(), stock)
        # Warm calibration/profile loading, then median of three sequential calls.
        for mode in [GrainMode.exact, GrainMode.fast]:
            measurements = []
            for repeat in range(4):
                linear, total, _, provenance = film_chain(
                    built.plates,
                    loaded.spec,
                    built.geometry,
                    loaded.spec.seed,
                    stock,
                    grain_mode=mode,
                )
                if repeat:
                    measurements.append(provenance["timings_s"])
                if width == 1024 and repeat == 3:
                    png = srgb8(linear)
                    write_png_rgba(png, out / f"preview_{mode}.png")
                    # Sky/roof patch: identical coordinates, no resizing or contrast change.
                    crops[f"preview_{mode}"] = png[24:280, 704:960, :3]
                del linear, total
                gc.collect()
            row = {"width": width, "height": built.geometry.height, "mode": str(mode)}
            row.update(
                {k: statistics.median(m[k] for m in measurements) for k in measurements[0]}
            )
            profiles.append(row)
            print(row, flush=True)
        pitch = built.geometry.pitch_um
        shape = (built.geometry.height, width, 3)
        maxima = np.ptp(stock.density_curves, axis=0)
        density = np.broadcast_to(maxima * 0.5, shape)
        _FITS.clear()
        start = time.perf_counter()
        apply_fast_grain(density, stock, pitch, grain, seed=37)
        cold = time.perf_counter() - start
        times = {}
        for name, function in [("exact", apply_grain), ("fast", apply_fast_grain)]:
            samples = []
            for _ in range(5):
                start = time.perf_counter()
                function(density, stock, pitch, grain, seed=37)
                samples.append(time.perf_counter() - start)
            times[name] = statistics.median(samples)
        costs.append({"width": width, "fast_cold_including_fit": cold, **times})
        model = fit_fast_grain(stock, pitch, grain)
        np.savez(
            out / f"fast_fit_{width}.npz",
            density=model.density,
            scale=model.std,
            bias=model.mean,
            frequencies=model.frequencies,
            power=model.power,
        )
        for fraction in [0.001, 0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98]:
            flat = np.broadcast_to(maxima * fraction, (256, 256, 3))
            exact = apply_grain(flat, stock, pitch, grain, seed=37) - flat
            fast = apply_fast_grain(flat, stock, pitch, grain, seed=37) - flat
            mismatch = []
            for c in range(3):
                _, a = radial_power(exact[..., c])
                _, b = radial_power(fast[..., c])
                mismatch.append(float(np.sum(abs(a - b)) / np.sum(a)))
            fidelity.append(
                {
                    "width": width,
                    "density_fraction": fraction,
                    "density_rgb": (maxima * fraction).tolist(),
                    "exact_std_rgb": exact.std((0, 1)).tolist(),
                    "fast_std_rgb": fast.std((0, 1)).tolist(),
                    "std_relative_error_rgb": (
                        fast.std((0, 1)) / exact.std((0, 1)) - 1
                    ).tolist(),
                    "radial_power_relative_l1_rgb": mismatch,
                }
            )
        del built
        gc.collect()
    if reference is not None:
        if reference.shape[:2] != (fmt.height_px(1024), 1024):
            parser.error("reference must be 1024 pixels wide, for 1:1 crops")
        crops = {"traced": reference[24:280, 704:960], **crops}
    for name, crop in crops.items():
        write_png_rgba(crop, out / f"crop_{name}.png")
    write_png_rgba(np.concatenate(list(crops.values()), axis=1), out / "comparison.png")
    data = {
        "shot": str(args.shot.resolve()),
        "traced": str(args.traced),
        "seed": loaded.spec.seed,
        "reference_commit": reference_commit,
        "profiles": profiles,
        "costs": costs,
        "fidelity": fidelity,
        "crop_xywh": [704, 24, 256, 256],
    }
    (out / "measurements.json").write_text(json.dumps(data, indent=2) + "\n")
    lines = [
        "# Preview grain audit",
        "",
        "The rebased preview already applied the tracer's exact CRN dye-cloud grain. "
        "No skipped grain, seed mismatch, or fixed-pixel-scale bug was found. Both "
        "use the shot seed, GrainSpec, and film pitch from the declared gate. The new "
        "default exact mode preserves this path bit for bit for identical exposure plates. "
        "Grain-disabled TOMLs remain disabled in exact and fast; off always disables it.",
        "",
        f"Shot: `{args.shot.resolve()}`; seed {loaded.spec.seed}; {fmt.name}. "
        f"1024 pitch {fmt.gate_width_mm * 1000 / 1024:.5f} um/px. "
        "The shot CLI defaults to width 384; this archived trace uses 1024. "
        "Across widths the physical cloud size stays fixed, but the pixel field is "
        "resampled, not an identical high-resolution realization averaged down.",
        "",
        "## Film-chain profile",
        "",
        "Seconds, median of three warm CPU calls, two Dr.Jit threads, single-thread "
        "BLAS. Includes plate combination and any declared filters; excludes plate "
        "building, PNG/EXR I/O and one-time printer calibration. No GPU jobs ran.",
        "",
        "| Width x height | Mode | Combine | Negative without grain | Grain | Print | Scan |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in profiles:
        lines.append(
            f"| {r['width']} x {r['height']} | {r['mode']} | "
            + " | ".join(
                f"{r[k]:.4f}"
                for k in ["combine", "negative_without_grain", "grain", "print", "scan"]
            )
            + " |"
        )
    lines += [
        "",
        "## Grain cost and fidelity",
        "",
        "| Width | Exact | Fast warm | Fast cold including fit | Speedup warm |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in costs:
        lines.append(
            f"| {r['width']} | {r['exact']:.4f} s | {r['fast']:.4f} s | "
            f"{r['fast_cold_including_fit']:.4f} s | {r['exact'] / r['fast']:.2f}x |"
        )
    lines += [
        "",
        "AV1-inspired statistical surrogate: fit 33 flat-field density knots "
        "(96x96 samples), and radially averaged spectra from four exact 128x128 "
        "mid-density fields. Synthesize independent per-layer random-phase 256x256 "
        "tiles with the fitted spectrum; scale by piecewise-linear local dye density. "
        "Near the toe, censored-normal moment fitting compensates for clipping. "
        "Fit cache is bounded to eight stock/GrainSpec/pitch combinations. "
        "This is not an AV1 bitstream decoder. A shader can use the fitted spectrum "
        "as a noise texture and the scaling knots as a LUT.",
        "",
        "Held-out seed 37 (calibration seeds 19001-19005). Density is fraction "
        "of each channel's D-max minus D-min. Std values below are negative-layer "
        "density units in R/G/B order. PSD mismatch is sum(|Pfast-Pexact|)/sum(Pexact) "
        "over 48 radial frequency bands (DC excluded), before printing.",
        "",
        "| Width | Fraction | Exact std RGB | Fast std RGB | Max std error | Max PSD error |",
        "|---|---:|---|---|---:|---:|",
    ]
    for r in fidelity:

        def rgb(key, r=r):
            return "/".join(f"{x:.5f}" for x in r[key])

        lines.append(
            f"| {r['width']} | {r['density_fraction']:.3f} | "
            f"{rgb('exact_std_rgb')} | {rgb('fast_std_rgb')} | "
            f"{max(abs(x) for x in r['std_relative_error_rgb']):.1%} | "
            f"{max(r['radial_power_relative_l1_rgb']):.1%} |"
        )
    lines += [
        "",
        "Limitations: fast repeats every 256 pixels and loses exact CRN phase, "
        "the small Cornish-Fisher skew and some directional spectrum detail. "
        "It is a future realtime surrogate, not a visual improvement over exact. "
        "The fit is per physical pitch, not a resolution-independent baked preset. "
        "Tests bound std error to 8% and radial power error to 18% over 2-98% of "
        "D-max, also exercising white grain and finer pitches (10.72 and 5 um/px). "
        "At the extreme toe (0.1% of D-max), linear interpolation underestimates "
        "grain std by about 17%; use exact for faithful toe statistics.",
        "",
        "## 1:1 crops",
        "",
        "Rectangle x=704, y=24, width=height=256; saved without resampling or "
        "contrast changes. Left to right in comparison.png: " + ", ".join(crops) + ".",
        "",
    ]
    if reference is not None:
        lines += [
            f"Existing traced reference: `{args.traced.resolve() / 'print_k75p.png'}`. "
            f"Renderer commit `{reference_commit}`. Its recorded TOML and source-image "
            "SHA256s match the archived inputs exactly. "
            "Preview and trace have different exposure plates; the traced image "
            "also contains transport noise. Grain parity is tested using identical "
            "plates, not inferred from unrelated pixels. The exact preview uses "
            "the same stock, pitch, structure and seed; residual perceptual "
            "differences in the whole render require owner judgement. The crop shows "
            "stronger fine texture in the archived trace; its precise source cannot be "
            "isolated without that trace's original exposure plates. No grain gain was "
            "invented to reproduce potentially unrelated transport noise.",
            "",
        ]
    else:
        lines += ["No traced reference supplied; this packet compares exact and fast only.", ""]
    for name in crops:
        lines += [f"{name}: ![{name}](crop_{name}.png)", ""]
    lines += [
        "Full-resolution previews: [exact](preview_exact.png), [fast](preview_fast.png). "
        "Raw timings and all per-channel statistics: [measurements.json](measurements.json).",
        "Fitted shader-oriented parameters: `fast_fit_384.npz` and `fast_fit_1024.npz` "
        "(density knots, latent Gaussian scale/bias after clipping correction, "
        "radial spectrum).",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines))
    print(out / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
