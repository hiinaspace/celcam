"""Probe: Monte Carlo noise floor for f32_artwork_plane's three checks.

Makes reproducible the measurements behind the tolerances in
``celcam.fixtures.spectral.f32_artwork_plane`` (p1-03). Three separate noise
floors, because the three acceptance-list checks measure different things:

1. **Flat-patch match** -- does a nearest-filtered patch's region-averaged
   band value match ``celcam.spectral.lift``'s prediction? Averaged over a
   whole texel-half region (free variance reduction: the ``independent``
   sampler seeds per pixel, so many pixels of an identical flat patch are
   near-independent draws of the same underlying value).
2. **Nearest spatial uniformity** -- does *every column* inside a texel's u
   range give the same answer, or does the mapping leak partial blending
   somewhere in the interior? Measured as the worst per-column deviation from
   the region's own mean -- noisier than (1) because each column only
   averages over the frame's rows, not the whole region.
3. **Hard-edge gap** -- at a pixel centred exactly on the bilinear ramp's
   midpoint (u=0.5), does the render match "blend the two spectra" (correct)
   or drift toward "blend the RGB then lift" (wrong)? Reports both the match
   noise against the correct prediction and the actual gap between the two
   predictions, so the fixture's tolerance can be shown to sit well below the
   gap it needs to distinguish.

Run:

    uv run python probes/artwork_plane_noise.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from celcam.determinism import configure
from celcam.render import render
from celcam.scene.artwork import artwork_plane_scene, write_artwork_png
from celcam.scene.spec import BandSpec

BANDS = [
    BandSpec.flat("blue", 400.0, 500.0),
    BandSpec.flat("green", 500.0, 600.0),
    BandSpec.flat("red", 600.0, 700.0),
]
RED = (1.0, 0.0, 0.0)
GREEN = (0.0, 1.0, 0.0)

NEAREST_SIZE = 16  # even, so the texel boundary (u=0.5) falls on a pixel edge
EDGE_SIZE = 33  # odd, so a pixel centre lands exactly on u=0.5
SPP = 4096


def _band_value(reflectance, band: BandSpec, radiance: float = 1.0, n: int = 4000) -> float:
    wl = np.linspace(band.wavelengths[0], band.wavelengths[-1], n)
    response = np.interp(wl, band.wavelengths, band.values)
    return radiance * float(np.trapezoid(reflectance(wl) * response, wl))


def main() -> None:
    configure()

    from celcam.spectral.lift import lift_srgb_reflectance

    out_dir = Path("/work/cel-runs/_probe_artwork_plane")
    texels = np.zeros((1, 2, 3), dtype=np.float64)
    texels[0, 0] = RED
    texels[0, 1] = GREEN
    png_path = write_artwork_png(texels, out_dir / "two_tone.png")

    r_red = lift_srgb_reflectance(RED)
    r_green = lift_srgb_reflectance(GREEN)
    pred_red = {b.name: _band_value(r_red, b) for b in BANDS}
    pred_green = {b.name: _band_value(r_green, b) for b in BANDS}

    # --- 1 & 2: nearest filter, flat-patch match + per-column uniformity ---
    n_seeds = 20
    flat_rel_errs: list[float] = []
    column_spreads: list[float] = []
    for seed in range(n_seeds):
        spec = artwork_plane_scene(
            f"probe_nearest_{seed}",
            png_path,
            BANDS,
            filter_type="nearest",
            width=NEAREST_SIZE,
            height=NEAREST_SIZE,
            spp=SPP,
        )
        img = render(spec, seed=seed).image
        for name in ("blue", "green", "red"):
            ch = img.channel(name)
            half = NEAREST_SIZE // 2
            for region, predicted in (
                (ch[:, :half], pred_red[name]),
                (ch[:, half:], pred_green[name]),
            ):
                region_mean = float(region.mean())
                flat_rel_errs.append(abs(region_mean - predicted) / predicted)
                col_means = region.mean(axis=0)
                column_spreads.append(
                    float(np.max(np.abs(col_means - region_mean))) / region_mean
                )

    flat_rel_errs_arr = np.array(flat_rel_errs)
    column_spreads_arr = np.array(column_spreads)
    print(
        f"1. Flat-patch match, nearest filter, {NEAREST_SIZE}x{NEAREST_SIZE} @ spp={SPP}, "
        f"{n_seeds} seeds x 3 bands x 2 colours = {len(flat_rel_errs_arr)} samples"
    )
    print(f"   max rel err  = {flat_rel_errs_arr.max():.5f}")
    print(f"   mean rel err = {flat_rel_errs_arr.mean():.5f}")
    print(f"   std rel err  = {flat_rel_errs_arr.std():.5f}")
    print()
    print("2. Nearest spatial uniformity (worst per-column deviation from region mean)")
    print(f"   max = {column_spreads_arr.max():.5f}")
    print(f"   mean = {column_spreads_arr.mean():.5f}")

    # --- 3: bilinear filter, hard-edge gap at u=0.5 ---
    mix_rgb_then_lift = tuple(0.5 * (r + g) for r, g in zip(RED, GREEN, strict=True))
    r_wrong = lift_srgb_reflectance(mix_rgb_then_lift)
    pred_correct = {}
    pred_wrong = {}
    for b in BANDS:
        pred_correct[b.name] = 0.5 * _band_value(r_red, b) + 0.5 * _band_value(r_green, b)
        pred_wrong[b.name] = _band_value(r_wrong, b)

    print()
    print("3. Hard-edge gap, bilinear filter, prediction only (no render):")
    print(
        f"   {'band':>6}{'spectra_blend (correct)':>26}{'rgb_blend (wrong)':>20}{'rel_gap':>12}"
    )
    for name in ("blue", "green", "red"):
        gap = abs(pred_correct[name] - pred_wrong[name]) / pred_correct[name]
        print(f"   {name:>6}{pred_correct[name]:>26.4f}{pred_wrong[name]:>20.4f}{gap:>12.4f}")

    n_seeds_edge = 10
    edge_rel_errs: list[float] = []
    for seed in range(n_seeds_edge):
        spec = artwork_plane_scene(
            f"probe_edge_{seed}",
            png_path,
            BANDS,
            filter_type="bilinear",
            width=EDGE_SIZE,
            height=EDGE_SIZE,
            spp=SPP,
        )
        img = render(spec, seed=seed).image
        col = (EDGE_SIZE - 1) // 2
        for name in ("blue", "green", "red"):
            measured = float(img.channel(name)[:, col].mean())
            edge_rel_errs.append(abs(measured - pred_correct[name]) / pred_correct[name])

    edge_rel_errs_arr = np.array(edge_rel_errs)
    print()
    print(
        f"   Render match to spectra_blend, {EDGE_SIZE}x{EDGE_SIZE} @ spp={SPP}, "
        f"{n_seeds_edge} seeds x 3 bands = {len(edge_rel_errs_arr)} samples"
    )
    print(f"   max rel err  = {edge_rel_errs_arr.max():.5f}")
    print(f"   mean rel err = {edge_rel_errs_arr.mean():.5f}")


if __name__ == "__main__":
    main()
