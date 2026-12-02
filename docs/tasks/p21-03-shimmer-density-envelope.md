# Task card: p21-03 — shimmer density and envelope

## Goal

Determine whether the Dragon Ball oracle's apparent sharpness is explained by
many more small circular points concentrated in a denser central reflection
patch, combined with the p21-02 preferred 0.5x halation prior.

## Evidence boundary

P21-02 found that circle, diamond, foil-facet and sparse explicit-star source
families were visually indistinguishable after the accepted optical/film chain.
Do not infer aperture shape from the coarse native-frame statistic. The external
Dragon Ball GIF remains an aesthetic density/falloff oracle only; compression,
resampling and merged highlights prohibit exact point counting.

## Gate

Reuse the accepted overhead background, water holdout, focused compound-lens
transfer, circular footprint/radius distribution, calibrated camera/printer,
K75P/D65 endpoints, and 0.5x p21-02 halation prior. Keep the random sequence and
per-point radiance distribution deterministic.

Sweep independently:

1. point counts at 1x, 2x and 4x the accepted 1400-point plate;
2. envelope width at 1.0x, 0.7x and 0.5x the accepted spatial standard deviations;
3. two declared energy policies:
   - matched total source energy, isolating density and redistribution;
   - fixed per-point radiance, exposing the additional total-energy consequence.

Use one camera exposure, printer timing, and endpoint transform across the full
declared sweep. Do not meter or normalize individual cases.

## Metrics and review

Record authored count, accepted/rejected placement draws, total source energy,
energy per point, occupied fraction, radial quantiles around the declared patch
center, nearest-neighbor quantiles, post-lens component count/merging, endpoint
clipping, and radial brightness falloff.

Provide separate invariant sheets for the two energy policies. Rows are envelope
widths; columns are point-count multipliers. Include a native reference crop and
source-field diagnostic, but do not fit pixels or use the reference to calibrate
an exposure.

## Acceptance

- [x] Count and envelope width are independent, deterministic axes.
- [x] Matched-energy cases conserve total source energy across counts.
- [x] Fixed-per-point cases report rather than hide their energy increase.
- [x] One exposure and fixed endpoint transforms cover the complete sweep.
- [x] Human review selects the smallest sufficient density/envelope and energy policy.
- [x] Ruff, targeted type checking, full tests and the exact CUDA command pass.

Production review command:

```sh
nix develop -c uv run celcam shimmer-density \
  --out /tmp/celcam-p21-03-cuda --resolution 256 --spp 1024 \
  --reference-frame /tmp/celcam-dragonball-frames/frame_001.png \
  --variant cuda_ad_spectral
```

The matched-energy sweep holds the source sum at 1035.0867807639156. The
fixed-per-point 4x-count cases increase it to approximately 4x, as intended and
reported. No endpoint case clips above linear 1.0 under the fixed nominal-derived
display transform.

Human review selected fixed per-point radiance, 0.5x envelope width and 2800
points as the closest declared case. The reference may be slightly denser, near
3500 points. Carry both 2800 and a narrow 3500-point bracket into p21-04 motion;
do not reopen the broad density sweep.

## Stopping rule

If one circle-density configuration passes, carry it and 0.5x halation into the
accepted temporal composition and close Phase 21. Do not reopen diffraction or
source-shape work without a higher-resolution oracle.

## Non-goals

No per-point shape variation, diffraction, historical-rig inference, exact GIF
point count, fluid simulation, cadence change, exposure retiming, or new film
calibration.
