# Task card: p21-04 — selected shimmer motion

## Goal

Animate the accepted p21-03 fixed-per-point, 0.5x-envelope overhead shimmer at
the exact cadence of the supplied Dragon Ball GIF, with a narrow 3500-point
density bracket beside the selected 2800-point case.

## Gate

- Use 11 frames at 12.5 fps, matching the native 0.88-second reference GIF.
- Preserve the accepted point centers, circular radii, per-point base radiance,
  focused compound-lens transfer, 0.5x halation, camera/printer and endpoints.
- Give each point an independent deterministic loop-periodic phase/rate and
  allow individual points to wink fully off.
- Renormalize modulation to the base plate's total glint energy per frame; do
  not introduce a traveling illumination field or exposure flicker.
- Render 2800 and 3500-point cases with nested point identities.
- Use one fixed transform per endpoint across both densities and all frames.
- Produce K75P/D65 GIFs, browser players, contact sheets, and float stages.

## Metrics

Record reference cadence, latent-support recovery, wink fraction, per-frame
energy drift, adjacent/loop-edge correlations, centroid drift, endpoint clipping
and GIF frame/duration metadata.

## Acceptance

- [x] GIFs contain exactly 11 frames at 12.5 fps and loop without a cadence discontinuity.
- [x] Point positions are fixed and individual radiances scintillate independently.
- [x] Total glint energy and endpoint transforms remain fixed across time.
- [ ] Human review selects 2800 or 3500 points and accepts the temporal match.
- [x] Ruff, targeted type checking, full tests and the exact CUDA command pass.

Production command:

```sh
nix develop -c uv run celcam selected-shimmer-motion \
  --out /tmp/celcam-p21-04-cuda --resolution 256 --spp 1024 \
  --variant cuda_ad_spectral
```

`ffprobe` reports 256x256, 25/2 fps, 0.880000 seconds and 11 frames for
all four GIFs. Relative source-energy drift is 8.99e-14 at 2800 points and
1.22e-13 at 3500 points. Loop-edge correlations (0.810 and 0.808) lie inside
the adjacent-pair ranges; no endpoint value exceeds linear 1.0.

## Non-goals

No new density/falloff search, moving source plate, per-point shape variation,
diffraction, historical-rig inference, temporal fitting, or exposure retiming.
