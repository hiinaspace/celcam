# Task card: p20-01 — fixed-support ocean-shimmer cadence

## Goal

Extend the accepted p19-02 overhead and horizon compositions into a short loop
matching the observable temporal oracle: glint positions remain fixed while
their radiance changes over time.

## Evidence boundary

Model independent loop-periodic radiance at each connected glint in the accepted
fixed sparkle plate. This is compatible with a stationary speckle matte under a
changing light distribution, but is not evidence for a specific historical rig.
Directly varying source radiance is the accepted abstraction for this gate.

## Gate

- Use the accepted p19-02 high-density spatial plates and water holdouts.
- Keep latent authored point shapes and positions bit-identical across every
  frame while allowing the active support to change as points wink fully off.
- Give each connected glint a deterministic independent loop phase and integer
  loop rate. Preserve total glint-source energy per frame.
- Render 12 loop-closing phases through focused direct compound-lens transfer.
- Keep background exposure, film, halation, p14-05 printer timing, and endpoint
  transforms fixed across time and between review frames.
- Preserve source modulation and all float output frames. Provide browser
  players for K75P and D65 at adjustable playback rate plus invariant contact
  sheets.

## Metrics

Record recovery of the latent support, active-support change and wink fractions,
total-energy drift, adjacent and loop-edge correlation, temporal coefficient of
variation, and centroid drift. The release gate requires fixed latent positions,
at least 35% of source support to wink, relative source-energy drift below
1e-12, a loop edge statistically comparable to other adjacent pairs, visible
radiance variation, and bounded centroid drift.

## Acceptance

- [x] Latent point positions are fixed while individual points wink fully off and on.
- [x] Radiance changes smoothly and the loop edge has no distinct discontinuity.
- [x] Spatial centroids remain fixed within the declared raster bound.
- [x] Camera, film, print, and endpoint transforms are fixed across time.
- [x] Players and contact sheets make both compositions reviewable.
- [x] Human review accepts the independent-point scintillation cadence as close to reference.
- [x] Ruff, targeted type checking, full tests, and the 4090 command pass.

Production command:

```sh
nix develop -c uv run celcam temporal-ocean-shimmer \
  --out /tmp/celcam-p20-01-cuda --resolution 256 --spp 1024 \
  --variant cuda_ad_spectral
```

Repository-wide `ty check` retains the known diagnostics in legacy probes and
tests outside this card; the phase implementation and focused tests type-check
cleanly.

## Non-goals

No historical-rig claim, moving matte, fluid simulation, star/diffraction burst,
defocused bokeh, ghost, grain, exact reference timing, or general animation
cadence preset.
