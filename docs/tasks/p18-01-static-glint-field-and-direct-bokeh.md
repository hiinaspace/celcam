# Task card: p18-01 — static glint field and direct-bokeh transfer

## Goal

Replace Phase 9's temporal wave-glass hypothesis with a static, measurable
high-spatial-frequency radiance field and establish how the compound lens turns
that field into the large and small shimmer shapes sought in the Dragon Ball and
ocean-horizon references.

The source stands in for spatial radiance variation produced by sunlight on
water, crinkled reflective foil, glitter/liquid, or another effects plate. It is
not a reconstruction of their macrogeometry. This card stops at direct imaging
and defocus; internal-reflection ghosts, stylized streaks and final film
composition belong to `p18-02`.

## Aesthetic anchors and evidence boundary

- The Dragon Ball block in the public Are.na Underlighting channel is the primary
  target: a localized overhead patch of dense solar glints around an island.
- Oniisama e and Are.na block 39495982 are the distant-horizon target: much
  smaller, denser angular highlights near an ocean horizon.
- Nadia's sun-through-palm flare and Ghost in the Shell's horizontal headlight
  flare are visual vocabulary only. They may be airbrushed or hybrid effects and
  are not evidence of the production optics. Exact matching is a non-goal.
- Channel captions and secondary discussions document plausible underlighting,
  reflective foil/liquid, lens-light and optical-composite operations, but do
  not identify the mechanism of every example.

## Source-field gate

Author the field at at least 4x output resolution and sample it without baking a
blur, bokeh kernel or ghost geometry into the source. Include:

1. isolated on-axis and off-axis disks spanning subpixel to resolved output size;
2. sparse, medium and dense deterministic blue-noise/Poisson glint regions;
3. a horizon strip with anisotropic short glints but no long flare streak;
4. one localized overhead shimmer patch with a smooth occupancy envelope;
5. two radiance-tail families with identical total energy: bounded and sparse
   high-dynamic-range.

For every field record the seed, exact emitter RGB/spectral lift, connected-
component size and radiance distributions, occupied fraction, total energy,
radially averaged power spectrum and nearest-neighbor distribution. Downsampling
must preserve total energy. No source parameter may be selected by comparing a
rendered final to the reference frame.

The radiance-field abstraction fails only if an accepted direct/defocused lens
transfer cannot produce finite-lived-looking glint scale, overlap and density
without putting those shapes into the input. That failure may motivate a later
facet-normal or caustic source model; it does not authorize a fluid simulation
inside this card.

## Direct-bokeh gate

Use the compound lens and accepted Phase 14 camera placement. First render the
isolated chart at best focus and declared positive/negative film-plane offsets,
then apply only the passing configurations to dense fields. Include at least two
aperture diameters if their footprint change resolves above noise.

Measure:

- source-to-image centroid mapping and field distortion;
- encircled-energy radii and radial/azimuthal profiles;
- second-moment footprint diameter and aperture-shape anisotropy;
- on-axis versus off-axis footprint variation and vignetting;
- energy transfer and clipping at a fixed exposure;
- component survival, merging and connected-component size distribution;
- glint/background contrast and occupied image fraction;
- spatial power-spectrum transfer from source to direct image.

The source field, focus offset and aperture are independent axes. Use isolated
sources to identify the optical transfer before interpreting dense-field output.

## Calibration and display

- Reuse the Phase 14 profile-neutral camera target and p14-05 internal K75P proxy
  printer timing without per-case retuning.
- Define glint strength in stops relative to the accepted ordinary reflected
  exposure. Bracket source radiance at fixed geometry, not endpoint PNG gain.
- Preserve unclipped film-layer exposure, negative, print, K75P and D65 EXRs.
- Derive one fixed transform per endpoint from the complete declared bracket and
  use it for every visual panel.
- Accumulate no named ghost, halation-only proxy or post-process glare in the
  direct-bokeh result. Film halation may be reported separately after the direct
  optical gate.

## Sampling and convergence

Large direct bokeh is broad but not necessarily low-throughput. Measure it
separately from ghosts rather than assigning one global SPP budget.

- Use independent seeds at full and quarter SPP.
- Gate total energy, centroid, encircled-energy radii, radial-profile bins and
  connected-component statistics against measured standard error.
- A visual effect is unresolved if its delta is below 3x its measured noise;
  unresolved cases are classified, not ranked.
- Report sampling efficiency versus source occupancy and footprint radius.
- Test source-texture supersampling convergence independently from Monte Carlo
  convergence so raster aliasing cannot masquerade as sparkle.

## Acceptance

- [x] Source charts are deterministic, supersampled, energy-preserving and have
      machine-readable spatial/radiance statistics.
- [x] Isolated-source renders establish field-dependent direct PSFs before dense
      shimmer is interpreted.
- [x] Source resolution and full/quarter-SPP convergence are measured separately.
- [x] One camera shutter, printer timing and endpoint transform are fixed across
      the declared field/focus/aperture/radiance brackets.
- [x] Static overhead and horizon packages preserve source, direct focused,
      direct defocused, halation delta and final endpoint plates separately.
- [x] Human review identifies at least one static source/optics configuration
      that plausibly reads as overhead or horizon shimmer without source-authored
      bloom shapes, or explicitly rejects the radiance-field abstraction.
- [x] Tests, Ruff, type checking, relevant fixtures and a 4090 review command pass.

## Stopping rule

Do not begin temporal animation or dense physical-ghost tracing until a static
direct configuration passes human review and its source/optical statistics are
resolved. If none passes, document whether the failure is source statistics,
optical transfer, film response or insufficient evidence before expanding scope.

## Human review

The 256-square, 2048-spp CUDA package at
`/tmp/celcam-p18-01-cuda/index.svg` passed human review. The best-focus direct
footprints retain a small optical shoulder and read as sparkling; the +4 mm
film-plane-offset footprints read clearly as bokeh. This accepts the static
radiance-field/direct-lens abstraction. The focused shoulder is a direct optical
footprint, not a post-process bloom claim.

The final gate independently compares 4x and 8x source rasterization; worst
normalized L1 difference is below the declared 0.15 bound. Independent 2048-spp
and 512-spp seeds differ by at most 1.61% integrated energy, 1.18 px centroid,
and 0.62 px encircled-energy r80 across the declared cases. One source-exposure
scalar, derived only from the nominal bounded overhead field, places its 99.5th
positive layer percentile four stops above profile-neutral. The same scalar and
unchanged p14-05 printer timing apply to every case. Review sheets are
`endpoint_k75p.svg` and `endpoint_d65.svg`; calibrated exposure, negative, print,
halation-delta and endpoint plates remain separate float EXRs.

Reproduce with:

```sh
nix develop -c uv run celcam static-shimmer \
  --out /tmp/celcam-p18-01-cuda --resolution 256 --spp 2048 --seed 181 \
  --variant cuda_ad_spectral
```

## Non-goals

No ocean geometry, wave dynamics, caustic solver, historical rig claim, exact
reference-frame reconstruction, internal lens ghosts, anamorphic optics,
diffraction/star filters, painted flare synthesis, or temporal cadence.
