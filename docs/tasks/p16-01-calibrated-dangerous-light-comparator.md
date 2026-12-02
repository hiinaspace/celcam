# Task card: p16-01 — calibrated dangerous-light and artistic bloom comparator

## Goal

Return to the integrated dangerous-light still using the accepted Phase 14
ordinary-camera exposure, then compare its physical pre-film mechanisms with a
source-faithful legacy Eevee bloom abstraction and a simple Gaussian control.

The comparator asks which visible features artists obtain from conventional
post-process bloom and which depend on defocused re-exposure, film halation,
nonlinear H-D response, or named lens ghosts. Blender is an artistic-prior
reference, not physical ground truth.

## Source oracle

Local Blender clone `~/code/blender` is currently at
`2d5132b6664534fb098c8d131bfaf81e002be974`. Legacy history is available there.
Pin the comparator to commit `1449ae042ef`:

- `source/blender/draw/engines/eevee/eevee_bloom.c`
- `source/blender/draw/engines/eevee/shaders/effect_bloom_frag.glsl`

The implementation performs:

1. maximum-RGB bright extraction with threshold and quadratic soft knee;
2. optional intensity clamp;
3. high-quality first downsample using four samples weighted by reciprocal
   `(brightness + 1)`;
4. repeated 4-tap downsampling;
5. repeated additive upsampling using the 9-tap tent kernel;
6. additive resolve with color and intensity.

Iteration count and fractional sample scale follow the pinned C implementation:
`maxIter = radius - 8 + log2(min(width, height))`, clamped to the legacy maximum.
Record the exact derived iteration count for every image size.

Legacy defaults after Blender commit `16fac2149b7` are threshold 0.8, knee 0.5,
radius 6.5, white color, intensity 0.05, and clamp disabled. These are one
declared reference setting, not a privileged fit or a claim about anime work.
Preserve source attribution and applicable licenses in implementation comments.

## Calibrated physical input

- Replace the dangerous-light still's old median-axis `+0.5 logH` reflected-pass
  meter with the Phase 14 profile-neutral scalar method.
- Keep the p14-05 internal K75P-neutral printer timing unchanged.
- Express focused and defocused transmitted-light strengths as stops relative
  to the calibrated reflected pass. Do not inherit a hidden scale tied to the
  rejected camera target.
- Accumulate physical direct, focused, defocused and named-ghost exposures
  before negative development. Film halation remains pre-H-D; no post-process
  comparator may be folded into the physical exposure result.

## Comparator boundary

Apply both post-process comparators to the same linear, unclipped reference
image at one explicitly named boundary. Prefer the clean calibrated reflected +
sharp transmitted result immediately before display encoding; if a different
boundary is selected, justify it and retain the pre-film physical result as a
separate panel. Never apply bloom to an independently normalized PNG.

- **Legacy Eevee:** reproduce the pinned bright response and multiresolution
  kernels. Provide a small declared sweep around defaults; do not optimize every
  parameter per exposure.
- **Gaussian control:** use the identical bright-pass threshold/knee and match
  one declared second-moment radius or halo-energy statistic. It exists to test
  whether the pyramid contains signal beyond generic thresholded blur.
- Keep source/base RGB, bloom-only RGB and composited RGB as lossless artifacts.

## Measurements

Across nominal and at least -1/+1-stop transmitted-light cases, report:

- source, core and halo energy with a fixed spatial partition;
- radial halo profile and second-moment radius;
- hue/chromaticity versus radius;
- spill across the authored matte edge;
- merging and survival of small bright apertures;
- physical halation-only, defocus-only and named-ghost-only deltas;
- fit residuals if one or two comparator parameters are matched at nominal;
- parameter transfer error when those settings are held fixed across the
  exposure sweep.

The transfer test is primary. A nominal-only match does not demonstrate that a
post-process reproduces film/exposure behavior.

## Acceptance

- [x] The reflected pass uses the accepted profile-neutral camera target; the
      previous +0.5 result is retained only as a fixed-transform diagnostic.
- [x] A focused + defocused physical result passes a measured CUDA convergence
      gate before visual comparison.
- [x] Legacy Eevee bright extraction, iteration count, downsample and upsample
      kernels have focused tests against the pinned source equations.
- [x] Gaussian and Eevee-style comparators consume the same linear input and
      expose their bloom-only energy separately.
- [x] Parameters selected at nominal remain fixed across the exposure sweep.
- [x] Fixed-transform K75P/D65 sheets group physical, Eevee-style and Gaussian
      results unambiguously, with one method per column and one exposure per row.
- [x] The report classifies each measured feature as reproduced, approximated,
      or absent in the post-process models; human review identifies which
      differences materially contribute to the desired dangerous-light read.
- [x] CPU fixtures, tests, Ruff and targeted type checks remain green; the 4090
      review package and exact reproduction command are recorded.

## Review artifact and preliminary classification

Two superseded reviews exposed missing artistic-pipeline assumptions. Applying
the threshold directly to the post-print scan first left bloom visually
inactive. Scaling that whole scan into HDR then put 96.9% of pixels above the
threshold and bloomed the background into a nearly uniform veil. The corrected
source is the sharp transmitted-light render on black, analogous to Eevee's
emissive HDR render buffer. Per-layer aperture white is neutralized and exposed
to 4.0; reflected light and the print scan do not enter bright extraction. A
declared Filmic-like display proxy compresses the result rather than clipping it
through the ordinary PNG path. At the corrected nominal CPU diagnostic, 8.9%
of pixels exceed the 0.8 threshold, rising from 7.4% at -1 stop to 9.9% at +1.

The target is a binary single-backlight aperture chart with line width, disk
size, ring wall, and diagonal ladders on a neutral dark field. The plate was
rescaled so the full photographed chart is clear of all four frame edges.

The completed local package is `/tmp/celcam-p16-01-emissive-cuda256`. Reproduce it with:

```sh
nix develop -c uv run celcam dangerous-light-still \
  --out /tmp/celcam-p16-01-emissive-cuda256 --resolution 256 --spp-level 2048 \
  --seed 0 --seed 1 --seed 2 --seed 3 --variant cuda_ad_spectral
```

`comparison_k75p.svg` and `comparison_d65.svg` use physical / Eevee / Gaussian
columns and -1 / nominal / +1-stop rows. The corresponding
`comparison_bloom_only_*.svg` sheets expose physical positive delta and both
bloom-only buffers under one fixed scale. `eevee_nominal_sweep.svg` brackets
the legacy radius and intensity defaults. The 256 px, 2048 SPP, four-seed CUDA
run passes all numeric checks. A 512 px attempt terminated during the first
CUDA render without metrics despite available VRAM; it is not an accepted
artifact.

Preliminary machine/author review classifies the broad, colored shoulder and
matte-crossing spill as absent from the default post-process results. Threshold
activation is approximated, but its exposure transfer differs strongly from the
physical branch. After nominal second-moment and energy matching, Eevee and the
Gaussian control remain visually close. Final aesthetic classification remains
subject to the human review recorded below.

Human review accepted the corrected emissive-source package. Eevee and Gaussian
now read as expected conventional bloom and validate that the comparator is
active. Both reproduce a generic thresholded halo, but neither reproduces the
additional spatial structure in the physical shoulders where focused and
defocused transmitted-light energy overlaps before development. The physical
result therefore passes as a higher-fidelity dangerous-light mechanism, not
merely a differently parameterized post-process blur.

## Non-goals

No claim that Eevee bloom is historically authentic, no unconstrained inverse
fit to a preferred image, no current-Blender scene integration, no replacement
of the spectral film chain, no historical stock or paint calibration, and no
general 1990s-anime preset.
