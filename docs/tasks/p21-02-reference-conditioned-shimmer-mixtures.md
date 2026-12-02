# Task card: p21-02 — reference-conditioned shimmer mixtures

## Goal

Determine whether a small population of compact diamond and foil-facet source
shapes is sufficient to reproduce the point-shape variation visible in the
low-resolution Dragon Ball ocean-shimmer oracle, without promoting explicit
stars or an unverified historical effects rig into the production model.

## Evidence boundary

The primary oracle is Are.na block 14685005 (`Dragon Ball`), whose original GIF
is small and externally hosted. Only visibly resolved points may guide human
classification; pixel/subpixel points are `unresolved`, not circular evidence.
Do not commit the copyrighted GIF or treat resampling/compression artifacts as
source geometry.

Historical backlit-animation descriptions support holdout mattes, repeated
exposures, filters and optional diffusion. Secondary accounts also support
liquid or crumpled reflective foil as plausible water-effect plates. Modern
digital recreations commonly use either explicit star sprites or a displaced
reflective surface plus compositor glare. None identifies the Dragon Ball rig.

## Gate

Reuse the accepted p19-02 overhead layout, high-density point identities, water
holdout, focused compound-lens transfer, p14 camera/printer calibration and
K75P/D65 endpoints. Preserve point centers, radiance draws and per-point
integrated source energy while changing only source footprint.

Compare deterministic population mixtures:

1. all compact circles;
2. subtle facets: 75% circle, 20% diamond, 5% 4:1 foil facet;
3. mixed irregular: 50% circle, 30% diamond, 20% foil facet;
4. star control: 65% circle, 20% diamond, 10% foil facet, 5% four-point star.

Assign identities and facet orientations once from a declared seed. Sweep a
small common source-size bracket around the accepted p19 radius distribution.
After one fixed optical transfer per source plate, process the same exposure
through 0.5x, 1x and 2x current halation-strength brackets. Use one exposure
scale and one display transform per endpoint across every case.

## Metrics and review

Record class counts, per-class integrated energy error, source component area,
post-lens thresholded component aspect/orientation distributions, endpoint
axis/diagonal extent ratios, clipping, and the effect of halation brackets.
Report unresolved components separately.

The review sheet must keep mixture fixed by row and source size/halation clearly
labelled by column. Ask whether subtle facets explain the resolved point-shape
variation, whether the stronger mixture is necessary, and whether the explicit
star control adds useful structure or merely authors the desired answer.

## Acceptance

- [x] Centers, radiance draws and per-point integrated source energy are invariant.
- [x] Mixture assignments and orientations are deterministic and machine-readable.
- [x] Source-size and halation axes are independent and use fixed transforms.
- [x] Unresolved reference and simulated points are excluded from shape claims.
- [x] Human review accepts the smallest sufficient non-star mixture, or explicitly requires stars.
- [x] Ruff, targeted type checking, full tests and the exact review command pass.

The native GIF supplied for review is extracted without scaling before the
benchmark; it is not copied into the repository:

```sh
mkdir -p /tmp/celcam-dragonball-frames
ffmpeg -i /tmp/dragonball-watershimmer.gif -vsync 0 \
  /tmp/celcam-dragonball-frames/frame_%03d.png
nix develop -c uv run celcam shimmer-mixtures \
  --out /tmp/celcam-p21-02-cuda --resolution 256 --spp 1024 \
  --reference-frame /tmp/celcam-dragonball-frames/frame_001.png \
  --variant cuda_ad_spectral
```

The coarse native-frame census retains 24 resolved and labels 33 pixel-scale
components unresolved in the declared far-water ROI. At nominal source size,
the scale-invariant aspect/axis heuristic ranks `mixed_irregular` closest, but
this is explicitly a triage statistic rather than a fit or production-rig claim.

Human review found no noticeable final-image difference among the tested source
families or radii. The appropriate smallest sufficient model is therefore the
existing circle population, not the numerically closest pre-film morphology.
**Withdrawn 2026-08-14 — see below.** Review did prefer the 0.5x halation prior and identified central point density
and spatial falloff as the dominant remaining discrepancy. Continue with p21-03
without admitting diamonds, facets, or stars to the production source model.

## Stopping rule

Stop after coarse population agreement. Do not optimize pixels against the GIF,
infer a unique matte/foil apparatus, or add fluid geometry. If the subtle or
mixed-irregular population passes human review, carry that mixture into the
temporal composition and close Phase 21.

## Non-goals

No copyrighted reference ingestion, automated inverse rendering, exact point
correspondence, historical-production claim, coherent diffraction, new film
calibration, bokeh, ghosts, or temporal-cadence change.


## The 0.5x halation preference was an artefact, 2026-08-14

This card's halation acceptance is withdrawn. It was not a judgement about
halation; it was a judgement about a halo inflated 5.5x by a hardcoded film
pitch.

`NegativePipeline.pixel_size_um` is micrometres of film per rendered pixel, and
it is what converts `HalationSpec`'s micron radii into pixels. Every benchmark
hardcoded 10.0. The shimmer family images through the compound lens at a 20 mm
diagonal and renders 256 px square, so the real pitch is **55.2 um/px** -- the
halo this card compared at 0.5x, 1x and 2x was 5.5 times too wide.

At the corrected pitch, measured on a point impulse through `apply_halation`:

| pitch | centre pixel keeps | energy beyond 1 px | 99% radius |
|---|---|---|---|
| 10.0 um/px (as judged) | 85.4% | 2.6% | 2 px |
| 55.2 um/px (derived) | 99.94% | 0.013% | 0 px |

`HalationSpec`'s 50 um sigma is **0.91 px** at the real pitch. It is a sub-pixel
density redistribution, not a halo, and this benchmark cannot resolve it. Across
the whole re-rendered sweep (`/tmp/celcam-p21-02-repitch`, 5/5 checks) the 0.5x
and 2x arms differ by **0.27 code values RMS**, max 14, with **8.9% of pixels
moving at all** -- and the 0.5x-to-1x step is half that.

So the axis this card swept was, at the intended film format, almost entirely
inert, and the preference recorded against it was a response to the bug.
`shimmer_density.HALATION_SCALE` reverts to **1.0**, the declared prior. That is
a revert, not the choice of a new look: there is no longer a reason to sit off
the prior, and no visible consequence either way.

What this card can still legitimately claim is everything on the *source*
axes -- mixture composition, point density, the reference-conditioned policy --
which the pitch does not touch. Only the halation column is withdrawn.

### Source-axis verdict, 2026-08-14

Reviewed again alongside the withdrawal above, on the axes the pitch does not
touch: **irregular hole shapes help a little over circles, but the margin is
subtle.** Recorded as it was given — a weak preference, not a result the card
should lean on, and specifically not one to carry into a gate. Anything built on
"irregular is better" should expect the effect to be small enough that other
choices will swamp it.
