# Task card: p18-02 — ghost/glare discrimination and static shimmer composite

## Goal

Starting from one human-accepted `p18-01` static glint field, determine which
additional visual structure comes from named compound-lens ghosts, film
halation, or heuristic glare controls. Produce a static full-film shimmer plate
before considering motion.

## Physical-ghost gate

1. Enumerate and rank valid double-reflection paths with the existing float64
   scalar oracle using isolated on/off-axis sources and wavelength samples.
2. Reject blocked, negligible or redundant paths before rendering.
3. Render selected paths one at a time on an isolated point grid. Measure
   position, inversion, magnification, footprint, chromaticity and energy.
4. Only then render selected paths on the accepted dense source field.

Do not assume the previously selected S2-S4 path is optimal for large shimmer
ghosts. Path selection must be field- and source-aware. Each named path remains
a separate exposure plate and report row.

## Ghost sampling budget

Broad, low-throughput ghosts can have adequate integrated energy convergence
while remaining visibly noisy per pixel. Give each path its own adaptive budget:

- independent-seed total energy and centroid gates;
- annular/radial-bin standard errors;
- footprint-support coverage and p95 per-pixel standard error;
- a maximum practical 4090 budget and explicit unresolved classification;
- low-resolution path ranking before review-resolution rendering.

Never denoise, spatially smooth or normalize a physical ghost into apparent
convergence. A path that cannot meet the declared budget is evidence about the
current estimator/implementation, not evidence that the optical effect is absent.

## Physical composition gate

Under one accepted camera exposure, accumulate before H-D development:

- sharp direct glints;
- one accepted defocused direct pass;
- each accepted named ghost;
- film halation through its existing pre-development model.

Emit component-only, cumulative and final print plates. Report exact exposure
accounting, overlap structure, component energy, radial profiles, connected-
component merging and chromaticity versus radius.

## Artistic discrimination controls

Use controls to classify visual vocabulary, not infer how reference shots were
made:

- a source-faithful Blender compositor Ghosts port or Blender-generated plate;
  its Gaussian-blurred, scaled/flipped copies and visually chosen constants must
  remain labelled heuristic;
- the accepted Phase 16 thresholded bloom control;
- an explicit horizontal streak convolution for GITS-like anamorphic vocabulary,
  labelled painted/postprocess control rather than modeled historical optics;
- optionally Blender Fog Glow only as a broad-glare/ocular-scatter control.

Nadia and Ghost in the Shell are aesthetic checks for large ghost and horizontal
streak structure even if their effects were airbrushed or hybrid. They are not
physical-match gates. Dragon Ball and the horizon references remain the shimmer
composition review targets.

## Historical evidence boundary

The canonical solar-disk experiment is a photographic calibration instrument,
not a claim about the animation stand. Japanese historical discussion reports
that animation-stand-era `nyuusha-kou` (incident-light) effects were made by
double-exposing actual light, while separately drawn ghost shapes could coexist
in the same shot. A less authoritative production note describes special-lens
footage made by illuminating reflective gold/silver tinsel and compositing the
result. Contemporary photography instruction likewise says film-era transmitted
light photographed real light, but does not specify a universal lamp, collimator,
lens or optical-printer arrangement.

Therefore keep these claims separate:

- actual-light exposure, diffusion, halation and any physically resolved taking-
  lens paths;
- authored or heuristic repeated-sun and streak vocabulary;
- a shot-specific historical mechanism, which remains unknown without a studio
  timing sheet, camera log, effects-cel package or practitioner account.

The first canonical flare source placed a 0.53-degree disk on the 2 m rostrum
plane. It concentrated energy usefully but retained the wrong finite conjugate
for a sun and remained a rare-event target for the backward sensor estimator.
Even at 65,536 spp the two retained paths were only marginally spatially
resolved. Do not spend more SPP or present that plate as solar-flare validation;
replace the estimator/source boundary before making a physical repeated-ghost
claim.

The current Blender compositor Ghost comparator is pinned to local revision
`2d5132b6664534fb098c8d131bfaf81e002be974`: threshold 1, three iterations,
color modulation 0.25, and the source-authored 16/32-pixel Gaussian base ghosts,
scale progression and center attenuation. Its highlight extraction omits
Blender's adaptive HSV smoothing and is labelled accordingly. The shared direct
HDR solar image peaks four stops above threshold. Legacy Eevee bloom and the
explicit horizontal-streak convolution consume that exact same boundary.

## Falsification and human review

The physical model passes only if it adds resolved source- and field-dependent
structure that the fixed postprocess controls do not reproduce: nonuniform
overlap shoulders, path-specific displacement/inversion, aperture-dependent
footprints or spectral/radial variation. “Attractive glow” alone is insufficient.

Human sheets must keep method columns and source/radiance rows unambiguous, with
component-only sheets separate from composites. Ask independently:

- Does the overhead patch read as localized solar shimmer?
- Does the horizon strip retain many small distant glints rather than one blob?
- Do large physical ghosts add useful structure, or distract from the shimmer?
- Can a fixed postprocess control transfer across isolated, overhead and horizon
  fields without retuning?

## Acceptance

- [x] Named physical paths are ranked on isolated sources before dense rendering.
- [x] Every accepted path meets its declared adaptive convergence budget or is
      explicitly unresolved and excluded from the final ranking.
- [x] Direct, defocused, ghost and halation exposures remain separately
      attributable and add before development.
- [ ] Blender Ghosts/bloom/streak controls consume the same declared HDR source
      boundary and remain fixed across source fields.
- [x] Measurements distinguish physical path structure from generic blur/glare.
- [x] Human review accepts or rejects the static overhead and horizon composites
      separately and identifies whether large ghosts materially help.
- [x] Full checks and the exact 4090 reproduction commands pass.

## Closeout decision: physical ghosts deferred

This card closes as a bounded negative result rather than a physical-ghost pass.
Human review found the named ghosts subtle on the shimmer fields. Replacing the
speckle chart with a concentrated 0.53-degree finite-plane disk made `g08_10`
and `g02_04` legible, but even at 65,536/16,384 spp their broad plates retained
visible estimator noise. More importantly, they did not reproduce the expected
small repeated-source chain: `g08_10` was a broad glow and `g02_04` a large
displaced disk clipped by the frame.

The current-Blender Ghost control did reproduce the expected source-to-frame-
center vocabulary immediately. Historical research then weakened the premise
that this vocabulary should emerge from the animation taking lens: actual light
could be double exposed while ghost shapes were separately drawn, and specific
shots may have used special-lens effects footage or optical compositing.

Do not spend more path-tracing samples, tune lens/exposure parameters toward the
Blender image, or place named physical ghosts on the project critical path.
Resume only with at least one of:

- a provenance-matched historical flare plate and camera/effects documentation;
- a practitioner account naming the lamp, lens, filters and exposure procedure;
- a physical camera/lens calibration photograph with known source geometry;
- a source-directed/forward estimator validated against such a photograph.

The unchecked Blender transfer item remains deliberately incomplete: the
control was established on one canonical HDR source but was not tuned across
the accepted overhead and horizon fields. It remains a labelled artistic
reference, not an inferred historical mechanism.

## Temporal decision

Physical-ghost completion is no longer a prerequisite for shimmer work. A later
card may compose the accepted p18-01 direct focused/defocused shimmer and film
response into a shot-level static plate. Temporal work remains deferred until
that composition has useful human-review signal.

## Non-goals

No claim that Nadia/GITS flare was photographed, no anamorphic lens model, no
fluid simulation, no temporal sequence, no unconstrained match to a reference
frame, and no denoised low-throughput ghost presented as physical evidence.
