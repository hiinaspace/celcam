# Task card: p21-01 — shimmer source geometry and sampling

## Goal

Determine whether p20 shimmer looks rounder/softer than its references because
of finite source-hole geometry and 256-square sampling, or because the source
itself needs authored or reflector-derived anisotropy.

## Evidence boundary

Crumpled foil is a plausible sparkle generator because its many oriented facets
redistribute specular reflection, but no measured foil surface or exact studio
rig is available. Model compact elliptical/crease-like radiance footprints only
as foil-facet proxies. Model woven scrim as an incoherently illuminated geometric
amplitude texture; do not claim coherent grating diffraction without mesh pitch,
distance, spectrum, and coherence evidence. A diffuse participating-medium proxy
is a negative control expected to soften rather than sharpen.

## Gate

Work in projected film-plane micrometres so source size does not change with
review resolution. Use a 2 µm analysis grid and preserve matched integrated
source energy.

1. Circular-hole radii: 2, 5, 10, 20, 40, and 80 µm.
2. At 20 µm equal-area scale: circle, four-point star, diamond, 4:1 foil-facet
   ellipse, short crossed-crease facet cluster, woven-scrim aperture cluster,
   and Gaussian diffuser negative control.
3. Integrate onto 10 µm film-analysis, 13.81 µm (1024-square), 27.62 µm
   (512-square), and 55.24 µm (256-square) sampling.
4. Apply one fixed radiance scale through the existing negative/halation,
   p14-05 printer, and K75P/D65 endpoints at 10 µm; do not normalize each shape
   after film response.

Preserve float source, sampled exposure, halation delta, negative, print, and
endpoint stages. Use fixed transforms and clearly separate linear source support
from developed appearance.

## Metrics

Record source energy, equivalent-area radius, second-moment eigenvalues/aspect,
occupied support, sampled peak/encircled energy, film shoulder/halation footprint,
and fixed-threshold radial/axis/diagonal extents. Sampling must conserve energy.

## Acceptance

- [x] Physical source dimensions remain invariant across sampling pitches.
- [x] Every non-diffuse source family has matched integrated energy and declared geometry.
- [x] Sampling conserves energy and reports unresolved sources without per-case scaling.
- [x] Film/print comparisons use one radiance scale and fixed endpoint transforms.
- [x] The p19-03 finite-window display border is removed without changing float PSFs.
- [ ] Human review identifies which source family/size best explains reference sharpness.
- [x] Ruff, targeted type checking, full tests, and exact generation command pass.

## Non-goals

No measured foil reconstruction, historical-rig claim, coherent scrim diffraction,
volumetric inverse rendering, composite ocean shot, temporal cadence, or admission
of a new source family to the production shimmer model.


## The pointed stars are probably a filter, not the aperture — 2026-08-14

p21-01 concluded that the reference shots' points are not aperture diffraction,
and left the source of the pointedness open. A likely answer, from reading
around actual photographic filters: **cross-screen (star) filters**. These are
ruled diffraction gratings in a filter holder — typically two or three crossed
sets of fine parallel grooves — sold precisely to turn small bright highlights
into 4, 6 or 8-point stars. They were standard glamour-and-sparkle kit through
exactly the period this project's aesthetic targets.

That reframes the question this card was asking. The pointedness was being
looked for in the *source geometry* — the shape of the glint itself — and in
aperture diffraction, and it may be in neither: a cross-screen sits in the
optical path and imposes its own fixed star axis on every highlight in frame
regardless of what shape the highlight is.

Two consequences worth carrying into any return to the glitter work:

- The star axis would be **globally fixed and identical on every glint**, not
  per-glint. That is a testable signature against the reference and it is
  strong: authored irregular source shapes give each point its own orientation,
  a filter gives them all the same one. **Checked against the reference by
  review, 2026-08-14: the axis is fixed on every glint.** That is the prediction
  this hypothesis makes and the source-shape explanation does not, so the
  hypothesis is now corroborated rather than merely plausible.
- It is a **grating**, so the streak length is wavelength-dependent — a real
  cross-screen disperses, with the outer streak going red. That is the second
  signature, and it is the one that separates a grating from a smeared source.

Modelling it is closer to `celcam.optics.diffraction` than to
`celcam.scene.gel`: a phase grating in front of the lens rather than a
scattering medium. Not attempted; recorded so the next pass starts from the
right hypothesis rather than re-deriving source shapes.
