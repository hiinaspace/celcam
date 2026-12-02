# Task card: p4-02 — H-D development and pre-development halation

## Goal

Map layer exposure through the published H-D curves, reconstruct spectral
density, and apply first-order scatter/back-reflection before development.

## Physics / reference

H-D, dye, and base-density values come from the pinned spektrafilm profile. The
interpolation and spectral mixture are cross-checked against its implementation.
Spatial defaults follow its generic cine/strong-antihalation preset; these are
explicit modelling priors, not public 5219 coating-stack measurements.

## Acceptance

```
uv run pytest tests/test_film.py
```

- [x] H-D values match pinned upstream reference points.
- [x] Base density is added once, after relative dye density.
- [x] Halation is wavelength/channel dependent and precedes the nonlinear curve.

## Non-goals

No directional couplers, development chemistry, or fitted highlight look.


## What makes the glow, measured 2026-08-14

Prompted by Fagin's *Dangerous Light* (`docs/REFERENCES.md`), which separates the
three artefacts and makes one falsifiable claim about profile shape.

### The film kernel is multi-scale; a Gaussian is not

Sampled at 2 um/px, fine enough to resolve the 2.2 um scatter core and the 50 um
halation, against the Eevee port and a Gaussian **matched to the physical
kernel's own radial second moment** so the comparison is of shape, not width:

| kernel | r50 | r90 | r99 | r99/r50 |
|---|---|---|---|---|
| physical | 4.5 px | 10.3 | 50.2 | **11.2** |
| eevee | 18.2 px | 138.6 | 262.7 | **14.4** |
| gaussian | 8.6 px | 16.0 | 22.5 | **2.6** |

Fagin's claim -- that real light stays hot and dense and then falls off, unlike a
Gaussian that fades like a gradient -- holds, and the mechanism is **scale count,
not falloff law**. `HalationSpec` is a three-scale mixture: a 2.2 um scatter
core, a 9.3 um tail, and a 50 um back-reflection. A single Gaussian has one
scale, so at matched width it must either keep a hot core *or* reach far, never
both; its r99/r50 of 2.6 against the physical 11.2 is that constraint measured.
Eevee's pyramid is also multi-scale, which is why it lands nearer the physical
kernel than the Gaussian does despite being a postprocess.

**This cannot be measured at benchmark resolution.** At the p22 clip's 31.25
um/px the whole kernel has a second moment of 0.13 px^2 -- sub-pixel, r50 of
zero. The measurement above samples the kernel in its own micrometre units,
independent of any render grid. See `docs/CONVENTIONS.md`.

### Halation responds once the stock permits it, and it is red

Both bundled profiles declare `"antihalation": "strong"` -- VISION3 carries
remjet -- so the bundled `halation_strength` is a *suppressed* one. A base/air
interface at n=1.5 reflects 4.0% at normal incidence, which bounds how much can
come back before any antihalation layer absorbs it:

| strength (R,G,B) | halo R:G:B at r=4 px | r99 |
|---|---|---|
| bundled remjet prior `(0.015, 0.005, 0.0)` | 1.000 : 0.337 : 0.000 | 1.4 px |
| half-suppressed `(0.025, 0.012, 0.004)` | 1.000 : 0.486 : 0.163 | 2.2 px |
| no antihalation `(0.040, 0.020, 0.008)` | 1.000 : 0.510 : 0.206 | 3.2 px |

The mechanism works and stays red-dominant throughout. These are a **mechanism
check against a Fresnel bound, not a named non-remjet stock** -- no such profile
is bundled, and inventing one would be fitting a stock to a demonstration.

### The diffusion sheet is spectrally flat, and that is a real gap

`diffusion_sheet_scene` takes a scalar `sigma_t`, a scalar `albedo` and a scalar
Beckmann `alpha`, so it has nothing to vary with wavelength. Measured at 96 px,
film bands, 512 spp:

| sheet | spread (2nd moment) | layer R:G:B |
|---|---|---|
| clear | 20.07 px^2 | 0.1901 : 0.3319 : 1.0000 |
| gel (alpha 0.15) | 54.78 px^2 | 0.1907 : 0.3319 : 1.0000 |
| gel + medium (sigma_s 40) | 323.03 px^2 | 0.1902 : 0.3318 : 1.0000 |

It diffuses hard -- 16x the spread -- and the layer ratios do not move past the
fourth decimal. **So this project cannot currently produce the cyan bloom the
article attributes to gels**, whatever the sheet's roughness or density. The fix
is cheap and belongs here rather than in the emulsion: Mitsuba's `homogeneous`
medium accepts a spectral `sigma_t`, the transport is already correct, and a
diffusion gel's particles are engineered fine enough that a wavelength-dependent
scattering prior is defensible. Not done; recorded as the identified gap.

### Why the *emulsion* should not get the same treatment

The obvious symmetric fix -- make emulsion scatter wavelength-dependent rather
than per-layer -- is the wrong move, for two reasons that are worth separating.

**The Rayleigh prior does not apply.** `GrainSpec.particle_area_um2` of 0.2 is an
equivalent radius of 0.252 um, so the size parameter `x = 2*pi*r/lambda` is
**3.52 at 450 nm and 2.44 at 650 nm**. That is the Mie resonance region, not the
Rayleigh regime (`x << 1`) where `lambda^-4` holds. Assuming a 4.35x blue excess
from `(650/450)^4` would be a physics error, not an approximation.

**The bundled numbers already say so.** `scatter_core_um` is `(2.2, 2.0, 1.6)` --
*widest in red*, B/R = 0.73. That is depth ordering: the red-sensitive layer sits
deepest, so light reaching it has traversed the whole stack. Whatever per-unit
length wavelength dependence exists is dominated by path length through the
coating, and spektrafilm's per-channel values already carry that integral.

Going spectral would need the emulsion's scattering coefficient against
wavelength, the per-layer thicknesses, and the base index and thickness. None of
those are in the bundled profile, which publishes per-channel radii precisely
because they are the *result* of that integration. The architecture is not the
blocker -- `specfilm` can carry as many bands as asked and the scatter could run
per band before the sensitivity integral -- the **data** is. Recorded as blocked
on measurement rather than on effort.

The standing approximation, now stated: **emulsion scatter is applied to the
three layer exposures rather than to the spectral field, which assumes scatter
commutes with the sensitivity integral.** It does not exactly, since the
scattering kernel varies across a layer's ~100 nm sensitivity band. The error is
that each layer's true PSF is a mixture over its band rather than one kernel --
and `HalationSpec` is already a core/tail mixture, so the model can represent the
shape even though it is not derived from a wavelength integral.


## The gel, built and measured 2026-08-14

`celcam.scene.gel` closes the gap above: a slab with a wavelength-dependent
`sigma_t` and a Henyey-Greenstein phase function, insertable into a rostrum
scene between the artwork and the taking lens, which is where a filter holder
sits. Two corrections were needed and both came from measurement.

**Isotropic scattering loses the halo.** The first build used Mitsuba's default
isotropic phase function. On an isolated source at optical depth 0.1 that gave a
*warm* halo -- blue ratio 2.83 against the ungelled 3.02 -- because half of
everything scattered goes backward and leaves the frame. Adding forward peaking
fixed it: at `g = 0.8` the halo went to **3.92** against a core warming to 2.58,
the sunset split, energy roughly conserved.

**But that pairing describes no real gel, and this is the finding.** Particle
size sets selectivity and forward peaking *together*. Sub-wavelength particles
give `lambda^-4` and a `1 + cos^2(theta)` phase function whose asymmetry is
essentially zero; particles at or above the wavelength forward-scatter tightly
and are only weakly wavelength dependent. Pairing `lambda^-4` with `g = 0.8`
produced a beautiful blue halo and is unphysical. `GELS` now names consistent
pairs -- `rayleigh` (4.0, 0.0), `intermediate` (2.0, 0.5), `mie` (0.5, 0.85),
`neutral` (0.0, 0.85) -- rather than exposing the two as free knobs.

So **a gel that tints strongly and blooms tightly cannot exist**, which is worth
knowing before anyone tries to tune one.

### In the Bad Apple shot it is a warming filter, not a bloom

Swept on source frame 2971, the darkest qualifying passage, gel 150 mm in front
of the lens, 2 mm thick, K75P, crossed against the defocus weight:

| sigma_s | optical depth | mean | edge | frame B:R |
|---|---|---|---|---|
| 0 | 0 | 82.9 | 6.92 | 1.180 |
| 200 | 0.40 | 76.3 | 9.41 | 0.837 |
| 600 | 1.20 | 56.0 | 14.41 | 0.344 |
| 1500 | 3.00 | 24.8 | 14.18 | 0.224 |

The first sweep used `sigma_s` up to 50, which at 2 mm is an optical depth of
**0.1** -- too thin to do anything, and a reminder that a scattering coefficient
means nothing without the thickness beside it.

At usable depth the gel removes light and warms hard, and *raises* the edge
metric rather than lowering it. It is behaving as a blue-subtracting scattering
ND: isotropically scattered light misses the pupil, so it is subtracted from the
image rather than redistributed within it. That is correct physics for this
geometry and it is not the effect the article describes.

**The reason is the subject, not the model.** A diffusion gel's visible halo
needs a small bright source against dark. Bad Apple's apertures are large-area
even in its darkest frames, so scattered light lands on an already-lit field and
reads as a veil rather than a halo -- the same structural reason halation and the
p21 halation axis both came out inert. The article's own reference shots are
headlights and alley signs: small, bright, isolated.

Left available and off by default. The honest note for p22 is that its glow comes
from the soft-focus pass, and that this is a property of the *subject* rather
than a shortfall in the chain.
