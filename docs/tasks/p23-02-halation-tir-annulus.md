# Task card: p23-02 — halation gets its total-internal-reflection term

## Goal

`apply_halation` currently models the base bounce as a stack of Gaussians
centred on the source. That is monotone decreasing from r=0 outward, so it can
produce a soft glow and **can never produce a ring at any pitch or exposure**.
Real halation's visible signature is an annulus with a sharp inner edge. Add the
term that produces it, derived from base thickness and refractive index, and
validate it against its own closed form.

## What is wrong now

Two defects, both introduced by the p22-04 card, both found while reading
p22-06's results.

### 1. The kernel has no annulus

```python
sigma = spec.halation_sigma_um[channel] * np.sqrt(bounce) / pixel_size_um
halo += weight * _blur_channel(before_halation[..., channel], sigma)
```

Three Gaussians at sigma = 50 / 70.7 / 86.6 um, weights 0.571 / 0.286 / 0.143.
Measured r99 of the resulting halo is ~100 um. The physical ring for a 125 um
base begins at ~224 um -- so essentially all of the model's halation energy sits
**inside the radius where the real ring starts**. This is not a coarse
approximation of halation; it is a fair model of the weak sub-critical Fresnel
component with the dominant component missing.

### 2. The 4% bound is wrong

`negative.py` currently says a base/air interface at n=1.5 "reflects 4.0% at
normal incidence, which bounds what can return", and `ANTIHALATION_STATES` was
set against that bound. **That bounds only the sub-critical specular return.**
Beyond the critical angle there is no transmitted ray at all and reflectance is
exactly 1. The bound is off by roughly an order of magnitude, which means the
`none` state we have been rendering (halo carrying under 4% of the energy) is
far too weak, and "de-remjet is invisible" was measured against a model that
could not show it.

The sanity check is the engineering: remjet is carbon black, coated on every
roll and washed off in the lab at real cost. Nobody does that to suppress 4%.

## Physics / reference

Point source in the emulsion, base of thickness `t` and index `n`, air behind.
A ray leaving at angle `theta` from the normal returns to the emulsion offset by

```
r(theta) = 2 * t * tan(theta)
```

Critical angle `theta_c = arcsin(1/n)`; for n = 1.5, `theta_c` = 41.81 deg.
Since `tan(arcsin(1/n)) = 1 / sqrt(n^2 - 1)`, the annulus has a **sharp inner
edge** at

```
r_tir = 2 * t / sqrt(n^2 - 1)        # = 1.7889 * t at n = 1.5
```

which is 223.6 um for t = 125 um. Below `theta_c` the return is the Fresnel
reflectance `R(theta)` for unpolarised light, rising from
`((n-1)/(n+1))^2` = 4.0% at normal incidence to 1 at `theta_c`. At and above
`theta_c`, `R = 1` exactly.

For a Lambertian angular distribution at the interface (power proportional to
`cos(theta) sin(theta) d(theta)`) the fraction of emitted power returned by
total internal reflection is closed-form:

```
f_tir = 1 - sin^2(theta_c) = 1 - 1/n^2 = 0.5556 at n = 1.5
```

and the sub-critical Fresnel share is the corresponding weighted integral of
`R(theta)` below `theta_c`, which is a few percent. Radial density follows by
change of variables `theta = arctan(r / 2t)`, distributed over the annulus area
`2 pi r dr` -- so the *total* returned energy is large while the *areal* density
stays low, which is exactly why halation reads as a wide faint ring rather than
a bright rim.

**Ground truth status.** The geometry, the critical angle, `r_tir` and `f_tir`
are exact and gate. Base thickness `t` is a declared parameter, not measured for
5219 -- state the value and its source in the docstring. The per-channel split
is a **prior, not a measurement**: halation reads red mainly because the
red-sensitive layer sits closest to the base and because light making the round
trip is filtered by the layers above it, not because the reflection is red.
Carbon-black remjet is spectrally neutral. Say all of this in the comment rather
than implying the triples are measured.

## Design

- Keep the existing Gaussian stack as the **sub-critical Fresnel** component. It
  is the right shape for that part.
- Add a TIR annulus term parameterised by `base_thickness_um` and
  `base_ior`, with the inner edge and energy fraction derived, not fitted.
- Re-express `ANTIHALATION_STATES` as **round-trip transmittance of the
  antihalation layer** multiplying a physically derived return, rather than as
  an invented `halation_strength`. `remjet` becomes near-total absorption,
  `none` becomes base absorption only. Keep the names.
- `renormalize_halation` divides by `(1 + strength)`, holding total exposure
  constant. Physically the halo is a *second pass* of light that adds exposure.
  Flag this; do not silently change it, since existing accepted results depend
  on the current behaviour. Surface it as a question with a recommendation.

## Acceptance

```
nix develop -c uv run celcam validate
nix develop -c uv run pytest
```

Analytic fixtures, no goldens:

- [ ] Impulse response of `apply_halation` on a single lit pixel has its TIR
      annulus inner edge at `2t/sqrt(n^2-1)` within one pixel, at three
      different `pixel_size_um` values and two base thicknesses.
- [ ] Integrated TIR energy fraction matches `1 - 1/n^2` for the Lambertian
      case, to the quadrature tolerance stated beside the test.
- [ ] `R(0) = ((n-1)/(n+1))^2` and `R(theta >= theta_c) = 1` exactly.
- [ ] The radial profile is non-monotone: there is a local minimum between the
      emulsion-scatter core and the annulus. This is the property the current
      model provably lacks, so it is the one that must be pinned.
- [ ] Energy is conserved to within the stated tolerance under the declared
      renormalisation convention, whichever is chosen.
- [ ] Existing suite still passes. **Existing halation results will move.** That
      is expected and correct; record in the commit message which fixtures moved
      and by how much, and do not adjust any tolerance to absorb it.

## Files

- `src/celcam/film/negative.py` -- `HalationSpec` gains base thickness and IOR;
  `apply_halation` gains the TIR term; `ANTIHALATION_STATES` re-expressed
- `src/celcam/fixtures/` -- the analytic halation fixture
- `tests/test_film.py`

## Non-goals

- **No sweep, no pretty pictures.** This card lands the model and its analytic
  validation only. The look study is p23-03 and comes after, on the synthetic
  target at a pitch ladder to ~8 um/px and an exposure ladder several stops into
  clipping.
- No Bad Apple frames.
- No re-litigating p22-06's H1. It will need re-running once this lands, but not
  here.
- No polarisation. Unpolarised Fresnel is the right level of detail.

## Rules

- **Do not loosen a tolerance to make a check pass.** A tolerance is a physics
  claim. If your prediction and the renderer disagree, one of them is wrong --
  find out which, and say which in the commit message.
- Set any new tolerance from a **measured** convergence rate, and write the
  measurement into the comment beside it.
- Read `docs/CONVENTIONS.md` before writing a fixture.
- Report the acceptance command's **actual output**. Do not paraphrase it.
- Surface design questions upward rather than improvising a physics decision --
  the renormalisation question above is exactly one of those.
