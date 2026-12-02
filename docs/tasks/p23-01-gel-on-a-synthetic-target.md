# Task card: p23-01 — the diffusion gel, measured on a synthetic target

## Goal

Establish what `celcam.scene.gel` actually does to a transmitted beam, on a
target that can express it, and answer one question that decides a lot of future
runtime: **is the gel a linear shift-invariant operator on the plate?** If it is,
it becomes post-render arithmetic and the `volpath` cost disappears.

## Why this is not the p22-06 sweep again

p22-06 ran the gel on the Bad Apple petal frames and produced a result that
cannot be interpreted. Measured cause, per-role energy at frame 5426, ratios
against each role's own gel-off value:

| gel | light_direct | reflected_direct | defocused_direct |
|---|---|---|---|
| rayleigh | 0.8834 | 25.60 | 0.8474 |
| intermediate | 1.4061 | 27.96 | 1.3363 |
| mie | 5.1688 | 24.12 | 4.8768 |
| neutral | 5.1686 | 23.88 | 4.8776 |
| opaque tau=60 | 0.0000 | 6.18 | 0.0000 |

`gel_object` builds the slab with `alpha=0`, i.e. a **smooth dielectric**
boundary at n=1.5, and `_scene` lights the reflected pass with a `constant`
environment furnace. The gel's front surface therefore specularly reflects a
full-radiance furnace straight into the lens: 6.18x even when the medium is
opaque, 24-28x when it scatters. `reflected_direct` is 50.7% of the gel-off
direct energy, so under a gel it dominates the frame. The p22-06 gel panels are
a picture of the furnace, not of diffusion.

**Transmitted-light scenes build with `emissive=True`, which adds no constant
environment emitter at all.** So a transmitted-only probe is clean by
construction and needs no scene fix first. That is the whole reason this card
exists and comes before the furnace repair.

The transmitted numbers above are already trustworthy and reproduce the earlier
finding: retained energy is monotone in anisotropy and crosses one
(0.883 / 1.406 / 5.169), and `mie` vs `neutral` agree to four digits, so
**retained energy is set by anisotropy alone** -- a forward-scattering sheet
redirects light from the large-area source into the small pupil that would
otherwise have missed it. A gel is a veil or an ND depending on its anisotropy.

## Physics / reference

- `celcam.scene.gel`: `GELS`/`gel_preset` pair exponent with anisotropy because
  particle size sets selectivity and forward-peaking together. Do not set one
  without the other -- `backlit_matte_sweep._scene` had exactly that defect
  until p22-04, which is why p4-02's gel numbers describe a gel that cannot
  exist.
- Optical depth `tau = sigma_s * GEL_THICKNESS_M` (2 mm). tau 0.40/1.20/3.00 is
  `sigma_s` 200/600/1500 per metre.
- Beer-Lambert gives the unscattered (ballistic) transmission `exp(-tau)`
  exactly: 0.670 / 0.301 / 0.0498. Anything above that is scattered light
  redirected into the pupil, which is the quantity of interest.
- Spectral selectivity: `scattering_ratio(exponent)` over the band set. Measured
  transmitted B:R at tau 1.20 -- off 1.3723, rayleigh 1.2194, intermediate
  1.3882, mie 1.3986, neutral 1.3755. Rayleigh scatters blue out of the direct
  beam, so the beam yellows and the veil goes blue.

## Target

`dangerous_light.build_light_matte()` -- white apertures on black: an 8 px
radius disc, a 4 px slit, two 2 px points. Transmitted light, no environment.

**Generate the matte analytically at each render resolution**, with exact area
coverage, rather than resampling a fixed bitmap. `build_light_matte` is already
procedural numpy, so this is a small change and it removes a real confound: in
`backlit_matte_sweep`, `object_field_half_extents` derives the object field from
the render resolution, so the matte grid and the film grid are locked 1:1 and a
resolution sweep varies both at once.

## The measurement

One frame. Axes:

| axis | levels | renders |
|---|---|---|
| material | rayleigh, intermediate, mie, neutral | yes |
| optical depth | 0.40, 1.20, 3.00, plus opaque 60.0 as a guard | yes |
| exposure | post-render arithmetic, several stops | no |

Report per level: total transmitted energy, ballistic vs scattered split, B:R,
and the radial profile around the isolated 2 px points.

### The LSI test, which is the point of the card

For each gel level, fit `gel_on ~= a * gel_off + b * (gel_off convolved with K)`
for a radially symmetric kernel `K` estimated from the isolated 2 px points, and
report the residual as a fraction of the gel-on energy.

- If the residual is small **and** `K` estimated from a 2 px point predicts the
  8 px disc and the slit within that same residual, the gel is LSI on this
  subject and can be precomputed. Say so, with the number.
- If the residual is large, or `K` fitted to one feature fails to predict
  another, the gel is genuinely a transport effect and `volpath` is the price.
  That is an equally good answer -- record it and stop.

**Do not tune the fit to get a small residual.** The residual is the result.

## Acceptance

```
nix develop -c uv run celcam gel-probe --out /tmp/celcam-p23-01
nix develop -c uv run celcam validate
nix develop -c uv run pytest
```

- [ ] Ballistic transmission matches `exp(-tau)` to within the measured
      convergence bound at the selected spp, at every tau. This is exact
      physics, so it gates.
- [ ] `an_opaque_gel_extinguishes_the_frame` -- transmitted energy at tau=60 is
      zero to within `OPAQUE_GEL_ATOL`. In p22-06 this fired and caught the
      furnace bug; keep it, and scope it to the transmitted roles.
- [ ] Retained energy is monotone in anisotropy, and `mie` vs `neutral` agree
      within the convergence bound.
- [ ] Rayleigh lowers transmitted B:R relative to gel-off; neutral does not.
- [ ] The LSI residual is reported per level, whatever it is.
- [ ] Existing suite unchanged.

Convergence: the p22-06 ladder measured the gel arm needing 8x the samples of
the gel-free arm at 512x384 (relative p95 0.2345 at 512 spp, 0.1197 at 2048,
0.0837 at 4096 against a 0.10 threshold). Re-measure on this target rather than
inheriting that number -- the subject is different.

## Files

- `src/celcam/benchmark/gel_probe.py` -- new
- `src/celcam/benchmark/dangerous_light.py` -- `build_light_matte` gains a
  resolution argument with analytic coverage; existing callers keep 160x160
  behaviour
- `src/celcam/cli.py` -- `celcam gel-probe`
- `tests/test_gel_probe.py`

## Non-goals

- **No reflected pass, and no composite.** Those need the furnace fixed first
  (separate card). This card is transmitted-only and that is what makes it valid
  today.
- No Bad Apple frames.
- No new gel preset. The four in `GELS` are the axis.
- Do not "fix" the furnace here as a drive-by.

## Rules

- **Do not loosen a tolerance to make a check pass.** A tolerance is a physics
  claim. If your prediction and the renderer disagree, one of them is wrong --
  find out which, and say which in the commit message.
- Set any new tolerance from a **measured** convergence rate, and write the
  measurement into the comment beside it.
- Read `docs/CONVENTIONS.md` before writing a fixture.
- Report the acceptance command's **actual output**. Do not paraphrase it.
- Surface design questions upward rather than improvising a physics decision.
