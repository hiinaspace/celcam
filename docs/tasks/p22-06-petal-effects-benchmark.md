# Task card: p22-06 — the falling-petal regime: gel and de-remjet halation

## Goal

One command that renders the Bad Apple falling-petal passage — the only passage
in the piece with small bright shapes on black — with the diffusion gel and the
antihalation ladder in **isolation and in composite**, against a large-area
control frame from the same clip, and reports a printed code-value number beside
each claim.

Afterwards the standing "these mechanisms are inert on this subject" conclusion
is either narrowed to the passages it was measured on, or confirmed for the whole
piece. **Both outcomes close this card.**

## Physics / reference

### The regime, and why it is the point

Film halation, the p21 halation axis and `celcam.scene.gel` were each measured
and recorded as inert, and each time the recorded reason was the same: Bad
Apple's apertures are large-area backlight, and a halo needs a small bright
source against dark. `83ed28d` found that verdict was about *the passages
sampled*, not the piece. `p22-02`'s own card says it:

> The claim "this subject cannot show a gel bloom" should be "the passages
> measured so far cannot", and the petal sequence is the place to re-test it
> before accepting that the glow here is only the soft pass.

Measured on the source frames (`/tmp/celcam-badapple-frames`, 642×480, 29.97 fps),
bright fraction at coverage > 0.5 and silhouette perimeter ÷ bright area:

| frame | bright fraction | perimeter/area | role |
|---|---|---|---|
| 5426 | 0.0090 | 0.579 | sparsest petals |
| 5441 | 0.0205 | 0.363 | mid petals |
| 5456 | 0.0285 | 0.287 | densest petals |
| 5501 | 0.2657 | 0.027 | large-area control |

The passage runs 5423–5473, about 1.7 s. An order of magnitude more edge per unit
area than the surrounding frames: that is what "many tiny shapes" measures as.

The tracker and `p22-02` both say "around source frame 5011". 5011 is the *start
of the 30 s window*, not the petals. Correct the tracker line as part of this
work.

### What the antihalation ladder can do here, before rendering anything

Impulse response through `apply_halation` on a delta, 20 mm film diagonal:

| pitch | E beyond r=1 px (remjet / half / none) | E beyond r=3 px | ring R:G:B, remjet → none |
|---|---|---|---|
| 31.25 µm/px (512×384) | 1.18 / 1.94 / 3.05 % | 0.432 / 0.713 / 1.124 % | 1.00:0.34:0.00 → 1.00:0.51:0.21 |
| 15.63 µm/px (1024×768) | 10.30 / 11.12 / 12.32 % | 1.065 / 1.758 / 2.772 % | — |
| 7.81 µm/px (2048×1536) | 45.41 / 45.93 / 46.69 % | 4.528 / 5.382 / 6.631 % | — |

At the accepted clip's own pitch the remjet-vs-de-remjet difference is a
low-contrast, wide, **red** veil carrying 0.4 % → 1.1 % of a point's energy
beyond r = 3 px, sitting entirely outside the emulsion scatter core. Whether the
print stock's contrast lifts that into visibility on a real petal is the question
— it must be **measured in printed code values**, not assumed either way.

The states are the same 5219 with the remjet backing peeled off and nothing else
changed. See `p22-04` for the Fresnel bound and for what this is not.

### The gel

`GELS` names four internally consistent (exponent, anisotropy) pairs, because
particle size sets selectivity and forward-peaking together: **a gel that both
tints strongly and blooms tightly does not exist.** Optical depth is
`sigma_s × GEL_THICKNESS_M` (2 mm), so τ = 0.40 / 1.20 / 3.00 is
`sigma_s` = 200 / 600 / 1500 m⁻¹. p4-02 recorded that `sigma_s` ≤ 50 does nothing
— τ = 0.1 — and that a scattering coefficient means nothing without the thickness
beside it. Every label, caption and metrics key therefore carries **τ**, not
`sigma_s` alone.

`intermediate` (exponent 2.0, g 0.5) is the **nominal gel**: it is the only
preset that is both meaningfully selective and forward-peaked enough to put
scattered light back through the pupil, and the probe below confirms it sits
between the two extremes on every measured quantity. `rayleigh` (g 0) is a
blue-subtracting scattering ND rather than a bloom, so making it nominal would
spend the sweep re-measuring a known negative result. All four still appear on
the material ray, so the selectivity/tightness trade-off is visible on one sheet.

**A caution about p4-02's gel numbers.** That card's sweep (frame mean 82.9 →
24.8, frame B:R 1.18 → 0.22 across τ 0 → 3.0) was rendered *before* `p22-04`
plumbed `gel_anisotropy`, so every arm in it silently carried g = 0.85 whatever
exponent it asked for — the unphysical pairing `GELS` exists to prevent. Those
numbers describe a gel that cannot exist and must not be used as a baseline
here. Re-measured values for all four presets are in the probe table below;
update p4-02 with them when this card closes.

### The exposure solve, and why it is metered gel-free

One grey-card solve for the whole run — 18 % card, front lights, same lens, log-
layer least squares against `invert_profile_midscale_neutral` — and it is metered
**without the gel in the path**.

This is load-bearing. Metering through each gel would make every gel arm
self-normalising and would erase the measurement that the gel *removes* light.
The gel's transmission loss must land in the print, visibly.

Per-frame metering is forbidden. p22-01 measured that a fixed exposure holds a
280× printed-brightness swing across this piece's polarity inversions, and that
per-frame auto-exposure would destroy the effect rather than serve it.

### Measured before planning: what the gel actually does here

Probed on frame 5426 at production geometry (512×384, `cuda_ad_spectral`, gel
150 mm in front of the lens, 2 mm thick), because three things about this axis
were unknown and one of them was suspected to be a confound. Sum of the three
film-layer energies, against the ungelled control:

| arm | integrator | wall (256 spp) | energy retained | frame B:R |
|---|---|---|---|---|
| control | `path` d8 | 0.11 s | 1.000 | 1.378 |
| control | `volpath` d8, no medium | 0.37 s | 0.9986 | 1.378 |
| control | `volpath` d24, no medium | 0.37 s | 0.9986 | 1.378 |
| `rayleigh` τ 1.20 (g 0.00) | `volpath` d24 | 4.45 s | **0.865** | 1.204 |
| `intermediate` τ 1.20 (g 0.50) | `volpath` d24 | 5.97 s | **1.406** | 1.391 |
| `mie` τ 1.20 (g 0.85) | `volpath` d24 | 4.40 s | **5.164** | 1.400 |
| `neutral` τ 1.20 (g 0.85) | `volpath` d24 | 4.22 s | **5.161** | 1.377 |

Four things fall out, and two of them change the checks below.

**1. `max_depth` is not a confound.** The gel arm switches `path`/8 to
`volpath`/24, so "energy retained" could have been measuring truncation rather
than scattering. It is not: with no medium, `volpath` at depth 8 and at depth 24
agree with `path` at depth 8 to four significant figures. The gel-off control is
honest as it stands. This worry is retired; do not re-litigate it.

**2. The slab is really in the path.** An opaque gel (τ = 60) gives *exactly*
zero at the film in all three layers, so the geometry hits and the medium is not
being silently missed — which is the failure the p4-02 σ_s ≤ 50 episode was.

**3. Retained energy is monotone in anisotropy, and it crosses one.** 0.865 at
g = 0, 1.406 at g = 0.5, 5.16 at g = 0.85. Energy at the film *rises above the
ungelled control* for a forward-peaked gel. That is not a bug: the light box is a
large-area source and the pupil normally accepts a tiny solid angle of it, so a
forward-scattering sheet in front of the lens redirects into the pupil light that
would otherwise have missed it. At g = 0 the same scattering throws light away
from the pupil instead, and energy falls. **The sign of the effect is set by the
anisotropy, not by the optical depth.**

**4. The predicted colour check was wrong, and this is why it was worth
measuring.** The plan asserted B:R falls monotonically as the exponent rises.
Measured, ordered by exponent, B:R goes 1.377 (`neutral`, 0.0) → 1.400 (`mie`,
0.5) → 1.391 (`intermediate`, 2.0) → 1.204 (`rayleigh`, 4.0). Not monotone, and
it was never going to be: these four presets vary exponent *and* anisotropy
together, so a colour comparison across them confounds the two. With forward
peaking the preferentially scattered blue stays in the pupil and the frame goes
*bluer*; only at g = 0 does it leave and the frame go warmer. Comparing colour
across different anisotropies is meaningless, so the check is rewritten below to
compare at **fixed** anisotropy — `mie` against `neutral`, the only pair in
`GELS` that shares one.

**5. `volpath` costs 50–85×, not the 1.5–3× the cost model assumed.** 4.2–6.0 s
against 0.11 s at 256 spp; 8.5–13.3 s against 0.155 s at 512 spp. This is the
budget, and §"Sampling" and the cost note below are sized around it.

## The nominal

The **frozen p22-02 clip tuple**, imported from `backlit_matte_sequence` rather
than retyped, so "the nominal is the frozen clip tuple" stays true instead of
merely stated:

```
focus_offset 2.0 mm   defocus_weight 0.5   exposure_scale 2.0   base_scale 1.0
lamp 3200 K           antihalation "remjet"   gel off   grain off (for measurement)
frames 5426, 5441, 5456, 5501     512×384     endpoints k75p + d65
```

Deliberately a different nominal from p22-01's, and the card says so: the
question is what the two mechanisms do *to the shot that is actually being made*.

The control frame 5501 is not optional and not a separate run. The claim under
test is subject-dependence, so it must sit in the same sheet, under the same
exposure solve and the same preview scale.

## Axes

Post-render arithmetic — **zero extra renders**:

| axis | levels | nominal |
|---|---|---|
| `remjet` | `remjet`, `half_suppressed`, `none` | `remjet` |
| `defocus` | 0.0, 0.25, **0.5**, 1.0 | 0.5 |
| `exposure` | 0.5, 1.0, **2.0**, 4.0, 8.0 | 2.0 |

`exposure` reaches 8× because the petals are small and dim and p22-01 measured
nothing clipping at 4× on this source. In this model there is no reciprocity
failure, so an exposure *time* and this scalar are the same axis — say so in the
metrics rather than implying a shutter study.

`focus_offset_mm` is **not** swept: it re-renders, p22-01 answered it, and it is
a declared non-goal.

Re-rendering — the gel is the only new render axis:

| axis | levels | configs |
|---|---|---|
| `gel_material` at τ = 1.20 | `off`, `rayleigh`, `intermediate`, `mie`, `neutral` | 4 gel-bearing |
| `gel_depth` at `intermediate` | τ 0.40 / **1.20** / 3.00 | 2 more |

Six render configurations per frame.

### The composite grid

gel {`off`, `intermediate@τ1.20`} × antihalation {`remjet`, `none`} × soft pass
{defocus 0.0, 0.5} = **8 cells**, at nominal exposure, on all 4 frames, both
endpoints. The edges of the cube are the isolation views (gel alone, remjet
alone, soft alone) and the far corner is the composite. Six cells need no new
render; the two gel-on ones are already in the gel axis. Emit as its own sheet at
4 columns, so a row is one gel state and a column is one (remjet, soft) pair.

### The resolution ladder

Frame 5441 only, **gel off at every rung**, defocus nominal, all three
antihalation states, both endpoints, at 512×384 / 1024×768 / 2048×1536.

This answers a standing question. `docs/CONVENTIONS.md` currently ends its pitch
section with *"A benchmark that wants to judge halation has to render finer than
this or say plainly that it is not judging it… Open; the fix is a supervisor
decision"*, and the org tracker carries the same item.

**The ladder is halation-only, and the module must enforce that rather than
merely say it.** Changing render size at a fixed film diagonal changes the film
pitch — that is the point — but the gel's scattering is a scene-side effect whose
imaged extent scales the other way, so gel panels are not comparable across
rungs. Enforcement: assert `gel == "off"` at every rung (check `i`), and put the
label string in a module constant so the sheet caption cannot drift from the
check.

Also solve the exposure scalar independently at each rung and assert the three
agree (check `j`). A shutter is one physical scalar and cannot be a function of
the render grid.

## Sampling: measure it, do not inherit it

**Do not assume 512 spp.** p22-01 selected 512 on large-area backlight, which its
own card calls *"a far easier estimator"*. This subject is small bright shapes on
black, which is the regime the Phase 18–21 glint line needed 1024–2048 for. Run
the existing convergence ladder (`_convergence_row`, thresholds
`CONVERGENCE_RELATIVE_P95 = 0.10`, `CONVERGENCE_ENERGY_RELATIVE = 0.05`,
`CONVERGENCE_CENTROID_PX = 0.25`) over spp levels and seeds on **two** conditions
— gel off and gel at nominal — and take the first passing level. Record the table.

### Measured: the gel arm needs 8x the samples of the gel-free arm

Probed on frame 5426 at 512x384 on the 4090, two seeds, against the declared
thresholds (`effect_relative_p95_stderr` < 0.10, energy 95 % CI < 0.05, centroid
stderr < 0.25 px). `effect_relative_p95_stderr`:

| spp | gel off | gel on (`intermediate` tau 1.20) |
|---|---|---|
| 512 | **0.0739 pass** | 0.2345 fail |
| 2048 | 0.0369 pass | 0.1197 fail |
| 4096 | 0.0257 pass | **0.0837 pass** |
| 8192 | 0.0178 pass | 0.0610 pass |

**Selected: 512 gel-free, 4096 gel-on.** This is exactly why the card forbids
inheriting p22-01's 512 — it is right for the gel-free arms and eightfold short
for the gel. The first ladder ran 512/2048/8192 and selected 8192; adding a 4096
rung halved the production cost. That is not a loosened tolerance, it is a
finer search for the true first passing level: noise falls as 1/sqrt(spp), and
0.1197 at 2048 predicts 0.0846 at 4096 against 0.0837 measured, so the estimator
is behaving as sqrt and 8192 was simply ladder overshoot.

Combined with volpath's 50-85x per-sample cost, a gel-on pass is ~500x a
gel-free one. The production grid is 72 gel passes (6 configs x 4 frames x 3
roles) and runs in hours, not minutes. Do not narrow it to save time: the gel
axis must keep the large-area control frame beside the petal frames, because
subject-dependence is the entire claim under test.

### The cost, now that `volpath` is measured

`volpath` at usable optical depth is **50–85× `path`**, not the 1.5–3× first
assumed: 8.5–13.3 s against 0.155 s per pass at 512 spp, 512×384, on the 4090.
That is the whole budget of this card, so two things follow.

**Render ghost passes on the gel-free arms only.** Six roles × 6 gel-on configs ×
4 frames at ~10 s is 24 minutes of GPU for plates the frozen tuple does not even
sum (ghosts have been off by default since the ghosts-out decision). Three roles
halves it to ~12 minutes. The ghost energy fraction on this subject is still
worth reporting — p22-01's 0.08 % was measured on large-area backlight and a
ghost is visible precisely in this regime — so measure it on the **gel-off** arms,
where a pass costs 0.155 s, and say plainly that it was not measured through a
gel.

**Run the gel-on convergence rung on `light_direct` alone.** The estimator
question is whether the transmitted signal has converged; four roles × two seeds
at 2048 spp volpath is ~5 minutes to answer it four times over. One role is
enough, and the gel-off condition still runs the full set.

Budget after both: roughly 12 min of gel renders, under a minute of everything
else, and the film chain (~703 ms per print, deduped on the full key) on top.

## Checks and hypotheses — two dicts, not one

`checks` carries **mechanism and wiring** claims: things that must hold for the
run's numbers to mean anything. Any `False` raises `AssertionError`, as
everywhere else in this repo.

A separate **`hypotheses`** dict carries the claims that are under test and are
allowed to come out either way. Each entry records `claim`, `statistic`,
`threshold`, `threshold_source`, `outcome` and `margin`. Thresholds are module
constants declared **before** the run and derived from measured convergence
quantities — never from this run's output. The CLI prints `SUPPORTED`/`REFUTED`
after the `PASS`/`FAIL` block, and a `REFUTED` hypothesis **exits 0**.

This split is the charter's, not a new invention: analytic and monotonic checks
are release gates, and aesthetic or historical comparisons are separately
labelled evidence. "Never loosen a tolerance" governs `checks`. A hypothesis
threshold is not a tolerance — but it is still declared in advance, and it is
still not to be moved after seeing the answer.

### `checks`

- **a. `gel_retained_energy_is_monotone_in_anisotropy`** — at τ = 1.20, imaged
  transmitted energy (gel-on ÷ gel-off, summed over the three layers) increases
  strictly with the preset's anisotropy. Measured 0.865 (g 0) < 1.406 (g 0.5) <
  5.164 (g 0.85), so the ordering has enormous margin; put those numbers in the
  comment. `mie` and `neutral` share g = 0.85 and measured 5.164 vs 5.161, so
  compare *those two* with `abs(...) <= margin` rather than ordering them.
  Margin: 3× the convergence table's measured energy 95 % CI half-width at the
  selected spp.
- **b. `isotropic_gel_subtracts_and_forward_gel_adds`** — the sign claim, and the
  one that carries the physics. `rayleigh` (g 0) retains **less** than the
  ungelled control; `mie` and `neutral` (g 0.85) retain **more**. Measured 0.865
  against 5.16. A large-area source plus a small pupil means a forward-scattering
  sheet redirects light *into* the pupil that would otherwise have missed it,
  while isotropic scattering throws it away — so a gel is a veil or an ND
  depending on its anisotropy alone.
- **c. `gel_selectivity_shifts_colour_at_fixed_anisotropy`** — the colour claim,
  comparable only where the anisotropy is held constant. `mie` (exponent 0.5)
  must give a higher frame B:R than `neutral` (exponent 0.0); they are the only
  pair in `GELS` sharing an anisotropy, which is exactly why they are the pair
  used. Measured 1.400 vs 1.377 against an ungelled 1.378. Predict the direction
  from `scattering_ratio(exponent)` (1.2019 vs 1.0000) rather than hardcoding the
  ratio, so the check is tied to `gel.py`'s closed form.
  **Do not** compare B:R across different anisotropies: measured across the four
  presets it is 1.377 / 1.400 / 1.391 / 1.204 by rising exponent, which is not
  monotone and never could be, because those presets vary both quantities at
  once.
- **d. `gel_is_scattering_not_absorbing`** — `neutral` (exponent 0.0) moves the
  frame's B:R by less than 1 % from the ungelled control (measured 1.377 vs
  1.378, 0.07 %) while still measurably changing the radial second moment. A gel
  that tints at exponent 0 is absorbing, which `gel_medium`'s docstring says it
  must not do.
- **e. `an_opaque_gel_extinguishes_the_frame`** — a τ = 60 arm gives exactly zero
  in all three layers. Cheap, and it is the guard against the failure mode p4-02
  actually hit: a gel that is present in the scene but too thin to do anything,
  reported as "the gel does nothing".
- **f. `remjet_ladder_is_monotone_in_halo_energy_beyond_3px`** — on the rendered
  petal frame's printed delta outside a 3-px-dilated support:
  `remjet` < `half_suppressed` < `none`. The pure-arithmetic version (the impulse
  numbers above) belongs in `tests/test_petal_effects.py` with those values in
  the comment; the benchmark asserts the non-trivial rendered version.
- **g. `remjet_halo_stays_red_dominant`** — for all three states the printed halo
  ΔRGB outside the dilated support has R strictly largest. This can genuinely
  fail: p22-01 measured a neutral redistribution printing as a *blue* halo under
  the wrong illuminant. A real guard on the whole chain, not a formality.
- **h. `remjet_axis_is_actually_plumbed`** — the printed delta between `remjet`
  and `none` is finite and non-zero wherever the support is non-empty. Wiring
  only. **The magnitude is reported, never asserted to be large.**
- **i. `resolution_ladder_is_gel_free`** and **`ladder_pitches_match_the_derivation`**
  — every rung has `gel == "off"`, and each rung's
  `film_pixel_pitch_um(FILM_DIAGONAL_MM, w, h)` equals 31.25 / 15.625 / 7.8125
  to 1e-9.
- **j. `shutter_scalar_is_resolution_independent`** — the three independently
  solved `reflected_scale` values agree within the meter render's own relative
  standard error at the selected spp.
- **k. `gel_arms_use_volpath_and_gel_free_arms_use_path`** — read off each built
  `SceneSpec.integrator.type`.
- **l. `gel_phase_asymmetry_matches_its_preset`** — for every gel arm, the built
  medium's `phase.g` equals `GELS[name][1]` exactly (and `rayleigh`, at g = 0,
  emits no `phase` key at all — `gel_medium` omits it). This is the guard for the
  defect `p22-04` fixes and it is the most important check in the list: without
  it a future refactor silently reintroduces the unphysical pairing.
- **m. `every_declared_hypothesis_has_an_outcome`** — makes it impossible for a
  hypothesis to be quietly dropped from the payload.
- Plus the inherited mechanical ones: `matte_hashes_are_unique_per_frame`,
  `matte_resample_conserves_transmission`, `every_plate_uses_the_compound_lens`,
  `one_preview_scale_per_endpoint`, `one_exposure_solve_across_the_whole_sweep`,
  `convergence_thresholds_met`, `all_outputs_are_finite`.

### `hypotheses`

- **`petal_halo_response_exceeds_large_area_control`** — the actual claim. For
  each frame, *R* = (mean printed code-value delta between `none` and `remjet`
  over pixels outside a 3-px-dilated matte support) ÷ (mean printed code value
  inside the support). Claim: `min(R over the three petal frames) > R(5501) ×
  (1 + margin)`. Reported per frame and per endpoint, so a partial result — holds
  at 0.9 % coverage, fails at 2.9 % — stays legible instead of collapsing to one
  bit.
- **`gel_produces_a_halo_rather_than_a_veil_on_this_subject`** — measured on the
  **difference image** `gel_on − gel_off`, which is exactly the light the gel
  redistributed. The two outcomes are distinguishable in its sign structure, and
  that is what makes this testable rather than a matter of taste:
  - a **veil / scattering ND** gives a delta that is negative nearly everywhere,
    because isotropically scattered light misses the pupil and is subtracted;
  - a **halo** gives a delta that is negative inside the source support and
    **positive in a ring just outside it**, because the light stayed in frame.

  **Corrected after the probe, and the correction matters.** The formulation
  above assumed the gel *subtracts*, which is what p4-02 recorded. It does not:
  the nominal `intermediate` gel retains **1.406×** the ungelled energy, so the
  whole frame brightens. A bare "is the annulus delta positive" test would then
  report a halo for a perfectly uniform veil — it would have been trivially
  SUPPORTED for the wrong reason. What separates the two is whether the annulus
  gains **more than the background does**.

  Statistic: `(mean_annulus − mean_far_field) / abs(mean_inside)`, where the
  annulus is between the matte support and its 3-px dilation and the far field
  is everything beyond 10 px of any source — outside the antihalation kernel's
  reach, so it measures uniform gain and not a halo tail. A uniform veil scores
  zero; only light redistributed *toward* the sources scores positive. Claim:
  positive at nominal τ on **both** of the two sparsest petal frames (the claim
  names them, so all must hold, not any); a partial result is reported as such.
  p4-02 measured the veil outcome on frame 2971, where the edge metric *rose*
  under a blue-subtracting ND. Equally allowed to be refuted here.

  `_spatial_bloom_metrics` (`backlit_matte_sweep.py:459`) already returns energy,
  centroid, `radial_second_moment_px2` and RGB chromaticity — run it on the delta
  image and report those alongside, rather than writing a second one.

### Reported, never asserted

Printed code-value delta between antihalation states (max, p99, RMS, and fraction
of pixels above one 8-bit step), per frame, per endpoint, per rung; gel
transmission loss per arm; per-role energy fractions **including the ghost
roles, on the gel-off arms only** — p22-01 measured them at 0.08 % of transmitted
energy on large-area backlight, and a ghost is visible precisely in this regime,
so the number may not transfer; through a gel it is not measured at all, and the
metrics must say so rather than leave the omission to be inferred; the convergence table; per-render wall seconds; and one
grain-on/grain-off preview pair, since the halo delta is measured grain-free and
review should see whether the negative's own grain hides it.

## Acceptance

Probe first. The volpath multiplier is already measured (50-85x, see above); what
this still answers is the **selected spp on this subject**, which must not be
inherited from p22-01:

```
nix develop -c uv run celcam petal-effects \
  --frames-dir /tmp/celcam-badapple-frames --out /tmp/celcam-p22-06-probe \
  --frame 5426 --probe-only --spp-level 512 --spp-level 2048 --spp-level 8192 \
  --seed 0 --seed 1 --variant cuda_ad_spectral
```

Then the CPU smoke, then production:

```
nix develop -c uv run celcam petal-effects \
  --frames-dir /tmp/celcam-badapple-frames --out /tmp/celcam-p22-06-smoke \
  --frame 5426 --frame 5501 --width 128 --height 96 \
  --spp-level 128 --endpoint k75p --no-resolution-ladder

nix develop -c uv run celcam petal-effects \
  --frames-dir /tmp/celcam-badapple-frames --out /tmp/celcam-p22-06-cuda \
  --resolution-ladder --variant cuda_ad_spectral
```

- [ ] Every `checks` entry passes.
- [ ] Both hypotheses have a recorded outcome, and the card is updated with
      whichever occurred.
- [ ] `uv run celcam validate` — 34/34 fixtures, unchanged.
- [ ] `uv run pytest` passes, including `tests/test_petal_effects.py`.
- [ ] Ruff and `ty` clean on the touched files.
- [ ] `compare_k75p.html` and `compare_d65.html` written, and the SVG sheets
      `sweep_gel_material`, `sweep_gel_depth`, `sweep_remjet`, `sweep_defocus`,
      `sweep_exposure`, `grid_composite`, `ladder_resolution`, per endpoint.

## Files

- `src/celcam/benchmark/petal_effects.py` — new. Imports rather than restates:
  `_scene`, `_layers`, `_print_rgb`, `_convergence_row`, `_spatial_bloom_metrics`,
  `build_reflected_field`,
  `object_field_half_extents`, `ENDPOINTS`, `FILM_DIAGONAL_MM`, `GEL_OFFSET_M`,
  `GEL_THICKNESS_M`, `LIGHT_TO_REFLECTED_SCALE`, `METER_CARD_ALBEDO`,
  `OBJECT_DISTANCE_M`, `ROLES`, `CREDIT_CHAIN`, `CONVERGENCE_*` from
  `backlit_matte_sweep`; the frozen tuple constants from
  `backlit_matte_sequence`; `ANTIHALATION_STATES` and
  `halation_spec_for_antihalation` from `celcam.film.negative`; `GELS`,
  `gel_preset`, `scattering_ratio` from `celcam.scene.gel`;
  `film_pixel_pitch_um` from `celcam.optics.film_plane`; `_contact_sheet`,
  `_write_png`, `_normalize_preview` from `benchmark.rostrum`;
  `write_compare_viewer`, `ComparePanel` from `celcam.review.compare`.
  Note `spec_for`, `meter_spec` and `render_level` are **closures inside**
  `run_backlit_matte_sweep` and are not importable — define local equivalents,
  as `backlit_matte_sequence.py` already does.
- `src/celcam/benchmark/__init__.py` — export `run_petal_effects`.
- `src/celcam/cli.py` — `@app.command("petal-effects")`, house shape.
- `tests/test_petal_effects.py` — pure logic, no rendering.
- the owner's tracker note — correct "around source frame 5011" to the
  measured 5423–5473.

Dedupe every print on the full key `(gel, remjet, defocus, exposure, frame,
endpoint, resolution)`. The axes and the composite grid overlap heavily and
without dedup the film-chain count roughly doubles for no new information.

Keep `grain=None` and the exact `PrintPipeline` path, no LUT: the residual under
test is a sub-code-value print delta, and the LUT's own measured residual is
0.368 max / 0.038 RMS code values at size 96 — the same order as the thing being
measured. Record that reasoning in the module docstring so nobody optimises it
later.

`_dilate(mask, radius)` is a `np.maximum` over shifted slices, three lines. There
is no scipy in the pinned dependency set and none is to be added.

## Non-goals

- No motion or sequence work. Stills first; a strip only after a tuple is chosen.
- No new `FilmStock` or profile for a non-remjet stock.
- No fixture in `celcam validate`, and no new tolerance in the gated suite.
- No focus-offset axis. No Eevee or Gaussian comparator arm.
- No changes to `run_backlit_matte_sweep`'s cases, metrics schema or checks;
  p22-01 stays frozen and reproducible.
- Not p22-03. The streaming film chain stays open and is unaffected.
- No committing of source frames or rendered output.

## Stopping rule

Each hypothesis gets one outcome and the card records it. **A refutation closes
this item.** Do not re-run at different levels chasing a positive result — that
is fitting a setting to a desired answer, and it is the failure mode this whole
harness exists to prevent.

## Rules

- **Do not loosen a tolerance to make a check pass.** A tolerance is a physics
  claim. If your prediction and the renderer disagree, one of them is wrong —
  find out which, and say which in the commit message.
- Set any new tolerance from a **measured** convergence rate, and write the
  measurement into the comment beside it.
- Read `docs/CONVENTIONS.md` before writing a fixture. Several conventions here
  are counter-intuitive and were measured, not assumed.
- Report the acceptance command's **actual output**. Do not paraphrase it.
- Surface design questions upward rather than improvising a physics decision.
