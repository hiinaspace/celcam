# Deferred findings

Known gaps that are **not** bugs today but will be by a named phase. Recorded so
they are inherited deliberately rather than rediscovered. Each says what breaks
and when it must be fixed.

Source unless noted: external design review of Phase 0 / p1-01,
`gpt-5.6-sol` at high reasoning effort, 2026-08-12.

---

## RESOLVED 2026-08-12 — Phase 2 does not need a C++ plugin

Was the largest architectural risk: Mitsuba's plugin guide is C++-only, this
container has no `cmake`, and its rootfs is ephemeral, so a C++ custom sensor
would have been a large detour. Measured instead (`probes/python_sensor_cost.py`):

| sensor | best of 3 | vs built-in |
|---|---|---|
| `perspective` (built-in C++) | 5.7 ms | 1.00x |
| Python sensor, 0 interfaces | 5.3 ms | **0.94x** |
| Python sensor, 8 interfaces | 9.0 ms | 1.59x |
| Python sensor, 16 interfaces | 14.4 ms | 2.54x |

A Python sensor with no work in it matches the built-in C++ sensor, so **there is
no per-ray Python overhead** — Dr.Jit-style Python runs once to trace a kernel
that then compiles to LLVM. Cost scales with interface count (trace length), not
ray count; ns/ray stayed flat while rays grew 16x. A 16-surface lens costs ~2.5x
the trivial sensor, and the sensor is a fraction of total render cost.

**Consequence for Phase 2:** write the compound lens as a Python sensor in
vectorised Dr.Jit style. The constraint that comes with it: no per-ray early
`break`. Rays that miss a surface or total-internal-reflect must be killed by
masking throughput to zero, not by branching, or the kernel devectorises.

**Consequence for Phase 3, which is the more interesting one:** the charter's
"enumerate/sample low-order ghost paths" is not only a physics preference, it is
what keeps Phase 3 implementable on this substrate. A *named* ghost path has a
fixed interface sequence, so it stays a straight-line vectorisable kernel — one
per path. General stochastic branching over variable-length interaction sequences
is what would fight Dr.Jit. Prefer explicit enumeration for this reason too, and
record it as a substrate constraint, not only an efficiency choice.

---

## Phase 2 prerequisite — the absolute exposure contract

`specfilm` band values are a **radiance** band integral, `∫L(λ)S(λ)dλ`. The
charter's `H_i` is film-plane **irradiance** integrated over pupil solid angle and
shutter time. Two integrals are missing; see `docs/CONVENTIONS.md`, which now
states this.

Every Phase 0 fixture is internally consistent, so nothing fails — but any
*absolute* exposure carries an arbitrary scale factor. Before Phase 2 ships a
lens, write down the scene-radiance → film-plane-irradiance → exposure contract
(the lens is what supplies the pupil geometry). Until then, band values are
relative radiometry and **flare/halation must not be calibrated against them**.

## Phase 3 prerequisite — image metrics cannot grade a ghost

`rel_mse` and the p99 gate (`src/celcam/metrics.py`) suit dense changes. They will
miss a ghost occupying <1% of pixels, and will dilute a faint halo across a mostly
black frame. The fixed absolute floor also has no band- or exposure-scaling policy.

Flare and halation fixtures must grade **integrated ghost/halo energy, geometry,
and spectral ratios over targeted regions or paths**, keeping whole-image metrics
as secondary diagnostics only. Adding a ghost fixture that leans on `rel_mse`
would produce a green suite that proves nothing.

## Phase 2/3 prerequisite — convergence discipline for rare events

`f21` records a six-seed multi-SPP study and `f01` documents observed `1/√spp`
behaviour, but that evidence lives in **prose comments**, and no fixture currently
exercises the seed-override path at all. There is no shared requirement to retain
seeds, sample counts, fitted rate, and an upper-quantile bound.

This is adequate for diffuse Phase 0 fixtures and will not be for low-probability
ghost paths, where the fixed regression seed can sit far from the mean. Before
Phase 3: distinguish **bias tests from variance tests**, and set variance
tolerances from multi-seed confidence bounds rather than from one seed. The
manifest now records the effective seed per render, which is the mechanism this
needs.

## RESOLVED 2026-08-12 — Phase 4 film data licensing accepted

Was a blocker; **decided by S, so Phase 4 is unblocked.**

Phase 4 needs Kodak VISION3 spectral sensitivity, H-D characteristic curves,
spectral dye density and granularity. Kodak publishes these as **plots in PDF
datasheets, not tables**, and digitising a plot introduces an error that is hard to
bound — which collides with this project's central rule that a tolerance must name
its residual cause. "Whatever my curve-tracing produced" is not such a cause.

**Decision: adopt GPLv3 and use spektrafilm's digitised data and code directly.**
`LICENSE` added, `pyproject.toml` declares `GPL-3.0-or-later`, and the README
records the reasoning. This is a deliberate departure from the author's usual
CC0/UNLICENSE default, taken *because* the alternative was unbounded digitisation
error in the exact numbers Phase 4 tolerances rest on. The licence follows from a
physics-data decision.

What this permits, and what it still requires:

- spektrafilm data and code may be used directly. **Attribute it**, and keep its
  copyright notices intact where code is derived rather than merely consulted.
- **Spectral Film LUT** — verify its licence separately before use. GPLv3
  compatibility is not automatic for every open licence.
- Still record, per curve, **where each number came from** (spektrafilm vs a Kodak
  datasheet vs our own digitisation). The licence question is settled; provenance
  is a separate and still-live requirement, because a Phase 4 tolerance has to name
  what sets its residual.
- Anything *we* digitise ourselves still needs its digitisation error propagated
  explicitly. Using spektrafilm reduces how often that is necessary; it does not
  change the rule.

**Phase 4 audit update:** upstream subsequently separated profile licensing from
software licensing. At pinned commit `3bb2c2d`, software remains GPLv3 while
profiles and direct encodings are CC BY-SA 4.0. The VISION3 profile is therefore
bundled unmodified with its full CC license and attribution; our implementation
remains GPLv3. The earlier decision still permits both, but “profile is GPLv3” is
no longer an accurate description of current upstream.

## APPROVED 2026-08-12 — Phase 2 validates against closed form, not PBRT

The charter's Phase 2 gate says distortion/vignetting/DOF/CA should match "PBRT or
another trusted implementation". Building PBRT in this container is a detour: no
`cmake`, ephemeral rootfs, and a large dependency tree.

Recommended amendment, consistent with the project's own "prefer analytic fixtures
over golden images" rule: make **closed-form paraxial optics the primary gate** —
thick-lens/Gaussian predictions for focal length, principal planes, focus
distance, and pupil-area exposure scaling, all of which are analytic for a known
prescription. Treat cross-renderer comparison as optional corroboration, valuable
but not the gate. A closed-form check says *what* is wrong; matching another
renderer only says the two agree, possibly for shared wrong reasons.

Approved by S 2026-08-12, with an explicit standing note on how to treat the
charter generally: **it was itself AI-written, so it is not a record of the
author's considered choices** and should be refined as the domain and the libraries
become better understood. Amend it when evidence warrants — the phase *gates* are
the real commitments, not the prose around them. Do not treat a charter sentence as
more authoritative than a measurement.

That licence applies to judgement, not to rigour: the tolerance rule in `CLAUDE.md`
is not charter prose and is not up for refinement.

## RESOLVED 2026-08-12 — Phase 6 scene scale vs. absolute radiometry

Found by the `p1-02` implementer, then quantified and extended during review
(2026-08-12). Reproduce: `uv run python probes/transmission_thin_slab_bias.py`.

**The measurement.** Mitsuba's rendered transmittance through an absorbing slab is
biased, and the bias depends on the slab's thickness *in scene units* at fixed
optical depth `τ = σ_a·d`:

| `d` (m) | rel. bias |
|---|---|
| 1.27e-1 | +0.05% |
| 1.27e-2 | +0.58% |
| 1.27e-3 | +6.04% |
| **1.27e-4** | **−72%** |

Fitting `rel_bias = exp(σ_a·δ) − 1` gives a **constant** implied path loss
`δ ≈ 1.49e-4 m` across three decades of `σ_a`, so the mechanism is a *fixed
absolute path loss*, not anything σ-dependent. Its magnitude is the same order as
`RayEpsilon = Epsilon<float32> * 1500 ≈ 1.79e-4`
(`/work/mirrors/mitsuba3/include/mitsuba/core/math.h:18`). Confirmed independent of
Fresnel presence, emitter type, `has_spectral_extinction`, and lateral extent; it
vanishes in the lossless limit. The exact code path was not pinned down.

**Why this blocks Phase 6.** A real acetate cel is 5 mil = 0.127 mm = `1.27e-4` m —
*below* `δ`. In that regime the bias does not merely grow, it **inverts** to about
−72%: far too much absorption rather than too little. Phase 6 wants real
sub-millimetre cel and paint thicknesses, which is exactly the broken regime.

**The mitigation, and the conflict it creates.** The fix is scale, not σ: keep an
absorbing slab comfortably thicker than `δ` in scene units (empirically `d ≥ 1e-2`
holds the bias under ~0.6%, `≥ 1e-1` under ~0.1%). Modelling cels in millimetres
rather than metres does this — a 0.127 mm cel becomes 0.127 scene units, ~850·δ.

**But that collides with the absolute-radiometry requirement.** Mitsuba's
`blackbody` emitter is in absolute W·m⁻²·sr⁻¹·nm⁻¹ and its documentation states the
scene must therefore be **modelled in metres** (`src/spectra/blackbody.cpp:113-115`;
see `p1-05`). So:

* metres → absolute exposure is meaningful, but sub-millimetre absorbing geometry
  is badly biased;
* millimetres → the absorption is right, but every blackbody-anchored absolute
  exposure is off by a factor of 10⁹ unless explicitly corrected.

These two constraints cannot both be satisfied by picking one global unit. Phase 6
(or whichever phase first needs real cel thickness *and* calibrated exposure) must
resolve it deliberately. Plausible routes, none yet evaluated:

1. **Metres everywhere, with absorption applied analytically** rather than by a
   rendered medium for thin layers — trading the medium's generality for a closed
   form that has no epsilon.
2. **Millimetres everywhere, with a documented emitter-scale correction** applied at
   the one place blackbody radiance enters. Requires the correction to be
   unit-tested, since it is exactly the kind of constant that silently rots.
3. **Find and fix the epsilon path** in Mitsuba, or find the parameter that controls
   it. Best outcome, most work, and it would need re-verifying on every upgrade.

Do not resolve this inside a Phase 1 card. Phase 1 thicknesses (10 cm–1.2 m) sit
safely in the unbiased regime and `f31_transmission`'s tolerances are set from Monte
Carlo noise, well above the residual bias there.

**Resolution:** retain metres and absolute emitter units, but do not trace a ray
through real-gauge absorbing carrier geometry. `CelCarrier` uses Mitsuba's
analytic `thindielectric` paired-interface BSDF and modulates its lossless
transmission by the ratio of the desired absorbing-slab transmission to the
lossless slab transmission. `f36_thin_cel_carrier` renders a 125 µm CTA proxy and
matches the independent incoherent Fresnel+Beer–Lambert equation without a
volume or global scale correction. Thick diffusion media remain real volumes.

## Phase 6 — the reflectance lift is a D65 prior, not measured material

`p1-01` adopts Jakob & Hanika deliberately as a *provisional, D65-referenced
opaque-reflectance prior*. Off-D65 renders are plausible metamers, not predictions.
Phase 6 replaces it with measured or fitted palette spectra; until then no card
may claim off-D65 colour accuracy. Explicit spectral material overrides should
land before anything depends on a specific paint colour being right.
