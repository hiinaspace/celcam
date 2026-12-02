# Task card: p1-06 — diffusion sheet

Charter Phase 1, last mechanism: *"Add a diffusion sheet as rough interface and/or
participating slab."* Depends on `p1-02` (slab transmission) and `p1-05` (something
to diffuse).

## Goal

A diffusion element whose spread is controlled by physical parameters — interface
roughness and/or medium scattering — rather than by an image-space blur.

## Honest note on validation strength

**This card is weaker than the rest of Phase 1, and that is worth stating up
front.** There is no simple closed form for the angular distribution out of a rough
dielectric slab with multiple scattering, so unlike `p1-04`'s similar triangles
there is no exact prediction to check against. Do not manufacture false precision.

What *is* available, and what this card must therefore lean on:

1. **A limit check, which is the strongest anchor here.** As roughness → 0, a
   `roughdielectric` interface must converge to the smooth `dielectric` result
   already validated by `f10_fresnel_dielectric`. That is a real analytic target,
   and it ties this card to an existing verified fixture. Make this the primary
   check.
2. **Energy conservation.** Reflected + transmitted + absorbed must account for
   all incident energy within tolerance, at several roughnesses and angles. A
   diffuser that brightens the scene is broken.
3. **Monotonicity.** Angular spread must increase monotonically with roughness and
   with slab optical thickness. Weak, but it is a real physical constraint and it
   catches sign and parameterisation errors.
4. **Beer–Lambert limit for the medium**: with scattering off (`σ_s = 0`), the slab
   must reduce exactly to `p1-02`'s absorption-only transmittance.

Checks 1 and 4 are exact; 2 is exact; 3 is directional. That combination is
defensible. What is *not* acceptable is a golden image blessed because it "looks
like diffusion".

## Physics / reference

- Mitsuba `roughdielectric` with the Beckmann distribution for the interface.
  Its explicit `alpha` is the dimensionless RMS microfacet slope parameter.
  It is not a compositing alpha or a percentage-roughness control; preserve
  Mitsuba's parameterisation at the scene-builder boundary.
- `volpath` integrator plus a participating medium for the slab; note the project's
  `IntegratorSpec` already allows `volpath`.
- Charter validation plan: *"Diffuser position/thickness sweep changes illumination
  spread physically."*

## Acceptance

```
uv run celcam validate f35_diffusion
```

- [x] **Smooth limit:** f35 renders `roughdielectric` at `alpha=1e-3` at
      2° FOV and divides by an identical null-interface baseline. The measured
      two-interface transmission is `0.923234` versus the Fresnel prediction
      `0.923077` for η=1.5 (5e-4 bound); the independent Fresnel reference also
      agrees with `f10_fresnel_dielectric`.
- [x] **Absorption-only limit:** with `σ_s = 0`, slab transmittance equals
      `p1-02`'s Beer–Lambert prediction within its tolerance.
- [x] **Energy conservation** at 3 roughnesses × 2 incidence angles.
- [x] **Monotonic spread** in roughness and in optical thickness, using the
      weighted radial image second central moment in pixel² (defined in
      `docs/CONVENTIONS.md`).
- [x] **Diffuser position matters:** with emitter and sensor fixed, moving only
      the sheet changes measured spread (36.60 → 78.19 → 130.35 px² at z=0,
      0.5, 1 m). Both propagation distances change, so this check asserts
      position dependence rather than an unsupported universal direction.
- [x] Full suite green: `uv run celcam validate` and `uv run pytest`.

## Files

- `src/celcam/scene/diffusion.py` — sheet builder (interface and/or medium)
- `src/celcam/fixtures/diffusion.py` — `f35_diffusion`
- `docs/CONVENTIONS.md` — the spread metric, if a new one is introduced

## Non-goals

- Matching a specific real diffusion filter (Hollywood Black Magic, ProMist, etc.)
  — that is Phase 6 calibration and needs measured data.
- Wave-optics diffraction through the diffuser structure.
- Performance tuning of `volpath`.
- Bloom/veiling glare in the *lens* — that is Phase 3 and a different mechanism;
  do not let this card grow into it.

## Rules

See `TEMPLATE.md`. **This is the Phase 1 card most at risk of a tolerance being
quietly fitted**, because the honest checks are limits and directions rather than
one exact number. If a limit check will not close, that is a real finding — report
it rather than widening the bound or downgrading the check to a direction test.
