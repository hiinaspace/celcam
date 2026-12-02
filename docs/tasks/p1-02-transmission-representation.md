# Task card: p1-02 — spectral transmission for carrier and paint

Blocks the Phase 1 backlighting gate. Depends on `p1-01` only for the reflectance
side; the transmission representation here is deliberately independent of it.

## Goal

A spectral transmission representation for the cel carrier and for
semitransparent paint, with real path-length dependence — so backlit paint and
stacked carriers get their colour from absorption over a thickness, not from a
reused reflectance metamer.

## Why this is a separate card from p1-01

Jakob & Hanika is formulated and validated as *reflectance* upsampling. Its
`[0,1]` output can be read as a transmittance metamer arithmetically, but doing so
buys nothing physical: no thickness dependence, no absorption/scattering split,
and no coupled `R + T + A ≤ 1`. An RGB(A) cel colour cannot determine both
reflectance and transmission, and alpha is a compositing coverage value, not
spectral transmittance. An external review flagged reusing the lift here as
*critical if misapplied* — it renders plausibly while being unphysical, which is
the exact failure mode this project's harness exists to catch.

## Decision (settled)

**Beer–Lambert thin slab, with explicitly authored spectral parameters.** Paint
and carrier transmission are authored as a spectral absorption coefficient
`σ_a(λ)` (and optional `σ_s(λ)`) plus a thickness `d`, not derived from RGB:

```
T(λ) = exp(-σ_a(λ) · d)          (pure absorption, first implementation)
```

Hand-authoring a handful of plausible spectra is acceptable and expected at this
phase — the point is that the *form* is physical and the parameters are stated,
so Phase 6 can replace the numbers with measured or fitted ones without changing
any transport code. Do not fit these to look like a particular RGB colour.

Where this meets Mitsuba: a `dielectric`/`roughdielectric` carrier interface for
Fresnel (already checked by `f10`), with absorption carried by a thin
participating medium or an equivalent slab transmittance. Choose one, state why
in the fixture, and keep the interface separate from the medium so the Fresnel
check stays independent.

## Physics / reference

- Beer–Lambert absorption over a path length.
- Fresnel at the carrier interfaces — `src/celcam/optics/fresnel.py`, `f10`.
- Charter Phase 1: *"Verify backlit semitransparent paint using a simple
  thin-medium model"* and *"Add a transparent cel carrier and verify Fresnel
  reflection/transmission."*
- Charter Phase 6 is where measured acetate/cel-vinyl constants arrive; this card
  must not pre-empt that, only leave a slot for it.

## Acceptance

```
uv run celcam validate f31_transmission
```

- [ ] **Thickness monotonicity, against closed form.** `T(λ)` for a stack of
      thicknesses matches `exp(-σ_a d)` within a measured tolerance, and is
      strictly decreasing in `d`. This is the check the RGB-derived approach
      cannot pass, so it is the core of the card.
- [ ] **Doubling a thickness squares the transmittance** — `T(2d) = T(d)²` — which
      is the property that makes it a real path-length model.
- [ ] **Joint energy conservation:** measured `R + T + A ≤ 1` per wavelength at
      normal incidence, within a measured tolerance, for the carrier slab. State
      how absorption is accounted for.
- [ ] Backlit band exposures move in the expected direction and magnitude for a
      stated `σ_a(λ)`, graded against the analytic slab prediction — not against a
      golden image.
- [ ] Full suite still green: `uv run celcam validate` and `uv run pytest`.

## Files

- `src/celcam/spectral/transmission.py` — `σ_a(λ)`/thickness → `T(λ)`, pure
  function
- `src/celcam/fixtures/spectral.py` — `f31_transmission`
- `docs/CONVENTIONS.md` — the transmission representation and where its numbers
  come from (i.e. "authored, not measured", explicitly)

## Non-goals

- Deriving transmission from RGB or from alpha. Explicitly rejected above.
- Kubelka–Munk, pigment mixing, wet paint (Phase 6).
- Measured acetate or cel-vinyl optical constants (Phase 6) — leave the slot.
- Multiple scattering inside the paint layer. Pure absorption first; add `σ_s`
  only when a fixture shows it is needed.
- Diffusion sheets — separate Phase 1 item, different mechanism.

## Rules

See `TEMPLATE.md`. Tolerances measured and explained. If the `R + T + A ≤ 1`
check cannot be made to close, stop and surface it — a leak there means the
transport is wrong and every later exposure inherits it.
