# Task card: p1-05 — spectral area lights and backlight

Charter Phase 1: *"Add spectral area lights + backlight."* Depends on `p1-02`
(a backlight shining *through* a cel needs real transmission).

## Goal

Animation-stand lighting with physically meaningful spectra — a tungsten
key/backlight and at least one other illuminant — validated against Planck's law
computed in our own code.

## Physics / reference

Verified in the pinned source (`docs/REFERENCES.md`), and this is better news than
expected for the charter's absolute-exposure principle:

**Mitsuba's `blackbody` spectrum is in absolute physical units** —
W·m⁻²·sr⁻¹·nm⁻¹ (`src/spectra/blackbody.cpp:113-115`). Its own documentation says
attaching it "introduces physical units into the rendering process of Mitsuba 3,
which is ordinarily a unitless system", and consequently **the scene must be
modelled in metres**.

Two consequences worth internalising:

1. This is the project's **absolute radiometric anchor**. Everything else in
   Mitsuba is relative; a blackbody emitter is not. Phase 4 exposure calibration
   should be built on this rather than on an arbitrary emitter scale.
2. Our metres convention (`units.py:9`, `docs/CONVENTIONS.md`) stops being merely
   a convention we chose and becomes a *requirement* the moment a blackbody is in
   the scene. Record that upgrade — a future contributor scaling a scene "because
   it is unitless anyway" would silently corrupt every absolute exposure.

Planck's law, for the independent prediction:

```
L(λ,T) = 2hc²/λ⁵ · 1/(exp(hc/λkT) − 1)      [W·m⁻²·sr⁻¹·m⁻¹]
```

Mitsuba applies a `1e-9` factor to convert per-metre to per-nanometre densities
(`blackbody.cpp:103-107`) — match that, and be careful not to double-apply it.

Also note `blackbody` **clamps to zero outside `[wavelength_min, wavelength_max]`**
(default 360–830 nm, `blackbody.cpp:110-111`). A band integral near either end is
therefore truncated, not merely small. State this where a fixture depends on it.

Tungsten reference points: a practical animation-stand lamp is ~3200 K; Illuminant
A is 2856 K. Wien's displacement (`λ_peak·T = 2.898e-3 m·K`) gives a cheap,
independent anchor on the spectral shape.

## Acceptance

```
uv run celcam validate f34_spectral_emitters
```

- [x] **Planck's law round-trip.** For a blackbody area light at ≥2 temperatures,
      band values from the render match our own Planck integration over the same
      band, within a measured tolerance. Compute the prediction independently — do
      not call Mitsuba's spectrum to predict Mitsuba's render.
- [x] **Absolute, not relative.** The comparison is against absolute
      W·m⁻²·sr⁻¹·nm⁻¹, with no free scale factor fitted. If a scale factor is
      needed to make it agree, that is a finding to report, not a constant to
      introduce — it would mean the units contract is wrong.
- [x] **Wien peak** of the reconstructed spectrum sits at `2.898e-3/T` within the
      resolution of the band set used. Cheap, and catches a spectral-axis error
      that a single-band integral would not.
- [x] **Colour temperature ordering:** raising `T` must monotonically raise the
      blue/red band ratio. A direction check that survives any scale error.
- [x] **Truncation is explicit:** one check demonstrates a configured blackbody
      clamp using a *legal* in-range film band that overlaps a deliberately
      narrower `wavelength_min`/`wavelength_max` (for example, a 450–750 nm
      `BandSpec` with a 500–700 nm blackbody). The render must read the value
      predicted by our own integration over 500–700 nm. `BandSpec` rejects a
      band extending outside 360–830 nm, so an out-of-range film-band example
      is invalid and must not be used as the truncation check.
- [x] **Backlight geometry:** an emitter behind the cel stack produces
      transmitted illumination consistent with `p1-02`'s slab transmittance —
      reusing that prediction rather than restating it.
- [x] Full suite green: `uv run celcam validate` and `uv run pytest`.

## Files

- `src/celcam/spectral/illuminants.py` — Planck evaluation and any tabulated
  illuminant, with sources named in comments
- `src/celcam/scene/lighting.py` — key/fill/backlight builders
- `src/celcam/fixtures/emitters.py` — `f34_spectral_emitters`
- `probes/spectral_emitters_convergence.py` — reproducible wavelength-sampling
  convergence measurement used to set the fixture tolerance
- `docs/CONVENTIONS.md` — the metres-is-now-required upgrade, and the clamp

## Non-goals

- Fluorescent/LED spiky SPDs. Tabulated illuminants are a later, easy addition;
  the physics being validated here is the absolute-units contract.
- Emitter importance-sampling performance work.
- Colour-temperature *appearance* matching or white balance — that is a
  display-referred concern and belongs at the very end of the chain.
- Reciprocity failure or time-dependent exposure (charter defers these).

## Rules

See `TEMPLATE.md`. The "no fitted scale factor" bullet is the one that matters: a
free multiplier would hide exactly the units error this fixture exists to detect,
and would silently invalidate the absolute exposure the charter wants for flare
and halation.
