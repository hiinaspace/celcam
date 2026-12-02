# Task card: p1-03 — sRGB artwork on an opaque plane

Charter Phase 1, first bullet. Depends on `p1-01` (the lift and its CIE
integration must exist).

## Goal

Render an actual image file as spectral reflectance on one opaque plane, through
a texture path whose colour handling we have verified rather than assumed.

## Physics / reference

Mitsuba's `bitmap` texture already does the subtle part correctly, and this was
checked in the pinned source rather than inferred — see `docs/REFERENCES.md`.
`src/textures/bitmap.cpp:786-800` fetches the four enclosing texels and
**spectrally upsamples each one before interpolating**, with the comment:

> Upsampling is nonlinear, so blending the RGB values first would be incorrect.

That is the physically right order, and it matters more for this project than for
most: cel artwork is flat colours meeting at hard edges, so the filtered-edge case
is the *common* case, not a corner case. Blending reflectance spectra is linear and
means "this pixel is partly colour A and partly colour B", which is what partial
pixel coverage physically is.

Two traps, both verified in source:

- **Never set `raw=true`.** It disables sRGB→linear *and* spectral upsampling
  (`bitmap.cpp:85-90`), silently turning artwork into meaningless coefficients.
  It is correct only for normal maps.
- **`format="uint8"` throws in spectral variants** — 8-bit storage cannot hold
  upsampling coefficients (`bitmap.cpp:223-227`). This fails loudly, which is
  fine; just do not work around it by reaching for `raw`. Leave `format` at its
  default and let an 8-bit PNG be promoted.

## Acceptance

```
uv run celcam validate f32_artwork_plane
```

- [ ] A flat patch of known sRGB in a generated test image renders to the same
      band values that `p1-01`'s lift predicts for that colour, within a measured
      tolerance. This ties the texture path to the already-validated lift, so a
      failure localises to the texture path.
- [ ] **Nearest-neighbour filtering is exact.** With `filter_type="nearest"` and
      the plane aligned so texels map to whole pixels, each rendered patch equals
      its predicted spectrum to within Monte Carlo noise only. State the mapping
      that makes this exact; if it cannot be made exact, say why rather than
      loosening.
- [ ] **A hard two-colour edge blends as a reflectance mixture.** With bilinear
      filtering, a pixel straddling the edge equals the coverage-weighted mix of
      the two *spectra*, not the spectrum of the mixed RGB. Assert the difference
      between those two predictions is larger than the tolerance — otherwise the
      test would pass under the wrong implementation too and proves nothing.
- [ ] A regression test asserts we never pass `raw=true` for artwork.
- [ ] Full suite green: `uv run celcam validate` and `uv run pytest`.

## Files

- `src/celcam/scene/artwork.py` — build a textured-plane scene from an image path
- `src/celcam/fixtures/spectral.py` — `f32_artwork_plane`
- test artwork generated **in code** at fixture time, not committed as a binary —
  a few flat patches and one hard edge. Keep it tiny and deterministic.

## Non-goals

- Transparency, alpha, or transmission (`p1-02`). This plane is opaque.
- Mipmapping/anisotropic filtering quality work. Pick `nearest` for analytic
  checks and `bilinear` for the edge check; that is the whole filtering story here.
- Multiple layers or separation (`p1-04`).
- Colour management beyond sRGB input — no ICC, no wide gamut.

## Rules

See `TEMPLATE.md`. Note the third bullet above is the one with teeth: a test that
passes under both the right and the wrong implementation is worse than no test,
because it produces confidence without evidence.
