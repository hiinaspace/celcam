# Task card: p23-04 — one declared film format, and a pitch derived from it

## Goal

Make it structurally impossible for two benchmarks to disagree about how big the
film is. Today `FILM_DIAGONAL_MM = 20.0` is copy-pasted into six modules and the
pitch is derived independently in each; `docs/CONVENTIONS.md` has carried "the
film pitch is currently wrong everywhere" as an open item since p22. Replace the
duplication with one declared format that a film plane cannot be constructed
without, and take the Super 35 decision at the same time.

## Why these are one card and not two

Changing where the format lives and changing what the format *is* touch exactly
the same call sites. Doing them separately means two passes over every benchmark
and two rounds of moved results. Do them together, land one set of moved
numbers, and record both causes in the commit message.

## Physics / reference

**The calibration is format-independent.** H-D curves, spectral sensitivities
and dye densities are per-unit-area emulsion properties. Changing the frame size
does not invalidate any of the bundled VISION3 500T data.

**The bundled stock is a 35 mm product.** The profile is 5219 — Kodak's 35 mm
catalogue number for VISION3 500T. The 16 mm/Super 16 version of the same
emulsion is 7219. A 20 mm diagonal is therefore inconsistent with the data
already in the repository, and Super 35 is the faithful choice, not the
ambitious one.

| format | aperture | diagonal |
|---|---|---|
| current, undeclared | — | 20.00 mm |
| Super 35 full aperture | 24.89 x 18.66 mm | 31.11 mm |
| Academy | 21.95 x 16.00 mm | 27.16 mm |

**What format does change** is the size of grain and halation *relative to the
frame*, and the focal length needed for a given field of view. The second is the
real work in this card.

**The counter-intuitive interaction, stated so nobody trips on it:** a larger
format at fixed render resolution gives a *coarser* pitch. 2048x1536 is
7.81 um/px at 20 mm and 12.15 um/px at Super 35. Real scanning for reference: a
2K scan of Super 35 is ~12.2 um/px, a 4K scan ~6.1 um/px.

## Design

- One declared format type — aperture width, height, and a name — living beside
  the film plane, not in benchmarks.
- `film_pixel_pitch_um` derives from that format and the render resolution. A
  film plane cannot be constructed without a format; make that a type error, not
  a convention.
- Benchmarks with a **compound lens** derive everything. Benchmarks with an
  **orthographic** sensor (`dangerous_light`, `water_shimmer`) have no derivable
  film size, so they must carry an explicit declared format. `CONVENTIONS.md`
  already flags these as "not wrong so much as undeclared" — this is where that
  gets fixed.
- Lens prescriptions need their focal lengths revisited for the new format at
  the same field of view. **This is the part most likely to hide a mistake.**
  Check the field of view explicitly rather than assuming a scale factor
  transfers.

## Acceptance

```
nix develop -c uv run celcam doctor
nix develop -c uv run celcam validate
nix develop -c uv run pytest
nix develop -c uv run celcam rostrum
```

- [ ] No module outside the film-plane module defines a film size. Grep for
      `FILM_DIAGONAL_MM` and `pixel_size_um` literals; the only hits should be
      the declaration itself and orthographic benchmarks declaring their own.
- [ ] A test asserts a film plane cannot be built without a format.
- [ ] `film_pixel_pitch_um` reproduces the table above for both formats at
      512x384 and 2048x1536, as an exact arithmetic test.
- [ ] Field of view is unchanged per benchmark across the format change, to a
      stated tolerance. If a benchmark's framing *should* change, say which and
      why in the commit message.
- [ ] All 34 fixtures pass.

**Results will move, and appearance-level results will move visibly.**
`CONVENTIONS.md` records that the accepted p20/p21/p22 halation looks were all
judged at the wrong pitch, so re-deriving it changes them by design. That is the
point of the card. Record which fixtures moved and by how much. **Do not adjust
any tolerance to absorb the movement** — if a numeric tolerance fails, that is a
finding to surface, not to accommodate.

## Files

- `src/celcam/optics/film_plane.py` — the declared format and the derivation
- the six benchmarks carrying `FILM_DIAGONAL_MM = 20.0`: `highlight_optics`,
  `ocean_shimmer_shot`, `static_shimmer`, `dangerous_light_still`,
  `backlit_matte_sweep`, `ordinary_rostrum`
- `dangerous_light`, `water_shimmer` — orthographic, need declared formats
- `docs/CONVENTIONS.md` — replace the open item with the resolved statement
- `tests/` — the structural tests above

## Non-goals

- No new film stock, and no 16 mm profile. 5219 is what is bundled.
- No halation model changes. That is p23-02, and it is in flight; coordinate
  rather than colliding.
- No resolution increase for any benchmark. Format and pitch here; choosing to
  render finer is p23-03's decision.
- No re-blessing of goldens as a convenience. If a golden must move, say why the
  new image is correct.

## Rules

- **Do not loosen a tolerance to make a check pass.** A tolerance is a physics
  claim. If your prediction and the renderer disagree, one of them is wrong —
  find out which, and say which in the commit message.
- Set any new tolerance from a **measured** convergence rate, and write the
  measurement into the comment beside it.
- Read `docs/CONVENTIONS.md` before writing a fixture.
- Report the acceptance command's **actual output**. Do not paraphrase it.
- Surface design questions upward rather than improvising a physics decision.
  The lens focal lengths are the likely place for one.
