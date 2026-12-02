# Task card: p13-01 — ordinary synthetic-cel rostrum chart

## Goal

Photograph one ordinary, front-lit synthetic bitmap cel stack through the compound
lens and complete 500T→2383→K75P/D65 chain. Establish a credible animation-stand
baseline before adding historical paint calibration or artistic period styling.

## Physics / reference

Kodak's Gray Card Plus defines 3%, 18%, and 90% neutral reflectance references;
the 18% patch is photographed under the subject lighting and used as the exposure
and timing reference. ISO 12233 low-contrast slanted edges use 4:1 contrast to
measure spatial response without relying on clipped black/white boundaries.

The cel is explicitly synthetic. A binary bitmap selects between the existing
analytic clear-CTA carrier BSDF and a provisional diffuse RGB→spectral paint BSDF
on one geometric surface using Mitsuba `blendbsdf`. Do not introduce a second
paint surface or pretend the RGB-derived spectrum is measured acrylic. Painted
pixels omit the carrier's front-interface reflection in this first spatial model;
record that limitation in the report.

## Implementation

- Add a reusable spatial synthetic-cel builder that accepts an RGB paint bitmap,
  a binary paint mask, and a `CelCarrier`. Mask 0 must select the carrier and mask
  1 the diffuse paint; reject non-binary source masks before scene construction.
- Build a square chart containing 3/18/90% neutral patches, restrained RGB/CMY
  patches, 4:1 slanted edges at center and four field positions, fine outlines,
  clear windows, registration crosses, and named one-/two-carrier overlap regions.
- Use a diffuse 18% background receiver and one foreground cel at 6 mm plus a
  second partial cel at 12 mm. Keep all scene lengths in metres.
- Illuminate the stack with two symmetric rectangular 3200 K blackbody area lights
  at ±35° in x, 1.2 m above the artwork, each 0.6×0.4 m. No environment emitter,
  backlight, multiple exposure, named ghost, diffusion sheet, or creative filter.
- Use the D-Gauss compound lens at the finite conjugate for a 2 m object distance,
  circular stop, fixed focus, and 20 mm film diagonal. Center the stand normal to
  the optical axis.
- Meter the nominal exposure by rendering the physical scene once, measuring the
  central 18% patch's three film-layer exposures, and applying one scalar shutter
  multiplier whose geometric-mean layer exposure reaches log10 exposure 0.5, the
  midpoint of the bundled 500T profile. Record measured layers, target, and scalar.
- Produce -1/0/+1-stop brackets by scaling that shutter time only. Process every
  bracket through grain-free 500T with halation, K75P-proxy-timed 2383, adapted K75P, and
  D65 scan. Also produce one fixed-seed grained nominal K75P result.
- Emit source bitmaps, linear film exposure, negative, print, K75P/D65 finals,
  lossless EXRs, PNG review panels, scene specs, timings, and JSON provenance.

## Acceptance

```sh
nix develop -c uv run celcam validate f75_ordinary_rostrum
nix develop -c uv run pytest
nix develop -c uv run ruff check src tests
nix develop -c uv run ty check src
```

- [x] `celcam ordinary-rostrum` writes the complete report; standalone defaults
      to 512 square / 2048 spp and accepts `--resolution`, `--spp`, `--out`, and
      `--variant`.
- [x] `f75_ordinary_rostrum` uses 128 square / 256 spp and gates structure, not
      presentation noise.
- [x] Every camera render uses the compound lens and contains exactly the declared
      two front lights, with no emissive artwork, environment light, or backlight.
- [x] The metered 18% patch geometric-mean layer exposure matches the declared
      500T target to relative error <1e-6; -1/0/+1 film exposures scale 0.5/1/2
      exactly from the same rendered exposure.
- [x] The 3/18/90% neutral patches remain strictly ordered in linear film exposure
      and both final endpoints; all six color patches remain finite and distinct.
- [x] Clear, one-carrier, and two-carrier regions are structurally present and
      their mean exposure is ordered no-carrier > one-carrier > two-carrier.
- [x] The larger declared cel separation produces a larger rendered two-sided shadow spread;
      this is a monotonic geometry check, not a fitted period-look tolerance.
- [x] Center/corner slanted-edge MTF50 values and outline contrast are recorded as
      diagnostics only. Human review grades illumination evenness, line survival,
      carrier/shadow legibility, clipping, color behavior, and ordinary-shot
      coherence.
- [x] Existing CPU and CUDA fixture suites remain green. Report actual command
      output verbatim.

## Result

The 512-square / 2048-spp CUDA review render keeps all six color and three neutral
patches visible. The physical layout includes a receiver-only margin, one clear
foreground carrier, and a narrow two-carrier overlap; their rendered film-layer
means were `38.5612 > 31.5501 > 28.3977`. Rendered two-sided shadow spread grew
from `4.3995 px` at 6 mm to `6.6902 px` at 12 mm. Human review passed this
style-neutral mechanism plate; it is not an animation-paint or period-look match.

Both `llvm_ad_spectral` and `cuda_ad_spectral` passed all 33 fixtures. The unit
suite passed 185 tests; Ruff and ty both reported `All checks passed!`.

## Non-goals

No measured animation-paint claim, Kubelka–Munk fitting, binder gloss/roughness,
historical palette, aged carrier, animation, backlight, multiple exposure, full
flare, or “90s anime” timing. Do not loosen an existing tolerance or invent a new
numeric aesthetic target. Surface any Mitsuba mask/blend ambiguity to the
supervisor rather than choosing silently.
