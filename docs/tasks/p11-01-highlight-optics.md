# Task card: p11-01 — transmitted-highlight optical decomposition

## Goal

Demonstrate, in isolation, how small holes in a transmitted-light matte become
direct point images, aperture-shaped defocus, internal-reflection ghosts, and film
halation. Validate a literal same-frame focused/defocused multiple exposure before
using those mechanisms in a water composite.

## Physics / reference

Geometric defocus maps a small source through the entrance/exit pupils into a
circle of confusion whose shape follows the effective aperture. PBRT's realistic
camera is the independent compound-lens reference; Mitsuba's thin-lens sensor is
the simple oracle. Hullin et al. remains the reference for even-reflection lens
ghost paths. Film halation is separately applied to film-layer exposure before
development.

The user-supplied Blender reconstruction establishes that a thresholded bloom can
approximate the overall percept cheaply, but it is deliberately a post-process
baseline rather than physical ground truth.

## Acceptance

```
uv run celcam validate f73_transmitted_highlight_optics
```

- [x] A sparse small-hole chart is rendered through the existing compound lens at
      best focus and at declared positive/negative focus offsets.
- [x] Defocus footprint diameter changes monotonically with focus offset and its
      circular/polygonal aperture shape agrees with a thin-lens or geometric oracle.
- [x] Direct image, each selected named ghost path, and film-halation delta are
      emitted as separate plates with energy accounting before the combined view.
- [x] Repeating exposure on the same negative is numerically identical to summing
      the separately rendered layer exposures before development.
- [x] A focused base pass plus defocused matte pass is accumulated before H-D
      development; it is not an alpha blend or post-development blur.
- [x] The fixture remains style-neutral and makes no claim that every historical
      glow or sea-shimmer shot used this recipe.
- [x] `uv run celcam validate`, `uv run pytest`, Ruff, and production-source `ty` pass.

## Result

The release fixture uses a three-hole finite-conjugate chart and declared film-plane
offsets of -2, 0, +2, and +4 mm. The release fixture uses 192 px and 256 spp, while
the standalone human-review command defaults to 8192 spp. A regular six-blade stop
and circular stop are checked against their shared geometric second-moment symmetry
invariant. The selected S2-S4 named ghost is rendered independently and carries about
0.13% of the focused direct plate's energy in the release run.

The 8192 spp review render takes about 2m31s on the CPU-only cluster. Its measured
RMS-equivalent footprint diameters are 13.42, 2.00, 13.50, and 26.76 px, and the
circular/six-blade x:y second-moment ratios are 1.001 and 0.996. The lower-sample
release fixture retains the same integrated checks without making its noisier PNGs
the visual-quality reference.

The report keeps direct exposure, named ghost, and film-halation delta as separate
plates. Its final mechanism plate is a literal sum of focused and +4 mm defocused
film-layer exposures before H-D development. Repository-wide `ty` still includes the
known experimental-probe and Mitsuba-binding diagnostics; `uv run ty check src` is the
production boundary agreed for this project.

## Files

- `src/celcam/benchmark/` — small-hole chart and decomposition report.
- `src/celcam/fixtures/benchmark.py` — objective optical/exposure gates.
- `tests/` — deterministic chart and energy-accounting tests.

## Non-goals

No water artwork, temporal matte design, shot matching, diffraction/starbursts, or
creative bloom. Do not collapse direct bokeh, lens ghosts, diffusion, and halation
into one fitted blur kernel.
