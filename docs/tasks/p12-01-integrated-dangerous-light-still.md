# Task card: p12-01 — integrated dangerous-light still

## Goal

Produce a review-resolution, style-neutral dangerous-light still through the
finite-conjugate compound lens and complete negative/2383/view chain. Keep every
direct, selected-ghost, focused, defocused, and halation contribution attributable.

## Physics / reference

The reflected artwork and holdout-matte exposures are separate camera passes and
add at the film-layer exposure boundary before development. A +4 mm film offset
provides the declared defocused re-exposure. The S2–S4 path is one named
two-reflection ghost, not a complete flare model. The negative is metered to the
midpoint of the bundled 500T profile rather than inheriting the Phase 8
orthographic exposure constant.

## Acceptance

```sh
nix develop -c uv run celcam validate f74_integrated_dangerous_light
nix develop -c uv run celcam dangerous-light-still --variant cuda_ad_spectral
```

- [x] Every plate uses the compound-lens sensor.
- [x] Direct and S2–S4 ghost plates remain separate and use identical exposure weights.
- [x] Focused and defocused light add before halation and H-D development.
- [x] Four-seed CUDA convergence is measured on linear ghost exposure, not grain.
- [x] The clean mean and fixed-seed grain realization pass through 500T, 2383, and K75P.
- [x] Lossless EXRs, review PNGs, metrics, seeds, subpasses, and environment are recorded.

At 1024 square on the RTX 4090, the 95th-percentile effect-relative standard
error measured 17.54%, 8.77%, and 4.37% at 512, 2048, and 8192 spp. The declared
10% gate therefore selects 2048 spp. Mitsuba cannot directly launch
1024²×8192 spectral samples because its wavefront index is 32-bit; the command
explicitly averages recorded subpasses of at most 2048 spp.

Human review passed the mechanism gate. Residual Monte Carlo structure remains
most visible in the isolated normalized ghost plate, while the K75P clean and
grained finals are stable and legible. The final background trends pink and may
be overexposed relative to a production cel shot; that follows this diagnostic
scene's reflected-light level and is retained rather than tuned into a period
look. Shot-specific exposure/art direction remains outside this card.

## Non-goals

No historical-shot match, stock-specific cel-paint calibration, animation,
diffusion-sheet pass, or sum over all 45 named ghost paths. The procedural image
is a mechanism target, not an anime-style preset.
