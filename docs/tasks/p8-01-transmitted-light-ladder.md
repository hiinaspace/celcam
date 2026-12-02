# Task card: p8-01 — static transmitted-light exposure ladder

## Goal

Reproduce the documented analog operation behind localized transmitted light:
photograph ordinary reflected artwork, rewind/add a sharp holdout-matte backlight
pass, optionally add the same matte through a physical diffusion sheet, and only
then develop/print the accumulated film exposure.

## Acceptance

- [x] Every pass is a separately rendered, manifest-recorded spectral exposure.
- [x] Passes add linearly before negative scatter, halation, grain, and H-D response.
- [x] Sharp-pass energy is linear with authored exposure; diffusion increases the
      light profile's second moment; film halation spreads energy independently.
- [x] `celcam dangerous-light` emits an exposure ladder, JSON metrics, and review
      sheet; `f71_dangerous_light` carries only numeric physical gates.
- [x] Human review explicitly covers edge character, core/halo relationship,
      clipping/hue behavior, and whether increasing exposure feels integrated
      rather than pasted on. It does not alter numeric pass/fail.

## Non-goals

- Claiming one exposure/diffusion setting is the canonical 1980s/1990s look.
- Fitting the Animation Obsessive examples or encoding their informal physics
  explanations as equations.
- Temporal shimmer, restoration/mastering emulation, or a generic glow filter.

## Review correction (2026-08-13)

The first 160x120 plate exposed two presentation problems. First, the complete
chain was orange even with the backlight disabled: this was the then-provisional
3400 K printer/2383/D65 endpoint under a low scene exposure, not matte leakage.
Phase 10 superseded it with TH-KG3 printing and an explicit adapted-K75P
view. The report retains a separately labelled shared balance for isolating light
structure; it is not inserted into the physical pipeline. Second, a
circular aperture appeared oval because a non-square orthographic benchmark
mixed normalized texture coordinates with physical diffusion. The plate is now
160x160 and gates the rendered sharp aperture's pixel-axis ratio.
