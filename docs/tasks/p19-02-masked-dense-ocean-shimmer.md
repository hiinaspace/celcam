# Task card: p19-02 — masked dense ocean-shimmer composition

## Goal

Correct p19-01 against human review of the overhead Dragon Ball and horizon
oracles: dense focused sparkle belongs only to water, the island/house reads as
an opaque foreground layer, and neither shot uses a general defocused/bokeh
pass.

## Evidence boundary

Reproduce the observable layer ordering without claiming a historical assembly
method. A later ordinary foreground exposure cannot remove an earlier exposure
from the negative, so use an explicit water holdout on the sparkle plate. The
holdout may stand in for on-stand matting, bipack/contact work, optical printing,
or another unknown production route.

## Gate

- Keep diffuse background exposure, p14 camera calibration, p14-05 printer
  timing, film response, halation, and endpoint transforms fixed.
- Build deterministic medium- and high-density sparkle plates with fixed
  per-glint radiance. Density changes point count, not exposure or normalization.
- Overhead sparkle is localized around the island but zero inside the shoreline
  holdout. Horizon sparkle is zero above the water line and concentrated close
  to it.
- Use only the focused direct compound-lens pass. Exclude defocus, bokeh, named
  ghosts, and authored star/diffraction bursts.
- Preserve source background, water mask, sparkle plate, accumulated exposure,
  halation delta, negative, print, K75P, and D65 float stages.

## Review package

Use stable columns: source context, water holdout, medium density, high density.
Use separate overhead and horizon rows and one fixed transform per endpoint.

Ask whether the island fully occludes sparkle, the horizon contains no authored
sky sparkle, and either density bracket approaches the reference vocabulary.
Small optical/halation spill across a matte boundary is permitted and must not
be confused with authored source support.

## Acceptance

- [x] Deterministic source support is exactly zero outside the declared water mask.
- [x] Density changes point count while per-glint radiance remains fixed.
- [x] Only focused direct transfer contributes to the sparkle exposure.
- [x] Camera, print, film, halation, and endpoint assumptions remain fixed.
- [x] K75P and D65 review sheets use invariant columns.
- [x] Human review accepts overhead and horizon as close matches to the references.
- [x] Ruff, targeted type checking, full tests, and the 4090 command pass.

Production command:

```sh
nix develop -c uv run celcam masked-ocean-shimmer \
  --out /tmp/celcam-p19-02-cuda --resolution 256 --spp 2048 \
  --variant cuda_ad_spectral
```

Repository-wide `ty check` retains the known diagnostics in legacy probes and
tests outside this card; the phase implementation and focused tests type-check
cleanly.

## Non-goals

No claim about the historical compositing route, diffraction/star filter,
defocused bokeh, named ghosts, fluid surface, temporal cadence, or exact frame
reconstruction. A separate p19-03 gate will study star/diffraction vocabulary in
isolation before it is admitted to a shot.
