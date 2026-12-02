# Task card: p19-01 — static ocean-shimmer shot composition

## Goal

Place the accepted p18-01 static glint fields and direct compound-lens focus /
defocus transfer into two style-neutral shot contexts: an overhead island/ocean
layout and a distant ocean-horizon layout. Judge shimmer as part of an image,
without named lens ghosts, temporal motion or a claim about an exact historical
effects rig.

## Evidence boundary

- Dragon Ball's overhead island shot is the primary spatial-composition oracle:
  a localized dense patch of solar glints on water.
- Oniisama e and Are.na block 39495982 are horizon oracles: many small distant
  highlights concentrated near the water line.
- Animation-photography instruction identifies water reflections as sparkle /
  bokeh effects and says reflective-light finishing remains a photography task
  even when complex water is produced in 3D.
- A film-only art-animation thesis documents directly photographing crumpled
  foil and rhinestones for material water-reflection sparkle. This validates the
  source-plate abstraction as a technique class, not the production method of
  the named commercial-anime frames.
- No universal historical lamp, foil/liquid rig, lens, exposure or optical-
  printer procedure was found. Do not infer one.

## Composition gate

Author two simple synthetic background/cel plates with no baked glints, bloom,
bokeh or ghosts. Photograph each through the same finite-conjugate compound
lens as a diffuse front-lit plane. Meter a separate 18% neutral plane with the
p14 profile-neutral scalar; do not meter or retime from the aesthetic plate.

Accumulate before development:

1. reflected synthetic background exposure;
2. accepted focused direct glints;
3. an optional accepted +4 mm defocused direct pass;
4. film halation.

Exclude all named lens ghosts. Bracket glint radiance at fixed -2, -1 and nominal
stops relative to the p18-01 nominal source scale. Use one background shutter,
printer timing and endpoint transform across the complete bracket.

## Review package

Use invariant columns and separately labelled shot rows. Preserve source
background, source glint field, focused direct, defocused direct, calibrated
background exposure, accumulated exposure, halation delta, negative, print,
K75P and D65 float plates. Provide separate focused-only and focused+defocused
compositions so “sparkle” and “large bokeh” are independently judgeable.

Ask:

- Does the overhead patch read as sunlight concentrated on water rather than
  random lights pasted over an island?
- Does the horizon version retain many small distant glints rather than becoming
  one luminous band?
- Does adding the defocused pass help the target, or should it be sparse and
  selectively authored rather than applied to every glint?
- Which fixed radiance bracket transfers acceptably between the two layouts?

## Acceptance

- [x] Background and glint source plates are deterministic and separately attributable.
- [x] A separate 18% calibration render fixes background exposure without aesthetic metering.
- [x] Focused, defocused and halation contributions add before H-D and remain separate.
- [x] One shutter, p14-05 printer timing and per-endpoint transform remain fixed.
- [x] K75P and D65 sheets have invariant method columns and shot/radiance rows.
- [ ] Human review accepts or rejects overhead and horizon compositions separately.
- [x] Ruff, targeted type checking, full tests and the exact 4090 command pass.

Repository-wide `ty check` retains 42 known diagnostics in legacy probes and
tests outside this card; the phase implementation and focused test type-check
cleanly.

Production command:

```sh
nix develop -c uv run celcam ocean-shimmer-shot \
  --out /tmp/celcam-p19-01-cuda --resolution 256 --spp 2048 \
  --variant cuda_ad_spectral
```

## Non-goals

No fluid surface, facet-normal inference, caustic solver, historical-rig claim,
named lens ghosts, artistic flare control, exact frame reconstruction, temporal
cadence, general period-look preset or measured ocean color.
