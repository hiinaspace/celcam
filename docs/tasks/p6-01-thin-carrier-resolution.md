# Task card: p6-01 — real-gauge carrier without ray-epsilon bias

## Goal

Represent a 125 µm cel in metre-scale scenes without corrupting Beer–Lambert
path length or rescaling absolute emitter radiometry.

## Physics / reference

Use the incoherent two-interface slab equation already validated in Phase 1.
Mitsuba's `thindielectric` exactly sums lossless paired interfaces without a
geometric traversal; a spectral multiplier adds the desired slab absorption.

## Acceptance

```
uv run celcam validate f36_thin_cel_carrier
```

- [x] Real thickness remains 125 µm in metadata and all scene units remain metres.
- [x] Rendered bands match independent Fresnel+Beer–Lambert transmission.
- [x] No thin absorbing volume or emitter scale correction is involved.
