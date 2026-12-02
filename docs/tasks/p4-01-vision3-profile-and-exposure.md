# Task card: p4-01 — VISION3 profile and layer exposure

## Goal

Ingest one traceable negative-stock profile and connect its measured layer
sensitivities directly to renderer film-plane exposure.

## Physics / reference

The unmodified spektrafilm 0.3.2 `kodak_vision3_500t` profile at commit
`3bb2c2d2801ff68b92019cf1dbcbb133d60832bc`, CC BY-SA 4.0. `specfilm` integrates
the linear sensitivity response without normalization, as established by f21.

## Acceptance

```
uv run celcam validate f60_film_layer_exposure
```

- [x] Profile arrays and provenance are validated by a typed loader.
- [x] Renderer bands preserve the measured relative sensitivity scale.
- [x] A unit spectral field agrees with the independently integrated response.

## Non-goals

No exposure fitting, white balance, or extrapolation outside 380–780 nm.
