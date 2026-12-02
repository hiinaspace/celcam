# Task card: p6-02 — late-cel-era Japanese material boundary

## Goal

Narrow the material target to mid-1980s–late-1990s Japanese cel production and
provide honest ingestion paths for carrier and paint measurements.

## Physics / reference

Production-history sources support 117/125 µm cellulose triacetate/Fujitac and
opaque vinyl-acetate/acrylic paint applied to the reverse. Generic CTA optical
literature supplies only a proxy range; no public animation-paint spectra were
found.

## Acceptance

```
uv run pytest tests/test_cel_materials.py
uv run celcam validate f37_spectral_paint_override
```

- [x] Carrier fit removes Fresnel loss before deriving absorption.
- [x] Every proxy/measurement carries provenance and uncertainty.
- [x] Supplied paint reflectance reaches Mitsuba without RGB reconstruction.
- [x] Paint enforces nonnegative spectra and `R + T <= 1`.

## Non-goals

No invented “anime palette,” aged-cel yellowing preset, or unsupported roughness.
