# Task card: p5-02 — explicit scan/display endpoint

## Goal

Convert developed spectral density into a documented display signal without
hiding a creative grade inside the photographic model.

## Physics / reference

Transmission under D65, CIE 1931 2-degree integration, D65-normalized XYZ, and
the standard XYZ-to-linear-sRGB matrix. IEC sRGB encoding is optional and does
not clip or gamut-map.

## Acceptance

```
uv run pytest tests/test_print.py
```

- [x] Zero density maps to linear/display sRGB white within table quadrature error.
- [x] NaN density endpoints are excluded rather than treated as measured values.
- [x] Endpoint omissions and the D65-versus-K75P choice are documented.

## Non-goals

No scanner flare, optics, sharpening, gamut compression, chromatic adaptation,
or theatrical-projector calibration.
