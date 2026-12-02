# Task card: p5-01 — 2383 stock and printer exposure

## Goal

Treat the developed negative as a spectral filter and integrate a configurable
printer SPD into Kodak 2383's three print-layer exposures.

## Physics / reference

The unmodified spektrafilm 0.3.2 `kodak_2383` profile at pinned commit
`3bb2c2d2801ff68b92019cf1dbcbb133d60832bc`, CC BY-SA 4.0. Optical density uses
`T=10^-D`; printer exposure is the wavelength integral of SPD × T × sensitivity.

## Acceptance

```
uv run pytest tests/test_print.py
```

- [x] Clear/dense-filter limits and linear printer exposure pass analytically.
- [x] 2383 H-D reference points match pinned upstream curves.
- [x] Printer SPD and exposure are explicit separate inputs.

## Non-goals

No automatic neutral filter, fitted printer time, preflash, or enlarger diffusion.
