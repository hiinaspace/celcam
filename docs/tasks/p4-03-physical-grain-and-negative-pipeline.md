# Task card: p4-03 — physically scaled grain and complete negative pipeline

## Goal

Produce a reproducible developed spectral negative whose grain statistics change
with physical sampling area, and connect it end-to-end to named render channels.

## Physics / reference

The particle-count/binomial model is independently implemented from
spektrafilm's simple layer model. Particle count derives from pixel area divided
by particle area; it is stochastic dye density, applied after H-D development.

## Acceptance

```
uv run pytest tests/test_film.py
uv run celcam validate
```

- [x] Fixed seeds reproduce exactly.
- [x] Grain standard deviation follows inverse physical pixel width.
- [x] Named renderer channels feed exposure, density, and spectral transmittance.

## Non-goals

No scan/display grain, print stock, or claim that default grain parameters are a
stock-specific measurement. Multisublayer grain and DIR couplers remain possible
refinements if animation-domain comparisons show they are load-bearing.
