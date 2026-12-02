# Task card: p3-01 — named two-reflection ghost paths

## Goal

Represent and enumerate fixed two-reflection lens paths, provide an independent
float64 exact tracer, and add a simplified wavelength-dependent single-layer
coating model before embedding either in Dr.Jit.

## Acceptance

```
uv run pytest tests/test_ghost.py tests/test_coating.py
```

- [x] Every valid refracting-surface pair has a stable path name and event sequence.
- [x] Stop surfaces cannot be reflection events.
- [x] Exact on-axis two-bounce paths return toward the scene with `0 < weight < 1`.
- [x] Quarter-wave coating reflectance matches its closed-form design minimum.
- [ ] Dr.Jit geometry agrees with this scalar oracle (p3-02).

## Confidence

High confidence: sequential sphere intersections, Snell/specular direction,
Fresnel energy, and normal-incidence thin-film interference. Moderate confidence:
the sensor will scale full-angle Fresnel by the coating's normal-incidence
spectrum; this preserves wavelength dependence but defers the coating's angular
shift and polarization until a later coating model.
