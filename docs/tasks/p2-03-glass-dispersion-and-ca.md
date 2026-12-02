# Task card: p2-03 — patent glass dispersion and chromatic aberration

## Goal

Attach sourced glass dispersion to every element of the baseline double-Gauss,
trace wavelength-dependent direct paths without biasing Mitsuba's spectral
packets, and validate longitudinal chromatic aberration independently.

## Source and model confidence

**High confidence data:** the example table in U.S. Patent 2,673,491 gives all
six refractive indices at the helium d line and their Abbe numbers. These match
the rounded scalar PBRT prescription.

**Moderate confidence interpolation:** a two-term Cauchy curve is uniquely fit
to `n_d` and `V_d`. It exactly reproduces the d-line index and F–C primary
dispersion, but does not reproduce partial dispersion away from those anchors.
Use it for visible primary CA, not precision secondary-spectrum claims.

## Acceptance

```
uv run celcam validate f43_lens_dispersion
```

- [x] Catalog provenance and surface assignment are explicit and complete.
- [x] Each model reproduces `n_d`, `V_d`, and normal-dispersion ordering.
- [x] Exact blue/d/red near-axis focus agrees with the independent paraxial oracle.
- [x] The real dispersive sensor renders finite, repeatable hero-wavelength paths.
- [x] The multithreaded float32 reduction limit is measured and documented.

## Non-goals

Named modern glass-catalog matching, temperature dependence, anomalous partial
dispersion, coatings, diffraction, ghosts, flare, or sensor/emulsion response.
