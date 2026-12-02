# Task card: p14-02 — certify the profile-internal neutral coordinate

## Goal

Recover the layer exposures that best reproduce the bundled 5219
`midscale_neutral_density`, and make that inversion a deterministic diagnostic.
Do not change ordinary-rostrum exposure yet.

## Physics / reference

The bundled spectral density is modeled as base density plus the three layer
densities times `channel_density`. Solve the finite-wavelength least-squares
problem, then invert each monotonic H-D curve. Supervisor replication found
logH `(-0.26145, -0.25619, -0.24211)`, spectral RMS 0.01061 and maximum 0.02172
density. The profile also declares Status M and a 0.2-over-min sensitivity
criterion; expose those metadata without claiming access to Status-M spectral
responsivities.

## Acceptance

- [x] Reconstructed midscale RMS is below 0.02 density over all finite bands.
- [x] Each recovered layer logH is reported; their spread is below 0.03 logH.
- [x] A perturbation test fails for Phase 13's current +0.5 target.
- [x] Profile metadata and quadrature convention are machine-readable.
- [x] Existing CPU/CUDA fixtures and tests remain green.

## Non-goals

No exposure retarget, SI/EI fit, printer-light change, or aesthetic judgement.
