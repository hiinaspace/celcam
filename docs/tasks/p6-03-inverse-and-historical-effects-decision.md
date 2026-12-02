# Task card: p6-03 — inverse fitting and historical-effects decision

## Findings

The carrier's normal-incidence absorption inverse is monotone and is implemented
directly from measured total transmission. Differentiable rendering would add
optimizer and Monte Carlo error to a deterministic inverse. Mitsuba exposes the
thin-sheet parameters to traversal, so AD remains available for a future
calibrated multi-angle image dataset where roughness, lighting, and material
parameters are coupled. No such dataset exists today; fitting authored renders
would create precision without information.

For the target era, documented camera effects are shot-specific: filter work,
transmitted-light masks, pinhole screens, and slit-scan. Some apparent flare was
also deliberately drawn. Existing physical diffusion sheets and explicit scene
geometry can author these when required; a global “1980s/90s anime diffusion”
preset would falsely collapse production- and shot-dependent choices.

## Acceptance

- [x] Prefer analytic fitting where it is identifiable and deterministic.
- [x] Record when differentiable inverse rendering becomes justified.
- [x] Narrow historical effects to evidenced shot constructs.
- [x] Do not add an aesthetic preset without measurements or a named reference shot.
