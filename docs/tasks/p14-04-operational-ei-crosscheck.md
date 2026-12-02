# Task card: p14-04 — operational EI and quadrature cross-check

## Goal

Connect the renderer's SI spectral exposure to Kodak's EI-500 operating table as
an independent cross-check, without using it as a second fit to the internal
profile neutral.

Before interpreting the operational cross-check as a gray-card calibration,
add or identify a physically flat spectral gray reference. Phase 14.3 showed
that the current RGB-derived D65 metamer under 3200 K cannot reach the bundled
profile neutral with one shutter scalar (about 0.03 RMS density residual in the
CPU release render).
Do not hide that material/metamerism mismatch with per-layer gains.

## Physics / reference

Kodak documents 10 footcandles at f/2, 24 fps, 180-degree shutter: 0.20833
footcandle-seconds of scene illumination. Derive the diffuse-card luminance and
film-plane photometric exposure with explicitly sourced pupil/meter constants,
nominal f-number versus measured effective T-stop, cos-fourth behavior, and the
renderer sensor convention. Record celcam trapezoidal integration versus
spektrafilm's 5 nm sample-sum convention before comparing coordinates.

## Acceptance

- [x] Analytic Lambertian-card and rendered film-plane photometry agree within a
      tolerance set from measured convergence. The exact sensor disk integral
      includes its finite-pupil `cos^4` convention; eight 65,536-spp seeds put
      the maximum absolute residual at `1.801e-5 lux*s`, below the committed
      `2.5e-5 lux*s` bound.
- [x] Every conversion constant and uncertainty is reported with units.
- [x] Fixture `f76_operational_ei_photometry` detects the nominal 5 nm
      quadrature-convention mismatch, including endpoint half-weights.
- [x] The EI cross-check is reported independently from the profile inversion;
      disagreement is surfaced, never averaged away.
- [x] The current modeled D-Gauss has a center-field effective T-stop diagnostic
      of about T/2.638 under the isolated flat-card fixture. This is not a
      measurement of a real lens; real-lens T-stop remains unavailable.

## Result

Kodak's table row gives `107.639104 lux` of scene illuminance and
`2.242481 lux*s` over the 1/48-second shutter. An exactly flat 18% Lambertian
card is `6.167266 cd/m^2`. The centered paraxial, lossless f/2 result is
`0.0252279 lux*s` at film. Celcam's finite-pupil sensor convention predicts
`16/17` of that (`0.0237439 lux*s`) and the render agrees within its measured
Monte Carlo bound. The modeled D-Gauss produces `0.0145045 lux*s`, or 0.57494
of the paraxial lossless reference; this is the model-only T/2.638 diagnostic.

The bundled sensitivity grid gives trapezoid/sample-sum ratios
`(4.99963, 4.99960, 4.93921)` for its red, green, and blue layers. The blue
endpoint response makes the conventional shorthand "factor five" observably
inexact. Neither these photometric values nor the T-stop result enters the
profile inversion or changes printer timing.

The absolute profile sensitivity ordinate remains relative, Kodak's table
rounding uncertainty is unpublished, and no measured gray-card reflectance
spectrum or real-lens T-stop is available. Consequently this phase certifies
the renderer-side SI photometry and coordinate conversion, but it cannot map
the operational lux-second result onto an absolute profile `logH` zero.

## Non-goals

No assumption that nominal f/2 equals T/2, and no fitted constant chosen to make
the internal and operational anchors agree.
