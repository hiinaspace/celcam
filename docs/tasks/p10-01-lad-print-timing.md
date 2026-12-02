# Task card: p10-01 — LAD-timed print and projector endpoint

## Goal

Replace the arbitrary 3400 K `exposure=0.1` diagnostic path with an auditable
500T→2383 timing baseline, and distinguish a theatrical K75P projector view from
the existing D65 scanner/display endpoint.

## Physics / reference

Kodak H-61B defines the 2383 LAD patch as visual-neutral density 1.0 (Status-A
R/G/B 1.09/1.06/1.03). The 2383 sheet says camera negatives are color-timed
relative to LAD; it does not prescribe one exposure for every shot.

Pinned spektrafilm 0.3.2 provides an implementation cross-check: TH-KG3 printer
illumination, fitted CMY filtration for the negative/print-stock pair, and
geometric-mean normalization at 18.4% camera gray. Its fitted filters are not
independent measurements and must be labelled as such.

## Acceptance

```
uv run celcam validate f62_print_timing_decomposition
```

- [x] A committed TH-KG3 spectrum is provenance-recorded and differs measurably
      from an unfiltered 3400 K blackbody.
- [x] Independent scalar exposure and CMY filtration controls act before print
      development and move density/color in the expected directions.
- [x] A 500T midgray negative can be timed to the Kodak LAD visual-neutral target;
      report residual K75P chromaticity/luminance error and, if Status-A observer
      curves are added, the three density residuals.
- [x] K75P projection and D65 scanning are separate named endpoints. Any
      K75P→sRGB chromatic adaptation is explicit and independently switchable.
- [x] A parity probe against pinned spektrafilm records its configuration and
      expected intermediate layer exposures; parity is diagnostic because the
      two projects do not share every camera/input assumption.
- [x] `uv run celcam validate`, `uv run pytest`, Ruff, and `ty` pass.

## Files

- `src/celcam/film/print.py` — printer spectrum, filtration, and timing controls.
- `src/celcam/film/scan.py` — named projector/scanner endpoints.
- `src/celcam/fixtures/film.py` — LAD and endpoint fixture.
- `src/celcam/film/illuminants.py` and `src/celcam/data/license/` — sampled
  spectra/filter data with source and license.

## Non-goals

No shot-by-shot automatic grading, invented animation-studio printer settings,
projector flare, or tuning of the water-shimmer matte. Do not call a visually
neutral D65 white balance an LAD calibration.
