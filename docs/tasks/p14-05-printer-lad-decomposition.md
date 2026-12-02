# Task card: p14-05 — decompose printer and LAD calibration

## Goal

Separate print exposure, filter-basis choice, visual-density aim, and the current
projector-white chromaticity proxy so each resulting claim has its own evidence.

## Acceptance

- [x] The 2383 Status-A metadata is surfaced while Status-A/APD responsivity
      curves remain explicitly unavailable.
- [x] Celcam's Thorlabs filter regression is no longer named upstream parity;
      a separate spektrafilm-default custom-filter comparison is reported.
- [x] A scalar-only visual-density fit reports its chromaticity residual before
      any CMY fit is applied.
- [x] The current XYZ-neutral target is named as an internal K75P proxy, not LAD
      or Status-A conformance.
- [x] Camera exposure and printer timing cannot compensate for one another in
      the acceptance metrics.

## Non-goals

No reconstruction of paid Status-A/APD tables and no scene grading to LAD.
