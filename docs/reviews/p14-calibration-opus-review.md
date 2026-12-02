# Phase 14 Claude Opus 5 review and disposition

## Transport

The requested single adversarial review completed successfully on 2026-08-13.
Claude Code was invoked with exact model `claude-opus-5`, effort `xhigh`, no
fallback, read-only repository/upstream tools, and public web access. Its JSON
result reported `subtype: success`, `is_error: false`, 72 turns, and
`modelUsage["claude-opus-5"].canonicalModel: "claude-opus-5"`. Claude Code also
reported a small `claude-haiku-4-5` tool-support allocation; the substantive
53,023-token review was attributed to Opus 5. The raw JSON remains an ephemeral
transport artifact rather than a project input.

Opus could read the code and bundled numeric profiles but could not execute the
probe or extract the Kodak PDFs. The supervisor independently ran the probe,
release suite, and the profile inversion before accepting findings.

## Disposition

| Finding | Disposition | Evidence and consequence |
|---|---|---|
| The stored 5219 midscale determines an exposure coordinate near -0.25 logH | **adopted** | Independent all-wavelength least squares recovered layer densities `(0.63049, 0.58704, 0.68963)`, layer logH `(-0.26145, -0.25619, -0.24211)`, and spectral RMS 0.01061/max 0.02172 density over 76 finite wavelengths. Phase 13's +0.5 center is therefore about 0.753 logH, or 2.50 stops, higher. This is the first remediation card, but production behavior does not change in this audit. |
| The +0.5 negative explains the bright print and may create a cast | **adapted** | The measured +0.344 mean negative-density discrepancy has the correct bright-positive direction. Unequal print-layer slopes make a chromatic effect plausible, but the review's hand-estimated final cast is not adopted as a certified prediction; the next card must measure endpoint luminance and chromaticity. |
| `meter_matches_500t_midscale` is tautological | **adopted** | The target is imposed immediately before the gate. Replace it only when the recovered-midscale test is ready, so the current behavior remains explicitly regression-locked during the audit. |
| Kodak's 10 fc/f2 table closes an approximately 0.021 lux-second film-plane anchor | **qualified** | The 10/48 = 0.20833 fc-second scene illumination-time is documented. Converting an 18% diffuse card to film-plane photometric exposure requires an explicit imaging/meter constant, pupil convention, and T-stop treatment. A separate card will derive and bracket these rather than adopting `q=0.65` as ground truth. |
| Celcam trapezoidal integration differs from upstream's bare 5 nm sum | **adopted as a convention risk** | The factor of about 5 is absorbed by current normalizations, so it is not evidence that present images are wrong. It would become a 0.699-log error if an absolute bridge copied upstream coordinates without declaring the quadrature convention. Add a parity/conversion fixture before SI calibration. |
| Profile density metadata is discarded | **adopted** | Bundled 5219 declares Status M and 0.2-over-min; 2383 declares Status A and 1.0-over-min. The ledger is corrected: the curves carry those density conventions, while the spectral responsivities needed to reproduce the measurements remain unavailable. |
| Celcam's Thorlabs filter basis is not spektrafilm's default custom filter basis | **adopted** | Upstream `color_enlarger` defaults to analytic custom dichroics. Celcam's fitted Thorlabs chain can be a deliberate model, but its regression must not be called upstream parity. Printer/LAD remediation will separate the models. |
| The LAD XYZ chromaticity target is an unsourced projector-white-neutral proxy | **adopted** | Only the visual-density scalar is tied to the stated LAD proxy. The CMY chromaticity constraint is an internal viewing target, not Status-A/APD conformance. Rename and decompose it before any color-calibration claim. |
| The audit ramp omitted +0.5 and pooled endpoints into one scale | **adopted** | The non-production probe now spans -1.5 to +1.0 logH and uses one fixed scale across the three brackets within each endpoint. K75P and D65 retain separate presentation scales. |
| Direct equal-layer 0.184 control is informative | **rejected** | It invites confusion with upstream's scene-RGB 0.184 path while testing neither reflectance nor upstream parity. It was removed; the ledger keeps the documented data-flow comparison. |
| Real photometry, process control, paint/carrier data, responsivity curves, and characterized viewing chains remain gaps | **adopted** | These stay acquisition cards or explicit non-claims; no fitted constant substitutes for missing measurements. |

## Ordered program

1. `p14-02`: recover and certify the profile-internal 5219 neutral coordinate.
2. `p14-03`: retarget the ordinary camera benchmark and replace tautological
   gates, conditional on `p14-02`.
3. `p14-04`: define the quadrature convention and build an independent Kodak
   EI-500/SI operational cross-check.
4. `p14-05`: decompose printer exposure from the unsourced LAD chromaticity
   proxy and separate Thorlabs-model regression from spektrafilm parity.
5. `p14-06`: acquire or explicitly defer the evidence needed for a physical
   rostrum/cel/material/viewing characterization.

Historical stock selection and artistic 1990s-anime look work remain after this
calibration sequence.
