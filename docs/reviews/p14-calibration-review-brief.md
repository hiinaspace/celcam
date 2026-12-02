# Phase 14 calibration review brief

## Review question

Does the current 5219 -> 2383 synthetic-rostrum chain support its stated
physical and operational claims, and what is the smallest ordered program that
would turn its remaining model coordinates into defensible calibration bridges?

This is an adversarial audit, not a request to tune the image. Review every
bridge from scene radiometry through the review PNG. Distinguish a wrong
implementation from an undocumented prior, and distinguish either from a
calibration that is merely unavailable without measurements or a paid standard.

## Scope and constraints

- The modern VISION3 500T 5219 -> Kodak 2383 chain remains the baseline.
  Historical stocks and a 1990s-anime look are later work.
- No production exposure, printer-light, material, grain, halation, projector,
  scanner, or display constant may change in Phase 14.
- Public primary sources come first. Do not reconstruct or quote inaccessible
  paid standards.
- A monotonic or analytic test proves only the behavior it actually measures.
  It does not convert relative profile data into absolute sensitivity.
- The synthetic bitmap chart is not measured paint, and the current ideal D65
  endpoint is not a scanner model.

## Evidence to inspect

Repository:

- `docs/CALIBRATION_AUDIT.md`
- `docs/tasks/p14-01-calibration-audit.md`
- `src/celcam/benchmark/calibration_audit.py`
- `src/celcam/benchmark/ordinary_rostrum.py`
- `src/celcam/film/stock.py`
- `src/celcam/film/negative.py`
- `src/celcam/film/print.py`
- `src/celcam/film/calibration.py`
- `src/celcam/film/scan.py`
- `src/celcam/optics/sensor.py`
- `src/celcam/optics/prescription.py`
- `src/celcam/optics/raytrace.py`
- `src/celcam/data/profiles/kodak_vision3_500t.json`
- `src/celcam/data/profiles/kodak_2383.json`
- relevant focused tests and fixtures

Pinned upstream clone:

- `/tmp/spektrafilm-audit` at commit
  `3bb2c2d2801ff68b92019cf1dbcbb133d60832bc`
- especially `runtime/stages/filming.py`, `runtime/stages/printing.py`, and the
  profile loading/model code used by those stages

Primary public references:

- Kodak VISION3 500T 5219/7219 technical information, March 2026:
  <https://www.kodak.com/content/pdfs/motion/KODAK-VISION3-500T-5219-7219-technical-information.pdf>
- Kodak motion-picture gray-card procedure:
  <https://www.kodak.com/en/motion/page/gray-card/>
- Kodak LAD H-61A and H-61B:
  <https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-Color-Negative-Film-H-61a.pdf>
  and
  <https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-VISION-Color-Print-Film-H-61b.pdf>
- ACES Academy Printing Density overview:
  <https://docs.acescentral.com/encodings/apd/>

## Known observations to challenge

1. Phase 13 sets the geometric mean of the three rendered layer exposures to
   `log10 H=0.5`, the midpoint of the bundled profile coordinate range. No
   primary source currently identifies that coordinate as normal 18% exposure
   or EI 500.
2. The bundled spectral sensitivities are relative and celcam intentionally
   does not normalize them. The missing common sensitivity scale prevents a
   direct bridge from SI radiant exposure to the profile H-D axis.
3. The bundled `midscale_neutral_density` used for LAD printer fitting is not
   the negative produced by celcam's equal-layer `log10 H=0.5` exposure. On the
   76 jointly finite wavelengths, the latter is approximately 0.344 density
   higher on average (RMS 0.356, maximum absolute residual 0.474).
4. Pinned spektrafilm does not feed equal layer exposure 0.184 directly to the
   H-D curves. It films linear RGB 0.184 through its RGB-to-spectrum and
   sensitivity-normalization path, develops that negative, then derives the
   printer exposure normalization from the negative's print-layer response.
5. Kodak's 10-footcandle table entry at 24 fps, 180-degree shutter, f/2 is an
   operational scene-illuminance condition. Its illumination-time product is
   10/48 = 0.208333 footcandle-seconds; it is not, by itself, a film-plane
   radiant-exposure value and must not be divided by f-number a second time.
6. LAD is a laboratory/printer control reference. Kodak explicitly warns
   against forcing every scene to the LAD patch aim. Celcam currently uses a
   K75P/CIE-XYZ visual-density proxy, not Status-A or APD conformance.
7. Phase 13 review PNGs normalize every image independently to its 99.5th
   percentile, hiding much of the brightness relation between exposure
   brackets. The audit probe instead uses one fixed transform across all six
   K75P/D65 bracket panels.
8. Effective T-stop, real rostrum illuminance/SPD/uniformity, ECN-2 control,
   animation-paint/carrier measurements, Status-A/APD response data, and a
   characterized projector/scanner/display chain remain explicit gaps.

## Required response

Return a concise but technically specific review with:

1. Findings first, ordered by physical consequence. For each, cite the exact
   repository/upstream location and primary source that support it.
2. Any incorrect statement, unit error, circular fit, hidden double
   normalization, observer/illuminant confusion, or unjustified claim.
3. A disposition for each known observation: confirmed, qualified, or rejected,
   with the reason.
4. A minimal ordered remediation roadmap. Each item must state the new claim it
   would unlock, required evidence, and an acceptance test that does not depend
   on aesthetic preference.
5. A separate acquisition-gap list for work impossible to certify from current
   public inputs. Do not paper over those gaps with fitted constants.

Do not edit files, do not run another agent, and do not propose a historical
look preset as a calibration fix.
