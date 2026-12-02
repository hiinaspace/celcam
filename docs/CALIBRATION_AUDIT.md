# Calibration evidence ledger

This ledger audits the modern VISION3 500T 5219 -> Kodak 2383 baseline. It does
not select a period stock or tune an anime look. Each row says what is actually
anchored, what remains a model coordinate, and which downstream claims it may
support.

Evidence classes, strongest first: **measured/analytic**, **documented
operation**, **implementation parity**, **model prior**, **gap**. A green
monotonic fixture proves implementation structure; it does not promote a prior
or parity target into physical calibration.

| Stage | Current anchor | Class | Finding / uncertainty | Permitted claim |
|---|---|---|---|---|
| Scene units | Metres, absolute Mitsuba blackbody radiance, independent Planck integration | measured/analytic | Validates emitted spectral radiance and geometric transport, not the film profile's exposure-axis zero | Absolute scene and lens radiometry before the profile-coordinate bridge |
| Rostrum lamps | Two ideal 3200 K blackbody rectangles at declared geometry | model prior | Real lamp SPD, reflector efficiency, voltage, baffling, stand illuminance and uniformity are unmeasured | Reproducible ideal tungsten-like illumination, not a reconstructed stand |
| Synthetic chart | Numeric diffuse RGB reflectances lifted to D65 metamers | model prior | Not Kodak Gray Card spectra or animation paint; diffuse-only painted pixels omit the carrier front interface | Spatial/tone-order mechanism target only |
| Gray-card operation | Kodak says EI 500 at 3200 K applies to incident meters or an 18% card read from camera position; 24 fps, 180 degree shutter requires 10 footcandles at f/2 | documented operation plus analytic/rendered cross-check | The isolated flat-card fixture certifies renderer-side SI photometry. Kodak table rounding, real card spectra, and the profile's absolute sensitivity ordinate remain unavailable | Independent operational cross-check, not a solved profile normalization |
| Lens exposure | Pupil area, shutter time, cos-fourth and traced Fresnel throughput | measured/analytic | The isolated flat-card fixture reports center-field T/2.638 for the current nominal-f/2 D-Gauss model. This is not a real-lens measurement; mechanical/AR losses remain simplified | Relative and SI film-plane radiant exposure through the modeled lens; model-only center-field T-stop diagnostic |
| 5219 sensitivity | Pinned spektrafilm digitized relative layer sensitivities, integrated without normalization | implementation-derived | The profile declares Status M and a 0.2-density-over-min sensitivity criterion, but its spectral-sensitivity ordinate remains relative. Celcam's trapezoidal 5 nm quadrature also differs by a factor of about five from upstream's sample sum | Layer balance, internal speed-point relation, and declared conversion to the upstream convention; not absolute EI placement |
| Camera exposure target | One shutter scalar least-squares fits the rendered 18% patch to the three recovered internal-neutral layer exposures | implementation-derived | The p14-03 target is 2.504 stops below the former `log10 H=0.5` center. The D65-derived metamer under 3200 K still misses the stored neutral by 0.0292 RMS density; no per-layer gains hide that material mismatch | Accepted ordinary-benchmark exposure and internal profile bridge, not absolute EI-500 or a physical gray-card calibration |
| Negative development | Pinned H-D curves and spectral dye/base data | implementation parity | ECN-2 is assumed nominal; batch/process variation, DIR-coupler behavior and curve digitization uncertainty are not characterized | Response of the pinned profile under its assumed process |
| Profile midscale negative | Bundled `midscale_neutral_density` | implementation-derived | All-band inversion recovers layer logH `(-0.26145, -0.25619, -0.24211)` with spectral RMS `0.01061` and max `0.02172` density. That is a strong internal neutral coordinate, though not independently an absolute EI calibration | Internal camera/printer bridge target pending a dedicated inversion fixture |
| Camera/printer bridge | Phase 13 neutral at `log10 H=0.5` versus stored midscale negative | internally inconsistent | On the 76 jointly finite wavelengths, the developed neutral is mean `+0.344` density above stored midscale (RMS `0.356`, max `0.474`). That transmits less printer light and tends toward a lighter positive | Primary hypothesis for the repeated bright-print review; not yet the replacement calibration |
| Pinned spektrafilm bridge | Upstream forms its printer reference by sending linear RGB `0.184` through its own filming stage and normalizes print exposure from that negative's geometric-mean print-layer response | implementation parity | Celcam copied profile data and printer filters, but not this camera normalization/data flow | Upstream parity oracle and source of the bridge discrepancy |
| Printer light | TH-KG3 spectral shape, sampled Thorlabs CMY basis, and separate scalar exposure | implementation-derived/model prior | The Thorlabs intermediate is a celcam regression, not upstream parity. Pinned spektrafilm's distinct default analytic custom basis is reported separately. Absolute printer lamp geometry/time remains unsourced | Reproducible spectral printer setup and filter-basis comparison |
| LAD / K75P proxy | Scalar-only timing fits K75P Y density 1.0, then a separate internal fit targets one tenth of clear-projector XYZ | documented scalar aim plus model proxy | Before CMY, scalar timing leaves xy residual `(0.231643, 0.027287)`. The XYZ-neutral fit is explicitly an internal K75P proxy, not Status-A/APD or full LAD conformance | Decomposed visual-density and internal-neutral diagnostics, not scene grading |
| Status-A / APD | The bundled 2383 profile declares Status A; APD is standardized for negative printing density | documented convention plus gap | The H-D density convention is known, but the Status-A/APD spectral responsivities and reference device needed to reproduce those measurements are not bundled | Report the profile convention; do not label current XYZ residuals Status-A/APD measurements |
| K75P view | Licensed Kinoton 75P SPD, CIE observer, optional explicit Bradford adaptation | implementation parity/model prior | No projector optics, screen, auditorium flare or luminance calibration | Spectral transmission under a named illuminant, not theatrical appearance |
| D65 view | Ideal transmission under D65, illuminant-Y normalized | model prior | This is not a characterized scanner; no scanner SPD/sensor, flare, inversion, encoding or display calibration | Explicit ideal D65 viewing endpoint only |
| Review PNG | Each Phase 13 panel independently normalized to its 99.5 percentile | presentation diagnostic | It erases most bracket brightness differences and cannot support exposure comparison | Composition/detail review only; use a fixed shared transform for bracket judgment |
| Grain/halation | Spatial models act at physically appropriate exposure/density stages | model prior | Default widths, strengths and particle parameters are not stock-specific measurements | Mechanism and scale-ordering claims, not 5219 appearance calibration |
| Carrier/paint | Generic clear CTA prior and RGB-derived diffuse paint | model prior | No Fujitac, animation-paint spectra, haze or BRDF measurements | Synthetic-cel baseline only |

## Source and implementation evidence

- Kodak H-1-5219 (March 2026) specifies EI 500 at 3200 K, use with incident or
  reflected meters/18% gray card, the 24 fps/180 degree tungsten table, ECN-2,
  and the limited role of LAD:
  <https://www.kodak.com/content/pdfs/motion/KODAK-VISION3-500T-5219-7219-technical-information.pdf>.
- Kodak's motion-picture gray-card procedure says to put the card in subject
  light, meter from camera position, and make its spot reading agree with the
  incident-meter shooting stop:
  <https://www.kodak.com/en/motion/page/gray-card/>.
- Kodak H-61A/H-61B distinguish the negative control film from processed-print
  aim density and warn that gray/color patches outside the LAD patch are not
  objective setup measurements:
  <https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-Color-Negative-Film-H-61a.pdf>
  and
  <https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-VISION-Color-Print-Film-H-61b.pdf>.
- ACES documents Academy Printing Density as a print-stock/printer-light spectral
  response standardized by SMPTE ST 2065-2:
  <https://docs.acescentral.com/encodings/apd/>.
- Pinned spektrafilm commit `3bb2c2d2801ff68b92019cf1dbcbb133d60832bc`
  computes its printer midgray negative by exposing linear `0.184` RGB through
  `src/spektrafilm/runtime/stages/filming.py`;
  `src/spektrafilm/runtime/stages/printing.py` normalizes print
  exposure using that negative's geometric-mean print-layer response.

## Audit policy

1. Keep the modern 5219 -> 2383 chain as the data-rich baseline. Historical
   stock selection is a later program, not a variable in this audit.
2. Never fit a camera normalization from the final PNG. Resolve camera exposure
   against negative density and operational exposure evidence before judging the
   print.
3. Keep camera exposure, printer setup/LAD, scene timing, projection/scanning and
   display transforms as separate controls and reports.
4. Use fixed-transform panels for exposure comparisons. Independently normalized
   panels remain useful only for inspecting weak structure.
5. Missing public Status-A/APD tables, real stand photometry, process-control
   strips, physical cels/paint and a calibrated viewing chain remain explicit
   acquisition gaps.
