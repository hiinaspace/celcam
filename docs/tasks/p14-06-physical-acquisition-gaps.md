# Task card: p14-06 — physical acquisition and characterization decision

## Goal

Turn the remaining physical gaps into a concrete acquire, substitute, or defer
decision before claiming a realistic rostrum/cel material or viewing chain.

## Required decisions

- Rostrum lamp SPD, voltage, reflector/baffle geometry, stand illuminance and
  uniformity.
- Effective lens T-stop and flare for the modeled compound lens.
- ECN-2/process-control uncertainty.
- Animation paint reflectance/BRDF and carrier transmission, haze, and surface
  reflections.
- Projector/screen/flare/luminance or scanner SPD/sensor/inversion/encoding.
- Status-A/APD responsivity data obtainable without reconstructing paid tables.

## Decision rule

An acquisition is actionable only when the specimen and the measurement can be
named together. A generic measurement of a contemporary lamp, lens, acrylic
paint, acetate sheet, laboratory process, scanner, or projector must not be
silently relabelled as a Japanese animation-studio or Kodak reference. Public
proxies may bound a mechanism or sensitivity study; they cannot close a
provenance-matched calibration claim.

## Decisions

### Rostrum lighting and stand

**Decision:** defer historical/physical reconstruction; retain the current two
symmetric 3200 K blackbody area emitters as a bounded ideal tungsten-like proxy.
There is no accessible provenance-matched stand to measure.

A future acquisition requires one identified operating stand. Record lamp
make/type and regulated true-RMS voltage; measure spectral irradiance at the
artwork plane with a calibrated spectroradiometer; map lux and chromaticity on a
declared grid at working height; and measure lamp, reflector, baffle and
artwork-plane geometry. Until then, vary correlated temperature, emitter
extent/angle and center-to-edge illuminance only as declared sensitivity
brackets, never as inferred historical tolerances.

This unlocks mechanism tests for symmetry, falloff, metering and color
sensitivity. Absolute illuminance, lamp SPD/voltage behavior, studio uniformity,
reflector efficiency, stand flare, attribution and a historical exposure recipe
remain blocked.

### Effective T-stop and flare

**Decision:** accept the modeled-lens diagnostic; defer real-lens validation.
The flat-card fixture derives center-field T/2.638 for the modeled D-Gauss
relative to its finite-pupil f/2 reference.

For a physical lens, use a uniform calibrated luminance source at infinity focus
and compare image-plane irradiance with the lossless reference needed to derive
T-stop. Characterize veiling glare with a black target and controlled bright
surround, and point-source ghosts at declared field angles and exposures. The
specimen must be an identified lens, not merely another nominal 50 mm f/2.

This unlocks relative exposure, Fresnel-throughput and ghost studies for the
explicit model. Manufactured-lens agreement, coating/mechanical loss, measured
T-stop, veiling-glare index and absolute ghost energy remain blocked; T/2.638
stays labelled model-only.

### ECN-2 and process control

**Decision:** defer physical certification; retain the pinned nominal profile.

Closing the gap requires a named 5219 emulsion batch, calibrated sensitometric
wedge exposures, processing in a monitored ECN-2 line, and Status-M control-strip
densitometry with time, temperature and chemistry records. Repeat strips must
separate digitisation, batch and process variation. Public Kodak process manuals
and the pinned spektrafilm curves define nominal structure, not uncertainty
bounds for this profile.

The deterministic assumed-nominal profile remains usable. Absolute EI-to-profile
placement, real curve variation, batch/process uncertainty, push/pull behavior,
DIR-coupler fidelity and stock-specific color tolerances remain blocked. Final
images must not be used to fit away the missing control data.

### Animation paint and carrier

**Decision:** retain generic CTA and RGB-derived diffuse paint as proxies; defer
physical palette fitting.

A provenance-bearing acquisition must record production, manufacturer, color
code, carrier polymer/gauge, age/storage and painted side. Measure opaque paint
with a calibrated 45/0 or d/8 spectrophotometer and add multi-angle or
goniospectrophotometric measurements for gloss/BRDF. Measure unpainted carrier
spectral total/direct transmission, haze, surface reflection, refractive index
and thickness. Paired painted/unpainted regions are required to separate carrier
and paint.

The current 125 micrometre, eta 1.475 smooth CTA and bounded RGB-to-spectrum paint
unlock stable synthetic-cel transport, carrier ordering, metamerism studies and
future measured-data ingestion. A physical palette, binder/pigment identity,
opacity/thickness, gloss, Fujitac haze/transmission, aging and provenance-matched
appearance remain blocked. Generated or sampled screen color is not paint truth.

### Projector, screen, scanner and display

**Decision:** keep K75P and ideal D65 as separate mathematical endpoints; defer a
physical viewing chain.

A projector acquisition requires an identified print/projector/lamp/screen
combination. Measure SPD at the screen, white/gray/black luminance and
chromaticity, spatial uniformity, surround and black-field flare. A scanner
acquisition requires identified hardware/settings, raw channel response,
illuminant SPD, sensor/filter characterization or a characterized transmissive
target, flare, inversion, encoding and a calibrated display/viewing condition.

The current endpoints unlock reproducible spectral-density comparison under
named illuminants with explicit adaptation. Theatrical contrast and color,
projector/screen/room flare, scanner colorimetry and inversion, tone encoding,
display calibration, and any claim that a PNG reproduces a release print remain
blocked. Artistic grading must choose a declared endpoint rather than average
them.

### Status A and Academy Printing Density

**Decision:** explicitly defer standards-conformant reconstruction. Use public
Kodak aim values only as scalar operational references.

Kodak H-61B's public visual-density 1.0 and Status-A R/G/B aim values may be
reported as documented laboratory targets. Conformance requires an identified,
calibrated Status-A densitometer/control film or legitimately licensed
responsivity tables and, for APD, a conforming implementation/reference dataset.
Do not infer responsivities from three aim numbers, K75P XYZ, profile metadata or
fitted CMY values.

Scalar K75P visual-density timing and the separate internal K75P-neutral proxy
remain usable. Status-A channel measurements, APD values, full LAD conformance,
device agreement and standards-traceable printer calibration remain blocked;
these do not block narrower forward spectral-printing and visual-review claims.

## Consequences for the program

None of the deferred acquisitions invalidates the modern synthetic 5219 -> 2383
baseline accepted in `p14-02` through `p14-05`. They limit what it may be called:
it is a calibrated **internal model chain** with renderer-side SI photometry and
documented operational cross-checks, not a reconstruction of a particular
animation stand, laboratory process, lens specimen, cel palette, or release
viewing system.

The most productive next milestone does not attempt to manufacture missing
ground truth. It should map the camera-department controls that the current
forward model can already represent, using ordinary front-lit synthetic cels and
fixed endpoint transforms. A declared sensitivity envelope for lamp geometry and
color temperature, carrier count/spacing, aperture/focus, and modeled lens flare
will show which missing measurements materially affect the photographed result.
It also gives future acquisitions a ranked target list. This is specified in
`p15-01-rostrum-operational-envelope.md`.

Historical-stock selection, palette fitting and a general "1990s anime" look
remain downstream. They may use documented operations and human reference
comparison as hypotheses, but cannot convert any deferred row above into a
physical calibration claim.

## Acceptance

- [x] Each gap has a named acquisition method, public proxy with bounded claim,
      or explicit deferral.
- [x] No synthetic or generative artifact is promoted to physical ground truth.
- [x] The decision identifies which calibration claims and later artistic tasks
      remain blocked by each deferral.

## Non-goals

No equipment purchase or historical-look preset in this card.

## References and implementation boundaries

- `docs/CALIBRATION_AUDIT.md` is the controlling evidence ledger.
- `docs/tasks/p14-04-operational-ei-crosscheck.md` owns the model-only T-stop
  diagnostic and SI exposure result.
- `docs/tasks/p14-05-printer-lad-decomposition.md` owns the distinction between
  K75P visual density, the internal neutral proxy, Status A and APD.
- `docs/REFERENCES.md` records the Kodak 5219, H-61B, 2383, K75P, CTA,
  animation-material and camera-operation sources, including their limitations.
- `src/celcam/materials/cel.py` provides the measured-data ingestion boundary and
  deliberately refuses unsupported nonzero carrier roughness.
- `src/celcam/film/scan.py` keeps the K75P-projector and ideal-D65 endpoints
  separate; neither is a characterized scanner/display model.
