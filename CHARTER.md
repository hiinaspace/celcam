<!--
Seeded from the owner's private tracker note on 2026-08-11.
That note is the live tracker (State / Next / Log); this file owns enduring scope,
phase gates, and medium-term direction. Do not record session progress here.

This document was initially AI-written rather than a record of the author's fixed
choices. Refine it as evidence and project goals improve (S, 2026-08-12).
Git history and task cards retain the rationale; the phase *gates* are the real
commitments, not obsolete prose or an append-only amendment trail.

This licence covers judgement, not rigour: the tolerance rule in CLAUDE.md is not
charter prose and is not up for refinement.
-->


# cel-camera-sim — physically modeled cel-animation photography

## State

Initial research charter for a virtual cel-animation photography stack whose
interesting boundary is **optical image formation**, not reproducing the manual
workflow of a physical animation stand. The target is a renderer where changes to
lens prescription, aperture, coatings, focus, diffusion, exposure, film stock,
processing, backlighting, cel spacing/materials, etc. alter the image for the
same physical reasons they would in an analog camera rather than through a
collection of independent post-processing effects.

The scene itself can remain deliberately simple: mostly textured cel/background
planes plus finite separations, lights, occasional diffusion sheets and simple
participating/transparent materials. The computational and research effort should
be concentrated on **spectral light transport through the scene, compound lens,
and photographic film**.

Current preferred substrate is **Mitsuba 3** rather than Blender/Cycles. Blender
may remain useful later as an authoring/timeline frontend, but Mitsuba offers a
cleaner research surface for spectral and polarization-aware rendering,
Python/custom plugins, differentiable inverse rendering, arbitrary sensor
spectral response functions, and custom sensor/film implementations.

### Charter

Build a small, reproducible renderer for traditional-cel-style scenes that can
trace the forward photographic pipeline:

```text
artwork / scene
    ↓
spectral cel/material/light transport
    ↓
compound lens + aperture + coatings
    ↓
film-plane spectral irradiance
    ↓
film emulsion exposure + spatial scattering / halation
    ↓
negative development / spectral dye density
    ↓
optional optical print exposure + positive stock
    ↓
scanner/projector/display transform
```

The project is explicitly **not** initially about simulating hand painting,
paint mixing/rheology, pegboard labor, or animation-stand ergonomics. Upstream
artwork may begin as ordinary RGB/RGBA images and be lifted to spectral
reflectance/transmission using a documented approximation. Optional auxiliary
maps such as paint thickness, normals, roughness, or material IDs may be supplied
later where they materially affect transport.

### Design principles

- **Forward model first.** Prefer parameters with physical meaning over
  look-oriented controls such as generic `bloom`, `CA`, or `film grain` sliders.
- **Decomposable verification.** Every major subsystem should have isolated
  analytical or reference-render tests before integration.
- **Keep scene complexity bounded.** Do not build another general-purpose DCC or
  path tracer; use Mitsuba for general transport and spend custom work on the
  camera/film boundary.
- **Spectral internally, display-referred only at the end.** Preserve absolute or
  calibrated scene-linear/spectral exposure through lens and film simulation so
  highlights retain the energy needed to generate realistic flare and halation.
- **Separate expensive stages where possible.** Scene transport, lens transport,
  and film response should have explicit interfaces so lens/stock/process changes
  do not unnecessarily invalidate unrelated work.
- **Reference real data.** Prefer published lens prescriptions, Kodak/Fuji/etc.
  sensitometric and spectral-response data, measured material spectra, and
  literature models over hand-tuned imitation.
- **Automation-friendly.** Maintain deterministic fixtures, numeric error metrics,
  image-difference baselines, and small independently testable modules so coding
  agents can make progress and detect regressions without relying only on human
  aesthetic review.

## Proposed architecture

### 1. Scene transport

Use Mitsuba's existing spectral path tracing for the simple animation scene.
Likely scene primitives:

- textured planes for background and cel artwork;
- dielectric / rough-dielectric transparent carriers;
- diffuse or rough-plastic paint surfaces for the first implementation;
- optional thin participating-medium paint layers when backlit transmission is
  important;
- finite area / spectral emitters for animation-stand lighting and backlights;
- dielectric + participating-medium slabs for diffusion sheets;
- explicit layer spacing so cel shadows and inter-layer reflections emerge from
  the transport rather than from compositor effects.

Do **not** initially attempt microscopic pigment simulation. Start from RGB/RGBA
artwork plus a deterministic RGB→spectral reconstruction, then optionally add
material IDs / measured reflectance curves / thickness or normal maps. A later
branch can use Kubelka–Munk or fitted absorption/scattering coefficients as a
material-authoring representation without making paint application part of the
renderer.

### 2. Lens transport

Implement a custom compound-lens sensor/camera from real optical prescriptions.
The reference baseline is the realistic-camera lineage from Kolb, Mitchell &
Hanrahan and PBRT, extended beyond ordinary refractive image formation to retain
wavelength-dependent Fresnel throughput and low-probability internal-reflection
paths responsible for ghost flare.

Desired parameters / effects include:

- spherical/aspheric lens element geometry and spacing;
- wavelength-dependent refractive index / dispersion;
- aperture geometry and f-stop;
- focus and breathing;
- vignetting and mechanical occlusion;
- spherical/comatic/astigmatic aberrations and field curvature;
- lateral/longitudinal chromatic aberration;
- Fresnel transmission and AR coating behavior;
- internal-reflection ghost paths and flare;
- optional diffraction / starburst around the stop;
- optional diffusion/filter elements ahead of or inside the lens stack.

Initial correctness is more important than speed. Once brute-force lens tracing
is trusted, investigate polynomial optics or the 2026 Precomputed Lens Transport
Maps approach for acceleration while retaining Fresnel intensity and flare.

### 3. Film-plane / emulsion transport

Treat film as more than a terminal RGB sensor. The lens should produce spectral
irradiance / exposure at the film plane. Film then converts that energy into
latent exposures for individual emulsion layers through measured spectral
sensitivity curves.

A first implementation can use wavelength-dependent spatial kernels for
in-emulsion/base scattering and halation **before** nonlinear sensitometric
response. Later work can replace those kernels with an optical film-stack model
if useful.

For layer `i`, the conceptual quantity is roughly:

```text
H_i(x) = integral_t integral_lambda E(x, lambda, t) S_i(lambda) dλ dt
```

followed by measured/fitted H-D response, inter-layer/coupler corrections, and
spectral dye-density reconstruction.

### 4. Negative / print / scan chain

Start with one well-characterized negative stock. Then add an optional virtual
optical printer so the developed negative becomes a spectral filter illuminated
onto print stock. This is important because the characteristic final "film
look" is partly the interaction of negative and print materials rather than a
single response curve.

A useful second milestone is therefore:

```text
scene → lens → Kodak negative → printer light → Kodak print stock → scan
```

rather than trying to perfect many film stocks early.

### 5. Authoring / timeline boundary

Keep authoring outside the research core initially. Define a small scene format or
Python builder for:

- image sequence / held-cel timing;
- layer transforms and Z separation;
- camera/lens parameters;
- lighting / backlighting / diffusion configuration;
- exposure and film-stock/process selection.

If the optical core becomes useful, add Blender export/integration later instead
of coupling early research to Blender internals.

## Implementation sequence

### Phases 0–1 — reproducible spectral cel scene (complete)

The pinned environment, experiment manifest, deterministic numeric fixture
harness, spectral artwork/material/light transport, separated cel layers,
backlighting, and physical diffusion are implemented. Detailed decisions and
validation strength live in `docs/tasks/p1-*.md`.

### Phase 2 — reference compound lens, direct paths only

- [x] Port/adapt a known PBRT-compatible lens prescription.
- [x] Trace rays explicitly through each element with spectral dispersion.
- [x] Validate paraxial focal length / focus location against prescription.
- [x] Validate distortion, vignetting, DOF and CA against **closed-form paraxial
      optics** for the same prescription. (Amended 2026-08-12 — see
      `docs/tasks/DEFERRED.md`. Originally "against PBRT or another trusted
      implementation"; building PBRT here is a detour, and matching another
      renderer only proves the two agree, possibly for shared wrong reasons.
      Cross-renderer comparison stays welcome as corroboration, not as the gate.)
- [x] Add aperture-shape tests and off-axis point-source fixtures.

**Gate:** image formation without ghost reflections matches closed-form paraxial
predictions for the prescription, within measured tolerances.

### Phase 3 — stray light / flare

- [x] Retain Fresnel reflection branches at lens interfaces.
- [x] Enumerate/sample low-order ghost paths and validate their geometry.
- [x] Add wavelength-dependent coatings or simplified coating parameters.
- [x] Build point-source fixtures at several field angles and exposures.
- [x] Compare brute-force results against published lens-flare examples or
      reference implementations.
- [x] Evaluate Precomputed Lens Transport Maps as an acceleration backend only
      after brute-force reference behavior is stable.

**Gate:** changing coatings/aperture/lens prescription moves and changes ghosts
without any image-space flare primitive.

### Phase 4 — negative stock

- [x] Ingest one stock's published spectral sensitivities and sensitometric
      curves (initial candidate: Kodak VISION3 500T 5219/7219).
- [x] Produce per-layer exposure from film-plane spectral irradiance.
- [x] Implement H-D response and reconstruct developed spectral density.
- [x] Add first-order wavelength/channel-dependent halation/scatter before
      nonlinear development.
- [x] Port or independently implement a stochastic grain model with physical
      grain scale rather than overlay noise.
- [x] Cross-check behavior against spektrafilm for matched input exposures where
      feasible.

**Gate:** exposure changes produce believable coupled changes to density,
color, grain and halation from the physical pipeline, not independent post FX.

### Phase 5 — print stock and complete photographic chain

- [x] Treat developed negative as spectral transmittance.
- [x] Add configurable printer/enlarger SPD and exposure.
- [x] Implement one print stock (candidate: Kodak 2383).
- [x] Add scan/display model with explicit endpoint assumptions.
- [x] Compare negative-only versus negative→print rendering and verify expected
      characteristic-curve/color changes.

**Gate:** a single scene can be rerun through different lenses, exposure choices,
negative/print processes, and lighting while preserving a coherent radiometric
forward model.

### Phase 6 — calibration and material refinement

- [x] Add measured or fitted cel-carrier IOR/roughness/absorption.
- [ ] Add measured/fitted cel-paint spectral reflectance/transmission profiles.
- [x] Investigate inverse-render fitting of material/medium parameters with
      Mitsuba differentiable rendering.
- [ ] Add historically interesting diffusion filters / camera-stand materials.
- [ ] Add Blender/DCC interchange only if the core renderer is already useful.

The software foundation is complete: real-gauge carriers avoid Mitsuba's ray
epsilon through an analytic paired-interface model, spectral paint measurements
have an explicit ingestion boundary, and direct analytic fitting is preferred
over differentiable inversion until calibrated image data exists. Stock-specific
paint spectra and carrier haze remain empirical calibration work.

### Phase 7 — standardized rostrum-camera suite

- [x] Define one reusable, license-clean target with color/neutral patches, fine
      linework, transparent apertures, overlapping cel depths, point sources,
      effects mattes, and registration marks.
- [x] Define parameter sweeps and metrics for exposure, edge spread, bloom/halo
      profiles, ghost energy/position, spectral shifts, and layer interaction.
- [x] Separate analytic assertions from perceptual/reference comparisons in the
      manifest and reports.
- [x] Produce a compact contact sheet demonstrating which physical subsystem
      changes each result.

**Gate:** one command renders a human-readable camera chart and machine-readable
metrics across the scene, lens, negative, print, and display boundaries without
claiming a particular production aesthetic.

### Phase 8 — transmitted-light reference shot

- [x] Implement the documented analog pass structure: ordinary reflected-light
      exposure, sharp backlit matte exposure, and optional diffused/defocused
      backlight exposure with independent filter and exposure controls.
- [x] Build a static “dangerous light” exposure ladder over aperture size,
      backlight intensity, diffusion, color, lens, and film/print variants.
- [x] Attribute core spread and color changes to the responsible stage rather
      than fitting one aggregate image-space glow.
- [ ] Compare against a legally usable, provenance-recorded historical frame or
      published technique example; keep aesthetic scoring separate from physics
      gates.

The synthetic operation and human review pass. Phase 10 subsequently replaced
the provisional print endpoint with LAD-timed TH-KG3 printing and explicit K75P
and D65 endpoints. Historical comparison remains useful corroboration.

**Gate:** high-energy light passes through the same optical and photographic
pipeline as the artwork, and controlled sweeps explain the resulting saturation,
bloom, halation, grain, and print response.

### Phase 9 — temporal and historical extensions

- [x] Reconstruct shimmering-water transmitted light using an effects matte plus
      moving/rotating textured material, testing pinhole, foil, acrylic, and wave-
      glass hypotheses only where sources justify them.
- [ ] Add temporal metrics for sparkle lifetime, density, velocity, motion blur,
      and frame-to-frame correlation; reserve perceptual quality for human review.
- [ ] Add one off-axis flare chart and, if provenance permits, a matched original-
      material/final-frame comparison.
- [ ] Use image-generation or vision models only to propose hypotheses, create
      license-clean artwork, or triage comparisons—not as physical ground truth
      or a direct inverse-rendering target.

**Gate:** at least one temporal camera effect and one documented historical shot
demonstrate added value beyond static film texture or generic cel-style artwork.

### Phases 10–12 — calibrated endpoint and integrated GPU still

- [x] Calibrate the 500T→2383 printer path and name the projector/scan endpoints.
- [x] Isolate direct defocus, aperture shape, a named ghost, halation, and literal
      focused/defocused re-exposure through the compound lens.
- [x] Integrate those mechanisms into a 1024-square dangerous-light still with
      four-seed GPU convergence, profile-midscale metering, lossless stage plates,
      and separate clean/grained final prints.

**Gate:** the integrated review still passes through the compound lens and full
photographic chain, selects sampling from measured convergence, and keeps its
chosen S2–S4 ghost explicitly separate from any claim of complete flare.

## Testing / validation plan

Keep fixtures small enough for frequent autonomous execution. Prefer synthetic
scenes with known expectations before subjective image comparisons.

### Geometry / radiometry

- Empty lens / pinhole limit agrees with analytic projection.
- Inverse-square exposure and cosine falloff tests.
- Energy conservation at dielectric interfaces within tolerance.
- White/gray spectral targets under known illuminants produce expected sensor
  layer exposures.

### Lens

- On-axis point source: PSF symmetry and focus sweep.
- Off-axis grid: distortion field against reference implementation.
- Monochromatic wavelength sweep: longitudinal/lateral CA and focus movement.
- Aperture sweep: exposure scales with pupil area and DOF changes consistently.
- Mechanical vignetting sweep across field angle.
- Single-interface Fresnel reflection test before multi-element ghosts.
- Known two-interface ghost geometry before full-lens flare.
- Coating parameter sweep with monotonic reflected-energy expectation.

### Scene materials

- Bare cel transmission/reflection at angle against Fresnel equations.
- Layer spacing sweep produces predictable shadow softness/offset.
- Diffuser position/thickness sweep changes illumination spread physically.
- Backlit paint thickness sweep changes transmitted spectral energy monotonically.

### Film

- Published sensitometric curve reconstruction at calibration wavelengths.
- Exposure-bracket sweep across toe / straight-line / shoulder.
- Spectral monochromator test to verify layer sensitivities.
- Halation impulse test: energy stays coupled to source exposure and occurs before
  development response.
- Grain remains approximately fixed in physical scale when output resolution
  changes.
- Round-trip comparisons with spektrafilm for isolated stock stages.

### Integrated photographic fixtures

Maintain the Phase 7 rostrum target as the shared camera test chart containing:

- grayscale and spectral/color patches;
- fine line/resolution targets;
- bright point lights near center and edge;
- hard cel edges at several depths;
- translucent/backlit painted regions;
- diffuser/no-diffuser variants;
- extreme overexposure target.

Render the exact fixture across lens, aperture, focus, exposure, backlight, and
film/print presets. Analytic and monotonic checks remain release gates; historical
frame comparison and human evaluation are separately labelled evidence. This is
both the regression suite and the human-readable demonstration of why the
physical model matters.

## Open threads

- Best scene↔camera interface. A full cached 5D/6D spectral light field at the
  entrance pupil is conceptually clean but potentially enormous; lazy scene-ray
  evaluation or adaptive caching may be a better implementation.
- Whether polarization materially affects the target images enough to justify
  carrying it through lens coatings early. Mitsuba already makes it available,
  so defer until a concrete fixture demonstrates value.
- Historical material data for acetate/cellulose acetate/polyester animation
  cels and cel-vinyl/acrylic paints. Direct spectral measurement is preferred;
  inverse fitting needs calibrated multi-angle data before it adds information.
- Film reciprocity failure and time-dependent exposure are likely unnecessary for
  normal animation-camera exposures but could become interesting for special
  multi-pass effects.
- How to obtain legally usable, provenance-matched source cels/effects mattes,
  backgrounds, and final film frames for historical reconstruction.
- Which temporal metrics best predict human judgments of transmitted-light water
  shimmer without turning current video-language models into an unreliable gate.

## References / prior art

### Rendering / framework

- Mitsuba 3 — spectral/polarized differentiable renderer and plugin framework:
  https://mitsuba-renderer.org/
- Mitsuba sensors / spectral response functions:
  https://mitsuba.readthedocs.io/en/latest/src/generated/plugins_sensors.html
- PBRT, realistic cameras / camera and film chapters:
  https://pbr-book.org/
- Kolb, Mitchell, Hanrahan (1995), *A Realistic Camera Model for Computer
  Graphics*:
  https://graphics.stanford.edu/papers/camera/

### Lens transport / flare

- Steinert et al. (2011), *General Spectral Camera Lens Simulation*.
- Hullin et al. (2011), *Physically-Based Real-Time Lens Flare Rendering*:
  https://light.informatik.uni-bonn.de/physically-based-real-time-lens-flare-rendering/
- Hullin, Hanika, Heidrich (2012), *Polynomial Optics*:
  https://www.cs.ubc.ca/labs/imager/tr/2012/PolynomialOptics/
- Hanika & Dachsbacher (2014), *Efficient Monte Carlo Rendering with Realistic
  Lenses*.
- Chen et al. (2026), *Precomputed Lens Transport Maps* — wavelength-aware lens
  maps carrying Fresnel intensity/occlusion and supporting flare:
  https://arxiv.org/abs/2605.04017
- Realflare — open experimental physically based lens-flare renderer:
  https://github.com/beatreichenbach/realflare

### Film / emulsion

- spektrafilm — GPLv3 open spectral negative/print/scan simulation grounded in
  manufacturer data; important reference implementation:
  https://github.com/andreavolpato/spektrafilm
- Spectral Film LUT — open spectral film-stock data/model reference:
  https://github.com/JanLohse/spectral_film_lut
- Filmulator — open development-process-inspired image model:
  https://github.com/CarVac/filmulator-gui
- Newson et al. / IPOL, *A Stochastic Film Grain Model for
  Resolution-Independent Rendering* / *Realistic Film Grain Rendering*:
  https://www.ipol.im/pub/art/2017/192/
- Geigel & Musgrave, *A Model for Simulating the Photographic Development Process
  on Digital Images*.
- Kodak motion-picture technical publications, especially VISION3 negative stocks
  and 2383 print film; use published sensitometric curves, spectral sensitivity,
  spectral dye-density and granularity data as calibration inputs:
  https://www.kodak.com/en/motion/page/technical-information/

### Paint / material modeling (later/reference)

- Kubelka–Munk pigment absorption/scattering models as a possible spectral
  material-authoring representation; no need to simulate wet painting initially.
- Mitsuba dielectric / rough dielectric / diffuse / rough plastic / media and
  spectral-texture plugins for cel carrier, dry paint, diffusion and backlighting.
- Mitsuba differentiable/inverse rendering for fitting unknown material parameters
  from calibrated sample photographs.
