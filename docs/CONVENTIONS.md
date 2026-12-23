# Conventions

The charter requires recording every fixture's physical units and coordinate
conventions *as they are created*. This is that record. Anything here that was
**measured rather than assumed** says so — several of these were wrong on the
first attempt, and the wrong version looked plausible.

Read this before writing a fixture, a scene, or anything that touches the film.

---

## Units

| quantity | unit | where |
|---|---|---|
| scene length | metres | everywhere except lens prescriptions |
| lens prescription length | millimetres | converted at the boundary by `units.mm()` |
| wavelength | nanometres | matches Mitsuba's spectral variants |
| spectral radiance | W·m⁻²·sr⁻¹·nm⁻¹ | carried at absolute scale to the film plane |
| band value on film | radiance·nm | see *Spectral bands* below |

No fixture may hardcode a conversion factor. `src/celcam/units.py` is the single
conversion point.

Absolute scale is preserved end to end. Nothing normalises to "1.0 = white"
before the film stage, because halation, flare and highlight rolloff all depend
on real energy surviving that far.

> **Metres is not a free choice, and it is not yet a settled one.** Absolute
> radiometry *requires* metres, because Mitsuba's `blackbody` emitter is in
> absolute W·m⁻²·sr⁻¹·nm⁻¹ and assumes it. But a renderer path-length epsilon of
> `~1.49e-4` **scene units** makes sub-millimetre absorbing geometry badly wrong in
> metres — and a real cel is `1.27e-4` m, inside that broken regime (see *Spectral
> transmission* below). Phase 1 geometry is far larger and unaffected. Before
> modelling production cel thickness, read the Phase 6 blocker in
> `docs/tasks/DEFERRED.md`: the two requirements conflict and the resolution is not
> a matter of taste.

## Spectral range

The renderer samples **360–830 nm**. Energy outside that range is silently
invisible. `BandSpec` rejects bands extending past it rather than letting a
sensitivity curve quietly under-report.

### Blackbody emitters (p1-05)

Mitsuba's `blackbody` spectrum is the project's first absolute radiometric
anchor: its output is **W·m⁻²·sr⁻¹·nm⁻¹**, using scene metres. This upgrades the
metres convention from a modelling choice to a requirement whenever a
blackbody is present. The independent reference implementation is
`celcam.spectral.illuminants.planck_radiance`; it uses the same Planck constants
as the pinned Mitsuba source and applies the single `1e-9` per-metre→per-nm
conversion there. No emitter-scale multiplier may be fitted to a render.

The blackbody plugin evaluates to zero outside its configured
`wavelength_min`/`wavelength_max` (defaults 360–830 nm). A film band must still
be legal under `BandSpec` and therefore remain inside 360–830 nm; to test
truncation, use an in-range band that overlaps a narrower configured blackbody
range, such as 450–750 nm against 500–700 nm. Integrate only the overlap when
forming the independent prediction. This is distinct from an out-of-range film
band, which `BandSpec` rejects before rendering.

Reference wavelengths for dispersion (`units.py`): F 486.13, d 587.56, C 656.27 nm.
A glass's nominal `n_d` is quoted at the d line.

---

## Spectral bands — the one to read twice

**Mitsuba's `specfilm` is unnormalised.** A band pixel holds

```
value = ∫ L(λ) · S(λ) dλ          [radiance · nm]
```

not a weighted-average radiance. Measured, not assumed: a unit-radiance
environment through a flat 400–700 nm band reads exactly `300.0`.

This is the right convention for this project, because it is the *spectral* half
of the charter's exposure integral `H_i`: measured emulsion sensitivity curves
drop straight into `S(λ)` at Phase 4 with no renormalisation.

**It is not `H_i` itself, and the difference is two missing integrals.** The
charter's film model is

```
H_i(x) = ∫_t ∫_λ E(x, λ, t) · S_i(λ) dλ dt      [J/m²]
```

over *irradiance* `E` at the film plane. A band pixel holds a **radiance** band
integral — `[W·m⁻²·sr⁻¹]` — so relative to `H_i` it is missing

* integration over the exit-pupil solid angle (the aperture-area and `cos⁴`-type
  factors that make an f-stop change exposure), and
* integration over shutter time.

Every Phase 0 fixture is internally consistent under this convention, so nothing
fails — but an *absolute* exposure claimed today would carry an arbitrary scale
factor. Fixing the scale needs the scene-radiance → film-plane-irradiance →
exposure contract written down, which is a **Phase 2 prerequisite**: the lens is
what supplies the pupil geometry. Until then, treat band values as relative
radiometry and do not calibrate flare or halation against them.

The unnormalised convention also means:

* a band value is **not** comparable to a scene radiance until divided by the
  band's area (`BandSpec.area`, `BandSpec.mean_radiance()`);
* widening a band changes its value under identical illumination.

### Lens-to-film irradiance contract (Phase 2)

The custom lens sensor must estimate the film-plane irradiance integral, not
return an arbitrarily normalized “camera brightness.” For film point `x`, pupil
domain `P(x)`, scene radiance transported through the lens `L`, direction to the
pupil sample `ω`, and exposure time `Δt`, the target before film sensitivity is

```
H(x,λ) = Δt · ∫P(x) L(x,ω,λ) · τ(x,ω,λ) · cosθ / r² dA
```

where `τ` contains lens transmission and vignetting, `θ` is the angle between
the film normal and the pupil ray, and `r` is the film-to-sampled-pupil distance.
An area sample with density `p_A` therefore carries the factor `1/p_A` (equal
to `area(P)` for uniform sampling) through the Monte Carlo weight; equivalent
parameterizations may rearrange the Jacobian but may
not fit or discard it. In the centered paraxial limit this produces the familiar
pupil-area and `cos⁴` exposure behavior. `specfilm` then performs the wavelength
response integral described above.

Phase 2 validation requirements follow directly: doubling shutter time doubles
exposure; changing an unobstructed circular aperture scales on-axis exposure by
diameter squared; and off-axis falloff approaches `cos⁴` in the appropriate
paraxial limit. Until those rendered ratios pass, band values behind a lens are
relative diagnostics and flare/halation may not be calibrated against them.

Dispersive camera rays use one uniformly sampled **hero wavelength** because a
Mitsuba geometric ray has one direction while its spectral packet normally has
four wavelengths. The other three lanes are zeroed and the hero lane is
multiplied by four. Sending all four wavelengths along the hero direction would
be biased. Sparse hero packets also expose float32 film-reduction ordering:
fixed single-thread runs are bit-exact, while multithreaded reruns have shown a
maximum `3.8147e-6` difference at the Phase 2 fixture scale. Lens-render goldens
therefore need representation-level numeric tolerances; analytic optics gates
remain float64 and deterministic.

`f21_spectral_band_convention` guards this. If a future Mitsuba normalises
bands, every radiometric fixture shifts by a constant together — which reads
like an exposure change, not a bug, hence the dedicated fixture.

### Never use RGB `hdrfilm` for radiometry

In a **spectral** variant, `hdrfilm` emits a CIE→sRGB conversion of spectral
radiance, not radiance. A uniform spectrum of value 1.0 renders to roughly 1.22
in the red channel, with no simple closed form. Every analytic fixture uses a
flat `specfilm` band instead. (This cost an hour during Phase 0.)

### Band ordering — two different orders, both real

* The **renderer** emits bands in **declaration order**.
* The **EXR container** stores channels **alphabetically**, so an image read
  back from disk comes out permuted relative to a fresh render.

The permutation keeps each name attached to its own data, so it is harmless —
*provided* comparisons align channels by name. `metrics.compare_images` does.
Positional comparison of a fresh render against a golden would report enormous
errors for two identical images.

Mitsuba also strips band names entirely, writing `ch0..chN`. `FilmSpec.channel_names`
is the only thing that reattaches identity; `celcam.imageio` writes real names.

### Narrow bands converge slowly

Mitsuba importance-samples wavelengths from the **combined** response of all
bands on a film. A narrow band sharing a film with a wide one therefore receives
few samples and converges much more slowly. Measured on a 20 nm band beside a
300 nm band: relative standard deviation 2.3% at 1024 spp, 1.4% at 8192, 0.26%
at 65536, while the wide band sits at 0.01% throughout. Rendered alone, the same
band is exact.

Real emulsion layers are narrow and share a film. **Budget spp accordingly in
Phase 4.**

## Negative stock (Phase 4)

### The film pitch comes from a declared `FilmFormat` (p23-04 R1)

**Current rule.** A film size lives only in `celcam.optics.film_format`.
`NegativePipeline(stock, film_format, ...)` has no pitch argument and no default
format; it derives the pitch per exposure as `gate_width_mm / width * 1000`, and
refuses a render whose height is more than half a pixel off the gate aspect
unless `crop="inscribe"` is declared. `SensorSpec`/`CompoundLensSensor` lost
their silent 35 mm diagonal; pass `FilmFormat.sensor_diagonal_mm(w, h)`.

Period formats: `ACADEMY_35` (21.95 x 16.00 mm), `SUPER_35`, `STANDARD_16`,
`SUPER_16`. Two named non-period formats keep history reproducible bit for
bit: `LEGACY_20MM_DIAGONAL` (the old diagonal-at-render-aspect) and
`LEGACY_10UM_PITCH` (the old literal). Every existing benchmark declares one of
the two; none moved. **The 10 um literal was still live in compound-lens print
paths** that the section below did not list -- `ordinary_rostrum`'s print path,
`dangerous_light_still`'s halation delta, `rostrum_envelope`,
`paint_surface_envelope` -- which shoot a 20 mm film and halate at 10 um. They
now declare `LEGACY_10UM_PITCH` by name; moving them is an owner decision.

**Measured, not asserted:** `celcam calibrate --format F --width W` reports
ruler pitch, MTF50 (cyc/mm), granularity and halo radii (um) in film units, and
`celcam calibrate-compare` fails if two widths of one format disagree: grain, halo
radii and post-negative MTF50 by more than 5%, lens-only MTF at 10/20/30 cyc/mm by
more than 0.02 absolute (MTF50 is ill-conditioned for this lens; frequencies above
Nyquist at either width are skipped). `celcam calibrate --field-width-mm F --f-number N`
measures at a shot's field and stop instead of the legacy 2 m object distance and
wide-open lens. `tests/test_film_calibration.py` shows the old bug failing that check
by ~2x. A defect it found, `apply_halation` point-sampling its Gaussian kernels
(film-stage MTF50 +13% at Academy 1024), is fixed: tap weights are erf differences over
the pixel footprint, and synthetic-edge film-stage MTF50 is now 16.5 / 16.7 / 16.8
cyc/mm at Academy 1024 / 2048 / 4096 (analytic 17.0). **Known limit:** the lens-only
fixed-frequency check is itself pixel-limited near Nyquist: Academy 1024 vs 2048
differs by 0.056 at 20 cyc/mm (0.43 cyc/px at 1024) although 2048 vs 3072 agrees to 0.011.

The rest of this section is the history that motivated it.

### History: `pixel_size_um` was the film pitch, and it was wrong everywhere

`NegativePipeline.pixel_size_um` meant **micrometres of physical film per
rendered pixel**. It is the only thing that converts `HalationSpec`'s micron
scatter and halation radii into pixels (`scatter_core_um / pixel_size_um`), and
the only thing that sets particle count per pixel in `apply_grain`, where
`n_particles = pixel_size_um**2 / (particle_area_um2 * scale)`. Nothing else in
the film chain knows how big a pixel is.

**Every benchmark hardcodes `pixel_size_um=10.0`, and none derives it from the
film.** It entered in the Phase 7 rostrum commit as a literal and was copied
outward. The correct value follows from the sensor: `film_height_m =
film_diagonal / sqrt(1 + aspect^2)`, `film_width_m = aspect * film_height_m`
(`celcam/optics/sensor.py`), so the pitch is `film_width_m / width`. For the p22
clip — 20 mm diagonal, 512x384 — that is **31.25 um/px**, and for the 512x512
`ordinary_rostrum` chart at the same diagonal it is 27.6 um/px.

Two measured consequences, at 512x384:

- **Halation is 3.1x too wide.** A declared 50 um sigma renders as 5 px, which
  at the true pitch is 156 um of film. Silhouette edges are visibly softer and
  small elements lose definition.
- **Grain is 3.1x too strong**, since amplitude goes as `1/sqrt(N)` and `N` goes
  as pitch squared: 11.61 against 4.14 code values RMS on the p22 frame.

It also breaks the resolution independence `apply_grain`'s docstring claims.
With a constant 10 um, halving the render resolution halves the modelled film
rather than resampling a fixed negative, so a fixture at 96 px and its
standalone benchmark at 512 px are shooting different formats.

**Derived since, in `celcam.optics.film_plane`,** for every benchmark that
images through a compound lens and therefore has a film diagonal to derive from:
the p22 pair, `dangerous_light_still`, `highlight_optics`, `ordinary_rostrum`
and the whole shimmer family. It is still hardcoded in benchmarks with an
**orthographic** sensor (`dangerous_light`, `water_shimmer`), and there the 10 um
is not wrong so much as undeclared -- an orthographic sensor has no lens and so
no derivable film size, which makes the pitch a genuine declaration. Those want
a stated format rather than a derivation.

**Halation is sub-pixel at these resolutions, which is the larger consequence.**
At the shimmer family's 256 px on a 14.1 mm frame the pitch is 55.2 um/px, so
`HalationSpec`'s 50 um sigma is 0.91 px. Measured on a point impulse: the centre
pixel keeps **99.94%** of its row and **0.013%** lands beyond one pixel, against
85.4% and 2.6% at the old 10 um -- a 200x difference in the energy that forms a
visible halo. p22 at 512x384 is 31.25 um/px and 1.6 px sigma, better but still
close to the grid. A benchmark that wants to *judge* halation has to render
finer than this or say plainly that it is not judging it.

No numeric tolerance depends on this: every gated fixture that constructs a
`NegativePipeline` passes `halation=None, grain=None`, and the fixtures that do
exercise halation assert booleans out of the demo benchmarks. So the exposure is
demo appearance, not the harness — but the accepted p20/p21/p22 halation looks
were all judged at the wrong pitch, and re-deriving it would change them.
**Decided (p23-04): derive the pitch from one declared film format.** Two
findings closed this.

*The duplication is the defect.* `FILM_DIAGONAL_MM = 20.0` is copy-pasted into
six benchmark modules, so a constant that must be globally consistent can
silently disagree between benchmarks. One declared format, with no way to build
a film plane without it, is the fix.

*20 mm is the wrong format for the stock we bundle.* The profile is **5219**,
which is Kodak's 35 mm catalogue number for VISION3 500T; 7219 is the 16 mm
version of the same emulsion. The calibration itself is format-independent --
H-D curves, spectral sensitivities and dye densities are per-unit-area emulsion
properties -- so moving to Super 35 (24.89 x 18.66 mm, 31.11 mm diagonal) needs
no new calibration and is *more* faithful to the bundled data. What format
changes is how much film area the image covers, and therefore the size of grain
and halation relative to the frame.

Note the interaction with resolution, which runs opposite to intuition: a larger
format at fixed render resolution gives a **coarser** pitch. 2048x1536 is
7.81 um/px at 20 mm but only 12.15 um/px at Super 35, so the format change makes
halation harder to resolve, not easier, and the two decisions have to be taken
together.

Measured against real scanning, for calibration of judgement: a 2K scan of
Super 35 is ~12.2 um/px and a 4K scan ~6.1 um/px. The p22 sweeps at 31.25 um/px
were therefore rendered *below* 2K scan resolution, which is the plainest
statement of why halation was invisible there.

### Grain realisation, dye clouds and the print MTF (rostrum sprint R6)

**Grain is a common-random-number draw.** `NegativePipeline` calls
`apply_grain(..., seed=)`: a fixed standard-normal field per (seed, layer, absolute pixel
position) -- a counter-based hash, so it depends on neither the image shape nor the stream
order -- mapped through the local particle-count distribution. The developed count is
Poisson(`n p / s`) (binomial thinning of a Poisson count is exactly Poisson); a fixed
uniform cannot invert a discrete law continuously, so the count is replaced by its
second-order Cornish-Fisher expansion `lam + sqrt(lam) z + (z^2 - 1)/6`, floored at 0.
Mean density is unchanged; Selwyn granularity at D = 1 is 11.7 / 10.7 / 18.4 x 1000
(R1: 11.7 / 10.7 / 18.3; the legacy rng path agrees to 0.5 %). Swapping a film
parameter now changes the grain only through its local mean and variance: the flat-region
high-pass correlation between two scatter profiles is 0.99 (it was 0.07-0.27 at R5 --
that A/B was grain-confounded). The legacy `rng=` path remains for old callers.

**Declared dye clouds.** `GrainSpec.structure` is `"white"` (default) or `"dye_cloud"`:
the CRN field is convolved with a pixel-integrated Gaussian of FWHM
`dye_cloud_um = (8, 8, 11) um` (taps sum to 1). **These sizes are a prior**, not a
measurement: neither this repo nor the 5219 datasheet carries a dye-cloud figure, and
typical colour-negative dye clouds are of order 5-15 um. Unit tap sum leaves the
zero-frequency noise power, which Selwyn's law and Kodak's 48 um granularity scale with,
exactly unchanged; the per-pixel variance falls by `(sum k^2)^2`. Measure cloud grain with
`Granularity.selwyn_acf_x1000` (Selwyn's law with the summed autocorrelation): the
per-pixel `selwyn_x1000` and the discretised 48 um disc (`aperture_x1000`) both read lower
for correlated grain (aperture: -7 % red/green and -10 % blue at 5 um/px against the white field).

**Print MTF.** `PrintPipeline(print_mtf="kodak_2383_datasheet", print_path="contact_1to1")`
applies a per-layer Gaussian-mixture kernel, fitted to the digitised page-5 MTF plot of the
2383 datasheet (`probes/digitize_2383_mtf.py`, `probes/fit_2383_mtf.py`), to the print
exposure before print development, at the negative's pitch (a 1:1 contact print has the
same film-plane pitch; a projection printer's lens and magnification are not modelled).
Default `none`. The plotted curves end near 80 cyc/mm and the trace stops at 68; below
~7 cyc/mm the three layers are one drawn line. **Limit:** the discrete kernels are
pixel-footprint integrated, so a narrow component (here the 2 um core) is under-applied at
coarse pitch: at Academy 2048 px (10.7 um/px) the red print MTF at 30 cyc/mm is 0.81 as
applied against 0.76 analytic. Both are recorded in `runs/sprint/r6/measurements.json`.

**R7 (2026-10-20): `celcam shot` defaults are dye_cloud grain, CRN, 2383 datasheet print MTF**,
chosen by the owner after packet v2 (Q7 dye-cloud looks better; Q8 datasheet vs old film MTF
imperceptible); legacy benchmarks unchanged. They are the `[film]` fields `grain_structure`
and `print_mtf` of the shot spec (`dye_cloud`, `kodak_2383_datasheet`), wired through
`run_shot` and `refilm`, and recorded under `film_chain` in `metrics.json`. The
`GrainSpec` / `PrintPipeline` library defaults (`white`, `none`) are not changed, so
`celcam validate`, rostrum and dangerous-light numbers are identical. Grain was already CRN in
`NegativePipeline`; nothing further to switch.

**Graded T-light masks (2026-12-23).** `coverage = "transmission"` on a `[[t_passes]]` reads the
mask byte / 255 as linear transmission instead of requiring 0 or 255. Exposure is linear in the
mask, so a binary mask averaged over the positions it takes while the shutter is open gives the
streak of a move during exposure in one pass. The averaging is the artwork's job.

**Frame-relative T-light softening (R7, 2026-10-20).** `defocus_mm` and the diffusion
sheet's Beckmann `alpha` are film-plane/angle quantities: one setting blurs 16 mm (gate
10.26 mm) about twice as much, relative to the frame, as Academy (21.95 mm). A `[[t_passes]]`
entry may instead declare `defocus_frame` (geometric blur-circle **diameter** / gate width)
and, in `[t_passes.diffusion]`, `spread_frame` (per-axis RMS radius sigma of the sheet's
point spread on the film / gate width); each is mutually exclusive with its absolute form.
`celcam.shot.tframe` resolves them with the actual lens: `Delta = frac * W / (D_xp / z_xp)`
(paraxial exit pupil of the stop through the rear group, to the film) and
`alpha = frac * W / (F * v * (n - 1) * (u - d) / u)`. **Measured (`probes/r7_frame_relative.py`,
512 px, 256 spp):** defocus blur circle measured/predicted 1.01-1.13 (the excess is
residual lens blur, largest at the smallest offset); sheet sigma measured/analytic
1.32-1.38 on both formats and three alphas, linear and format-independent, so the analytic
small-angle model is replaced by a measured constant `F = SHEET_SIGMA_FACTOR = 1.354`
(mean of six; cause not established). Resolved absolute values are rounded to 1 nm /
1e-9 alpha so a frame fraction written to ~8 digits reproduces the old absolute scene
(and its plate-cache hash). `run_shot` records declared and resolved values per pass
(`resolved_defocus_mm`, `resolved_blur_diameter_um`, `resolved_diffusion_alpha`,
`predicted_sheet_sigma_um`, `gate_width_mm`). `shots/night_street.toml` now declares the
Academy-equivalent fractions of its former mm values. Not modelled: aberration and
vignetting of the blur circle, and the sheet's non-Gaussian tails.

**Plate cache, exposure sweeps, lens-front hook (R7).** The plate cache key used to be the
scene's `content_hash()`, which includes the paths of the derived PNGs in
`<out_dir>/work/assets`, so the same scene in another output directory never hit. The key
is now `plates.plate_cache_key`: the `work` prefix replaced by a sentinel and the bytes of
every referenced work asset hashed in. `celcam shot --cache-dir D` (a run argument) reads
and extends `D` instead of `<out>/work/cache`; if the new-style name is absent it also tries
the pre-R7 name as if the scene had lived in `D/..` (so the R3 hero caches, written to
`<abs>/runs/sprint/r3/<fmt>/work/cache`, are reusable; hits are listed in
`exposure.cache_hits` of `metrics.json`, `legacy:` prefix for old names). `celcam refilm
<shot_dir> --out D [--pass-scale NAME=V]... [--sweep NAME=V1,V2,...]` re-develops from the
stored `negative_exposure_<pass>.exr` plates: the pass list comes from the shot's
`metrics.json`, the total is always recomputed as the sum of linear per-pass plates after the
optional lens-front filters, and the scale of a pass multiplies that plate only (scale 2 is
the plate doubled, exactly). Each sweep value writes `<NAME>_x<V>/` with a print and a
`metrics.json` whose `effective_exposure_ratio` is declared ratio x scale. Stored plates are
unfiltered and unscaled. `shot/plates.py` defines the `PlateFilter` hook (`(plate, pitch_um,
geometry) -> plate`, registered per pass name or `"*"`), used by `run_shot` and `refilm`; no
filter is implemented there.

**Front filters in shots (R7, 2026-10-20).** `[lens] front_filters = [...]` puts fog and
cross-screen declarations (`celcam.optics.front_filter`) on the lens for every exposure;
`[[t_passes]] front_filters` adds filters for that T-light pass only (lens-level first).
`celcam.shot.front` applies them per plate to the linear exposure before summation, in
`run_shot` and `refilm`, with geometry from the shot (`v`, `u`, entrance pupil `D = EFL/N`)
and spectral weights = layer sensitivity x blackbody (stand lamps for the main plate; the
pass's lamp temperature x its gel for a T pass), 20 nm steps over 380-720 nm. Stored plates
stay unfiltered; an empty list is bit-identical to no filters. `metrics.json`
(`exposure.front_filters`) records, per filtered plate, the declarations, geometry, weights
label and per-filter kernel shape, per-layer kernel sum and the filter's own energy
accounting. `celcam refilm` takes `--fog N`, repeatable `--cross
4pt:pitch_mm=2,groove_um=50,passes=a+b` and `--no-front-filters` as overrides. Dumped
specs validate again: the exclusivity of `defocus_mm`/`defocus_frame` and `alpha`/
`spread_frame` treats the default value (0.0, 0.03) as "unset".

**T-light sparkles (R7).** A cross screen only shows on a point highlight far above its
surroundings; every T-light source in `night_street` is extended, so there it is physically
right and invisible. `shots/night_street_sparkles.toml` (derived by `probes/r7_sparkles_spec.py`:
neon at s = 0.5 plus one pass) adds `sparkles`: eight 0.15 %-of-width pinholes (lamp bulb,
three scooter chrome glints, four sky; `assets/shots/night_street/make_sparkles.py`) in a
black card, pale gel, `exposure_ratio` 8000. At 400 the stars were invisible and at 4000 just
visible (Academy, 1:1); 8000 is declared. A 4-point 15 um-groove screen is clearly visible on
Academy and barely on 16 mm: the same physical star spans twice as many 16 mm pixels, so
each carries half the exposure. `run_shot(pass_spp=...)` / a pass's own spp lets the
sparkles pass render at 1024 spp (nearly all opaque holdout: dark areas are exactly 0)
while the other plates keep their 8192 spp cache entries. `refilm(write_linear_exr=False)`
keeps variant directories to a PNG and a JSON.

### Operational photometric cross-check (p14-04)

Kodak's EI-500 operating row is retained as a scene-lighting condition, not a
fit of the profile exposure axis: 10 footcandles at 24 fps and a 180-degree
shutter is 107.639104 lux and 2.242481 lux-seconds. The conversion uses the NIST
definition `1 fc = 10.7639104167 lux`; photopic integrations use the SI defining
constant `K_cd = 683 lm/W` and the bundled CIE 1931 `ybar` table. For an exactly
flat 18% Lambertian fixture, `L_v = 0.18 E_v / pi`.

The paraxial centered lossless-lens equation is `E_film = pi L_v/(4 N^2)`.
Celcam's sensor integrates its finite circular pupil with `cos(theta)^4`; for
the isolated f/2 fixture that exact disk integral is 16/17 of the paraxial
value. This is a declared renderer convention, not a universal lens constant.
The D-Gauss T-stop diagnostic is derived from its rendered center-field ratio to
the paraxial lossless f/2 result. It characterizes only the current model; it is
not a measured real-lens T-stop and does not alter exposure or printer timing.

The profile sensitivity ordinate remains relative, so operational lux-seconds
cannot yet supply its absolute `logH` zero. The fixture reports both anchors
without averaging or fitting them together.

`FilmStock.bands()` uses the profile's linear `10**log_sensitivity` values
without normalising the three layers. Behind the compound-lens sensor, each
`film_{red,green,blue}` pixel is therefore shutter-integrated film-plane
irradiance weighted by that layer's relative sensitivity. There is no fitted
white balance or automatic exposure at this boundary.

`FilmStock.expose_spectrum()` integrates those sampled sensitivities with
trapezoidal quadrature over wavelength in nanometres; its machine-readable name
is `trapezoid_over_wavelength_nm`. Pinned spektrafilm contracts the same uniform
5 nm samples as an unweighted sum. The two coordinates therefore differ by
approximately the 5 nm sample spacing (with trapezoidal half-weight endpoints).
Current normalized pipelines absorb this scale, but an SI/profile or upstream
parity bridge must apply and report it explicitly.

Development order is fixed:

```
linear layer exposure
  -> wavelength/channel-dependent emulsion scatter + back-reflection
  -> log10 exposure
  -> tabulated H-D curve (relative dye density above D-min)
  -> stochastic developed-particle density
  -> dye spectra + measured base density
```

Halation cannot be applied to density or display RGB: light back-reflects before
development, so its spread must pass through the local nonlinear H-D curve.
Grain is stochastic density, not an image overlay. Its particle count is
`pixel_area_um2 / particle_area_um2`, so variance falls when a larger physical
patch of negative is represented by one output pixel.

The stock wavelength axis is 380–780 nm. Spectral density outside that measured
interval is unknown, not zero. NaNs at a few profile endpoints are preserved;
Phase 5 must restrict printer integration to jointly valid samples rather than
silently inventing endpoint density.

## Optical print and display endpoint (Phase 5)

The developed negative is a transmission filter by definition:

```
T_negative(x, lambda) = 10 ** -D_negative(x, lambda)
H_print_i(x) = exposure_print * integral(
    SPD_printer(lambda) * T_negative(x, lambda) * S_print_i(lambda), lambda)
```

`PrinterLight.relative_spd` contains spectral shape; its separate `exposure`
contains the combined lamp-intensity, geometry, and printing-time scale. The raw
3400 K tungsten factory remains an uncalibrated analytic control. The production
baseline uses 3400 K tungsten through committed Schott KG3 transmittance and
Thorlabs CMY dichroic curves. Kodak CC values alter that spectrum before print
exposure; doubling scalar exposure exactly doubles pre-development layer exposure.

`fit_scalar_visual_density_500t_2383` first holds CMY at zero and varies only
printer exposure until the profile's fixed 500T midscale negative reaches K75P
Y density 1.0. It yields exposure 0.153352 and, before any color correction, an
xy residual `(0.231643, 0.027287)` from clear-projector white. Camera exposure is
not an input to this fit.

`fit_k75p_neutral_proxy_500t_2383` then fixes cyan filtration to zero (removing
the neutral-density degeneracy) and solves scalar exposure plus magenta/yellow
CC values so the same stored negative prints under K75P to one tenth of
clear-projector XYZ. This yields exposure 0.185629 and C/M/Y
0/44.6610/52.1552. The XYZ-neutral constraint is an **internal K75P proxy**: it
is not Status-A/APD densitometry, full LAD conformance, automatic shot grading,
or a claim about one animation laboratory's printer.

The bundled 2383 metadata declares densitometer `status_A` and sensitivity at
1.0 density over minimum. Its Status-A/APD responsivity tables are not bundled,
so celcam reports those declarations but cannot compute three-channel Status-A
residuals. The production filter basis is sampled Thorlabs CMY. Its committed
intermediate values are a celcam regression, not upstream parity. A separate
diagnostic reproduces pinned spektrafilm's default analytic custom-dichroic
basis and `(0, 65, 55)` CC settings under celcam's own quadrature/exposure
conventions; at identical scalar and CC settings its largest print-layer
exposure difference from Thorlabs is 8.83%.

Kodak 2383's tabulated curves increase density with print exposure. The positive
tone order arises physically because a denser camera negative transmits less
printer light; no curve inversion is inserted in software.

The scan/projector endpoints are intentionally minimal:

- transmission viewing, not reflection scanning;
- CIE 1931 2-degree observer under a named D65 scanner or K75P projector SPD;
- Y normalized so zero-density clear film is display white;
- standard D65 XYZ to linear-sRGB matrix;
- optional, explicit Bradford adaptation from K75P white to D65;
- optional IEC sRGB encoding;
- no clipping, gamut mapping, flare, sharpening, tone curve, or creative grade.

A custom viewing SPD is accepted. Adaptation is never silently enabled: an
unadapted K75P result retains projector tint in the D65-referenced sRGB signal.

## Late cel-era material baseline (Phase 6)

The historical target is Japanese cel production from roughly the mid-1980s
through late 1990s. The current carrier prior is 125 µm cellulose triacetate,
`n=1.475`, fitted to 88.5% neutral visible total transmission. Thickness and
chemistry are period-targeted; optical numbers are midpoints of generic clear-CTA
literature ranges, **not a measurement of Fujitac animation stock**. Surface
roughness is explicitly zero pending haze/BRDF data from a surviving cel.

Real-gauge carriers may not be rendered as absorbing volumes in metre-scale
Mitsuba scenes. `RayEpsilon` is larger than a 125 µm cel and corrupts path length.
Use `CelCarrier.bsdf_dict()`: `thindielectric` analytically sums both interfaces,
and a spectral multiplier supplies the exact Beer–Lambert slab absorption. This
preserves metres, absolute blackbody radiance, physical thickness metadata, and
the closed-form total transmission without a ray entering thin geometry.

Paint spectral overrides carry measured/fitted reflectance and transmittance plus
provenance and uncertainty. Opaque front-side rendering uses the supplied
reflectance directly. RGB artwork remains a provisional D65 metamer only when no
material measurement is available. No “representative anime palette” is bundled:
public sources establish opaque vinyl-acetate/water-soluble acrylic paint and
reverse-side application, but do not publish stock/color-specific spectra.

The 2383 profile names K75P as its viewing illuminant. The named projector endpoint
uses Colour's Kinoton 75P distribution; the D65 endpoint remains available as a
separate reproducible scanner/display assumption. Neither includes projector or
scanner optics, flare, or a creative display transform.

---

## RGB → spectral reflectance lift (p1-01)

`celcam.spectral.lift.lift_srgb_reflectance` turns a linear sRGB triple into a
spectral reflectance using Mitsuba's built-in Jakob & Hanika `srgb` model
(`docs/tasks/p1-01-rgb-to-spectral-lift.md` has the full decision record).
Its scope, stated precisely because later phases need to know what they
inherited:

> It is a **provisional, D65-referenced opaque-reflectance prior**. It produces
> a smooth reflectance metamer that reproduces the input linear sRGB *under
> D65* (Mitsuba's table is optimised for D65). Transported under tungsten or a
> coloured emitter it stays energy-bounded and plausible, but it is **one
> metamer, not recovered paint**. Off-D65 colour is therefore not a prediction
> this project is entitled to claim accuracy for.

**Input is linear, not encoded.** The RGB triple this lift consumes is linear
sRGB in `[0, 1]` — the same convention Mitsuba's own `srgb` plugin and
(post-linearisation) `bitmap` texture use internally. An encoded `0.5` and a
linear `0.5` differ by more than 2×; texture loading (the gamma decode) is out
of scope for `p1-01` and belongs to whatever loads cel artwork later.

**Reflectance only — never transmission.** `[0, 1]` output is not a validated
transmittance and carries no thickness dependence; the cel carrier and backlit
paint are a distinct physical quantity, deliberately deferred to `p1-02`.

**Never set `unbounded=true`** on an `srgb` spectrum. Mitsuba throws for input
outside `[0, 1]` unless that flag is given; setting it discards the energy
guarantee the whole approach rests on. `f30_rgb_spectral_lift` asserts the
throw rather than adding a silent clamp in front of it.

**Measured error characteristics**, graded against an independently computed
CIE 1931 / D65 integral (`celcam.spectral.cie`, not any Mitsuba
spectrum-to-RGB conversion — see that module's docstring for why that
independence matters):

* Named swatches (grey, black, near-black, white, the saturated primaries and
  secondaries — colours that sit on an axis or a primary/secondary corner of
  the RGB cube) round-trip to within `1.74e-4` (worst: white). This is float32
  precision in the coefficient table and in Mitsuba's CIE table lookups, not
  quadrature — confirmed flat from 471 to 15041 wavelength samples.
* A dense walk of the RGB-cube's 12 edges (the gamut boundary) is
  **substantially worse near the white corner**: worst measured `1.07e-2`,
  about 1.3% of an edge away from white, i.e. inside a single cell of the
  coefficient table's 64-resolution grid (`data/srgb.coeff`). This is
  LUT-interpolation error, not a bug in this project's code — it is a known
  limitation of the plain lookup Mitsuba calls (`rgb2spec_fetch`); the library
  ships a separate `rgb2spec_fetch_opt()` specifically to "refine the solution
  and mitigate interpolation error," which Mitsuba's `srgb_model_fetch` does
  not use. Confirmed independent of quadrature the same way (flat from 471 to
  15041 samples). Anyone lifting a near-white, slightly-off-axis colour (pale
  cel highlights are exactly this) should expect up to ~1% linear-RGB
  round-trip error from this source alone.

**Reproduce it**, don't take the numbers above on trust:
`uv run python probes/lift_boundary_error.py`. It sweeps edge-sample density
(129→1601 per edge) and shows the peak converging to `1.074e-2`, plus a fine scan
of the approach to white. Supervisor check, 2026-08-12: the peak is
`1.074e-2` at `(1.0, 1.0, 0.9869)`, and **all three** edges approaching white
peak at `1.05–1.07e-2` at the *same* fractional distance from the corner
(`0.9869`/`0.9870`). That symmetry is the signature of within-cell LUT
interpolation error near a grid corner — three independent edges agreeing in both
magnitude and location is much stronger evidence for the stated mechanism than a
single worst-case point would be.

> **The general lesson, which will recur.** The card originally asserted that J&H
> is "near-exact across the in-gamut sRGB cube", and treated a large residual as a
> bug signal. That conflated two different things: the accuracy of the *fitted
> model* in the paper, and the accuracy of what Mitsuba *ships* — a 64³ table read
> with plain, unrefined interpolation. The paper's error figures do not describe
> the LUT. When a tolerance is set from a published accuracy claim, check whether
> the implementation in hand actually delivers it; "the paper says X" is not "this
> build does X".

## Spectral transmission (Beer-Lambert, p1-02)

`celcam.spectral.transmission` is the cel carrier's and paint's transmission
representation (`docs/tasks/p1-02-transmission-representation.md` has the full
decision record). It is **not** the p1-01 lift reused for a different purpose
-- J&H reflectance and Beer-Lambert transmission are different physical
quantities with different validated domains, and reusing the reflectance
metamer for transmission was the specific failure mode this card exists to
rule out (an external review flagged it as *critical if misapplied*: it
renders plausibly while being unphysical).

**Beer-Lambert, explicit parameters:** `T(lambda) = exp(-sigma_a(lambda) * d)`,
with `sigma_a(lambda)` a per-length absorption coefficient in inverse metres
(matching this project's scene-length-is-metres convention, so no conversion
factor is needed to hand a value to Mitsuba's `homogeneous` medium's
`sigma_t`) and `d` a thickness in metres. Pure absorption only -- no `sigma_s`
term yet; that is deferred until a fixture demonstrates it is needed.

**Authored, not measured.** Every concrete `SpectralAbsorption` curve in that
module (`CARRIER_SIGMA_A`, `PAINT_SIGMA_A`) is a plausible, hand-picked curve,
explicitly *not* fitted to reproduce any particular RGB colour and *not*
derived from measured acetate/pigment data. Phase 6 leaves these fixture
numbers in place and introduces provenance-bearing overrides in
`celcam.materials`; the Beer-Lambert *form* is inherited unchanged.

**Where Fresnel meets the medium:** the carrier's real air/acetate interface
(Fresnel, already validated by `f10_fresnel_dielectric`) and the medium's
absorption (this module) are implemented as two separate things, composed only
in `slab_round_trip_response` (an incoherent multiple-internal-reflection sum)
for the one check that needs both together. "Paint" is modelled with a `null`
BSDF (no Fresnel interface of its own -- the charter's "simple thin-medium
model"), consistent with paint sitting on/in a carrier rather than having its
own air boundary; the "carrier" is modelled with a real `dielectric` BSDF.

**Measured renderer characteristic: thin absorbing slabs render brighter than
predicted.** `f31_transmission` grades actual Mitsuba volumetric renders
against the closed forms above, and that turned up a small, real,
reproducible effect: a homogeneous absorbing medium bounded by a *thin* slab
transmits measurably more than `exp(-sigma_a d)` predicts, growing sharply as
thickness shrinks at fixed optical depth (measured: +0.01% at `d=0.5m`, +16%
at `d=0.5mm`, holding `sigma_a * d = 0.5` fixed). Isolated in
`probes/transmission_thin_slab_bias.py`: independent of the Fresnel interface,
the emitter type, `has_spectral_extinction`, and the slab's lateral extent --
present only when there is an absorbing path to traverse, and growing as that
path gets thin. The pattern (fixed absolute length scale, worse for thinner
geometry) points to a ray self-intersection epsilon consuming a larger
fraction of a thin slab's path; the exact code path was not pinned down
further. `f31`'s sweep thicknesses (tens of cm) keep this far below its
Monte-Carlo-noise tolerances.

**Quantified during review (2026-08-12), and it is worse than "brighter".**
Fitting `rel_bias = exp(sigma_a * delta) - 1` to that sweep yields a *constant*
implied path loss `delta ~= 1.49e-4 m` across three decades of `sigma_a`, i.e. a
fixed **absolute** path loss — the same order as Mitsuba's
`RayEpsilon = Epsilon<float32> * 1500 ~= 1.79e-4`
(`/work/mirrors/mitsuba3/include/mitsuba/core/math.h:18`), which corroborates the
epsilon hypothesis.

The practical consequence is a hard rule about **scene scale**, not about sigma. A
real acetate cel (5 mil = 0.127 mm = `1.27e-4` m) is *thinner than delta*, and in
that regime the bias does not just grow, it **inverts**: measured −72%, i.e. far
too much absorption. Measured, tau fixed at 0.5:

| `d` (m) | rel. bias |
|---|---|
| 1.27e-1 | +0.05% |
| 1.27e-2 | +0.58% |
| 1.27e-3 | +6.04% |
| 1.27e-4 | **−72%** |

> **Rule for any absorbing slab: keep it much thicker than `delta` in scene
> units.** `d >= 1e-2` holds the bias under ~0.6%; `>= 1e-1` under ~0.1%. Below
> ~`1e-3` do not trust rendered transmittance at all.

This collides with the **metres** requirement that absolute radiometry imposes (see
*Units*, and `blackbody` in `p1-05`): millimetres would fix the absorption and break
the absolute exposure scale. The two constraints cannot both be met by one global
unit choice. Phase 6 resolves the conflict for production carriers with
`CelCarrier.bsdf_dict()`: an analytic paired-interface sheet plus an absorption
multiplier. The investigation remains in `docs/tasks/DEFERRED.md`; do not
reintroduce real-gauge absorbing volumes.

## Artwork textures (bitmap, p1-03)

`celcam.scene.artwork` puts an sRGB image on an opaque plane through Mitsuba's
real `bitmap` texture, not a shortcut (`docs/tasks/p1-03-artwork-on-a-plane.md`
has the full decision record). Two things measured while building it, both
easy to get quietly wrong later:

* **A uint8 `mi.Bitmap` is tagged `srgb_gamma=True` by construction**
  (`src/core/bitmap.cpp:71-74`), and Mitsuba's own PNG reader tags every file
  it reads `srgb_gamma=True` unconditionally (`bitmap.cpp:1785`). Combined
  with the `bitmap` texture's default `raw=False`, this is what makes an
  8-bit file decode to linear before spectral upsampling
  (`bitmap.cpp:320-345`) — no manual gamma handling needed on the write side
  beyond encoding the bytes correctly in the first place. Getting the
  encode/decode direction backwards is the specific >2x error the task card
  warns about; `celcam.scene.artwork.srgb_encode` states which direction it
  goes in its docstring.
* **The UV <-> pixel mapping for an orthographic-sensor, `rectangle`-plane
  scene**, checked in source and then confirmed with an actual render because
  the source alone left a sign ambiguous once the sensor's own
  camera-to-sample transform was folded in: `rectangle`'s default extent is
  `[-1,1]^2`, matching the orthographic sensor's fixed footprint *only when
  the film is square* (`aspect = width/height`; a non-square film stretches
  the sensor's vertical footprint past the plane's — measured directly: a
  9x64 film left most rows seeing the background, not the plane). With a
  square film, image column increases monotonically with u across the whole
  frame, consistent with `IMAGE_X_SIGN`. See
  `celcam.scene.artwork.artwork_plane_scene`'s docstring for the full chain.

Same two traps as `p1-01`/`p1-02` apply here in a new form: never `raw=true`
(disables *both* the sRGB decode and the spectral upsample,
`bitmap.cpp:85-90`), and `format="uint8"` throws in spectral variants
(`bitmap.cpp:223-227`) — leave `format` at its default and let an 8-bit PNG be
promoted, per the card.

## Geometry

* World frame is right-handed, `up = +y` by convention in all fixtures.
* `mi.ScalarTransform4f().look_at(origin, target, up)` builds the camera.
* **Measured:** with `up=+y` and the camera on `+z` looking at the origin, world
  `+x` maps to **increasing image column**. `fixtures/geometry.IMAGE_X_SIGN`
  records this and `f00_pinhole_projection` asserts it, so a renderer upgrade
  that flips handedness fails loudly instead of mirroring every fixture.
* Mitsuba's `rectangle` spans `[-1, 1]²` before its `to_world` transform.
* Pinhole projection: a point at lateral offset `x` and depth `d` lands at NDC
  `(x/d) / tan(fov/2)`, i.e. image column `(1 + ndc)/2 · width`.

### Reconstruction filter

Analytic fixtures use `rfilter = box`, always. A box filter makes a pixel the
unweighted mean of its samples, so a pixel straddling an edge holds exactly the
covered fraction. Anything else convolves the result and invalidates comparison
against a closed form.

Corollary, learned the hard way: measure an edge by **summing coverage**, not by
interpolating to the 50% crossing. Interpolation assumes a linear ramp that a box
filter does not produce, and biased `f00` by ~2%.

---

## Determinism

* Variant is pinned to `llvm_ad_spectral` (`determinism.DEFAULT_VARIANT`).
* Seeds are fixed and recorded; never drawn from the clock.
* **Verified:** renders are **bit-identical** across thread counts and reruns,
  because the `independent` sampler seeds per pixel. `f20_determinism` asserts
  it continuously. If it ever fails, treat every tolerance in the suite as
  suspect, not just that fixture.

`CELCAM_THREADS` overrides the thread count; this box also runs other
background sync/sweep loops.

---

## Cel-shadow profiles (p1-04)

For a rectangular source of half-width `a`, source-to-occluder distance `L`,
and occluder-to-receiver separation `s`, the full geometric penumbra width is
`W = 2a·s/L`. Measure it by fitting the contiguous 20%–80% illumination ramp
and extrapolating that line to its 0% and 100% crossings. The 50% crossing is
used for shadow displacement. A paired unoccluded render divides out the area
light's spatial irradiance envelope, and the central 49 receiver rows are
averaged because this geometry is invariant along the occluding edge.

The f33 fixture uses a 96×96 box-filtered film at 1024 spp. Across two fixed
seeds and representative separation/source-size cases, the worst width error
was `0.168`, maximum ramp-linearity residual `0.079`, and worst offset error
`0.095`. At 512 spp the corresponding width and shape residuals rose to
`0.220` and `0.149`, establishing the convergence direction. Reproduce these
measurements with `probes/cel_shadow_convergence.py`. The narrow-source limit is
bounded by the pixel and box-filter footprint rather than asserted to reach a
mathematical zero-width edge.

## Diffusion sheets (p1-06)

`celcam.scene.diffusion.diffusion_sheet_scene` keeps diffusion in transport:
the interface is Mitsuba `roughdielectric` with an explicit Beckmann `alpha`,
and the optional interior is a homogeneous isotropic medium. Here `alpha` is
Mitsuba's dimensionless RMS microfacet slope parameter. It is not a
compositing coverage alpha and this project does not reinterpret it as a
percentage roughness. Medium `sigma_a` and `sigma_s` are in m⁻¹; Mitsuba's
`sigma_t` is their sum and its albedo is `sigma_s / sigma_t`.

The f35 spread metric is the weighted radial second central moment of the
rendered single-band image, in pixel²:

```
M2 = Σ I(x,y) · ((x - x̄)² + (y - ȳ)²) / Σ I(x,y)
```

Negative Monte Carlo samples are clipped to zero before the moment is formed.
The centroid is measured rather than assumed, so a displaced profile does not
masquerade as increased spread. This metric is only used for directional
comparisons; it is not a closed-form prediction for a multiple-scattering slab.

**The sheet is spectrally flat.** `sigma_t`, `albedo` and `alpha` are all
scalars, so nothing in it varies with wavelength. Measured at 96 px on the film
bands, driving the spread from 20.07 to 323.03 px² moves the layer R:G:B ratios
by less than one part in a thousand (0.1901:0.3319:1.0000 against
0.1902:0.3318:1.0000). A diffusion gel that tints — the cyan bloom real gels
produce — needs a spectral `sigma_t`, which Mitsuba's `homogeneous` accepts and
this wrapper does not yet expose. See `docs/tasks/p4-02-*`.

The measured f35 run (48×48, 512 spp) gave roughness moments
`[1.75, 5.23, 16.70, 36.60]` px² at alpha `[0.03, 0.1, 0.2, 0.3]`, and
scattering-thickness moments `[17.87, 31.18, 55.65]` px² at thickness
`[0.2, 0.4, 0.8]` m with `sigma_a = sigma_s = 1 m⁻¹`. With the emitter and
sensor held fixed, moving only the sheet through z = `[0, 0.5, 1]` m produced
`[36.60, 78.19, 130.35]` px² (a 93.75 px² range). The position check therefore
asserts dependence, not a universal sign: both source-to-sheet and
sheet-to-camera distances change, so no single monotonic direction is claimed.
These values establish the directional checks; they are not golden-image targets.

The smooth anchor uses alpha = `1e-3` as the smallest non-zero rendered
Beckmann slope. At 2° FOV, its rendered transmission divided by an identical
null-interface baseline was `0.923234`, against the two-interface lossless
Fresnel prediction `(1-R)/(1+R) = 0.923077` for η = 1.5; the bound is 5e-4.
The independent Fresnel implementations agree to 2.9e-9. The absorption-only
check rendered a null interface with `sigma_s = 0`, thickness 0.2 m and
`sigma_a = 1 m⁻¹`; measured `T = 0.81729` versus `exp(-0.2) = 0.81873`.
Its 1e-2 bound is set from the volume-path convergence run and the known
thin-slab ray-epsilon effect, not from fitting a failing seed. Reproduce the
furnace, smooth-alpha, and absorption convergence numbers with
`uv run python probes/diffusion_convergence.py`.

## Tolerances

A tolerance is a **physics claim**: "this prediction holds this closely, and the
residual has this cause". Every tolerance in the suite carries a comment naming
its source — Monte Carlo noise, pixel-footprint averaging, float precision, or
path truncation.

Set tolerances from a **measured convergence rate**, not from whatever the
current seed produced. Fitting a bound to one observation makes a fixture that
passes without meaning anything.

**Never loosen a tolerance to make a failing check pass.** If a prediction and
the renderer disagree, one of them is wrong; find out which. A tolerance change
is a physics claim and belongs in the commit message.

Gate on `rel_mse` and `rel_err_p99`. `rel_err_max` is a diagnostic — a single
Monte Carlo firefly trips it without indicating a regression.

---

## Storage

* Images are **float32** EXR. Half-float would quantise exactly the highlight
  energy the charter needs preserved.
* Goldens live in `tests/golden/`, small (64×64), committed.
* Run outputs go to `/work/cel-runs/<run-id>/`, **outside the repository** — the
  remote-control server spawns a git worktree per session, so anything written
  inside the tree dies with the session.
* Every run writes `manifest.json`: git SHA and dirtiness, `uv.lock` hash,
  package versions, variant, thread count, resolved scene spec and its hash,
  seed, timings, all metrics, output paths.

---

## Source animations are subjects, not references

`Bad Apple!!` is in this repository because it **behaves like a matte**: high
contrast, hard silhouettes, known geometry, and long passages of small bright
shapes on black. It was chosen as a demoscene test target with convenient
optical properties. It is **not** cel animation, not a period example of
anything, and not a photographic reference.

Two consequences, both of which have already cost a session's work:

**It cannot adjudicate an aesthetic question.** There is no ground truth for
exposure, soft focus, gel or halation on this source, because the source is a
digital silhouette animation and was never photographed on film. Choosing those
settings against "does it match the reference" is a category error. Every run
manifest states this as `evidence_policy`: *the source animation is a matte
input, never an oracle.* Read that literally.

**It is excellent for physics validation, which is why it is here.** Small
bright shapes on black is precisely the regime that halation, bloom and
scattering need in order to be measurable at all. Use it to ask whether a
mechanism is present and how large it is; use analytic fixtures to ask whether
it is *right*.

The corollary for anything that tries to reproduce a specific animated frame:
drawn and photographed effects are indistinguishable in a finished frame. Anime
"lens flare" is frequently painted, and cross-screen stars are a filter, not
lens physics -- this repository already records that distinction for the pointed
stars. A shot-recreation demo is therefore only honest when the technique is
independently *documented* as optical (transmitted light / 透過光 being the clear
case), and even then the claim is about the optical chain applied to a
reconstruction of the elements, never about matching pixels.

### The 1080p upload is an upscale — do not switch to it

Measured, so nobody re-litigates it. The 1080p copy is 1444x1080 against the
642x480 source: 480 x 2.25 = 1080 exactly, and 642 x 2.25 = 1444.5 -> 1444, so it
preserves the anomalous 642 width. Both extractions have exactly 6955 frames.
Downsampling the 1080p back onto the 480p grid and correlating gives 0.9973 to
0.9999 with a residual RMS of 1.1-2.8 code values against frame contrast of
33-122 -- codec noise.

The radially averaged power spectrum shows **no knee** at the original Nyquist
(f = 0.444): -60.1 dB at f = 0.394, -65.1 at 0.494, falling smoothly to -82.6 at
0.95. So it is not a plain bicubic resample; the high-frequency content was
*synthesised* by a neural or sharpening upscale. That is worse than bicubic for
this project's purposes, because it feeds invented edges into a physical
simulation.

Related: the greys in this source are **meaningful**. Motion blur, bloom and
grey shadows all carry partial transmission, and `ingest_matte_frame` maps
luminance to transmission accordingly. Do not threshold, binarise or
contour-extract this source to sharpen it -- that destroys real information.
Analytic aperture generation is right for *synthetic* targets only.

## Lens-front filters (R7)

`celcam.optics.front_filter` declares two period lens-front filters as physical
elements and derives their film-plane point spread by forward optics. Oracles:
`tests/test_front_filter.py`, `tests/oracle.py`, `probes/r7_front_filter_oracle.py`
(numbers below are its recorded JSON, `runs/sprint/r7/front_filter/`).

**Model and its validity.** Each filter is a thin element at distance `d` in front of
the lens, near the entrance pupil, so its effect is a shift-invariant convolution of
the linear film-layer exposure `(h, w, 3)` with a per-layer PSF. A ray deviated by
`theta` at the filter lands at film displacement `r = v tan(theta) (u-d)/u` (`v` image
distance, `u` object distance). Derivation: source on axis, ray slope `s0` before the
filter and `s0+theta` after; at the aperture `x_a = s0 u + theta d`, extended back to
the focal plane it lands at `X = -theta (u-d)`, and magnification is `v/u`. Valid for
a filter in the isoplanatic region near the pupil; **vignetting of scattered light,
path-length growth through the sheet (tau/cos), and cos^3/cos^4 weighting differences
(O(theta^2), <= ~1.5 % at the angles tested) are ignored.** Several filters compose by
convolution in list order. Light scattered into the frame from outside it is not
rendered (the frame's own light only); light scattered out of the frame is lost.

**Fog (`FogFilterDecl`).** Parameters: scattering optical depth `tau` (one value or a
per-layer R,G,B triple), Henyey-Greenstein `g`, `distance_mm`; no absorption. Angular
distribution = `e^-tau delta + sum_n e^-tau tau^n/n! HG(g^n)`: the n-fold spherical
convolution of HG(g) is exactly HG(g^n) (Legendre coefficients multiply), so multiple
scattering is closed form to Poisson remainder 1e-12. Film density per um^2 is
`p(theta) cos^3(theta) / c^2` with `c = v(u-d)/u`, which conserves flux through the
`r = c tan(theta)` map. Energy accounting is reported (`filter_psf_report`):
unscattered `e^-tau` exactly; backward-scattered (reflected) fraction; forward light
outside the kernel canvas (lost); the rest is the kernel. They sum to 1 to 1e-6.
`apply_front_filters` uses a `(2h-1, 2w-1)` canvas so every in-frame source reaches
every in-frame pixel. **Defaults are unsourced priors:** `FOG_TAU_PRIOR = {1: 0.15, 2: 0.4,
3: 0.9}` for "Fog 1/2/3" (Harrison/Tiffen publish no tau or phase function), `g = 0.98`,
`distance_mm = 30`.

**Cross screen (`CrossScreenDecl`).** Parameters: `line_pitch_mm`, `groove_width_um`,
groove amplitude transmission (default 0), `orientations_deg` (line directions, from
the film x axis toward +y/rows; the streak is perpendicular), `rotation_deg`, seeded
`pitch_jitter_um`. PSF per wavelength is `|FT(P t)|^2` (Fraunhofer, `P` the circular
beam footprint of diameter `D (u-d)/u` on the filter, `t` the engraved transmission,
anti-aliased exactly per pixel footprint), mapped to the film by `r = c lambda nu`
(`nu` cycles/mm), area-binned to the film pitch with a summed-area table, and
weighted per layer by the caller's `(wavelengths_nm, weights[3, n])`;
`tungsten_layer_weights(stock)` builds those for 3200 K from `celcam.film`. The pupil
is sampled at `groove/5` on a 41-48 mm padded grid (<= 4096^2; ~3 s, cached; kernels
cached in memory, and on disk if `CELCAM_FILTER_CACHE` is set). The beam footprint
gives an Airy core `v lambda / D` (sub-pixel at film pitches, so the lens's own
diffraction is double counted only below one pixel). Groove-hit light leaves the
coherent beam; by default it is renormalised back (`PSF` sums to 1, coherent fraction
reported as `1 - groove_loss_fraction`), or kept as loss with `absorb_groove_light`.
Limits: spatial frequencies above `0.45/dx` (about the second groove-envelope zero)
are cropped and renormalised; a film pixel must span >= 2 spatial-frequency cells
(`ValueError` otherwise; ~2.3 um at the hero geometry, so 16 mm at 4096 px is the
edge); the far-field order picture needs the orders resolved (true at Academy/16 mm
pitches, p >= 1 mm). **Sourced:** Tiffen lists star filters as 4/6/8-point glass with
1-4 mm grid spacing (line spacing; some products to 5 mm; tiffen.com / Adorama product
pages). **Priors:** groove width 50 um, groove transmission 0, jitter 0, distance 30 mm.

**Measured (probe).** Mitsuba oracle (`llvm_ad_spectral`, volpath, HG slab thickness
2 mm, `thinlens` camera, 0.3 mm disc source, 129 px at 100 um pitch, 16384 spp x 2
seeds): radii enclosing 50/80/95 % of the in-frame scattered energy, render/kernel =
A (f50 u=600 d=30 tau 1.2 g .99) 1.004/1.005/1.004; B (u=1200 d=60 tau 1.5 g .97)
1.005/1.004/1.002; C (u=400 d=120, (u-d)/u = 0.7) 1.002/1.003/1.004; in-frame scattered
total 1.003/1.007/1.000. Dropping the `(u-d)/u` factor would give 0.96/0.98/0.99,
0.98/0.99/1.00 and 0.75/0.81/0.91, so case C is the discriminating one. Single-scatter
radiance vs closed form: 0.994-1.001 over d = 5..200 mm. **Mitsuba 3.9.1 trap:** a
*sphere* area emitter's NEE from inside a medium was biased +0.9x..+1.4x (erratic in
d) at this scale; use a `disk`. Centre-pixel unscattered core is delta-tracking
binomial noise (~3 % at 4096 spp), so it is checked by Beer-Lambert separately.
Legendre-series slab transport vs the HG(g^n) sum: 1e-13. Cross screen (2 mm pitch,
50 um groove, 550 nm, d = 30 mm, hero 12-field geometry): streak marginal vs
`sum_m |c_m|^2 LSF(x - m s)` (LSF = inverse transform of the analytic circular-aperture
MTF) L1 error 0.69 % (5 um) / 0.42 % (10.7 um); zero-order weight vs `(1-w/p)^2`
-0.07 % / -0.03 %; coherent fraction 0.9743 vs `1-w/p` 0.975; order peaks 3..8 within
0.64 um of `m c lambda / p` (2.5 um sub-sample); streak axis error < 0.03 deg at
0/30/60/90/135; marginal CDF 5 vs 10.7 um differs 0.21 %; 4-point kernel sums to 1
within 1e-13.
