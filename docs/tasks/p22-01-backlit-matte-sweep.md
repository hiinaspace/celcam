# Task card: p22-01 — backlit matte still sweep

## Goal

Ingest an external silhouette animation as a sequence of backlit holdout mattes,
and sweep the exposure, halation and post-process bloom settings on a handful of
stills until one frozen settings tuple can be carried into a rendered clip. Every
prior dangerous-light subject is small bright apertures against dark; this is
large-area backlight whose polarity inverts, and it is not known in advance
whether halation and the H-D shoulder read as film or as a defect over a large
white field.

## Evidence boundary

The driving input is the *Bad Apple!!* shadow-art PV. There is an author-blessed
canonical form and the credit chain is recorded rather than assumed:

| stage | author | work |
|---|---|---|
| composition | ZUN | *Bad Apple!!*, Touhou 4 *Lotus Land Story*, 1998 |
| arrangement | Masayoshi Minoshima / Alstroemeria Records feat. nomico | *Lovelight*, 2007-05-20 |
| storyboard | MMM | niconico `nm3601701`, 2008-06 |
| shadow-art animation | あにら (Anira) | niconico `sm8628149`, 2009-10-27 |
| official MV | Alstroemeria Records | YouTube `i41KoE0iMYU`, [ACVS.008_Tr.00], 2020-05-21 |

Alstroemeria Records adopted Anira's animation as the official music video in
May 2020; the widely linked 100M-view upload is an unauthorised reprint. Source
from the official upload. No permissive licence exists at any link in the chain —
ZUN's derivative-work guidelines cover the Touhou material, not the arrangement
or the PV — so this carries credit, not a licence.

Do not commit source frames or rendered output into the tree; frames are read
from an external `--frames-dir` and nothing in the code depends on this
particular animation. Publication of rendered output is a separate, unresolved
decision and is recorded as such. The PV is a *matte source*, not an oracle:
make no historical-rig, technique or aesthetic-equivalence claim about it, and
do not calibrate any exposure against it.

Source preparation, outside the repository:

```sh
nix-shell -p yt-dlp --run "yt-dlp -f 'bv*[height<=480]' \
  -o /tmp/celcam-badapple-source.mp4 'https://www.youtube.com/watch?v=i41KoE0iMYU'"
mkdir -p /tmp/celcam-badapple-frames
ffmpeg -i /tmp/celcam-badapple-source.mp4 -vsync 0 \
  /tmp/celcam-badapple-frames/frame_%05d.png
```

## Gate

Frame geometry is 512x384 (4:3) — the first non-square film in the project.
`FilmSpec` already carries independent width/height and the compound-lens sensor
derives `film_width_m`/`film_height_m` from the film aspect
(`src/celcam/optics/sensor.py:98-100`), so no optics change is permitted here.

Ingest (`src/celcam/scene/matte_sequence.py`), deterministic and pure:

- Read the 8-bit PNG with `mi.Bitmap`; reduce to a single-channel linear
  transmission map under an explicit declared polarity.
- Keep the antialiased grey edge. A partial-coverage texel is a
  partial-density matte, which is the honest reading; do not hard-threshold.
- Resample to the film grid by supersampled energy-conserving reduction, the
  `SUPERSAMPLE`/`downsample_energy` idiom already used by `static_shimmer.py`,
  so total matte energy is preserved rather than point-sampled.
- Emit the emitter radiance texture through `write_artwork_png`; `raw=false` on
  the bitmap texture, per `scene/artwork.py`'s module rule.
- Return a sha256 of the resampled float array so every arm can be proven to
  have consumed byte-identical mattes.

Reuse the Phase 12/16 chain unchanged: matte as an `area` emitter bitmap on the
plate rectangle, compound-lens sensor at finite conjugate, a low reflected
neutral field behind the matte so print black is not degenerate,
`NegativePipeline` -> `PrintPipeline` -> `scan_spectral_density` at both
`k75p_projector` and `d65_scan`.

Render all six p12 roles (`reflected_direct`, `reflected_ghost`, `light_direct`,
`light_ghost`, `defocused_direct`, `defocused_ghost`) at the still frames and
record each role's energy fraction, so p22-02 can drop passes on measured
evidence rather than assumption. Dropping a pass is a budget decision and must
be justified by these numbers, not by eye.

Comparator arms reuse the p16-01 conventions exactly and are not re-derived: one
declared linear pre-display boundary, the neutralised `light_direct` plate with
aperture white fixed to 4.0 scene-linear, bloom applied there, the scalar undone
for the common preview, and never bloom applied to an independently normalised
PNG. `eevee_bloom` runs at the pinned legacy defaults (Blender `1449ae042ef`).
There is no Gaussian control arm. p16-01 carried one to establish that Eevee's pyramid is
not a single blur of matched width and energy; that point is made and reviewed,
and the question here is narrower — how the physical chain differs from the
post-process people actually ship. Eevee's kernel width is still measured from
its impulse response and recorded, because it makes the sweeps readable. No Ghost
or streak arm either.

Sweep independently around the nominal — separate 1-D axes, not a factorial:

1. transmitted-pass exposure scalar at 0.25x, 0.5x, 1x, 2x and 4x;
2. `HalationSpec` strength scale at 0x, 0.5x, 1x and 2x;
3. reflected base-field scale at 0x, 0.5x, 1x and 2x — added after the first real
   run showed the p12-inherited level prints a fully closed frame as grey;
4. Eevee threshold at 0.5, 0.8, 1.2 and 2.0;
5. Eevee knee at 0.1, 0.5 and 1.0;
6. Eevee intensity at 0.025, 0.05, 0.10 and 0.20.

Use one camera exposure solve, one printer timing and one endpoint transform
across the entire sweep. Do not meter or normalise individual cases.

Still frames are chosen for coverage, not for looks: at least one white-dominant
frame, one black-dominant frame, one frame with fine edge detail, one at a
polarity inversion, and one near-empty frame. Record the chosen source frame
indices in `metrics.json`.

Measure sampling convergence at 512x384 by the p12-01 method (relative p95
standard error, energy 95% CI half-width, centroid standard error across seeds
at 512/2048/8192 spp). The existing 1024-spp habit was measured at 256 square
and does not transfer.

## Metrics

Record per-frame matte sha256, matte transmitted-energy fraction, per-role plate
energy fraction, the single exposure solve, halation positive-delta energy,
bright-pass fraction above threshold, Eevee bloom energy, centroid, radial
second moment and spill outside the authored matte support, endpoint
clipping counts, the convergence table with the selected spp, and per-render
wall seconds.

Contact sheets per sweep axis and per endpoint, all panels on one fixed linear
scale per endpoint.

## Acceptance

- [x] Every arm consumes byte-identical mattes, proven by sha256 equality.
- [x] One exposure solve, printer timing and endpoint transform cover the sweep.
- [x] Matte resampling conserves transmitted energy to declared precision.
- [x] Per-role energy fractions are recorded so p22-02 can drop passes on evidence.
- [x] Convergence is measured at 512x384 and selects the production spp.
- [x] Human review freezes one settings tuple; the carried pass set is left to p22-02.
- [x] Ruff, targeted type checking, full tests and the exact CUDA command pass.

Cheap CPU smoke before any GPU time:

```sh
nix develop -c uv run celcam backlit-matte-sweep \
  --frames-dir /tmp/celcam-badapple-frames \
  --out /tmp/celcam-p22-01-smoke --width 128 --height 96 \
  --spp-level 128 --spp-level 512
```

Production review command:

```sh
nix develop -c uv run celcam backlit-matte-sweep \
  --frames-dir /tmp/celcam-badapple-frames \
  --out /tmp/celcam-p22-01-cuda --width 512 --height 384 \
  --spp-level 512 --spp-level 2048 --spp-level 8192 \
  --variant cuda_ad_spectral
```

### Result on the real source

6955 frames at 642x480, 29.97 fps, from the official upload. Selected review
frames 721 / 826 / 1516 / 1696 / 3331 / 6526, spanning open fraction 0.000 to
0.995. All eleven checks pass; `/tmp/celcam-p22-01-cuda/metrics.json`.

**Fixed exposure is well behaved across polarity inversion, and this was the
open question.** At `exposure_1x`, K75P:

| frame | open | mean linear | max linear |
|---|---|---|---|
| 6526 | 0.0% | 0.09006 | 0.25662 |
| 721 | 16.7% | 0.22900 | 0.77991 |
| 1516 | 37.2% | 0.40473 | 0.78341 |
| 1696 | 54.5% | 0.50494 | 0.77824 |
| 826 | 97.1% | 0.72770 | 0.78921 |
| 3331 | 99.5% | 0.73712 | 0.78922 |

Aperture white moves 1.2% between a 17%-open frame and a 99.5%-open one. It has
to: the light box sets radiance at an open point, and how much of the matte is
open does not change it. Only the *mean* tracks open area, which is the animation
being brighter when more of it is white — the effect, not an error. Across the
exposure axis a 16x change moves print white only 0.632 -> 0.880, so the shoulder
is doing the work. No pixel exceeds linear 1.0 anywhere in the sweep.

**A missing axis, found by that measurement.** The fully closed frame printed at
0.0900 mean / 0.2566 peak — a grey, not a black. The reflected base field
inherited from p12 is an unremarkable dark surround behind a chart, but here it
sets the black of half the composition. A `base` axis was added, scaling the
reflected term only (the reflected pass is linear in its texel values, so this
needs no re-render). On the fully closed frame, K75P mean: 0.00029 at 0x, 0.03212
at 0.5x, 0.09006 at 1x, 0.20650 at 2x — while frame 721's aperture white holds at
0.772-0.787 throughout. 1x is visibly fogged; 0x is clean but puts a fully closed
frame on the profile's clamp, which is exactly the degeneracy the nonzero level
existed to avoid; 0.5x reads as base-plus-fog. This is the human-review choice.

**Halation barely moves the scalars** (0.72740 -> 0.72775 mean across 0x to 2x on
a 97%-open frame) because it redistributes light within a mostly-white frame. Its
effect is entirely at edges, so judge it from the sheets, not the table.

**Eevee kernel width 46.68 px**; the p16-01 image-space estimator reports 14.95 px
on this reference frame, 32% of the true width — a second, independent
confirmation of the degeneracy on a different geometry from the shakedown's.

### Review findings, 2026-08-14

Two defects found on the sheets, both located to a stage. Neither is an aesthetic
question, so neither is settled by the human-review call still outstanding.

**1. The rings on the closed frame are quantisation in the scene, not in the
preview.** `build_reflected_field` produces linear values in
[0.017036, 0.025000], and `write_artwork_png` gamma-encodes that to 8 bits. The
whole vignette therefore lands on sRGB codes **35..44 — ten distinct levels**,
and one code step is **11.7% of the field's own contrast**. Confirmed on the
written file: `00_reflected_field.png` carries exactly 10 distinct values. Those
ten levels *are* the visible contours; they enter as the plate's albedo, before
any rendering, so they survive the render, the film chain, and the display
encode. Dithering the 8-bit display write would not touch them — `_write_png`
is downstream and cannot invent plateaus that are already in the albedo. (The
display write is not itself a suspect: on the same image the render's own noise
already spans 1-3 code values with a median plateau run of 1 px, so it is
self-dithering.)

The fix is to stop routing this texture through an 8-bit file. The matte already
goes to the emitter as a float32 EXR via `write_matte_radiance`; the reflected
field using `write_artwork_png` is an inconsistency, not a principle. The 8-bit
PNG boundary that `scene/artwork.py` insists on exists to model *scanned cel
artwork arriving as a real file*, which a synthetic dark surround is not.

**2. The closed frame is not neutral — it is blue, with red clamped off.** Mean
sRGB code per channel on frame 6526 at K75P:

| base | R | G | B |
|---|---|---|---|
| 0x | 1.0 | 1.0 | 1.0 |
| 0.5x | **0.0** | 44.7 | 89.1 |
| 2x | 85.3 | 134.5 | 179.1 |

At `base_0.5x` the red channel is identically zero over the entire frame. This
matters directly to the "higher base adds a natural vignette" reading: the
vignette that reading likes is arriving with a heavy blue cast and a dead red
channel. Whether that is genuine toe crossover in the stock or the K75P neutral
proxy extrapolating below where it was fit is **not yet determined**, and the
project's standing claim — that the TH-KG3/CMY solve is an internal proxy, not a
measurement — means it cannot be assumed to be the former. Resolve this before
the base level is frozen.

### Second run: float reflected field and the focus axis, 2026-08-14

`/tmp/celcam-p22-01b-cuda/metrics.json`, 3m19s, twelve checks pass.

**The banding is gone.** The reflected field now goes to the renderer as
`00_reflected_field.exr` (float32) instead of an 8-bit PNG, and the closed frame
at `base_2x` is a smooth vignette with no visible contours. A new check,
`reflected_field_texture_is_not_quantised`, reads the written texture back and
requires it to reproduce the analytic field to under 1e-6 of the field's own
contrast, so the regression cannot return silently. The blue cast is unchanged
and still open.

**Two new axes, deliberately separate.** `focus_{1,2,4,8}mm` moves the film plane
for the defocused pass and needs a re-render; `defocus_{0,0.25,0.5,1}x` scales
how much of that pass is added and does not. Frame 1696 (54.5% open), K75P:

| case | mean | max |
|---|---|---|
| focus_1mm | 0.47085 | 0.79198 |
| focus_2mm | 0.48688 | 0.78856 |
| focus_4mm (nominal) | 0.50500 | 0.77825 |
| focus_8mm | 0.51176 | 0.76148 |
| defocus_0x | 0.38859 | 0.71020 |
| defocus_0.25x | 0.42600 | 0.72026 |
| defocus_0.5x | 0.45714 | 0.74264 |
| defocus_1x (nominal) | 0.50500 | 0.77825 |

**The width was not the problem; the weight was.** Across a factor of eight in
focus offset the frame mean moves 8%, because defocus redistributes light rather
than adding it. What sets how veiled the frame looks is the *fraction of
transmitted energy in the soft pass*, measured here at **46.6%**
(`light_direct` 53.3%, `light_ghost` 0.08%,
`defocused_at_nominal_focus` 46.6%). At that weight the soft pass is nearly half
the light no matter how wide it is, which is why the inherited nominal reads as
excessive on large-area backlight and did not on small apertures. On the sheets,
`defocus_0.25x` holds the silhouette with a glow still present, where
`defocus_1x` has the veil eating into the figure.

Cost: 3m19s against the first run's 2m21s, for 24 extra renders and 60 extra
film-chain evaluations.

### The blue cast is an illuminant mismatch, not a print artefact, 2026-08-14

The closed frame at `base_0.5x` printed with red **identically zero** over the
whole frame. That is not a clip in the display write: `_normalize_preview`
clamps at zero, and the linear-sRGB red really is negative there.

The cause is upstream of the film chain entirely. The metering diagnostic
already recorded it:

```
measured_reflected_layers  [0.045243, 0.078770, 0.237528]   ratio [0.5744, 1, 3.0154]
target_layer_exposure      [0.546718, 0.553915, 0.571857]   ratio [0.9870, 1, 1.0324]
```

Integrating the 500T sensitivities against candidate illuminants reproduces the
measured ratio to five significant figures:

| illuminant | layer ratio R : G : B |
|---|---|
| equal-energy | 0.57435 : 1 : 3.01542 |
| 3200 K | 0.86678 : 1 : 1.19204 |
| 3400 K | 0.80961 : 1 : 1.33404 |
| 5500 K | 0.53495 : 1 : 2.71283 |
| **measured reflected plate** | **0.57437 : 1 : 3.01545** |

So the scene lights a **tungsten-balanced stock with equal-energy white**. The
profile declares `reference_illuminant: T`; VISION3 500T carries a deliberately
fast blue layer to make up tungsten's blue deficit, and handing it a flat
spectrum runs that layer 2.9x hot while starving red to 0.66x. Both p22 passes
do it, measured at 16px through the real renderer:

| pass, as built | layer ratio R : G : B |
|---|---|
| reflected — `constant` env, `uniform` radiance 1.0 | 0.5746 : 1 : 3.0183 |
| transmitted — neutral RGB emitter texture | 0.4727 : 1 : 2.8061 |
| *(3200 K blackbody area emitter, for contrast)* | *0.8677 : 1 : 1.1934* |

The transmitted pass is not flat but rgb2spec's smooth near-white polynomial,
which is why it differs slightly from the furnace; it is just as blue.

A single scalar shutter cannot correct a ratio, by construction — the metering
solve is a log-layer least squares and is *supposed* to leave this alone. What
it leaves is a 0.70 log10 red-to-blue spread, about **2.3 stops**, against the
0.12 log10 the same solve leaves under 3200 K. Carried to the print at the
p22 base levels, matched on geometric-mean layer exposure:

| base | illuminant | layer exposure | K75P linear sRGB |
|---|---|---|---|
| 0.5x | equal-energy | 0.1333, 0.2321, 0.6998 | **-0.0046**, 0.0229, 0.0874 |
| 0.5x | 3200 K | 0.2390, 0.2755, 0.3288 | 0.0161, 0.0302, 0.0346 |
| 1x | equal-energy | 0.2666, 0.4641, 1.3996 | 0.0066, 0.0802, 0.2075 |
| 1x | 3200 K | 0.4781, 0.5510, 0.6575 | 0.0807, 0.1027, 0.1190 |
| 2x | equal-energy | 0.5332, 0.9283, 2.7992 | 0.0849, 0.2047, 0.3729 |
| 2x | 3200 K | 0.9561, 1.1019, 1.3150 | 0.2384, 0.2467, 0.2587 |

Red crosses zero between base 0.5x and 1x under equal-energy, which is exactly
where the aesthetic review wanted to sit. Under 3200 K it stays positive
everywhere and B:R falls from 4.4 to 1.09 at base 2x.

**Audit for downstream compensation.** Three per-channel neutralisations exist
in the tree, all declared, none of them in `celcam validate`:

- `dangerous_light._neutralize` — per-channel gain against the no-backlight
  print, labelled "diagnostic white balance, not a pipeline stage".
- `dangerous_light_still` and this module's `aperture_white` — the p16-01
  per-layer division that puts the Eevee source on neutral aperture white.

The last one matters here: the **artistic arm is white balanced and the physical
arm is not**, so the two arms of the comparator do not share a white point. That
is why p16 review never surfaced the cast — its subject was small bright
apertures on near-black, with no large flat field to judge — and why p22, whose
subject is half flat field, surfaced it immediately.

Nothing else compensates. The metering solves are single scalars everywhere
(`ordinary_rostrum` states the rule outright: "a shutter is one physical scalar,
not three white-balance gains"). The K75P proxy fits against the profile's own
stored midscale patch and never sees scene content. `_normalize_preview` and the
per-endpoint preview scales are scalars. The `celcam validate` film fixtures
(`f60`, `f61`) use the equal-energy furnace deliberately, because it is what
makes their closed form exact, and they assert response integrals and exposure
ordering rather than any colour.

**Scope, unresolved.** `ordinary_rostrum` is the only benchmark that lights with
a real lamp (`blackbody_area_light`, `ROSTRUM_TEMPERATURE_K = 3200.0`), and its
output is correspondingly near-neutral. Every other photographic benchmark —
`rostrum`, `dangerous_light`, `dangerous_light_still`, `water_shimmer`,
`static_shimmer`, `ocean_shimmer_shot`, and this one — inherits the equal-energy
furnace from `artwork_plane_scene` or a neutral RGB emitter, and carries the
cast. Fixing p22 alone, fixing the dangerous-light lineage, and retiring the
diagnostic neutralisations are separate decisions with different re-review costs.

One consequence to recheck whichever scope is chosen: `REFLECTED_FIELD_LEVEL =
0.025` was picked to keep the field off the H-D toe clamp, but it was picked
against equal-energy layers where red sits far lower than green. A 3200 K lamp
moves all three layers together and changes what that level means.

### Which lamp, and why the spectrum went missing, 2026-08-14

**How the lamp was lost.** Mitsuba 3.9.1 ships no product, scale, or multiply
*texture* plugin (checked against the installed plugin set: `bitmap`,
`checkerboard`, `mesh_attribute`, `volume`, and the spectra `uniform`, `regular`,
`irregular`, `srgb`, `d65`, `blackbody`, `rawconstant`). An `area` emitter's
`radiance` slot therefore holds either a bitmap — spatial structure — or a
`blackbody` — a lamp SPD. Never both.

p1-05 built `scene.lighting.blackbody_backlight` for exactly this job, and
declared ~3200 K as the animation-stand lamp. Nothing uses it. The moment p8
needed a *spatially structured* backlight, a bitmap was the only way to get the
structure into the emitter, and the lamp spectrum went out with it. This was
never a decision anyone made; it is what the plugin set forced, silently.

**What lamp the profile actually wants.** Integrating the bundled 500T
sensitivities against candidate sources, and comparing each to the ratio of the
profile's own inverted midscale-neutral layer exposures (geometric mean
normalised to 1, so this is ratio only and the scalar shutter is already
discounted):

| source | R : G : B | residual spread | stops |
|---|---|---|---|
| profile neutral target | 0.9808 : 0.9938 : 1.0259 | — | — |
| equal-energy (as built) | 0.4783 : 0.8327 : 2.5110 | 0.7007 | 2.33 |
| 2856 K (Illuminant A) | 1.0148 : 1.0183 : 0.9676 | 0.0402 | 0.13 |
| **2936 K** | — | **0.0112** | **0.04** |
| 3000 K | 0.9415 : 1.0054 : 1.0565 | 0.0305 | 0.10 |
| 3200 K (stand lamp) | 0.8574 : 0.9892 : 1.1791 | 0.1189 | 0.39 |
| 3200 K x KG3 (light box) | 0.7673 : 1.0522 : 1.2386 | 0.1885 | 0.63 |
| 3400 K (photoflood) | 0.7891 : 0.9747 : 1.3002 | 0.1974 | 0.66 |
| 5500 K | 0.4725 : 0.8833 : 2.3961 | 0.6856 | 2.28 |

Bisecting for R = B puts this profile's neutral at a **2936 K** blackbody,
residual `[-0.0037, +0.0075, -0.0037]` log10 across all three layers. That is a
measurement of the bundled profile, not of Kodak's stock: it inherits the
spektrafilm sensitivity digitisation that `docs/CALIBRATION_AUDIT.md` already
flags as relative. A uniform scale on the sensitivities would not move the
ratio, so the number is robust to that particular caveat.

The consequence is that **the historically correct 3200 K stand lamp is not
neutral on this profile** — it leaves 0.39 stops of red-to-blue, printing
slightly cool. That is a real, small, defensible mismatch, and it is 6x smaller
than the p14-04 residual is large.

**The cast is level-dependent, and that part is not a bug.** K75P linear sRGB
for a flat field at the p22 base levels, all matched on geometric-mean layer
exposure:

| base | equal-energy | 2936 K | 3200 K | 3200 K x KG3 | 3400 K |
|---|---|---|---|---|---|
| 0.5x | B:R n/a (R<0) | 1.13 | 2.16 | 3.63 | 3.53 |
| 1x | B:R 31.40 | 0.98 | 1.48 | 1.98 | 1.96 |
| 2x | B:R 4.39 | 0.84 | 1.09 | 1.32 | 1.31 |

No lamp flattens this, and none should: the red layer sits lowest, so it is
furthest down the toe where the curve is shallowest, and a fixed ratio error
becomes a larger density error in the shadows. That is stock crossover. Even at
2936 K it runs 1.13 / 0.98 / 0.84 — cool in the shadows, warm in the midtones.
It is amplified in the sweep only because the ratio error is 2.33 stops instead
of 0.04.

**Do the two passes want the same source?** Physically, no. A rostrum's front
lights are bare tungsten photofloods on arms — which is what `ordinary_rostrum`
already models. Its bottom light is a lamp house under flashed-opal diffuser
*and* heat-absorbing glass, which a cel over a light box needs or it warps. Heat
glass cuts red, so the box is genuinely bluer than the front lights: 0.63 stops
against 0.39 using the repo's KG3 as the stand-in. But that KG3 curve is the
*printer's* glass, borrowed, and no light-box glass has been measured here. It
would be a plausible prior wearing the costume of a measurement, so the honest
default is a bare 3200 K box until someone measures one.

**Where the residual belongs.** Not in a per-channel output gain. `PrinterLight`
already takes `cmy_cc` and the K75P proxy already solves M and Y — but against
the profile's stored midscale patch, scene-independent, which is a lab setup
calculation rather than the per-scene timing a real lab does. A 0.39-stop
lamp/stock mismatch is exactly what printer filtration exists to absorb, and
absorbing it there keeps it auditable and spectral. That is a separate card.

**Feasibility of the fix, measured.** The physically true rig is a uniform light
box behind a holdout matte, so the spatial structure moves from the emitter to
the matte's *opacity* and the emitter becomes uniform — which is the one shape
that lets a blackbody back into the scene. Tested at 32px on a soft-edged
half-open matte:

| route | R : G : B at 512 spp | green rel. s.d. | time |
|---|---|---|---|
| emitter bitmap (as built) | 0.5727 : 1 : 3.0133 | 0.0436 | 0.02s |
| `mask` BSDF over 3200 K box | 0.8640 : 1 : 1.1911 | 0.0443 | 0.01s |

The mask route lands on the 3200 K prediction (0.8677 : 1 : 1.1934), costs 1.6%
more variance and no time, and reproduces the emitter's spatial profile to
0.021 at 512 spp against 0.130 at 64 — Monte Carlo, converging as expected.

One detail: the opacity bitmap wants `raw: true`, which is the single legitimate
inversion of `celcam.scene.artwork`'s rule. Opacity is geometric coverage, so it
must stay flat across wavelength; rgb2spec would tint the antialiased edge.
`matte_sequence`'s module docstring already argues the same point for why source
bytes are read as coverage rather than decoded as sRGB.

### Third run: holdout over a 3200 K box, metered off a card, 2026-08-14

`/tmp/celcam-p22-01e-cuda`, 12/12 checks, alongside 34/34 fixtures and 299
tests. Two coupled changes, both forced by the finding above.

**The matte is a holdout, not an emitter.** Structure moved into a `mask` BSDF's
opacity, the light box behind it is a uniform 3200 K blackbody area emitter,
present in both passes and unlit in the reflected one so it still occludes the
apertures. Front lighting is a `constant` environment carrying the same
blackbody spectrum.

| | before | after | predicted for 3200 K |
|---|---|---|---|
| reflected layer ratio | 0.4783 : 0.8327 : 2.5110 | 0.8591 : 0.9880 : 1.1781 | 0.8574 : 0.9892 : 1.1791 |
| residual vs profile neutral | 2.33 stops | **0.39 stops** | 0.39 stops |

Exposure is now anchored on absolute blackbody radiance rather than an arbitrary
emitter scale, so `reflected_scale` reads 0.00149 rather than 5.89.

**Halation stops printing blue.** Measured as print-with minus print-without,
on a ring outside a bright aperture:

| | halo dRGB | R:G | R:B |
|---|---|---|---|
| equal-energy | 3.95e-05, 5.22e-04, 1.17e-03 | 0.08 | 0.03 |
| 3200 K | 7.60e-04, 7.00e-04, 4.10e-04 | 1.09 | 1.84 |

The red component rises 19x. Note the mechanism, because it generalises:
`halation_scale` scales `scatter_amount` as well as `halation_strength`, and
scatter is spectrally neutral in *exposure* but lands at each layer's own place
on its own H-D curve. With blue 2.9x hot and steep and red crushed in the toe,
a neutral redistribution printed as a blue halo -- on the layer whose halation
strength is exactly zero. The cast was not merely hiding the red halo; it was
relocating the effect into the wrong layer.

**The mask exposed a second defect: the meter was on the wrong surface.**
`reflected_scale` solved so the *reflected plate* hit profile neutral, which
meters the black holdout paint to midgrey by construction and cancels whatever
albedo `REFLECTED_FIELD_LEVEL` is given. This was always wrong; the cast hid it
by dragging printed luminance down, and removing the cast printed the closed
frame at 0.578 mean linear -- near white. Metering now reads an 18% grey card
under the same front lights, exactly as `ordinary_rostrum` does with its
`neutral_18` patch, and the paint falls the declared 2.848 stops below it. That
also removes a matte dependence the mask introduced: the reference frame is
chosen for the *most open* aperture, so its reflected plate is almost entirely
holes and the old meter would have read partial-coverage edge texels.

K75P mean linear, base axis, after both fixes:

| case | 6526 (closed) | 1516 | 1696 | 826 | 3331 (open) |
|---|---|---|---|---|---|
| base 0x | 0.0003 | 0.0989 | 0.1384 | 0.2800 | 0.2886 |
| base 0.5x | 0.0006 | 0.1009 | 0.1404 | 0.2807 | 0.2891 |
| base 2x | 0.0054 | 0.1094 | 0.1484 | 0.2828 | 0.2906 |

Mean sRGB codes on the closed frame: base 0x `[3.0, 3.1, 3.1]`, base 0.5x
`[4.6, 7.4, 6.2]`, base 2x `[22.3, 38.0, 38.3]`. Red is nowhere zero and B:R
runs 1.01 to 1.72 -- the declared 0.39-stop lamp/profile mismatch amplified
through the toe, which is the crossover behaviour the table two sections up
predicts.

**Consequence for the aesthetic decision, stated plainly.** The base axis is
now a much weaker lever than it was, because a 2.5% black holdout under front
lights genuinely contributes almost nothing next to a light box. The "natural
vignetting" human review liked at base 0.5x was substantially an artefact of the
mis-anchored meter. It survives at base 2x, which is 5% paint -- still a dark
holdout, so it remains a plausible rig choice rather than a fudge. If more
surround is wanted than that, the honest sources are lighter paint, a dimmer
box, or lens veiling glare from the coating stack that is currently unmodelled.

**Two things now known to be misnamed or misplaced, neither fixed here.**
`LIGHT_TO_REFLECTED_SCALE = 0.25` predates absolute radiometry: with both lamps
at the same blackbody radiance, their relative contribution follows from
geometry and albedo, and a residual constant should be named as a *lamp power
ratio* and point the other way, a light box being brighter than the front lights
rather than 4x dimmer. `REFLECTED_FIELD_VIGNETTE = 0.008` is a centre-to-edge
lighting falloff painted into the paint texture; it belongs to lamp geometry,
which `rostrum_envelope` already models as a declared illumination imbalance.

### Frozen tuple, 2026-08-14

Human review off `/tmp/celcam-p22-01e-cuda`, plus one targeted render of the
chosen combination, which the 1-D sweep never produced: **focus 1.0 mm, defocus
0.25x, exposure 2.0x, base 1.0x, halation 1.0x, lamp 3200 K.**

Exposure was raised from the 1.0x nominal because review found small elements —
the stars in frame 721 — lost at 1x. Re-measured at the chosen focus and defocus
rather than at the swept nominal, which changes the reading substantially: the
soft pass was doing most of the washing out, not the exposure.

| frame | exposure | mean linear | p99 | fraction above unity |
|---|---|---|---|---|
| 721 | 1x | 0.0312 | 0.2165 | 0.0000 |
| 721 | 2x | 0.0622 | 0.3964 | 0.0000 |
| 721 | 4x | 0.0971 | 0.5991 | 0.0000 |
| 826 | 1x | 0.1786 | 0.2341 | 0.0000 |
| 826 | 2x | 0.3545 | 0.4168 | 0.0000 |
| 826 | 4x | 0.5415 | 0.6204 | 0.0000 |

Nothing clips at any level, so the earlier reading that 2x and 4x blew out the
castle was the nominal 4 mm / 1.0x soft pass, not the exposure. 2x holds the
stars and keeps the castle edge; 4x pushes the open frame toward paper white.

The base axis was accepted as-is rather than tuned back toward the vignette
human review had liked, that vignette having been an artefact of the
mis-anchored meter. Physical accuracy was preferred over the look.

Carried into `p22-02`.

### Re-swept after the pitch fix, 2026-08-14 — awaiting review

The frozen tuple was chosen against a halation 3.1x too wide in film
micrometres (see `docs/CONVENTIONS.md`). With the pitch derived, the soft pass
is no longer competing with a veil that should not have been there, so both
defocus axes were re-swept together on source frame 3835 at the new pitch with
grain on. Only the defocused plate depends on the offset, so this is two renders
plus one per offset and then pure recombination; one preview scale for the whole
grid, taken from the current tuple, so no panel can brighten itself.

Edge is the mean absolute horizontal luma gradient — the quantity a veil eats,
and the reason 1.0x was rejected the first time.

| offset | 0.25x mean / edge | 0.5x mean / edge | 1.0x mean / edge |
|---|---|---|---|
| 1 mm | 217.0 / 6.05 | 230.0 / 5.13 | 240.5 / 1.66 |
| 2 mm | 217.1 / 6.05 | 230.5 / 5.23 | 242.3 / 1.76 |
| 4 mm | 217.0 / 6.08 | 230.7 / 5.43 | 244.7 / 2.04 |
| 8 mm | 216.1 / 6.10 | 229.6 / 5.62 | 245.8 / 2.67 |

Two things fall out, and the second reverses the p22-01 reading:

- **Weight is still the axis that matters.** Offset moves the frame mean by
  under 1 code value across 1-8 mm; weight moves it 217 to 246 and collapses
  edge from 6.05 to 1.66. That is the same conclusion as the original sweep.
- **At higher weight, a *wider* offset preserves more edge, not less.** At 0.5x
  the edge metric rises monotonically with offset, 5.13 to 5.62. A narrow soft
  image sits close enough to the silhouette to blur the silhouette itself; a
  wide one spreads the same energy as a global veil and leaves the edge alone.
  Visible in the panels: 4 mm / 0.5x has a mushy hem and staff, 8 mm / 0.5x
  keeps them crisp under a broader glow.

So the original choice of 1 mm was right *for* 0.25x and does not generalise.
Wanting more prominence means moving **both** axes, not just the weight.
Recommended for review: **8 mm / 0.5x** — a more prominent veil that still holds
more edge than the current 1 mm / 0.25x loses at any higher weight. 1.0x remains
rejected at every offset; the edge collapse is the veil eating the silhouette.

Contact sheet and panels at `/tmp/celcam-defocus-rejudge`.

**Frozen: 2.0 mm / 0.5x.** Review took the middle of the offset axis rather than
the 8 mm end this card recommended — 2 mm gives most of the prominence with a
tighter, more legible veil, and the edge cost against 8 mm is 5.23 against 5.62,
which is small next to the 5.13-to-1.66 collapse that rejecting 1.0x avoids. The
governing intent is that this demo is a proof that physical modelling looks
*different*, not that it matches the source PV, so the prominent end of the
plausible range is the right end to sit at.

The full frozen tuple is now **focus 2.0 mm, defocus 0.5x, exposure 2.0x, base
1.0x, halation 1.0x, lamp 3200 K, grain on, pitch derived (31.25 um/px)**.

### Shakedown result (synthetic stand-in, superseded by the above)

Run at production geometry on a **synthetic** stand-in silhouette sequence
(growing disc, swinging ribbon, one polarity inversion), because the Bad Apple
source had not yet been fetched. Every mechanical check passes and every number
below is from `/tmp/celcam-p22-01-shakedown/metrics.json`. The settings decision
still needs the real frames; the *budget* numbers do not.

**Convergence at 512x384** — the declared gate (p95 relative standard error
< 0.10, energy 95% CI half-width < 0.05, centroid standard error < 0.25 px)
passes at the lowest level tested:

| spp | p95 rel. stderr | energy 95% CI | centroid s.e. | passed |
|---|---|---|---|---|
| 512 | 0.0255 | 0.00012 | 0.0094 px | yes |
| 2048 | 0.0128 | 0.00008 | 0.0045 px | yes |
| 8192 | 0.0064 | 0.00002 | 0.0019 px | yes |

512 spp is selected. The Phase 18–21 habit of 1024–2048 spp was measured on
sparse point glints; a large-area emitter is a far easier estimator and does not
inherit it.

**Cost, and where it actually is.** 0.068 s per 512-spp render at 512x384 on the
4090; 14.6 s of GPU across 132 subpasses against **92 s wall**. The CPU film
chain dominates by roughly 5x — measured separately at 512x384: negative 0.121 s,
print 0.837 s, scan 0.323 s (1.28 s per endpoint), Eevee bloom 0.149 s, Gaussian
0.038 s. The suspicion that `bloom._gaussian_blur`'s `np.apply_along_axis` would
be the bottleneck was wrong; `PrintPipeline.process` is.

Extrapolated per-frame sequence cost with all six roles and both endpoints:
~0.41 s render + ~2.6 s film chain ≈ **3.2 s/frame**, so the full 6570-frame
piece at 30 fps is ≈ 5.8 h and a 12-fps cadence ≈ 2.3 h. Dropping an endpoint
halves the dominant term; dropping the ghost roles barely matters.

**Pass energy.** Ghost roles carry 0.080% (`light_ghost`) and 0.066%
(`defocused_ghost`) of transmitted energy; `light_direct` 53.2% and
`defocused_direct` 46.7%. p22-02 may drop the ghosts on this evidence, but the
saving is in renders, which are not the bottleneck.

**Disk.** 31 MB for the whole sweep. The 630 GB figure feared for a full-length
run assumed the Phase 20/21 preserve-every-float-stage habit; without it a
sequence costs ~300 KB/frame, i.e. ~2 GB for the full piece.

**Gaussian control.** Impulse-response sigma 46.68 px; the p16-01 image-space
estimator gives 0.50 px on the same rendered subject — degenerate, as predicted
from the geometry rather than only from a synthetic probe. Gain 6.706. No
endpoint pixel exceeds linear 1.0 anywhere in the sweep, at either endpoint.

**Geometry.** Object field half-extents 0.3197 x 0.2398 m, aspect 4:3, matte
reaching all four frame edges. Image orientation was checked separately with a
single-quadrant test matte: energy stays in the same quadrant, so the plate's
180-degree rotation already cancels the lens inversion and no presentation flip
is needed.

Open for the real run: the physical arm's surround goes strongly blue at the
K75P endpoint on a near-black reflected field. That is the projector-white
chromatic adaptation acting on an almost-unexposed area, and it is a human-review
question for the real frames, not a defect to fix here.

## Stopping rule

If one settings tuple passes human review, freeze it and move to p22-02. Do not
reopen the sweep to chase a look; a second sweep pass needs a stated reason that
the first one could not have answered.

## Non-goals

No fixture in `celcam validate`; no new numeric tolerance; no Ghost or streak
comparator arm; no motion blur, audio, temporal work or video assembly; no
driving an actual Blender/Eevee render for parity against `bloom.py`'s port
(deferred, worth doing later); no new film, printer or lens calibration; no
committing source frames or rendered output; no per-method eye-tuning outside
the declared sweep axes.


## The banding is the source's, and a better download does not fix it — 2026-08-14

Review saw contouring in the smooth field of the rendered frames and reasonably
suspected another accidental quantisation of the kind the film pitch turned out
to be. It is not one. Traced stage by stage:

- The **output** is thoroughly dithered. In the rendered smooth field one 8-bit
  step spans about **4 px**, and the grain/noise there measures **5.68 code
  values RMS** — five times the quantisation step. Our own 8-bit write cannot
  band at that noise level.
- No histogram plateaus, a smooth radial profile, and 6x6 box averaging plus a
  hard stretch leaves the halo clean.
- The **source frame** does band, visibly and hard. Its dark smooth ramp holds
  **41 distinct levels across a 2-48 range** with flat runs of 45-52 px on a
  single scanline, in clean staircase contours.

**The higher-quality download does not help, and the prediction that it would
was wrong.** The 480p source is 247 kbit/s; 1080p is 844 kbit/s, 3.4x, and the
whole file is 23 MiB. Fetched and compared on the same frame and region:

| source | field distinct levels | max gap | flat runs (px) | after ingest |
|---|---|---|---|---|
| 480p, 642x480 | 41 | 2 | 52, 45, 35 | 1970 distinct |
| 1080p, 1444x1080 | 40 | 2 | 105, 96, 80 | 2484 distinct |

The level count is **identical** — the longer flat runs are just 2.25x the linear
resolution making each band physically wider. The banding is not a bitrate
artefact; it is 8-bit quantisation of a very dark, very smooth ramp, where only
about 46 code values exist across the whole gradient. The larger downsample ratio
does dither slightly more, 2484 distinct against 1970 after ingest, which is a
26% gain and not worth 647 MB of frames. **Keep the 480p source.**

Why grain does not hide it: grain is spatially *uncorrelated* and the banding is
*correlated*, and the eye integrates over area to pull correlated structure out
from under uncorrelated noise well below the noise floor. This is the same reason
film grain never masked banding in practice.

Review also observed the banding weakening at higher gel loadings, and that is a
real mechanism rather than a coincidence: scattering spatially mixes adjacent
bands, which is exactly what the correlated structure is vulnerable to and the
grain is not.

Nothing to fix in the chain. Recorded because "there is visible banding" is a
reasonable thing to re-investigate later, and this is the answer.
