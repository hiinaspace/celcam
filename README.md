# cel-camera-sim

Physically modeled cel-animation photography. Spectral light transport through a
simple cel scene, a compound lens, and photographic film — so that changing a
lens prescription, an aperture, a coating, a diffusion sheet, an exposure or a
film stock changes the image for the same physical reason it would in an analog
animation camera, rather than through a stack of independent post-processing
effects.

Built on [Mitsuba 3](https://mitsuba-renderer.org/) + Dr.Jit. See `CHARTER.md`
for scope, design principles and the phased plan; `docs/CONVENTIONS.md` for
units, coordinate frames and the spectral-band conventions.

**Status: Phase 13 complete** — the spectral cel scene feeds a sourced
double-Gauss sensor with physical exposure, patent-derived dispersion, and
explicit low-order ghost paths. Field angle, aperture, prescription, exposure,
Fresnel energy, and simplified spectral coatings change flare through traced
optics rather than image-space primitives. Measured VISION3 500T layer
sensitivities and H-D/dye curves now turn that film-plane exposure into a
spectral negative, with pre-development scatter/halation and physically scaled
stochastic grain.
That negative is now a spectral filter in an explicit optical-printer model:
an internally K75P-neutral TH-KG3 printer with spectral CMY controls exposes Kodak 2383. Named
K75P-projector and D65-scan endpoints keep chromatic adaptation explicit.
Real-gauge late-cel-era carrier parameters now use an epsilon-safe analytic
thin-sheet model, and measured paint spectra can bypass RGB metamer lifting.
Stock-specific Japanese animation-paint spectra remain a calibration-data gap,
not a hand-authored preset disguised as a measurement.
The style-neutral rostrum benchmark now carries a procedural camera chart through
scene exposure, negative development, optical print, and display, with numeric
checks separated from an explicit human visual-review list.
A static transmitted-light benchmark adds separately rendered reflected, sharp-
matte, and physically diffused passes in linear film exposure before development.
Its report now uses the K75P-neutral-proxy adapted-K75P endpoint and separately labels a
shared no-backlight-balanced ladder for judging light structure.

## Quick start

```sh
uv sync
uv run celcam doctor      # verify the environment (run this first)
uv run celcam validate    # the gate: every fixture, numeric pass/fail, ~25s CPU
uv run pytest             # unit tests + the same fixtures
uv run celcam rostrum     # Phase 7 chart, metrics, and visual-review sheet
uv run celcam dangerous-light  # Phase 8 transmitted-light ladder
uv run celcam water-shimmer    # Phase 9 temporal strip and local frame player
uv run celcam dangerous-light-still --variant cuda_ad_spectral
uv run celcam ordinary-rostrum --variant cuda_ad_spectral
```

On NixOS, enter the pinned project environment first with `nix develop`. It
supplies Python 3.13, LLVM 19, uv, the C++ runtime required by the binary wheels,
and NixOS NVIDIA driver-library wiring. `celcam doctor --variant
cuda_ad_spectral` performs a real CUDA kernel computation rather than trusting
the variant list.

`celcam validate` prints a table with a `worst` column — how close each fixture
came to its tolerance — and writes a full manifest per run under `/work/cel-runs/`
(git SHA, package versions, resolved scene spec, seed, timings, every metric).

Other commands: `celcam list`, `celcam render <scene.toml>`,
`celcam compare a.exr b.exr`, `celcam bless`.

### CPU shot preview and grain

```sh
uv run celcam preview shot.toml --out out/preview --width 1024 --grain exact
uv run celcam preview shot.toml --out out/preview-fast --grain fast
uv run celcam preview shot.toml --out out/preview-clean --grain off
```

The preview builds approximate 2D exposure plates, then uses the traced shot's
negative, print and K75P scan. `exact` is the default: the same stock, physical
film pitch, grain structure and shot seed use the tracer's grain code. Identical
exposure plates produce identical grain and prints. Changing resolution changes
the sampled field and per-pixel variance while preserving cloud sizes in film
micrometres. All modes respect `[film].grain = false`.

`fast` fits noise strength across 33 flat-field density levels and the radial
noise spectrum from the exact configured grain. It applies independent seeded
256-pixel noise tiles per layer with piecewise-linear density scaling, inspired
by AV1 film grain synthesis. Fitting is cached per stock, grain parameters and
physical pitch. Warm synthesis is cheaper at preview width; first use also pays
for fitting. The tile repeats and does not reproduce the exact grain pattern or
all higher-order statistics. `off` suppresses grain. Stage timings and the
effective grain mode are recorded in `metrics.json`.

For a CPU-only profile and 1:1 comparison packet (no tracing):

```sh
OPENBLAS_NUM_THREADS=1 uv run tools/preview_grain_report.py shot.toml \
  --traced path/to/traced-output --out out/preview-grain
```

The optional trace must be 1024 pixels wide with a matching archived TOML SHA256
and seed. Without `--traced`, the packet compares exact and fast only. The report
includes warm/cold grain cost, flat-field standard deviations and radial power
spectrum differences. For a sandbox without `/work`, set `CELCAM_RUN_ROOT` to
a writable scratch directory when running the full test suite.

### Drafts and draft loops

`celcam draft` is the same preview made fast enough to choose with: held artwork is
composited once and kept in `~/.cache/celcam/draft`, and the film steps use tables and one
FFT per channel.

```bash
uv run celcam draft shot.toml --out out/draft                # one frame, 512 px
uv run celcam draft frames/f*.toml --out out/loop --fps 24   # frames and loop.mp4
```

On eight reference shots, a warm frame takes 0.2 to 0.3 s at 512 px and 0.6 to 1.7 s at
1024 px, against about 9 s for a warm trace (GPU) and 5 s for `celcam preview`. Wherever two
traces with different seeds agree on which of two prints is brighter, more contrasty, more
colourful or glows more, the 1024 px draft agrees too in 164 of 165 pairs across shots and
1250 of 1255 pairs across settings of one shot (`tools/preview_rank`).

Do not judge these from a draft: grain and fine texture (127 of 146 pairs), the darkest
blacks, small highlights at 512 px, the shadow a raised layer casts on the level below, and
the outermost edge of the frame.

## What is checked

Analytic fixtures, graded against closed form rather than against a saved image:

| fixture | claim |
|---|---|
| `f00_pinhole_projection` | image geometry matches the analytic perspective projection |
| `f01_white_furnace` | a unit-albedo convex diffuse body in a uniform field is invisible |
| `f02_inverse_square` | point-source irradiance falls as 1/d², absolutely and as a ratio |
| `f03_cosine_falloff` | Lambert's cosine law across incidence angle |
| `f10_fresnel_dielectric` | our Fresnel implementation vs Mitsuba's, plus R+T=1, Brewster, TIR |
| `f20_determinism` | renders are bit-identical across reruns and thread counts |
| `f21_spectral_band_convention` | spectral bands stay unnormalised; channel identity survives EXR |
| `f22_golden_image` | full transport path matches the committed golden |
| `f30_rgb_spectral_lift` | RGB reflectance lift vs an independent CIE/D65 integral |
| `f31_transmission` | Beer–Lambert thickness, spectral direction, and carrier energy |
| `f32_artwork_plane` | real PNG texture path and spectra-before-filtering behavior |
| `f33_cel_separation` | separated-layer penumbra width and shadow displacement |
| `f34_spectral_emitters` | absolute Planck radiance, clamp, and transmitted backlight |
| `f35_diffusion` | rough/slab limits, conservation, and transport-dependent spread |
| `f36_thin_cel_carrier` | real-gauge CTA proxy versus analytic paired-interface transport |
| `f37_spectral_paint_override` | supplied paint spectra survive the renderer unchanged |
| `f40`–`f45` | paraxial/exact compound-lens geometry, radiometry, dispersion and imaging |
| `f50`–`f51` | named ghost geometry/energy and rendered ghost movement |
| `f60_film_layer_exposure` | measured 5219 sensitivities from render through H-D development |
| `f61_negative_print_chain` | camera exposure through negative, printer, 2383 and display |
| `f62_print_timing_decomposition` | 500T→2383 scalar/K75P-proxy timing, TH-KG3/CMY controls, and K75P/D65 endpoints |
| `f70_rostrum_suite` | style-neutral target through scene, negative, print, and display |
| `f71_dangerous_light` | multi-pass reflected/sharp/diffused exposure before film |
| `f72_water_shimmer` | moving transmitted-light matte through a wave-glass proxy and film |
| `f73`–`f74` | transmitted-highlight optics and an integrated dangerous-light still |
| `f75_ordinary_rostrum` | front-lit synthetic bitmap cel through the compound lens and photo chain |

Every tolerance carries a comment naming its source — Monte Carlo noise, pixel
footprint, float precision or path truncation. **Tolerances are physics claims
and are not to be loosened to make a check pass**; see `CLAUDE.md`.

## Layout

```
src/celcam/
  env.py          celcam doctor — environment verification
  units.py        the single unit-conversion point
  determinism.py  variant, seed and thread-count policy
  scene/          typed scene spec (pydantic) -> Mitsuba scene
  render.py       render entry point
  imageio.py      EXR I/O with spectral band identity preserved
  metrics.py      comparison metrics and the check log
  manifest.py     experiment manifests
  optics/         analytic optics, prescriptions, exact ray tracing and sensor
  film/           negative-stock profile, spatial exposure effects and development
  materials/      calibrated/provenance-bearing cel carrier and paint models
  benchmark/      integrated rostrum target, metrics, and review report
  fixtures/       the graded experiments
docs/
  CONVENTIONS.md  units, frames, spectral bands — read before writing a fixture
  tasks/          task cards for delegated work
probes/           feasibility probes and their recorded findings
```

## License / contact

**GPLv3** — see `LICENSE`.

Chosen deliberately, and it is a departure worth explaining: this author's default
for projects like this is UNLICENSE/CC0. GPLv3 is here because Phase 4 needs film
sensitometry, and the practical source of *digitised* Kodak data is
[spektrafilm](https://github.com/andreavolpato/spektrafilm). Its software is
GPLv3; its profiles are separately licensed CC BY-SA 4.0.
Rather than reimplement from plots in Kodak PDFs — where the digitisation error is
hard to bound, and this project's tolerances are required to name their residual
cause — the project adopts GPLv3 so that data and code can be used directly.

The bundled `kodak_vision3_500t.json` is an unmodified spektrafilm profile by
Andrea Volpato, retained at its original precision and under CC BY-SA 4.0; its
full license is bundled beside it. So the project licence follows from a
physics-data and implementation decision, not a philosophical one. If a future
version drops the spektrafilm dependency entirely, relicensing project code to
CC0 would be consistent with the author's intent.

Hiina <hiina@hiina.space>
