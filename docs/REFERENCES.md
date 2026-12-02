# Local reference material

Cloned/downloaded outside the working tree, at **`/work/mirrors/`**, because the
remote-control server spawns a git worktree per session and anything inside the
tree dies with it. Not in `.gitignore` — it is not in the repo at all.

`/work` is the container rootfs and does not exist on every host this project is
worked from. On the NixOS GPU workstation the same material lives at
**`~/mirrors/`**; `fetch.sh` is host-agnostic, so refill with it rather than
assuming either path. Check which one exists before reaching for a paper.

Prefer these over recalled knowledge. Several Phase 0 conventions were
counter-intuitive and had to be measured; reading the actual source is cheaper
than rediscovering them.

## Mitsuba source, at the pinned version

```
/work/mirrors/mitsuba3        # shallow clone, tag v3.9.1 — matches the wheel
/work/mirrors/rgb2spec        # the sRGB→spectrum coefficient table generator
/work/mirrors/pbrt-v4         # sparse source clone; realistic-camera implementation
/work/mirrors/pbrt-v4-scenes  # sparse lenses clone; prescription data
/work/mirrors/spektrafilm     # commit 3bb2c2d; Phase 4 profile/code cross-check
```

**Pinned deliberately at `v3.9.1`.** Conventions differ between versions, so
`main` would be the wrong reference. If the wheel is ever unpinned, re-clone to
match — a docs/source mismatch is worse than no local copy.

Load-bearing things verified from this source rather than assumed:

| Claim | Where |
|---|---|
| The sRGB table is fitted under **D65** (`case SRGB: illuminant = cie_d65`) | `rgb2spec/rgb2spec_opt.cpp:114` |
| Mitsuba's own name for the plugin is `SRGBReflectanceSpectrum` — *reflectance* | `mitsuba3/src/spectra/srgb.cpp` |
| Boundedness is **structural**: the sigmoid `0.5·v/√(v²+1) + 0.5` maps ℝ→(0,1) | `mitsuba3/include/mitsuba/render/srgb.h:16-19` |
| `srgb` **throws** for input outside [0,1] unless `unbounded=true` | `mitsuba3/src/spectra/srgb.cpp:53` |
| Python-implemented sensors are registrable, and used in-tree | `mitsuba3/src/python/python/ad/loaders/ray_loader.py:131` |
| The official plugin guide is **C++ only** — Python plugins are undocumented | `mitsuba3/docs/src/developer_guide/writing_plugin.rst` |

**Never set `unbounded=true` on an `srgb` spectrum.** It defeats the exact
property the lift was chosen for (see `docs/tasks/p1-01-*`): bounded reflectance
that cannot emit energy the scene never supplied.

## Papers

```
/work/mirrors/papers/
  jakob2019-spectral-upsampling.pdf   # the p1-01 lift
  hullin2012-polynomial-optics.pdf    # Phase 2/3 acceleration lineage
  chen2026-lens-transport-maps.pdf    # Phase 3, arXiv 2605.04017; see below
  newson2017-film-grain.pdf           # Phase 4 grain
  kolb1995.ps                         # PostScript; no ghostscript in this container
  fetch.sh                            # re-run to refill; skips what it has
```

Chen et al. is **neural, not tabular**, despite the title: one tanh MLP regressor
(5 hidden layers, 32 neurons) plus a 2-layer MLP occlusion classifier, trained
*per light path* on ~81 M traced samples (4.27 GB regressor + 1.85 GB classifier
per path), fused into compute kernels in LuisaRender for 12-15x. Read
`docs/tasks/p3-03-*` before assuming any of it is cheap to adopt — the measured
lens share of a p22 render pass is recorded there, and it bounds the payoff.

Not obtained: Kolb 1995 as PDF (source is PostScript — the PBRT book covers the
same lineage freely at https://pbr-book.org, and `pbrt-v4/src/pbrt/cameras.cpp`
is the reference implementation), Steinert 2011 and Hanika & Dachsbacher 2014
(paywalled / no public URL found). `fetch.sh` records the working URLs; note that
several publisher landing pages need the real PDF path scraped out first.

Phase 3 follows Hullin et al., *Physically-Based Real-Time Lens Flare
Rendering* (SIGGRAPH 2011), author PDF:
https://resources.mpi-inf.mpg.de/lensflareRendering/pdf/flare.pdf. Its relevant
structural claims—ghosts are even-reflection paths through explicit lens
interfaces, with aperture occlusion, aberration, Fresnel products, and
anti-reflection coatings—match the named-path implementation here. Its images
use different/partly unknown prescriptions and scenes, so they are qualitative
corroboration rather than numeric golden data; the independent scalar tracer is
the numeric geometry/energy oracle.

## Calibrated film data

- **Kodak VISION3 500T:** the unmodified spektrafilm 0.3.2 profile at commit
  `3bb2c2d2801ff68b92019cf1dbcbb133d60832bc`, bundled under CC BY-SA 4.0. It
  contains 380–780 nm spectral sensitivity, dye and base density, and H-D curves.
  spektrafilm attributes its processed measurements to manufacturer datasheets
  and scientific literature; it does not publish per-point digitisation error,
  so the numeric values are a reproducible source but not metrological ground
  truth with known confidence intervals.
- **Spatial/grain priors:** Phase 4 follows the spektrafilm particle-count model
  and its 2026 generic VISION3 strong-antihalation preset. The ordering and scale
  dependence are testable; its particle sizes, blur widths and reflection
  strengths are modelling priors rather than stock-specific public measurements.
- **Kodak Vision 2383:** the unmodified spektrafilm 0.3.2 profile from the same
  pinned commit, bundled under CC BY-SA 4.0. It supplies print-layer sensitivity,
  H-D, dye-density, and base-density curves on 380–780 nm. Its metadata identifies
  TH-KG3 as reference printer illumination and K75P as viewing illumination.
- **2383 laboratory aim:** Kodak H-61B defines the processed-print LAD patch as a
  visual-neutral density of 1.0, corresponding to Status-A densities R/G/B =
  1.09/1.06/1.03. It also states that one printer-light trim is 0.025 log exposure
  and changes 2383 density by approximately 0.07 near aim. This is the independent
  calibration target for the print endpoint, not a license to fit arbitrary shots:
  https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-VISION-Color-Print-Film-H-61b.pdf
- **2383 printer conditions:** Kodak's current 2383/3383 technical sheet requires
  color timing relative to LAD, identifies additive or subtractive printing and
  UV filtration, and documents the usable exposure-time range. It does not specify
  one universal set of printer lights for every negative:
  https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION-Color-Print-Film-2383-3383-technical-information.pdf
- **Pinned spektrafilm print calibration:** commit
  `3bb2c2d2801ff68b92019cf1dbcbb133d60832bc` uses a normalized 3400 K source
  filtered by Schott KG3 (`TH-KG3`), fitted stock-pair CMY filtration, and a
  geometric-mean midgray exposure normalization. Its 500T→2383 neutral-filter
  values are C/M/Y = 0/44.6135/56.7641 CC. These are useful parity targets from a
  reference implementation, but fitted model parameters rather than Kodak
  measurements.
- **Kinoton 75P projector spectrum:** Colour 0.4.7's open
  `SDS_LIGHT_SOURCES['Kinoton 75P']` dataset, resampled to the stock's 5 nm grid
  and bundled under Colour's BSD-3-Clause license. This defines the spectral
  viewing illuminant; it does not model projector optics or auditorium flare:
  https://github.com/colour-science/colour

## Data still to source

- **Phase 2 baseline lens:** official `mmp/pbrt-v4-scenes` lens subset at commit
  `30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572`.
  `lenses/dgauss.50mm.dat` identifies the Tronnier D-Gauss F/2 22° HFOV from
  U.S. patent 2,673,491 / *Modern Lens Design* p.312. Its scalar indices are
  useful for monochromatic geometry but contain no dispersion data.
- **Phase 2 glass data:** the example table in expired U.S. Patent 2,673,491
  supplies `n_d` and `V_d` for all six elements and matches the rounded PBRT
  prescription. The committed catalog preserves the patent URL and assignments.
- **Remaining printer/projector calibration:** Phase 10 now carries TH-KG3/filter
  spectra, LAD timing, and a K75P viewing spectrum. Absolute lamp/exposure geometry,
  Status-A densitometer response curves, projector optics/flare, and a calibrated
  scanner remain unsourced.

## Late cel-era Japanese material/camera baseline

- Kim & Mitsumata, “Toward a Phenomenological and Polymer-chemical Study of
  Animation Cels” (Japanese Journal of Animation Studies 21(2), open access),
  studies Japanese production materials retained from 1970s–1990s work and
  emphasizes the transparent/colorless polymer sheet and reverse-side paint:
  https://doi.org/10.34370/jjas.21.2_13
- Niigata University animation archive material history identifies cellulose
  triacetate/Fujitac as the dominant Japanese carrier and reports 117/125 µm as
  common gauges. This is production-history evidence, not optical metrology:
  https://blog.loppo.co.jp/look-up-animation-cel/
- Generic clear cellulose triacetate literature reports refractive index
  1.47–1.48 and visible total transmission 87–90% including interfaces. Phase 6
  uses their midpoints as an explicitly labelled proxy:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC5394688/
- CEL LAB's craft description and Katsuhisa Yamada's Asahi Film recollection
  describe Japanese “anime color” as vinyl-based water-soluble acrylic / opaque
  vinyl acetate resin plus acrylic, applied flat without visible brush variation:
  https://cel-lab.com/en/about/cel/
- Japanese animation-camera research documents multiplane filter work and
  transmitted-light effects at Toei; period-specific accounts of 1987's *Royal
  Space Force* document pinhole screens and slit-scan. These support shot-authored
  physical masks/effects, not a universal “anime diffusion” preset:
  https://database.jsas.net/mapping/en/items/ar0022002009

## Phase 6 calibration gaps

- No open stock-specific reflectance/transmittance spectra were found for Stack,
  Taiyo Color, or Fujitac-era painted cels. `SpectralPaint` is the ingestion
  boundary; a real palette requires spectrophotometer measurements and sample
  provenance.
- No measured animation-cel haze/roughness distribution was found. The carrier
  proxy is smooth; nonzero roughness deliberately refuses to render until a
  validated paired-interface rough-transmission model and data exist.

## Rostrum-camera benchmark and transmitted-light sources

- Animation Obsessive, “Dangerous Light,” describes the operational structure
  relevant to the first reference benchmark: ordinary artwork exposure followed
  by one or more holdout-matte backlight exposures with color and optional
  diffusion/defocus. Its aesthetic analysis is a useful hypothesis source, not an
  optical or film-chemistry ground truth:
  https://animationobsessive.substack.com/p/dangerous-light
- Watanabe, *Japanese Journal of Animation Studies* 17(1), records analog camera-
  department vocabulary including diffusion/fog/cross filters, wave glass,
  incident-light flare, outline/silver-foil transmitted light, and shimmering-sea
  transmitted light. This is the strongest public checklist found for the
  style-neutral effects chart and temporal follow-on:
  https://www.jstage.jst.go.jp/article/jjas/17/1/17_25/_pdf
- Watanabe's later production-history account distinguishes ordinary wave glass
  (moved upward in front of the lens to distort the whole image) from transmitted
  light, while listing `wave-glass transmitted light` among variants used for sun,
  flame, and sparkling water. This supports a combined operation but does not
  specify the water matte geometry or exposure values:
  https://shonan-it.repo.nii.ac.jp/record/2000214/files/069-083_%E6%B8%A1%E9%83%A8%E8%8B%B1%E9%9B%84_%E6%97%A5%E6%9C%AC%E3%81%AE%E5%95%86%E6%A5%AD%E3%82%A2%E3%83%8B%E3%83%A1%E3%83%BC%E3%82%B7%E3%83%A7%E3%83%B3%E5%88%B6%E4%BD%9C%E3%81%AB%E6%96%BC%E3%81%91%E3%82%8B%E3%83%87%E3%82%B8%E3%82%BF%E3%83%AB%E5%8C%96%E3%81%AB%E3%82%88%E3%82%8B%E6%98%A0%E5%83%8F%E8%A1%A8%E7%8F%BE%E3%81%AE%E6%BC%94%E5%87%BA%E6%8A%80%E8%A1%93%E7%A0%B6%E7%A9%B6.pdf
- The CoreRETAS special-effects course preserves the analog construction behind
  its digital wave-glass operation: uneven glass, or oil between two blank cels,
  was moved in front of the lens; its displacement map is slid frame by frame.
  Treat its downloadable example as technique evidence unless its asset license is
  independently established:
  https://howto.clip-studio.com/library/page/view/retasstudio_cr_sfx_00_001
- Contemporary camera-department vocabulary calls distant-sea shimmer `wave-chira`
  and describes it as `sudare-biki` (sliding-blind) transmitted light. This is a
  promising matte-family hypothesis for a representative composite, but the public
  example is commentary rather than a measured historical rig:
  https://usapen3.hatenablog.com/entry/2016/12/18/234110
- The user-supplied Blender reconstruction accurately describes the broad two-pass
  structure—ordinary cel plus a backlit matte combined by double exposure—then
  deliberately replaces the photographic mechanisms with Eevee post-process
  bloom. It is a useful perceptual baseline, not historical or optical evidence:
  https://www.youtube.com/watch?v=RSkk5MDmfz0
- The Anime & Manga Stack Exchange thread collects useful 1990s reference frames
  and illustrates that superficially similar glow may come from airbrush, underlit
  mattes, multiple exposure, diffusion, or painted flare cels. Its answers are
  informed reconstructions without shot-specific production records, so retain the
  frames as comparison candidates rather than ground truth:
  https://anime.stackexchange.com/questions/42151/how-was-this-glow-effect-created-in-cel-shaded-anime
- PBRT's realistic-camera implementation is an independent sequential compound-
  lens reference for finite focus and exit-pupil sampling. Mitsuba's documented
  thin-lens sensor supplies a simpler aperture-shaped defocus oracle. Use both to
  isolate direct bokeh before adding internal-reflection ghosts:
  https://pbr-book.org/3ed-2018/Camera_Models/Realistic_Cameras
  https://mitsuba.readthedocs.io/en/latest/src/generated/plugins_sensors.html
- *Animation Photography Techniques, Second Edition* gives a practitioner-level
  account of multiple exposure and a two-level underlit stand, including light
  containment, diffusion, and empirical exposure testing. It concerns small-
  format practice, so do not silently generalize its lamp/camera settings to a
  Japanese studio 16/35 mm pipeline:
  https://w.wafl.jp/~kei/satsuei/satsuei1_5.html
- Hikawa's animation-history column explains the reflected-light pass, reversed
  holdout matte, under-table light, color filter, and multiple exposure used for
  localized transmitted light:
  https://anime.eiga.com/news/column/hikawa_rekishi/105883/
- Published books worth consulting if available, but not treated as open numeric
  sources: Mindy Johnson's *Ink & Paint* and BNN's *Studio Ghibli no Satsueijutsu*
  on photography director Atsushi Okui.

Benchmark evidence should be labelled in descending order: analytic/measured
truth, documented physical operation, provenance-matched historical material,
human perceptual comparison, and model-assisted hypothesis or triage. Never use a
generated “90s anime” frame as physical ground truth or a direct fitting target.
