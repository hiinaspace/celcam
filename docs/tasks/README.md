# Task cards

Task cards are durable implementation and decision records. One card should be
small enough that a focused validation command decides whether it is done;
`TEMPLATE.md` defines the expected shape. Cards remain after completion because
they record provenance, validation strength, and non-obvious constraints that
should survive code changes. Current direction belongs in `CHARTER.md`, not here.

`DEFERRED.md` records cross-card findings and blockers. Resolved entries stay when
their failure mode could be reintroduced—for example the thin-volume ray-epsilon
problem—but stale scheduling language should be corrected when a blocker closes.

## Completed foundation

| Phase | Cards | Durable result |
|---|---|---|
| 1 | `p1-01`–`p1-06` | Spectral artwork, transmission, separated cels, lights, backlight, diffusion |
| 2 | `p2-01`–`p2-04` | Sourced prescription, paraxial/exact lens tracing, dispersion, finite imaging |
| 3 | `p3-01`–`p3-03` | Named ghost paths, coatings, rendered flare gates, acceleration decision |
| 4 | `p4-01`–`p4-03` | VISION3 exposure/development, halation/scatter, physical-scale grain |
| 5 | `p5-01`–`p5-03` | Kodak 2383 optical print chain and explicit display endpoint |
| 6 | `p6-01`–`p6-03` | Epsilon-safe carrier, spectral material boundary, historical-effects decision |
| 7 | `p7-01` | Rostrum target/report complete, including human review |
| 8 | `p8-01` | Static transmitted-light ladder complete; report migrated to Phase 10 endpoint |
| 9 | `p9-01` | Water-shimmer mechanism passed; historical/aesthetic match unvalidated |
| 10 | `p10-01` | TH-KG3 print and explicit K75P/D65 endpoints; Phase 14 reclassified timing as an internal K75P proxy |
| 11 | `p11-01` | Small-hole defocus, named ghost, halation, and re-exposure chart |
| 12 | `p12-01` | GPU-converged integrated dangerous-light still through the full chain |
| 13 | `p13-01` | Ordinary front-lit synthetic-cel rostrum calibration chart |
| 14 | `p14-01`–`p14-06` | Audited and retargeted internal camera/print calibration; physical acquisition gaps explicitly bounded or deferred |

The current release gate is `uv run celcam validate`: 34 fixtures spanning
analytic subsystem checks and integrated rendered checks. `uv run pytest` also
runs the unit and fixture tests. Tolerance policy and physical conventions live
in `CLAUDE.md` and `docs/CONVENTIONS.md`.

## Next card

`p18-01` accepts a static supersampled glint field and direct compound-lens bokeh
transfer. `p18-02` ranks and measures named ghosts but closes them as a bounded
negative result: the physical plates do not supply the expected repeated-source
vocabulary, historical production may be hybrid/authored, and no adequate oracle
exists. Defer physical ghosts like measured paint until acquisition evidence is
available. The next preferred milestone is a shot-level static ocean-shimmer
composition using the accepted direct focus/defocus and film response only.
`p19-01-static-ocean-shimmer-composition.md` passed only directionally. Human
review found incorrect layer topology, insufficient density, sky/island source
leakage, and an unsupported general bokeh pass. Correct those in
`p19-02-masked-dense-ocean-shimmer.md`; study star/diffraction vocabulary
separately in `p19-03-star-diffraction-isolation.md`.
Human review accepted the corrected p19-02 still compositions. Proceed with
`p20-01-fixed-support-shimmer-cadence.md`; keep the p19-03 diffraction study
separate.
Human review accepted p20-01 after replacing a traveling illumination field with
independent authored-point scintillation. Proceed with the isolated physical
sampling decision in `p19-03-star-diffraction-isolation.md`.
Human review found physical blade diffraction sub-resolution and identified a
finite FFT display-window border. Proceed with
`p21-01-shimmer-source-geometry-and-sampling.md` before choosing an authored
star, foil-facet, scrim, or diffuser mechanism.
Human review found compact circle, diamond and facet sources all plausible, but
the low-resolution Dragon Ball oracle cannot identify a unique apparatus.
Proceed with `p21-02-reference-conditioned-shimmer-mixtures.md`: compare coarse,
energy-matched source populations and stop at the smallest sufficient non-star
mixture rather than fitting pixels or claiming a historical rig.
Human review found the p21-02 source-family/radius differences visually erased
by the final chain, preferred 0.5x halation, and identified central density and
falloff as the remaining discrepancy. Proceed with
`p21-03-shimmer-density-envelope.md`, keeping matched-total-energy and fixed-per-
point-radiance sweeps separate.
Human review selected the p21-03 fixed-per-point, 0.5x-envelope, 2800-point case
and requested a narrow 3500-point bracket in motion. Proceed with
`p21-04-selected-shimmer-motion.md` at the reference GIF's exact 11-frame,
12.5-fps cadence.
Phase 21 closed with the accepted 2800/3500-point motion bracket. Phase 22 turns
the accepted dangerous-light chain onto an external silhouette animation as a
sequence of backlit holdout mattes, against matched Eevee and Gaussian
post-process baselines. Proceed with `p22-01-backlit-matte-sweep.md`; it freezes
one settings tuple and one carried pass set on stills before any clip is
rendered, because large-area backlight is a different regime from the small
apertures every earlier dangerous-light subject used.
Human review of p22-01 read the shoulder/defocus as excessive and asked for a
focus-offset axis, on the suspicion that a small shoulder carried mostly by
halation rather than defocus reads better; it also found ring contours on the
closed frame, traced in that card to the reflected field's 8-bit albedo, and a
blue cast with clamped red that must be resolved before the base level freezes.
Before the clip cards, `p22-0x-film-chain-lut.md` replaces the per-pixel spectral
film chain with a 3-D LUT over log layer-exposure — the chain is measured to be
pointwise in space, so this is exact in structure and 26x faster. Grain is
deliberately out of that path: sampling noise is already present, and synthesis
at the codec (AV1 film grain) is purpose-built for it. Registration jitter is
cheap and belongs in the clip card as a declared comparison, not in the still
sweep.

Keep analytic/monotonic release gates separate from historical-image comparison
and human aesthetic evaluation. Generative or vision models may help propose
hypotheses, create license-clean artwork, or triage outputs; they are not physical
ground truth and should not be direct inverse-rendering targets.
