# Task card: p22-02 — backlit matte short clip

## Goal

Render two short clips from the frozen p22-01 tuple, assemble them for review,
and produce the measured timing report that p22-03's full-piece budget decision
depends on. The still sweep answered what one frame should look like; this card
asks the questions only motion can answer — whether the shoulder pumps as the
polarity inverts, whether registration jitter reads as film or as a defect, and
what a frame actually costs.

## Evidence boundary

Unchanged from `p22-01`, and it is the whole of the boundary: the credit chain,
the external `--frames-dir`, no source frames or rendered output in the tree,
and publication as a separate unresolved decision. The PV is a matte source, not
an oracle. Nothing here calibrates against it.

## The frozen tuple

Carried from `p22-01` human review, and **fixed across every frame of both
clips**. No per-frame or per-cut auto-exposure: that is the single most likely
way to manufacture temporal flicker that looks like a physics result and is not
one.

| setting | value | why |
|---|---|---|
| focus offset | 2.0 mm | re-judged after the pitch fix; at 0.5x weight edge retention *rises* with offset, so a wider soft image veils around the silhouette instead of blurring it |
| defocus weight | 0.5x | the axis that actually matters; 1.0x still rejected at every offset (edge collapses 5.2 to 1.8) but 0.25x undersells the effect this demo exists to show |
| film pitch | 31.25 um/px | derived from the 20 mm diagonal at 512x384, not declared; see `docs/CONVENTIONS.md` |
| grain | on | the negative's own particle model, per-frame seed |
| exposure scale | 2.0x | measured at the chosen focus/defocus rather than at nominal: stars in frame 721 are readable, the castle keeps its edge, and `frac_above_unity` is 0.0000 |
| base scale | 1.0x | the honest albedo after the p22-01 metering fix; the surround is a 2.5% black holdout and contributes little, which is what such a holdout does |
| halation scale | 1.0x | a stock property, not a style knob — see below |
| lamp | 3200 K | rig guess, declared, leaving a measured 0.39 stops against the profile neutral |

**Halation is not swept here and should not be.** `HalationSpec`'s own docstring
calls its values plausible priors rather than measurements, which makes the
`p21` 0.5x acceptance an exploration of a prior's uncertainty band rather than a
choice of look. Those are different activities and only the second belongs in a
clip. p22 runs the prior at 1.0x and says so.

## The carried pass set, still open

p22-01e measured the role energies: `light_direct` 52.4%, the defocused pair
46.0%, `reflected_direct` 1.2%, and the two ghost passes 0.2% each. Six passes
per frame at 72 ms is 432 ms, and dropping both ghosts would cut a third of the
GPU time for 0.4% of the energy.

Do not drop them on that number alone. Energy fraction is the wrong metric for a
ghost: it is structured, localised flare, and it is visible precisely because it
sits where nothing else does. That is also the entire reason the compound lens
models named ghost paths rather than a veiling constant. Decide this by
rendering one clip both ways and looking, and record which it was — the honest
form of "justified by these numbers, not by eye" is that the numbers say the
question cannot be settled by energy.

## The two clips

Selected by measurement, for what they stress:

1. **A polarity inversion**, source frame 781, 30 frames. The shoulder and
   halation behave differently over a large white field than a large black one,
   and the transition is where a fixed exposure is most likely to look wrong.
   Rendered; the transition turned out to be a wipe across output frames 19-21
   rather than the hard cut the coarse scan suggested.
2. **A quiet passage**, source frame 3835, 150 frames, 10 s. Registration jitter
   and lens ghosts are both motion-legible, and the inversion clip proved a poor
   place to judge either: it carries so much subject motion that a sub-pixel shift
   disappears underneath it.

The quiet passage was found by scanning every 6th source frame at 64x48 for the
lowest mean frame-to-frame change over a 10 s window, subject to the window
holding real content and no hard cut. It measures 0.0728 against the inversion
clip's 0.0973, and its coverage stays within 0.490-0.960 throughout: a bright
field carrying dark silhouettes, no polarity flip, edges everywhere for
registration to show on and little else moving. The quietest qualifying window is
2971 at 0.0625, coverage 0.156-0.458 — stiller, but carrying less edge, so it is
the fallback rather than the default.

Bad Apple has no 10 s window that is both quiet *and* non-empty by a strict
threshold; the piece is relentlessly busy by design, and the only genuinely still
passages are the near-black frames at the end.

Cadence: **15 fps, every second source frame.** The source is 29.97 fps
(`30000/1001`, 6955 frames, 232 s), so 15 fps is an exact integer decimation and
is "on twos" relative to the source — the cel cadence. 12 fps is *not* cleanly
available from this source: it needs every 2.4975th frame, which means either
uneven frame selection or resampling, and either would put judder into the
result that could be mistaken for a rendering artefact.

## Registration jitter, as a declared comparison

A real rostrum registers each cel on pegs, and the residual is a sub-pixel
translation that changes every frame. It is cheap to model and it is one of the
few remaining things that separates this from a digital composite. It is
rendered as a **comparison arm**, not folded into the baseline: one clip with
jitter and one without, same frames, same exposure, so the reviewer can say
whether it reads as film or as a defect.

Amplitude is a declared rig guess in the p22-01 sense, recorded in metrics, and
applied as a translation of the matte before ingest so it goes through the same
area resample every other frame does.

## Gate

Mechanical checks only, as `p22-01`. No numeric tolerance, nothing enters
`celcam validate`.

```python
checks = {
    "matte_hashes_are_unique_per_frame": ...,
    "exposure_transform_is_fixed_across_every_frame": ...,
    "no_per_frame_renormalisation": ...,
    "frozen_tuple_matches_p22_01": ...,
    "jitter_arm_differs_only_by_registration": ...,   # same source frames, same settings
    "cadence_matches_declared": ...,                  # ffprobe frames / fps / duration
    "all_outputs_are_finite": ...,
}
```

`human_review` carries the aesthetic questions and never changes pass/fail:
whether the shoulder pumps across the inversion, whether jitter reads as film,
whether 2x holds the small elements in motion as it does in the still.

## Metrics

Per-frame render seconds (`RenderResult.seconds` already carries them), plus
separately timed film-chain and bloom stages, because p22-03's budget rests on
them. The measured baseline from p22-01e on the 4090, 512x384:

| stage | cost |
|---|---|
| render, median per pass | 72 ms |
| film chain, per frame per endpoint | 703 ms |
| — of which halation (spatial, not LUT-able) | 41 ms |
| — of which develop, print and scan (per-pixel) | 661 ms |

Six passes per frame at the frozen tuple, so **the film chain is already 1.6x
the render cost at one endpoint**.

### The parallelism prediction was wrong

This card first claimed frame-parallelism would take the full piece from 40.8 min
to about 2.6 min on 16 cores. Measured, at 512x384, both endpoints from one
negative:

| workers | 16 frames | speedup | efficiency |
|---|---|---|---|
| 1 | 15.65 s | 1.0x | 98% |
| 2 | 10.09 s | 1.5x | 76% |
| 4 | 8.83 s | 1.7x | 43% |
| 6 | 11.15 s | 1.4x | 23% |
| 8 | 14.22 s | 1.1x | 13% |

**Peak is 1.7x at four workers, and it degrades beyond that.** The chain is
memory-bandwidth bound rather than compute bound: it streams (h, w, 81) float64
spectral arrays, 127 MB apiece, through elementwise operations, and extra cores
buy no extra bandwidth. Defaulting the pool to the core count would have been
worse than running serially.

So the full piece is about 24 min of film chain, not 2.6, which **reverses the
recommendation**: the 3-D LUT is the better option for p22-03 after all, because
it collapses exactly the 81-wavelength streaming that is the bottleneck. It still
cannot absorb halation and still needs verifying against the exact path before
use. Recorded here rather than quietly fixed, because the prediction was made in
this card and a reader is entitled to see it fail.

Two other measurements worth carrying:

- Both endpoints come from **one** worker call. Halation, development and
  printing are 455 of the 703 ms and are shared; only the 248 ms scan is
  per-endpoint. One job per endpoint would redo that work and pickle the same
  4.7 MB array twice.
- The film chain is not pure numpy, though it looks it. `scan_spectral_density`
  reads the CIE observer from Mitsuba's tables, so a worker needs a *vectorised*
  variant set — a scalar variant's `mi.Float` will not take the wavelength grid.

## Result, 2026-08-14

`/tmp/celcam-p22-02-cuda`, 9/9 checks. Source frames 781-839 on twos, 30 output
frames at 15 fps, four arms, both endpoints, 512 spp.

Sample count is 512 rather than the 2048 first written here: the p22-01e
convergence ladder passed at 512 (p95 relative stderr 0.0235, energy 95% CI
half-width 6.7e-05, centroid stderr 0.0049 px), and using 2048 would have been
4x the samples the measurement licenses.

| stage | wall |
|---|---|
| 541 render passes, median 52 ms | 37.1 s |
| 120 film-chain evaluations, 4 workers | 106.0 s |

The polarity change is a **wipe** across output frames 19-21, not the hard cut the
coarse scan suggested. Baseline K75P frame means run 0.049-0.056 before it, drop
to 0.009 through the dark passage, and settle at 0.354-0.359 after — a 39.7x
swing under one fixed exposure, with the post-wipe frames flat to within 1%. No
pumping.

## Delivery grain, measured 2026-08-14

`NegativePipeline` carries a real grain model — the spektrafilm particle-count
model, on by default everywhere else in the repo — and both p22 benchmarks pass
`grain=None`. That stays true here. The clip's grain is instead an **AV1
delivery-stage** choice, which is a different claim: AV1 grain synthesis is a
normative *decode-side* post-process, so the strength lives in the bitstream
header and no rendered pixel changes. A player that ignores it shows the clip
ungrained. The two are not substitutes and the card should not pretend they are.

Encoded with `libsvtav1 -preset 4 -crf 18` and
**`film-grain-denoise=0`**. The default of 1 denoises the source before coding
and re-synthesises grain over it, which would strip both the rendered detail and
the path tracer's own sampling noise. Measured, the flag changes only how much
detail is discarded — coded-vs-source RMS 1.69 at denoise=0 against 1.97 at
denoise=1, level 50 — and leaves the synthesised amplitude alone (1.5978 vs
1.5961). It costs about 6% bitrate, which is not a reason to lose detail.

Amplitude measured by decoding each file twice, `-filmgrain 1` against
`-filmgrain 0`, and differencing; 8-bit code values, chroma-averaged, over all
150 frames:

| level | RMS | lag-1 ACF | lag-2 ACF | shadow | midtone | highlight |
|---|---|---|---|---|---|---|
| 4 | 0.686 | 0.052 | -0.012 | 0.392 | 0.540 | 0.738 |
| 8 | 0.978 | 0.083 | -0.011 | 0.632 | 0.972 | 1.040 |
| 12 | 1.078 | 0.131 | -0.003 | 0.724 | 1.169 | 1.141 |
| 20 | 1.167 | 0.165 | 0.005 | 0.833 | 1.395 | 1.224 |
| 30 | 1.213 | 0.203 | 0.021 | 0.927 | 1.587 | 1.258 |
| 50 | 1.311 | 0.302 | 0.087 | 1.110 | 1.949 | 1.333 |

**`film-grain=N` is not primarily an amplitude control.** Amplitude not quite
doubles across a 12.5x parameter range. What moves is grain *size* — lag-1
autocorrelation 0.052 to 0.302, from near-white per-pixel noise to visibly
clumped — and tonal placement, which flips from highlight-peaked at level 4
(0.74 against 0.39 in shadow) to midtone-peaked at level 50 (1.95 against 1.33
in highlight). Midtone-peaked is the film-like placement, so the higher levels
are more film-like in *where* the grain sits, independent of how much there is.
Read "strength" here as coarseness.

Both endpoints, seven levels, plus H.264 bakes with the grain already applied
for players that ignore the header, at `/tmp/celcam-p22-02-grain` with an
`index.html` comparison page. The bakes cost 0.9-2.9 MB against the AV1's
constant ~260 KB, which is the entire argument for synthesis: grain is
expensive to code conventionally and free to signal.

`human_review`: which level, and whether the clip wants delivery grain at all
given the negative's own model is available and physical.

### The physical model beats it, and costs almost nothing

A/B on source frame 3835, one frame, K75P endpoint, same preview scale for both
so grain cannot move its own normalisation. Same axes as the AV1 table above:

| grain | RMS | lag-1 ACF | shadow | midtone | highlight |
|---|---|---|---|---|---|
| AV1, level 50 (the ceiling) | 1.311 | 0.302 | 1.110 | 1.949 | 1.333 |
| physical, 31.25 um/px | 4.137 | -0.002 | 1.339 | 4.741 | 4.245 |
| physical, 10.0 um/px (as coded) | 11.606 | 0.021 | 4.068 | 14.761 | 12.410 |

At the geometrically correct pitch the particle model is **3.2x** AV1's maximum,
and it is midtone-peaked out of the H-D curve and particle statistics rather
than out of a preset table. It costs **35 ms per frame** — 363.7 ms against
328.8 ms for the whole chain, about 10% — which is not a reason to prefer a
codec feature. It must take a per-frame seed: `NegativePipeline.seed` defaults
to 0, and a fixed seed would freeze the grain into a dirty-gate pattern.

AV1 wins on exactly one axis, spatial correlation: 0.302 against ~0.0. But
per-pixel independence is the physically right answer here — silver halide
grains are sub-micron to a few microns against a 31 um pixel, so grain structure
lives well below the sampling grid, and AV1's clumping is closer to a scanner or
enlargement artefact than to the negative.

**Which pitch is a separate and larger question.** See `docs/CONVENTIONS.md`:
10.0 um/px is hardcoded in every benchmark, is not derived from the film, and
also makes halation 3.1x too wide. The clip A/B is worth rendering only after
that is settled, because the two candidate pitches differ by more than grain.

## Result, quiet clip at the corrected pitch, 2026-08-14

`/tmp/celcam-p22-02-final`, **9/9 checks**. The first clip that is right end to
end: pitch derived (31.25 um/px, so halation at its declared 50 um rather than
156), the negative's own grain on with a per-frame seed, and the re-judged
2.0 mm / 0.5x soft pass.

| stage | wall |
|---|---|
| 2701 render passes, median 57.8 ms | 199.7 s |
| 450 film-chain evaluations, 4 workers | 240.0 s |

Grain costs 14 s of that 240 — about 31 ms per frame, against the 35 ms measured
standalone. `clip_kind` classifies as `quiet`, max coverage step 0.0702,
coverage 0.490-0.960, 668 MB, 6 GIFs and 6 MP4s.

`human_review`: whether 0.5x reads as prominent-but-not-washed in motion the way
it does in the still, and whether the grain reads as film at 15 fps — a per-frame
seed means it scintillates, which is correct for a negative but is the one thing
a still cannot show.

## The LUT, and the defaults it came with, 2026-08-14

Three changes, and their effects compound, so they are reported together and
separately.

**Where the chain actually goes**, at 512x384, both endpoints, measured per
stage rather than assumed:

| stage | cost | LUT-able? |
|---|---|---|
| halation | 36.8 ms | no — spatial |
| develop | 17.4 ms | no need — 1-D interps |
| grain | 34.6 ms | no — stochastic |
| reconstruct + print + scan | **379.9 ms (81%)** | **yes** |
| — of which the *second* endpoint | 90.6 ms | |

That settles the endpoint question: the two endpoints are **not two chains**.
Everything up to the print's spectral density is shared and only the scan is
per-endpoint, so dropping D65 saves 19% of the film chain, not half. It is
dropped anyway — review found the two close enough that carrying both is poor
value — and K75P is the one kept, because the projector is what "photographed
on film" means here.

**The LUT** keys on *negative layer density*, not exposure. That is the whole
design decision: grain perturbs density, between development and reconstruction,
so keying on exposure would put the LUT upstream of a stochastic stage that no
LUT can absorb. Keying on density leaves develop and grain exact and cheap and
captures all of the expensive part. Residual against the exact path on a real
clip frame, in 8-bit code values at the run's own preview scale:

| size | build s | max cv | p99.9 | rms cv |
|---|---|---|---|---|
| 16 | 0.01 | 9.767 | 6.055 | 1.0066 |
| 32 | 0.04 | 2.062 | 1.458 | 0.2285 |
| 48 | 0.13 | 1.337 | 0.635 | 0.1060 |
| 64 | 0.31 | 0.942 | 0.362 | 0.0643 |
| **96** | **1.06** | **0.368** | **0.166** | **0.0380** |

The standing worry was that the print stock's piecewise-linear H-D curve would
put kinks in the map and stall the residual. **It does not**: the error keeps
falling at trilinear's own O(h^2) rate — doubling 32 to 64 divides RMS by 3.6
against a theoretical 4 — so this is ordinary interpolation error and it buys
down with resolution. 96 was selected there, not for roundness.

On the production run the residual measured **max 0.282 code values, RMS 0.038,
and 2.86% of pixels differing by one 8-bit step**. 97% of the frame is bit
identical to the exact path and no pixel is off by a third of a code value.

**It is bounded every run, not once.** `lut_residual_within_one_code_value`
rebuilds the LUT, runs both paths on the run's own first frame at the run's own
preview scale, and fails the run above one code value — the output's own
quantisation step, which is a boundary that means something rather than a number
fitted to a seed. A LUT is the only approximation in this chain and a card
nobody re-derives is not a bound.

**Registration** is frozen at 0.25 px and folded into the baseline rather than
sitting beside it, so the default is one arm carrying the accepted value instead
of a sweep around it. That retired `jitter_arms_differ_only_by_registration`,
which had become a comparison of the baseline with itself; the replacement,
`registration_reaches_every_matte`, re-ingests each frame without jitter and
requires every hash to differ — a stronger claim, and one that needs no second
render.

### Result, `/tmp/celcam-p22-02-lut`, 11/11 checks

| | before | after |
|---|---|---|
| render | 199.7 s, 2701 passes | 65.9 s, 901 passes |
| film chain | 240.0 s, 450 evals | **12.8 s, 150 evals** |
| per evaluation | 533 ms | **85.6 ms** |
| total | 440 s | **79 s** |
| output | 668 MB | 132 MB |

**5.6x end to end.** Per evaluation is 6.2x, of which the LUT is most and the
dropped endpoint the rest; the arm and registration counts do the remainder. The
full piece extrapolates from about 24 minutes of film chain to under two.

## Result, 30 s clip, 2026-08-14

`/tmp/celcam-p22-02-30s`, **11/11 checks**. Source frame 5011, 450 frames, 30 s.
Selected by scanning every 10th source frame for the 30 s window with the widest
coverage variation that is not mostly empty: std 0.327, coverage range 0.986,
a real polarity inversion and a hard cut, and late in the piece where nothing had
been sampled. Bad Apple has **no** 30 s window that avoids both a near-empty and
a fully blown stretch, which for a long clip is a feature: it exercises the fixed
exposure at both ends.

Coverage runs 0.001 to 0.996 and the printed frame mean runs 0.0015 to 0.4096 --
a **280x swing under one fixed exposure**, with no per-frame metering anywhere.

| stage | wall | per unit |
|---|---|---|
| 1351 render passes, median 60.6 ms | 110.3 s | |
| 450 film-chain evaluations | 140.0 s | 311 ms |

### Half of every clip's render time was being thrown away

The render loop shot both the direct and the ghost pass unconditionally and
`_role_totals` then discarded the ghost, which has been off by default since the
ghosts-out decision. 1351 passes here against the 2701 the same clip would have
cost. Fixed; a ghost of `None` now means a pass that was never rendered, and an
arm that asks for ghosts and was given none raises rather than silently
rendering without them.

### The film chain does not scale, and this is p22-03's real problem

Per evaluation went from **85.6 ms on the 10 s clip to 311 ms here**, 3.6x worse,
at the same worker count of 4. The cause is not the chain: the benchmark
accumulates *every* frame's plates and then *every* frame's exposure before the
film stage runs.

| frames | exposures held | plates held |
|---|---|---|
| 150 | 0.66 GiB | 2.0 GiB |
| 450 | 1.98 GiB | 5.9 GiB |
| 6955 (full piece) | 30.6 GiB | 91.7 GiB |

At 450 frames that is already ~8 GiB resident against 11.4 GiB available, and
the throughput loss is the memory pressure. At the full piece it is not a
slowdown but an impossibility.

The fix is structural and belongs to p22-03: **stream**. Render a frame, run its
film chain, write it, discard. Memory then goes as O(1) in frame count rather
than O(n), and the 85.6 ms per evaluation should return. This supersedes the
`--keep-stages` framing in the plan, which addressed disk rather than RAM.

### The piece does contain the regime we said it lacked

Halation, the diffusion gel and the p21 halation axis all came out inert on the
passages sampled so far, and the reason recorded each time was that Bad Apple is
large-area backlight with no small bright sources against dark. **That is true of
those passages, not of the piece.** This window contains a falling-petal
sequence: dozens of small bright shapes on black, which is exactly the regime a
gel halo and a non-remjet halation would show in.

So the standing conclusion narrows. The claim "this subject cannot show a gel
bloom" should be "the passages measured so far cannot", and the petal sequence is
the place to re-test it before accepting that the glow here is only the soft
pass.

## Acceptance

- [ ] Two clips at 15 fps, 512x384, both endpoints, one fixed exposure across
      every frame of both, no per-frame renormalisation.
- [ ] A registration-jitter arm on one clip, differing from its baseline only by
      registration, with the declared amplitude recorded.
- [ ] GIF for review and H.264 MP4 for the side-by-side; `ffprobe` frame count,
      fps and duration match the declared cadence.
- [ ] Per-frame render, film-chain and bloom seconds recorded in `metrics.json`.
- [ ] Every mechanical check passes; `celcam validate`, `pytest` and Ruff green.
- [ ] Human review records whether the shoulder pumps across the polarity
      inversion and whether jitter reads as film.

## Non-goals

No fixture in `celcam validate`; no new numeric tolerance; no Gaussian or
streak arm; no motion blur beyond what the source frames already carry; no
audio; no per-cut exposure; no LUT; no full-piece render. Grain stays out of the
*negative* — see below; the delivery-stage grain ladder is measured here but
changes no rendered pixel.
