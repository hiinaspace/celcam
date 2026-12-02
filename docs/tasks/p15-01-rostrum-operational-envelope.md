# Task card: p15-01 — synthetic rostrum operational envelope

## Goal

Measure how strongly the accepted ordinary synthetic-cel result depends on
camera-department controls that the current forward model already represents.
Produce a compact, fixed-transform review artifact and machine-readable
sensitivity report without claiming a reconstruction of a particular stand.

This follows the `p14-06` acquisition decision: missing physical measurements
remain gaps, but a bounded model sensitivity study can identify which future
measurements are consequential and establish useful rostrum-level controls
before period-look work.

## Inputs and labels

- Use the `p14-03` certified profile-neutral exposure and the decomposed
  `p14-05` printer setup without retiming individual cases.
- Use the Phase 13 synthetic bitmap, generic smooth CTA prior and RGB-derived
  diffuse paint. Label every output **synthetic material / model parameter
  study**.
- Use ordinary front lighting only: no transmitted light, multiple exposure,
  historical stock substitution, palette fitting or aesthetic grading.
- K75P and ideal D65 remain separate endpoints with one fixed transform per
  endpoint across every case used for exposure comparison.

## Parameter families

Declare a nominal case and change one family at a time:

1. lamp correlated temperature and symmetric emitter extent/angle;
2. a declared center-to-edge illumination gradient or imbalance, implemented at
   the scene-light level rather than as an image-space correction;
3. carrier count and inter-layer spacing already supported by the chart;
4. lens aperture and focus offset within the validated modeled prescription;
5. modeled direct-path versus named low-order ghost/flare paths at an ordinary
   exposure where Monte Carlo error is below the reported effect.

Ranges are sensitivity brackets, not inferred historical tolerances. Record
their rationale and units before rendering. Do not vary camera exposure or
printer timing to compensate for a case.

## Acceptance

- [x] A machine-readable manifest records every varied physical/model parameter,
      fixed control, seed, renderer variant, sampling budget and endpoint
      transform.
- [x] One-at-a-time cases report film-layer exposure, developed-negative
      residual, final luminance/chromaticity, spatial uniformity and at least one
      edge/detail metric appropriate to focus/aperture.
- [x] Analytic or paired-render gates cover lamp symmetry/gradient direction,
      carrier ordering, aperture/focus direction and direct-versus-ghost energy;
      tolerances come from measured convergence, never from desired appearance.
- [x] A fixed-transform contact sheet makes nominal and bracket cases visually
      comparable. Independently normalized images cannot support exposure or
      uniformity findings.
- [x] The report ranks parameter families by measured consequence and maps each
      to the corresponding `p14-06` acquisition, so a future measurement campaign
      has an explicit priority.
- [x] CPU release fixtures, tests, Ruff and targeted type checks remain green;
      a converged CUDA review render receives human review.

## Stop conditions

If a requested control is not represented by a validated physical stage, report
the missing model boundary rather than adding a post-process surrogate. If Monte
Carlo uncertainty overlaps the effect, increase samples or report it unresolved;
do not rank noise.

## Non-goals

No claim about a historical studio's lamp settings or tolerances, no real-lens
or real-cel characterization, no ECN-2/process fit, no Status-A/APD
reconstruction, no scanner/projector emulation and no "1990s anime" preset.

## Implemented brackets and release status

The bounded study uses 2800/3200/3600 K lamps, 25/35/45 degree symmetric lamp
angles, 0.67/1.0/1.33 linear emitter extents, a 0.70-width right-emitter
imbalance, one/two carriers with 3/6/9 mm inter-layer spacing, the prescription's
17.1 mm nominal stop versus a 12 mm stop, plus/minus 0.5 mm film-plane focus,
and direct versus named G06-G09 energy. These are model brackets only.
The blackbody emitter uses absolute Planck radiance at fixed emitting area, so
the temperature cases vary radiant output as well as chromaticity. They are not
constant-lux CCT comparisons or a model of voltage-controlled practical lamps.

`celcam rostrum-envelope` derives the camera shutter once from the nominal case,
retains one printer timing, and derives one nominal K75P and one nominal D65
preview transform. Every case reports the fraction clipped by that fixed
transform. An independent full-SPP seed and a quarter-SPP nominal render set
per-metric noise bounds; effects below three times their corresponding bound are
reported unresolved and omitted from the consequence ranking.

The 128 square / 64 spp LLVM release probe is at
`/tmp/celcam-p15-01-cpu7`. The 512 square / 2048 spp CUDA review package is at
`/tmp/celcam-p15-01-cuda`. At CUDA quality, focus clears its dedicated measured
noise threshold; carrier spacing and G06-G09 remain unresolved and unranked.
The acquisition order is stable across CPU and CUDA: lamp SPD/output, emitting
extent/geometry, aperture/T-stop, lamp angle/geometry, then stand uniformity.

The reported consequence score is a screening heuristic: the maximum of
absolute K75P luminance change in stops, ten times xy distance, absolute
right/left-uniformity change, and mean MTF50 change. Its components and measured
noise threshold remain in JSON. It ranks which acquisition deserves attention;
it is not a perceptual distance or a historically meaningful tolerance.

Human review found the first generic three-column SVG confusing because its two
endpoint panels wrapped across case boundaries. The final sheet is grouped by
parameter family, repeats the nominal reference within every group, and uses
fixed K75P/D65 columns. Review accepted the variations as plausible and the
resolved focus cases as blurring in the expected direction.
