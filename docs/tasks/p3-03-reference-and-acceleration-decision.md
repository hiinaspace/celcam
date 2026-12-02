# Task card: p3-03 — reference lineage and acceleration decision

## Goal

Close the non-code Phase 3 requirements: compare the brute-force model's
structure against published flare work and decide whether to implement a
precomputed transport backend now that the reference path is stable.

## Findings

Hullin et al. (SIGGRAPH 2011) identify lens ghosts as even-reflection paths
through explicit optical interfaces and model aperture occlusion, aberration,
Fresnel products, and anti-reflection coatings. That structure matches p3-01/02.
Their reference photographs and Canon prescription are not numeric goldens for
this Tronnier double-Gauss, so the float64 scalar tracer remains the quantitative
reference rather than fitting our output to a visually similar published image.

Chen et al., *Precomputed Lens Transport Maps* (arXiv:2605.04017), is directly
applicable in principle: it targets static rotationally symmetric geometric
optics, predicts wavelength-aware ray mappings, occlusion masks, and Fresnel
intensity, and reports roughly an order-of-magnitude speedup over brute tracing.
It is **not implemented now**. The current Phase 3 validation renders selected
named paths in about seven seconds on CPU and keeps every gate attached to exact
surface events. A learned/precomputed backend would add fitting error and
discontinuity validation before a production workload has demonstrated need.

Revisit transport maps when a shot needs many of the 45 paths at production
resolution, or after profiling brute-force enumeration on the available RTX
4090. The exact named-path implementation remains the training/reference oracle.

## Revisit, 2026-08-14 (p22 scale)

Read the paper rather than the abstract. Three things changed since the
deferral, and two of them cut against it.

**The lens is 73% of a render pass.** Same p22 scene, same 512 spp, same seed,
compound-lens sensor against a pinhole, `cuda_ad_spectral` on the 4090:
75.8 ms against 20.4 ms median of five. So 55.4 ms of every pass is lens
transport. This is close to an upper bound — the p22 scene is two rectangles, so
scene intersection is nearly free and the lens share can only fall in a real
scene. On the p22-02 quiet clip, render is 200 s of a 426 s total, so the lens
is about 146 s; Chen's reported 12-15x would return roughly 135 s, taking the
clip to ~291 s. **1.46x overall, not 12x.** The film chain is the larger half.

**Dropping the ghosts collapses the training cost.** The paper needs one
regressor plus one classifier *per path*, at ~4.27 GB and ~1.85 GB of traced
samples each. At 45 named paths that was the objection. p22-02 renders no ghosts
at all, so production needs exactly one path — the full-transmittance refractive
one — which is ~6 GB and one training run, not 45.

**The substrate is already here.** The paper fuses its MLP into compute kernels
via LuisaRender, and the pinned Dr.Jit 1.5.0 ships `drjit.nn` with `CoopVec`,
`Linear`, `Tanh`, `Sequential` and `pack`/`unpack` — cooperative-vector fused
inference, including the tanh activation the paper specifically requires (its
Fig. 4 shows ReLU MLPs producing striping and piecewise-linear flare
boundaries). No new dependency and no renderer swap.

Still deferred, and the reason is now the *only* reason: it is an approximation
where we currently have an exact prescription. The Tronnier double-Gauss is real
ground truth from the patent's own example table, and the independent float64
scalar tracer is the numeric oracle. Swapping in a fitted model for production
renders while the gate keeps the exact path means the shipped clip is not what
the harness validates, which is precisely the split this project exists to
avoid. **1.46x is not worth buying that.** Revisit if the lens share rises (a
real scene, more paths, or higher resolution) or if the film chain is
accelerated far enough that the lens becomes the bottleneck — the LUT would do
exactly that, so the order matters: film chain first, then re-measure.

## Acceptance

- [x] Published structural behavior is compared without inventing numeric ground truth.
- [x] The transport-map applicability and missing Fresnel limitation of older
      polynomial models are recorded.
- [x] Acceleration is deferred by measured scope, not overlooked.
