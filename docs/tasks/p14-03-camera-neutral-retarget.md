# Task card: p14-03 — retarget the ordinary camera neutral

## Goal

After `p14-02`, replace the +0.5 profile-coordinate center with the certified
internal neutral and replace algebraic gates with developed-negative and final
tone/chromaticity measurements.

## Acceptance

- [x] The camera uses one physical shutter scalar: the explicit log-layer
      least-squares solution against the `p14-02` recovered exposures.
- [x] The existing tautological `meter_matches_500t_midscale` gate is removed.
- [x] The metered patch's developed-spectrum residual is reported against the
      bundled midscale. It is not accepted as neutral conformance: the current
      RGB-derived D65 metamer viewed under 3200 K has a chromatic layer mismatch,
      so one shutter scalar leaves about 0.03 RMS density residual at the CPU
      release resolution, outside the
      `p14-02` 0.02 bound. Per-layer gains are explicitly forbidden.
- [x] 3%, 18%, and 90% patches have the correct positive-image polarity and a
      predeclared minimum separation at both K75P and D65 endpoints.
- [x] Endpoint luminance and chromaticity changes are reported under fixed
      per-endpoint transforms; no per-image normalization supports exposure
      claims.
- [x] The implied shutter/exposure scale is reported, not silently absorbed.
- [x] CPU and CUDA release renders receive human review before acceptance.

## Human review

The 512 px / 2048 spp CUDA fixed-transform comparison passed on 2026-08-13.
At nominal retargeted exposure, the contrast/luminance scale read as sound and
the changed colors still read as the source bitmap having been photographed.
The former +0.5-logH result remained visibly washed toward paper white. This is
a perceptual acceptance of the retargeted ordinary benchmark, not evidence that
the RGB-derived D65 metamer is a physical gray card or measured paint.

## Non-goals

No by-eye compensation, printer retiming, period look, or measured-paint claim.
