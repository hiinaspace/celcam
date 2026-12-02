# Task card: p17-01 — synthetic paint-surface envelope

## Goal

Measure how much the ordinary rostrum result changes when the provisional
Lambertian paint is replaced by bounded dielectric-coated diffuse proxies. This
is a model-sensitivity study and an acquisition-priority tool, not a fit to
animation paint or a historical palette.

The immediate modeling defect is explicit: painted pixels in `p13-01` replace
the carrier BSDF with diffuse paint, so they omit any camera-facing dielectric
surface response. Real reverse-painted cels present clear carrier/binder
interfaces above pigment, but no provenance-matched BRDF, paint thickness, or
surface measurements are available. Phase 17 must bracket that missing response
without silently choosing a physically certified acrylic model.

## Model families

Use the same RGB-derived spectral diffuse bitmap and compare:

1. the accepted Lambertian baseline;
2. a smooth dielectric-coated diffuse proxy;
3. rough coated-diffuse proxies at a small declared alpha ladder;
4. an intentionally broad upper sensitivity bound.

The coated family may use Mitsuba's `plastic`/`roughplastic` model with the CTA
proxy IOR, but must be named a synthetic coated-diffuse proxy. Do not call its
microfacet alpha measured paint roughness, and do not imply that a single
interface reproduces the full reverse-painted carrier/paint geometry. Keep the
existing `SpectralPaint` measured-spectrum ingestion API independent of this
surface model.

## Scene and controls

- Reuse the accepted ordinary front-lit chart, Phase 14 profile-neutral shutter,
  unchanged p14-05 internal K75P proxy timing, and separate K75P/D65 endpoints.
- Add large constant-color/neutral regions and dark ink boundaries suitable for
  measuring broad glare and local contrast. Do not retune exposure per material.
- Hold lamp SPD, extent, placement, carrier count/spacing, lens, focus, aperture,
  camera shutter, printer timing, endpoint transforms, resolution, SPP and seeds
  fixed across the material ladder.
- Preserve the Lambertian result bit-for-bit when the new model option is not
  selected.

## Measurements

For each material proxy report:

- film-layer exposure and developed density changes by named chart region;
- K75P and D65 mean XYZ/xy for neutral and color patches;
- within-patch coefficient of variation and center-to-edge gradient;
- dark-outline/local-contrast retention;
- specular/high-percentile energy and clipped-pixel fraction under one fixed
  endpoint transform;
- delta images against Lambertian and convergence/noise bounds;
- monotonicity only where the selected microfacet model predicts it. Do not
  invent an aesthetic ordering for roughness.

## Acceptance

- [x] The default ordinary-rostrum path remains the accepted Lambertian proxy
      and its existing tests remain green.
- [x] Coated proxies use the same diffuse spectrum/bitmap; only the declared
      surface response changes.
- [x] Every proxy name, parameter, provenance and uncertainty is machine-readable
      in the report.
- [x] One shutter, printer timing and endpoint transform are fixed from the
      Lambertian nominal and reused across all cases.
- [x] Independent-seed full/quarter-SPP measurements distinguish resolved
      surface effects from Monte Carlo noise.
- [x] K75P and D65 review sheets use material columns and common diagnostic rows,
      including fixed-scale final and delta panels.
- [x] Human review identifies whether coated response adds useful cel-like
      photographic structure or merely an implausible hotspot/contrast loss.
- [x] Tests, Ruff, type checking, the ordinary-rostrum fixture and a 4090 review
      command pass.

## Review artifact and measured result

The local 4090 package is `/tmp/celcam-p17-01-cuda`. Reproduce it with:

```sh
nix develop -c uv run celcam paint-surface-envelope \
  --out /tmp/celcam-p17-01-cuda --resolution 256 --spp 2048 --seed 41 \
  --variant cuda_ad_spectral
```

`index.svg` is the K75P sheet and `d65.svg` is the D65 sheet. Columns are the
five material proxies; the first row is the fixed-scale final and the second is
the signed delta from Lambertian under one endpoint-wide delta scale.

The independent Lambertian full/quarter raw RMS is 2.405, giving a conservative
resolved threshold of 7.214. Smooth coating, alpha 0.03, and alpha 0.12 remain
unresolved at RMS 1.574, 1.566, and 2.598. Only the deliberately broad alpha
0.35 upper bound resolves at RMS 7.313. This preliminary result ranks a paint
BRDF acquisition below measurements that already produced resolved sensitivity,
unless human review finds the upper-bound change artistically informative.

Human review found all cases broadly plausible but provided no defensible signal
for choosing or tuning a coated proxy. Judging that distinction requires a
practitioner with painted cels and a photographed reference setup, or paired
painted/unpainted material measurements. Phase 17 therefore retains Lambertian
as the default, promotes no coated case, and ranks this acquisition below the
remaining milestones that can be evaluated with current evidence.

## Acquisition consequence

If plausible proxy brackets are visually/numerically indistinguishable, paint
BRDF measurement remains low priority relative to the other p14-06 gaps. If they
materially change glare, patch color or line retention, a future acquisition
should prioritize paired painted/unpainted samples and multi-angle reflectance,
not merely another flat-bed scan or screen-color sample.

## Non-goals

No measured acrylic claim, pigment/binder identification, Kubelka-Munk fit,
paint-thickness inference, carrier rough-transmission implementation, palette
design, aging/yellowing, hand-painted texture synthesis, or general period-look
preset.
