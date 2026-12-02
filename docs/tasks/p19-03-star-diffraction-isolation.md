# Task card: p19-03 — isolated star/diffraction vocabulary

## Goal

Determine whether the small star-shaped bursts in ocean-shimmer references can
be reproduced by physically sampled aperture diffraction, separate from shot
composition.

## Physical baseline

Use scalar Fraunhofer diffraction: the focal-plane complex field is the Fourier
transform of pupil amplitude and the PSF is its squared magnitude. This is a
diffraction-only oracle, not an extension of the geometric Mitsuba sensor. The
current nominal-f/2 D-Gauss calibration is primary; f/4 and f/8 are sensitivity
brackets, not accepted stand settings.

Evaluate circular and regular 4-, 6-, and 8-blade pupils at 460, 550, and 650 nm.
Normalize every monochromatic PSF to unit energy. Preserve pupil masks and raw
float PSFs.

## Scale and review gate

Show diffraction at three explicitly different scales:

1. a magnified micron diagnostic with a fixed log10 intensity range;
2. integration onto the model's 10 µm film-analysis pitch;
3. integration onto the 20 mm-diagonal, 256-square review pitch (~55.24 µm).

Report λN core scale, encircled energy, energy outside one physical pixel, and
axis/diagonal wing profiles. Do not enlarge the PSF to make spikes attractive.
Pass energy, wavelength-scaling, centro-symmetry, and sampling checks before
asking for aesthetic review.

## Decision

- If regular-blade diffraction remains visible at physical film sampling and
  resembles the reference bursts, it may advance to a later composite.
- If it is only visible in the magnified/log diagnostic, record blade
  diffraction as physically sub-resolution for this setup.
- Only after that result may a separately labelled cross-screen/star-filter or
  authored-star proxy be considered. It must never be called aperture
  diffraction.

## Acceptance

- [x] Unit-energy PSFs pass energy, symmetry, and wavelength-scale checks.
- [x] Circular and 4/6/8-blade pupils use one physical sampling convention.
- [x] Magnified-log and physical-film views are clearly separated.
- [x] Physical-pixel integration conserves energy and reports unresolved tails.
- [ ] Human review classifies physical blade diffraction as sufficient or insufficient.
- [x] Ruff, targeted type checking, full tests, and exact generation command pass.

Generation command:

```sh
nix develop -c uv run celcam aperture-diffraction --out /tmp/celcam-p19-03
```

At the primary f/2, 550 nm operating point, the six-blade model places 10.69%
of captured energy outside the central 10 µm pixel but only 1.93% outside the
central 55.24 µm review pixel. The spike directions remain visible in the fixed
-8-stop log diagnostic; ordinary review sampling is effectively unresolved.

## Evidence boundary

NASA/JPL material describes focal-plane PSFs from the aperture-plane diffraction
integral and identifies aperture perimeter as the dominant ideal-PSF shape;
STScI documentation likewise treats λ/D sampling and detector/scatter halos as
separate from diffraction. These support the model class, not an animation-camera
blade count or historical star-filter claim.

## Non-goals

No composite shot, historical blade count, inferred star filter, geometric
defocus, ghost, artistic glare kernel, fluid surface, or exact-reference match.
