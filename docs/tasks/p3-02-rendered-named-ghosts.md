# Task card: p3-02 — rendered named ghosts and simplified coatings

## Goal

Embed fixed ghost event sequences in the Dr.Jit sensor, keep each named path
separate from the direct image, and grade targeted ghost energy/geometry rather
than dense whole-image metrics.

## Acceptance

```
uv run celcam validate f50_named_ghost_paths f51_rendered_ghosts
```

- [x] Dr.Jit direction and Fresnel throughput match the float64 scalar oracle.
- [x] Direct and named ghost paths are separately renderable and additive.
- [x] Point-source field angle moves the ghost with lens symmetry.
- [x] Exposure scales integrated ghost energy linearly.
- [x] Aperture changes both targeted ghost energy and centroid.
- [x] Simplified single-layer coatings change ghost intensity and spectrum.
- [x] Multi-seed convergence probe records energy and centroid bounds.

## Rules and limits

No image-space flare primitive or dense MSE gate. A named path is an intensity
transport approximation: coherent interference and polarization are excluded.
The single-layer coating has exact normal-incidence wavelength dependence but
scales the bare interface's angular Fresnel curve; full oblique thin-film
amplitudes are future work.

`probes/ghost_convergence.py` separates the float64 bias oracle from rendered
variance. Across six seeds at 8192 spp, the field-symmetry energy ratio stayed
within `0.034` of one and the mirrored centroid sum within `0.526 px` of the
analytic center; fixture bounds are `0.08` and `0.65 px`. Coating band ordering
was stable at 16384 spp across all six seeds.
