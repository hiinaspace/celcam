# Task card: p2-04 — finite imaging, DOF limit, and aperture shape

## Goal

Close the remaining Phase 2 charter gate: validate finite-conjugate focus,
magnification, small-field distortion, paraxial defocus, non-circular aperture
area, and an actual off-axis image through the real compound-lens sensor.

## Acceptance

```
uv run celcam validate f44_lens_imaging f45_off_axis_lens_image
```

- [x] ABCD finite conjugates reproduce the thin-lens Gaussian equation.
- [x] Exact near-axis rays meet at the predicted finite image plane.
- [x] Vanishing-field image height is linear and defocus spread matches ABCD.
- [x] An inscribed polygonal stop has its closed-form area throughput.
- [x] A rendered off-axis finite emitter lands at the predicted image coordinate.
- [x] Vignetting in the paraxial limit is covered by f42's cos-fourth gate;
      real mechanical clipping remains an exact traced effect, not a fitted law.

## Confidence and scope

The Gaussian/ABCD limits and polygon area are high-confidence analytic checks.
The real-lens off-axis fixture has a tolerance from finite emitter size, exact
aberration, pixel footprint, and Monte Carlo convergence. Detailed full-field
distortion maps, exit-pupil optimization, PSFs and artistic bokeh
characterization are follow-on work, not prerequisites for direct-path image
formation.

`probes/lens_imaging_convergence.py` measured a worst horizontal centroid error
of `0.044 px` across 128–512 spp and four seeds. The fixture uses 512 spp and a
`0.2 px` bound (4.5× the measured sweep maximum).
