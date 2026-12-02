# Task card: p2-02 — exact spherical tracing and direct-path sensor

## Goal

Trace direct rays through every spherical interface and the aperture stop, then
use the same equations in a Mitsuba Python sensor whose weights preserve the
film-plane irradiance contract. The scalar tracer is the readable oracle for the
eventual vectorized Dr.Jit path.

## Acceptance

```
uv run celcam validate f41_exact_lens
```

- [x] Exact meridional rays converge to the independent p2-01 paraxial matrix.
- [x] Rays outside any clear aperture are rejected; on-axis rays transmit.
- [x] Refraction obeys vector Snell law and reports total internal reflection.
- [x] A Mitsuba sensor matches the scalar reverse tracer and produces repeatable
      direct-path images within the documented float32 reduction bound.
- [x] Doubling shutter time doubles exposure; on-axis exposure follows pupil area.
- [x] Off-axis irradiance approaches the paraxial cos-fourth law.

`probes/lens_sensor_convergence.py` measured a worst absolute cos-fourth ratio
error of `5.63e-4` at 4096 spp over four seeds; the committed `2e-3` bound is
3.5× that measured floor. The same probe measured a worst hexagon/circle area
ratio error of `1.14e-3` at 65536 spp; its bound is `5e-3`. The fixture remains
under one second on CPU.

## Confidence and limits

**High confidence:** sphere intersection, Snell refraction, paraxial convergence,
and analytic exposure ratios. **Moderate confidence:** exact behavior of the
sourced prescription because its scalar indices omit dispersion. Coatings,
ghosts, diffraction, scattering and flare remain out of scope.
