# Task card: p2-01 — lens prescription and paraxial core

Charter Phase 2 foundation. This card deliberately stops before a Mitsuba
sensor: the ray tracer needs an independent analytic oracle and a settled
prescription convention first.

## Goal

Represent spherical compound-lens prescriptions with provenance, parse the PBRT
four-column format, and compute first-order cardinal behavior with paraxial ray
matrices. Ship the sourced Tronnier 50 mm double-Gauss as a characterization
prescription, without treating its nominal name as exact ground truth.

## Physics / confidence

**High confidence — analytic gate.** Use reduced paraxial ray coordinates
`[y, u=nθ]`. Translation through thickness `d` in index `n` and refraction from
`n₁` to `n₂` at signed radius `R` are

```
T(d,n) = [[1, d/n], [0, 1]]
S(n₁,n₂,R) = [[1, 0], [-(n₂-n₁)/R, 1]]
```

For the front-to-rear system matrix `M=[[A,B],[C,D]]` in air, effective focal
length is `f=-1/C`, and back focal distance from the last refracting surface is
`BFD=-A/C`. Validate these against independently written closed forms for a
single spherical interface, a thin lens, a thick lens, and two separated thin
lenses. Do not use production matrix composition to generate expected values.

**Moderate confidence — sourced characterization.** Prescription rows are
ordered scene-to-film and contain signed radius, distance to the next surface,
refractive index after the surface, and clear-aperture diameter, all in
millimetres. Radius zero with index zero is the aperture stop. The bundled
`dgauss.50mm` data comes from official `mmp/pbrt-v4-scenes` commit
`30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572`; its comments identify the
Tronnier D-Gauss F/2 22° HFOV, U.S. patent 2,673,491, *Modern Lens Design*
p.312. Its scalar indices omit dispersion, so this card may characterize
monochromatic EFL/BFD but must not claim chromatic accuracy.

**Open contract — record now, implement with the sensor.** A lens sensor
estimates film-plane irradiance by sampling the exit pupil. Its weight must
retain pupil area/PDF, obliquity (`cos⁴` in the paraxial/symmetric limit), lens
throughput, and shutter time. `specfilm` then integrates wavelength response.
No arbitrary normalization is allowed between scene radiance and this
estimator. Record this in `docs/CONVENTIONS.md`; p2-02 validates aperture-area
and shutter-time ratios before any absolute exposure claim.

## Acceptance

```
uv run celcam validate f40_paraxial_lens
```

- [x] Typed prescription rejects missing provenance, negative spacing,
      impossible aperture diameters, and stops with refractive index.
- [x] PBRT parser preserves all 11 double-Gauss rows and converts millimetres
      only through `celcam.units.mm()`.
- [x] Matrix results match independent single-interface, thin-lens, thick-lens,
      and separated-thin-lens predictions at float64 precision.
- [x] Reversing the real prescription and tracing in reverse gives the same EFL
      (reciprocity); report its EFL/BFD as characterization metrics, not targets.
- [x] The aperture stop affects pupil geometry but contributes no power.
- [x] Full gate and tests pass. CPU target: new fixture under 0.1 s; no render.

## Files

- `src/celcam/optics/prescription.py` — typed surfaces, provenance, PBRT parser
- `src/celcam/optics/paraxial.py` — matrix composition and cardinal results
- `data/lenses/dgauss.50mm.dat` — sourced prescription with provenance header
- `src/celcam/fixtures/lens.py` — `f40_paraxial_lens`
- `tests/test_prescription.py`, `tests/test_paraxial.py`
- `docs/CONVENTIONS.md`, `docs/REFERENCES.md`

## Non-goals

- Exact spherical-ray tracing or a Mitsuba sensor (p2-02).
- Glass catalogs, Sellmeier dispersion, chromatic aberration (p2-03).
- Focus mechanics, exit pupils/vignetting, DOF, distortion, or PSFs.
- Fresnel throughput, coatings, ghost paths, diffraction, or flare.

## Rules

See `TEMPLATE.md`. Keep millimetres at the prescription boundary and metres in
all calculations. A nominal filename such as “50mm” is not a tolerance source.
