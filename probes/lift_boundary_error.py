"""Probe: where is the J&H lift's round-trip error worst, and how big is it?

Makes reproducible the measurement that sets ``BOUNDARY_TOL`` in
``f30_rgb_spectral_lift``. That tolerance was originally set from a dense scan run
once by hand and then described only in a comment — which is the failure mode
``docs/tasks/DEFERRED.md`` flags for convergence evidence generally: a number in
prose cannot be re-checked after Mitsuba's coefficient table or our own code moves.

The fixture walks the cube edges at 129 points/edge to stay fast. That density
undersamples the peak, because the error varies *within* one cell of Mitsuba's
64-resolution LUT. This probe sweeps density so the peak's location and magnitude,
and its convergence, are all visible.

What the error is, established in the pinned source rather than guessed
(`docs/REFERENCES.md`):

* `rgb2spec.h:41-43` ships `rgb2spec_fetch_opt()`, documented as performing "one
  Levenberg-Marquardt step to refine the solution and mitigate interpolation
  error. ~16 times slower."
* `mitsuba3/src/render/srgb.cpp:32` calls the plain `rgb2spec_fetch()` instead.

So this residual is a documented property of the *shipped table lookup*, not of the
Jakob & Hanika method itself — a distinction worth keeping, since the paper's own
accuracy figures describe the fitted model, not a 64³ LUT read with plain
interpolation.

Run:

    uv run python probes/lift_boundary_error.py
"""

from __future__ import annotations

import numpy as np

from celcam.determinism import configure
from celcam.spectral.cie import reflectance_to_linear_srgb, wavelength_grid
from celcam.spectral.lift import lift_srgb_reflectance

# The 12 edges of the RGB cube, as (start, end) corner pairs.
_CORNERS = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
EDGES = [
    (a, b)
    for i, a in enumerate(_CORNERS)
    for b in _CORNERS[i + 1 :]
    # Adjacent corners differ in exactly one coordinate.
    if sum(1 for p, q in zip(a, b, strict=True) if p != q) == 1
]


def round_trip_error(rgb: tuple[float, float, float], wl: np.ndarray) -> float:
    """Worst-component abs linear-RGB error. Same definition the fixture grades."""
    reflectance = lift_srgb_reflectance(rgb)
    out = reflectance_to_linear_srgb(reflectance(wl), wl)
    return float(np.max(np.abs(out - np.array(rgb))))


def scan(samples_per_edge: int, wl: np.ndarray) -> tuple[float, tuple[float, float, float]]:
    worst, where = 0.0, (0.0, 0.0, 0.0)
    for a, b in EDGES:
        for t in np.linspace(0.0, 1.0, samples_per_edge):
            rgb = tuple(float(p + (q - p) * t) for p, q in zip(a, b, strict=True))
            err = round_trip_error(rgb, wl)  # type: ignore[arg-type]
            if err > worst:
                worst, where = err, rgb  # type: ignore[assignment]
    return worst, where


def main() -> None:
    configure()
    wl = wavelength_grid()

    print("Density sweep over the 12 cube edges")
    print(f"{'pts/edge':>10}{'total':>10}{'worst err':>13}  at")
    print("-" * 62)
    for n in (129, 257, 513, 801, 1601):
        worst, where = scan(n, wl)
        pretty = "(" + ", ".join(f"{c:.4f}" for c in where) + ")"
        print(f"{n:>10}{n * 12:>10}{worst:>13.3e}  {pretty}")

    # The peak sits very near the white corner; resolve that neighbourhood finely
    # to show the error is a within-cell interpolation artefact rather than noise.
    print("\nFine scan of the last 3% of each edge approaching white")
    print(f"{'edge toward white from':>26}{'worst err':>13}  at")
    print("-" * 62)
    white = (1.0, 1.0, 1.0)
    for a, b in EDGES:
        if white not in (a, b):
            continue
        other = a if b == white else b
        worst, where = 0.0, white
        for t in np.linspace(0.97, 1.0, 601):
            rgb = tuple(float(p + (q - p) * t) for p, q in zip(other, white, strict=True))
            err = round_trip_error(rgb, wl)  # type: ignore[arg-type]
            if err > worst:
                worst, where = err, rgb  # type: ignore[assignment]
        pretty = "(" + ", ".join(f"{c:.4f}" for c in where) + ")"
        print(f"{other!s:>26}{worst:>13.3e}  {pretty}")


if __name__ == "__main__":
    main()
