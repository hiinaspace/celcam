"""Convergence probe for f42's stochastic cos-fourth sensor check.

Run with ``uv run python probes/lens_sensor_convergence.py``. The shutter and
pupil-area checks use paired identical samples and are effectively exact; only
the off-axis pixel average needs a Monte Carlo bound.
"""

from __future__ import annotations

import numpy as np

from celcam.determinism import configure
from celcam.fixtures.lens import _ideal_sensor_scene
from celcam.render import render


def expected_ratio(width: int, diagonal_mm: float, pixel: int) -> float:
    aspect = float(width)
    film_width = diagonal_mm * 1e-3 * aspect / np.sqrt(1.0 + aspect * aspect)
    x0 = (0.5 - (pixel + 1) / width) * film_width
    x1 = (0.5 - pixel / width) * film_width
    focal = 0.05

    def primitive(x: float) -> float:
        q = x / focal
        return focal * 0.5 * (np.arctan(q) + q / (1.0 + q * q))

    return (primitive(x1) - primitive(x0)) / (x1 - x0)


def main() -> None:
    configure()
    width, diagonal_mm, pixel = 33, 40.0, 4
    expected = expected_ratio(width, diagonal_mm, pixel)
    print(f"expected pixel-average ratio: {expected:.9f}")
    print(f"{'spp':>6} {'seed':>5} {'measured':>12} {'abs error':>12}")
    for spp in (256, 1024, 4096):
        for seed in range(4):
            image = render(
                _ideal_sensor_scene(
                    name=f"cos4_convergence_{spp}_{seed}",
                    aperture_diameter_mm=0.02,
                    width=width,
                    film_diagonal_mm=diagonal_mm,
                    spp=spp,
                ),
                seed=seed,
            ).image.channel("flat")[0]
            measured = float(image[pixel] / image[width // 2])
            print(f"{spp:6d} {seed:5d} {measured:12.9f} {abs(measured - expected):12.9f}")

    expected_hexagon = 6.0 * np.sin(2.0 * np.pi / 6.0) / (2.0 * np.pi)
    print(f"\nexpected hexagon/circle area ratio: {expected_hexagon:.9f}")
    print(f"{'spp':>6} {'seed':>5} {'measured':>12} {'abs error':>12}")
    for spp in (4096, 16384, 65536):
        for seed in range(4):
            circular = render(
                _ideal_sensor_scene(name="circle_convergence", spp=spp), seed=seed
            ).image.channel("flat")[0, 0]
            hexagonal = render(
                _ideal_sensor_scene(name="hexagon_convergence", spp=spp, aperture_blades=6),
                seed=seed,
            ).image.channel("flat")[0, 0]
            measured = float(hexagonal / circular)
            print(
                f"{spp:6d} {seed:5d} {measured:12.9f} {abs(measured - expected_hexagon):12.9f}"
            )


if __name__ == "__main__":
    main()
