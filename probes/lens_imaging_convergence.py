"""CPU convergence for the f45 off-axis image centroid tolerance."""

from __future__ import annotations

import numpy as np

from celcam.determinism import configure
from celcam.fixtures.lens import _off_axis_scene
from celcam.render import render


def main() -> None:
    configure()
    print(f"{'spp':>6} {'seed':>5} {'centroid x':>12} {'abs error':>12}")
    for spp in (128, 256, 512):
        spec, expected = _off_axis_scene(spp)
        for seed in range(4):
            image = render(spec, seed=seed).image.channel("flat")
            _, columns = np.indices(image.shape)
            measured = float(np.sum(columns * image) / np.sum(image))
            print(f"{spp:6d} {seed:5d} {measured:12.6f} {abs(measured - expected):12.6f}")


if __name__ == "__main__":
    main()
