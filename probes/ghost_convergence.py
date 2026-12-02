"""Multi-seed variance study for Phase 3 targeted ghost metrics.

This separates bias checks (scalar-vs-Dr.Jit geometry/Fresnel equations) from
variance checks (rendered point-source energy and centroid). Run with
``uv run python probes/ghost_convergence.py``.
"""

from __future__ import annotations

from statistics import mean, pstdev

from celcam.determinism import configure
from celcam.fixtures.ghosts import _centroid, _coating_scene, _ghost_point_scene
from celcam.render import render


def point_metrics(spp: int, seed: int) -> tuple[float, float]:
    negative = _centroid(
        render(_ghost_point_scene(-0.1, spp=spp), seed=seed).image.channel("flat")
    )
    positive = _centroid(
        render(_ghost_point_scene(0.1, spp=spp), seed=seed).image.channel("flat")
    )
    return positive[0] / negative[0], negative[1] + positive[1]


def main() -> None:
    configure()
    print("Point-source named path g02_04")
    print(f"{'spp':>6} {'seed':>5} {'energy +/-':>12} {'centroid sum':>14}")
    for spp in (1024, 4096, 8192):
        energy_ratios: list[float] = []
        centroid_sums: list[float] = []
        for seed in range(6):
            energy, centroid = point_metrics(spp, seed)
            energy_ratios.append(energy)
            centroid_sums.append(centroid)
            print(f"{spp:6d} {seed:5d} {energy:12.6f} {centroid:14.6f}")
        print(
            f"  mean±sd energy {mean(energy_ratios):.6f}±{pstdev(energy_ratios):.6f}; "
            f"centroid {mean(centroid_sums):.6f}±{pstdev(centroid_sums):.6f}"
        )

    print("\nCoated/bare named path g06_09")
    print(f"{'spp':>6} {'seed':>5} {'blue':>10} {'green':>10} {'red':>10}")
    for spp in (16384, 65536):
        for seed in range(6):
            bare = render(_coating_scene(False, spp), seed=seed).image
            coated = render(_coating_scene(True, spp), seed=seed).image
            ratios = [
                float(coated.channel(band)[0, 0] / bare.channel(band)[0, 0])
                for band in ("blue", "green", "red")
            ]
            print(f"{spp:6d} {seed:5d} " + " ".join(f"{value:10.6f}" for value in ratios))


if __name__ == "__main__":
    main()
