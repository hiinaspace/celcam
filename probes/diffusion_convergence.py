"""Reproduce f35's load-bearing diffusion tolerances.

Run with::

    uv run python probes/diffusion_convergence.py

The probe reports convergence for the rendered smooth-interface ratio and the
two noisy limits used by f35: the furnace energy fraction and absorption-only
Beer--Lambert transmission.  It is deliberately separate from the fixture so
changing a bound cannot hide a changed renderer convergence trend.
"""

from __future__ import annotations

import numpy as np

from celcam.determinism import configure
from celcam.scene.diffusion import diffusion_sheet_scene
from celcam.scene.spec import BandSpec

BAND = BandSpec.flat("flat", 400.0, 700.0)
BAND_AREA = BAND.area


def _mean(
    *,
    name: str,
    spp: int,
    interface: str = "roughdielectric",
    alpha: float = 0.15,
    thickness_m: float = 0.02,
    sigma_a_per_m: float = 0.0,
    sigma_s_per_m: float = 0.0,
    source_half_size: float = 0.05,
    source_radiance: float = 1.0,
    environment_radiance: float = 0.0,
    fov: float = 20.0,
    sensor_origin: list[float] | None = None,
    width: int = 32,
) -> float:
    from typing import Literal, cast

    from celcam.render import render

    spec = diffusion_sheet_scene(
        name,
        [BAND],
        interface=cast(Literal["roughdielectric", "null"], interface),
        alpha=alpha,
        thickness_m=thickness_m,
        sigma_a_per_m=sigma_a_per_m,
        sigma_s_per_m=sigma_s_per_m,
        source_half_size=source_half_size,
        source_radiance=source_radiance,
        environment_radiance=environment_radiance,
        fov=fov,
        sensor_origin=sensor_origin,
        width=width,
        height=width,
        spp=spp,
    )
    return float(render(spec).image.data.mean())


def main() -> None:
    configure()

    print("smooth alpha sweep: rendered T / null-interface baseline")
    rho = 0.04
    predicted = (1.0 - rho) / (1.0 + rho)
    base = _mean(
        name="probe_smooth_base",
        spp=4096,
        interface="null",
        alpha=0.0,
        source_half_size=0.2,
        fov=2.0,
    )
    print(f"predicted={predicted:.9f} baseline={base:.9f}")
    for alpha in (0.001, 0.003, 0.01, 0.03):
        rough = _mean(
            name=f"probe_smooth_alpha_{alpha:g}",
            spp=4096,
            alpha=alpha,
            source_half_size=0.2,
            fov=2.0,
        )
        ratio = rough / base
        print(f"alpha={alpha:g} ratio={ratio:.9f} abs_err={abs(ratio - predicted):.3e}")

    print("\nfurnace energy convergence: alpha=0.15, incidence=30 deg")
    theta = np.radians(30.0)
    origin = [float(4.0 * np.sin(theta)), 0.0, float(4.0 * np.cos(theta))]
    for spp in (512, 1024, 2048, 4096):
        value = (
            _mean(
                name=f"probe_furnace_{spp}",
                spp=spp,
                alpha=0.15,
                source_radiance=0.0,
                environment_radiance=1.0,
                sensor_origin=origin,
                width=16,
            )
            / BAND_AREA
        )
        print(f"spp={spp:>4} energy_fraction={value:.9f} abs_err={abs(value - 1):.3e}")

    print("\nabsorption-only convergence: sigma_a=1/m, d=0.2m, sigma_s=0")
    for spp in (512, 1024, 2048, 4096):
        base = _mean(
            name=f"probe_abs_base_{spp}",
            spp=spp,
            interface="null",
            thickness_m=0.2,
            source_half_size=0.1,
        )
        absorbed = _mean(
            name=f"probe_absorbed_{spp}",
            spp=spp,
            interface="null",
            thickness_m=0.2,
            sigma_a_per_m=1.0,
            source_half_size=0.1,
        )
        value = absorbed / base
        print(f"spp={spp:>4} T={value:.9f} abs_err={abs(value - np.exp(-0.2)):.3e}")


if __name__ == "__main__":
    main()
