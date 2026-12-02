"""Measure spectral blackbody emitter sampling error at fixture settings.

This is the reproducible measurement behind the ``f34_spectral_emitters``
comment that cites a 2.7e-3 worst relative residual at 65536 spp. It renders
the same direct area-emitter scene as the fixture at four fixed seeds and
compares the centre-pixel bands with the independent Planck integrals. The
sample-count sweep makes it possible to distinguish wavelength Monte Carlo
noise from a systematic radiance/geometry scale error.

Run::

    uv run python probes/spectral_emitters_convergence.py
"""

from __future__ import annotations

import numpy as np

from celcam.determinism import configure
from celcam.fixtures.emitters import _VISIBLE_BANDS, _emitter_scene
from celcam.render import render
from celcam.spectral.illuminants import integrate_planck_band

TEMPERATURE_K = 2856.0
SEEDS = range(4)
SAMPLE_COUNTS = (16384, 32768, 65536)


def main() -> None:
    configure()
    expected = np.array(
        [
            integrate_planck_band(TEMPERATURE_K, band.wavelengths[0], band.wavelengths[-1])
            for band in _VISIBLE_BANDS
        ]
    )

    print("Direct blackbody area emitter convergence")
    print(f"temperature={TEMPERATURE_K:g} K, seeds={list(SEEDS)}")
    print(f"{'spp':>8}{'mean max rel err':>20}{'worst rel err':>18}")
    print("-" * 50)
    for spp in SAMPLE_COUNTS:
        errors: list[float] = []
        for seed in SEEDS:
            spec = _emitter_scene(
                f"spectral_emitters_convergence_{spp}_{seed}",
                TEMPERATURE_K,
                list(_VISIBLE_BANDS),
                spp=spp,
            )
            image = render(spec, seed=seed).image
            values = np.array(
                [image.channel(band.name)[8, 8] for band in _VISIBLE_BANDS], dtype=np.float64
            )
            errors.extend((np.abs(values - expected) / expected).tolist())
        per_seed_max = [max(errors[i : i + 3]) for i in range(0, len(errors), 3)]
        print(f"{spp:>8}{np.mean(per_seed_max):>20.4e}{max(per_seed_max):>18.4e}")


if __name__ == "__main__":
    main()
