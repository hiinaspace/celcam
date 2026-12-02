"""Reproduce the f33 shadow-profile tolerance measurements.

Run separately at two sample counts so Dr.Jit's accumulated kernels are released
between sweeps::

    uv run python probes/cel_shadow_convergence.py --spp 512
    uv run python probes/cel_shadow_convergence.py --spp 1024

The fixture uses 1024 spp. The lower run demonstrates the expected improvement
with sample count rather than fitting a bound to the production seed.
"""

from __future__ import annotations

import argparse

import numpy as np

from celcam.determinism import configure
from celcam.fixtures.scene import (
    _L,
    _WIDTH,
    _edge_measure,
    _profile,
    _shadow_scene,
    _threshold_crossing,
)
from celcam.render import render
from celcam.scene.spec import SamplerSpec


def _pair(spec, seed: int):
    occluded = render(spec, seed=seed)
    baseline = render(
        spec.model_copy(
            update={"objects": {k: v for k, v in spec.objects.items() if k != "paint"}}
        ),
        seed=seed,
    )
    return _profile(occluded, baseline)[:2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spp", type=int, default=1024)
    args = parser.parse_args()
    configure()

    width_errors: list[float] = []
    shape_errors: list[float] = []
    for separation, source_half_width in (
        (1.2, 1.2),
        (2.4, 0.6),
        (2.4, 1.2),
        (3.6, 1.2),
    ):
        predicted_world = 2 * source_half_width * separation / _L
        predicted_px = predicted_world * _WIDTH / 2
        for seed in (0, 1):
            spec = _shadow_scene(separation, source_half_width).model_copy(
                update={"sampler": SamplerSpec(sample_count=args.spp)}
            )
            profile, x = _pair(spec, seed)
            measured, _, shape = _edge_measure(
                profile,
                x,
                center_hint=0.0,
                window_half=predicted_world / 2 + 0.04,
            )
            width_errors.append(abs(measured / predicted_px - 1))
            shape_errors.append(shape)

    theta = np.radians(8.0)
    offset_errors: list[float] = []
    for separation in (1.2, 2.4, 3.6):
        predicted = separation * float(np.tan(theta))
        for seed in (0, 1):
            spec = _shadow_scene(
                separation, 0.2, source_x=-_L * float(np.tan(theta))
            ).model_copy(update={"sampler": SamplerSpec(sample_count=args.spp)})
            profile, x = _pair(spec, seed)
            measured = _threshold_crossing(profile, x, 0.5, center_hint=predicted)
            offset_errors.append(abs(measured / predicted - 1))

    print(
        f"spp={args.spp} width_rel_worst={max(width_errors):.6f} "
        f"shape_abs_worst={max(shape_errors):.6f} "
        f"offset_rel_worst={max(offset_errors):.6f}"
    )


if __name__ == "__main__":
    main()
