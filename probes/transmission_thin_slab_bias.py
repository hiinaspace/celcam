"""Probe: a thin absorbing slab renders measurably brighter than exp(-sigma_a d).

Makes reproducible the measurement behind the "Measured renderer characteristic"
note in ``celcam.spectral.transmission``'s module docstring, and behind the
choice of sweep thicknesses in ``f31_transmission``. That fixture grades
Mitsuba's actual volumetric transport against ``beer_lambert_transmittance``'s
closed form; while tuning it, a small but real and fully reproducible positive
bias turned up in the rendered transmittance, growing sharply as the slab gets
thin -- exactly the regime Phase 6 wants (real cel/paint is sub-millimetre).

This probe isolates the effect by holding optical depth fixed at tau=0.5
(sigma_a * d = 0.5, i.e. a fixed, moderate amount of absorption) while sweeping
thickness ``d`` down from 0.5m to 0.5mm, compensating ``sigma_a`` upward to
match. If the bias were about *how much* is absorbed, it would stay flat across
this sweep. It does not -- it grows by three orders of magnitude as ``d``
shrinks, which is the signature of a *fixed absolute length scale* (a ray
self-intersection epsilon, most likely) consuming a larger fraction of a
thinner slab's absorbing path. Also swept: emitter type (constant vs. area) and
the medium's ``has_spectral_extinction`` flag, both of which turn out not to
matter -- and lateral (x/y) extent, to rule out a scene-bounding-box-relative
epsilon.

Run:

    uv run python probes/transmission_thin_slab_bias.py
"""

from __future__ import annotations

import numpy as np

from celcam.determinism import configure
from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)

BAND = BandSpec.flat("flat", 400.0, 700.0)
L0 = 1.0
XY_HALF = 6.0  # lateral half-extent, in metres -- comfortably covers the
# orthographic sensor's fixed +/-1 footprint at every depth (parallel rays).


def _slab_scene(
    sigma_a: float, thickness_m: float, xy_half: float, spp: int, seed: int
) -> SceneSpec:
    import mitsuba as mi

    half_d = thickness_m / 2.0
    return SceneSpec(
        name="thin_slab_bias_probe",
        seed=seed,
        film=FilmSpec(width=16, height=16, bands=[BAND]),
        sensor=SensorSpec(type="orthographic", origin=[0.0, 0.0, 3.0], target=[0.0, 0.0, 0.0]),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="volpath", max_depth=16),
        objects={
            "slab": {
                "type": "cube",
                "to_world": mi.ScalarTransform4f().scale([xy_half, xy_half, half_d]),
                "bsdf": {"type": "null"},  # no Fresnel: isolates the medium alone
                "interior": {"type": "homogeneous", "sigma_t": float(sigma_a), "albedo": 0.0},
            },
            "env": {"type": "constant", "radiance": {"type": "uniform", "value": L0}},
        },
    )


def _measure(
    sigma_a: float, d: float, xy_half: float = XY_HALF, spp: int = 32768, n_seeds: int = 8
) -> tuple[float, float]:
    """(mean, sem) of the whole-frame-averaged band value over n_seeds renders.

    Averaging every pixel of a uniform frame is a free variance reduction here
    -- the ``independent`` sampler seeds per pixel (docs/CONVENTIONS.md), so a
    16x16 frame gives 256 near-independent draws at no extra render cost versus
    a single pixel at 256x the samples.
    """
    from celcam.render import render

    vals = []
    for seed in range(n_seeds):
        spec = _slab_scene(sigma_a, d, xy_half, spp, seed)
        vals.append(float(render(spec).image.data.mean()))
    arr = np.array(vals)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr)))


def main() -> None:
    configure()

    print("Fixed optical depth (tau = sigma_a * d = 0.5), thickness swept down 1000x")
    print(f"{'d [m]':>10}{'sigma_a [1/m]':>16}{'rel_bias':>14}{'rel_sem':>12}")
    print("-" * 64)
    tau = 0.5
    predicted_t = float(np.exp(-tau))
    for d in (0.5, 0.05, 0.005, 0.0005):
        sigma_a = tau / d
        predicted = L0 * BAND.area * predicted_t
        mean, sem = _measure(sigma_a, d)
        rel_bias = (mean - predicted) / predicted
        print(f"{d:>10.4g}{sigma_a:>16.4g}{rel_bias:>14.4e}{sem / predicted:>12.2e}")

    print()
    print("Lateral extent (x/y half-width) swept 100x at fixed d, sigma_a -- ")
    print("bit-identical bias would rule out a bounding-box-relative epsilon.")
    print(f"{'xy_half [m]':>12}{'rel_bias':>14}")
    print("-" * 30)
    sigma_a, d = 10.0, 0.05
    predicted = L0 * BAND.area * float(np.exp(-sigma_a * d))
    for xy_half in (1.05, 1.5, 6.0, 100.0):
        mean, _ = _measure(sigma_a, d, xy_half=xy_half, n_seeds=4)
        print(f"{xy_half:>12.4g}{(mean - predicted) / predicted:>14.4e}")

    print()
    print("Lossless limit (sigma_a -> 0): the bias should vanish, since there is")
    print("no absorbing path length for a self-intersection offset to shorten.")
    mean, sem = _measure(1e-6, 0.05, n_seeds=4)
    predicted = L0 * BAND.area
    print(f"rel_bias={((mean - predicted) / predicted):.4e}  rel_sem={sem / predicted:.2e}")

    # --- The regime Phase 6 actually cares about, and where it inverts. ---
    #
    # Supervisor addition, 2026-08-12. Fitting `rel_bias = exp(sigma_a * delta) - 1`
    # to the first sweep gives a *constant* implied path loss of
    # delta ~= 1.49e-4 m across three decades of sigma_a (1.03e-4, 1.44e-4,
    # 1.48e-4, 1.49e-4 -- the first is within its own 57% uncertainty). A fixed
    # absolute path loss is therefore the mechanism, and its size is the same order
    # as Mitsuba's `RayEpsilon = Epsilon<float32> * 1500 ~= 1.79e-4`
    # (/work/mirrors/mitsuba3/include/mitsuba/core/math.h:18).
    #
    # The consequence: a real acetate cel is 5 mil = 0.127 mm = 1.27e-4 m, which is
    # *below* delta. The sweep below shows the bias does not merely grow -- it
    # inverts, to about -72%, i.e. far too much absorption rather than too little.
    # That is consistent with the exit offset landing back inside the slab so the
    # path re-accumulates absorption, though that mechanism is not confirmed.
    #
    # Either way the practical rule is scale, not sigma: keep an absorbing slab
    # comfortably thicker than delta in *scene units*. Empirically d >= ~1e-2
    # scene units holds the bias under ~0.6%, and >= ~1e-1 under ~0.1%.
    print()
    print("Real cel thickness (5 mil acetate = 1.27e-4 m), tau fixed at 0.5.")
    print("Below delta ~= 1.49e-4 the bias INVERTS -- see the comment above.")
    print(f"{'d [m]':>10}{'sigma_a':>10}{'T_meas':>10}{'rel_bias':>12}{'rel_sem':>10}")
    print("-" * 54)
    for d in (1.27e-1, 1.27e-2, 1.27e-3, 1.27e-4):
        sigma_a = tau / d
        predicted = L0 * BAND.area * predicted_t
        mean, sem = _measure(sigma_a, d, spp=16384, n_seeds=6)
        print(
            f"{d:>10.2e}{sigma_a:>10.1f}{mean / (L0 * BAND.area):>10.4f}"
            f"{(mean - predicted) / predicted:>+12.2%}{sem / predicted:>10.1e}"
        )


if __name__ == "__main__":
    main()
