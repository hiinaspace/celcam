"""Phase 0 feasibility probe: can the compound lens be a Python Mitsuba sensor?

Phase 2 replaces the pinhole with a lens whose ``sample_ray`` traces a stack of
refracting surfaces. The cheapest implementation is a Python subclass of
``mi.Sensor`` written in Dr.Jit ops; the fallback, if that is unusable, is a
decoupled lens stage operating on ray batches outside Mitsuba (the charter's
"scene↔camera interface" open thread).

Choosing between those in Phase 2 — after the lens is written — would be
expensive. This probe answers it now, on three questions:

1. Does a Python sensor work at all under ``llvm_ad_spectral``?
2. Does it produce the *same image* as the equivalent built-in sensor?
3. What does it cost in throughput?

Run: ``uv run python probes/python_sensor.py``
"""

from __future__ import annotations

import time

import drjit as dr
import mitsuba as mi
import numpy as np

from celcam.determinism import configure

configure()


class PythonPinhole(mi.Sensor):
    """A pinhole camera reimplemented in Python, matching ``perspective``.

    Deliberately mirrors what a real lens sensor would do — build a primary ray
    from a film sample, in Dr.Jit ops, vectorised over the whole wavefront. If
    this is fast enough, tracing N refracting surfaces in the same place is a
    difference of degree, not of kind.
    """

    def __init__(self, props: mi.Properties) -> None:
        super().__init__(props)
        fov = props.get("fov", 45.0)
        self.m_camera_to_sample = mi.perspective_projection(
            self.film().size(),
            self.film().crop_size(),
            self.film().crop_offset(),
            fov,
            0.01,
            10000.0,
        )
        self.m_sample_to_camera = self.m_camera_to_sample.inverse()

    def sample_ray(
        self,
        time: float,
        wavelength_sample: float,
        position_sample: mi.Point2f,
        aperture_sample: mi.Point2f,
        active: bool = True,
    ):
        wavelengths, wav_weight = self.sample_wavelengths(
            dr.zeros(mi.SurfaceInteraction3f), wavelength_sample, active
        )
        near_p = self.m_sample_to_camera @ mi.Point3f(position_sample.x, position_sample.y, 0.0)
        direction = dr.normalize(mi.Vector3f(near_p))
        to_world = self.world_transform()
        ray = mi.Ray3f(
            o=to_world @ mi.Point3f(0.0, 0.0, 0.0),
            d=to_world @ direction,
            time=time,
            wavelengths=wavelengths,
        )
        return ray, wav_weight

    def sample_ray_differential(
        self, time, wavelength_sample, position_sample, aperture_sample, active=True
    ):
        ray, weight = self.sample_ray(
            time, wavelength_sample, position_sample, aperture_sample, active
        )
        return mi.RayDifferential3f(ray), weight

    def to_string(self) -> str:
        return "PythonPinhole[]"


mi.register_sensor("python_pinhole", lambda props: PythonPinhole(props))


def scene_dict(sensor_type: str, resolution: int, spp: int) -> dict:
    return {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 8},
        "sensor": {
            "type": sensor_type,
            "fov": 40.0,
            "to_world": mi.ScalarTransform4f().look_at(
                origin=[0, 1.2, 4.5], target=[0, 0, 0], up=[0, 1, 0]
            ),
            "film": {
                "type": "specfilm",
                "width": resolution,
                "height": resolution,
                "rfilter": {"type": "box"},
                "flat": {
                    "type": "irregular",
                    "wavelengths": "400, 700",
                    "values": "1, 1",
                },
            },
            "sampler": {"type": "independent", "sample_count": spp},
        },
        "floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f()
            .translate([0, -1, 0])
            .rotate(axis=[1, 0, 0], angle=-90)
            .scale(4.0),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.4}},
        },
        "ball": {
            "type": "sphere",
            "radius": 0.7,
            "bsdf": {"type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0},
        },
        "env": {"type": "constant", "radiance": {"type": "uniform", "value": 0.6}},
    }


def timed_render(sensor_type: str, resolution: int, spp: int) -> tuple[np.ndarray, float]:
    scene = mi.load_dict(scene_dict(sensor_type, resolution, spp))
    mi.render(scene, spp=spp, seed=0)  # warm up the JIT; not part of the measurement
    start = time.perf_counter()
    image = mi.render(scene, spp=spp, seed=0)
    dr.eval(image)
    dr.sync_thread()
    return np.array(image), time.perf_counter() - start


def main() -> None:
    resolution, spp = 128, 128

    builtin, t_builtin = timed_render("perspective", resolution, spp)
    python, t_python = timed_render("python_pinhole", resolution, spp)

    denominator = np.maximum(np.abs(builtin), 1e-6)
    rel = np.abs(python - builtin) / denominator

    print(f"resolution {resolution}x{resolution}, {spp} spp")
    print(f"  built-in perspective : {t_builtin:.3f}s")
    print(f"  python sensor        : {t_python:.3f}s  ({t_python / t_builtin:.2f}x)")
    print(f"  mean |rel error|     : {rel.mean():.3e}")
    print(f"  p99  |rel error|     : {np.percentile(rel, 99):.3e}")
    print(f"  max  |rel error|     : {rel.max():.3e}")
    print(f"  bit-identical        : {np.array_equal(python, builtin)}")


def convergence() -> None:
    """Is the difference from the built-in sensor bias, or just different noise?

    A different sampling pattern produces a different Monte Carlo noise
    realisation, whose apparent "error" shrinks as 1/sqrt(spp). A wrong camera
    model produces a difference that does not shrink. Comparing image means
    separates them further: noise cancels in the mean, bias does not.
    """
    resolution = 64
    print(f"\nconvergence at {resolution}x{resolution}")
    print(f"  {'spp':>6}  {'mean|rel|':>10}  {'mean ratio':>12}  {'time ratio':>10}")
    for spp in (64, 256, 1024, 4096):
        builtin, t_b = timed_render("perspective", resolution, spp)
        python, t_p = timed_render("python_pinhole", resolution, spp)
        rel = np.abs(python - builtin) / np.maximum(np.abs(builtin), 1e-6)
        print(
            f"  {spp:6d}  {rel.mean():10.3e}  "
            f"{python.mean() / builtin.mean():12.8f}  {t_p / t_b:9.2f}x"
        )


FINDINGS = """
Measured 2026-08-11 on the dev container (i7-8700, 12 threads, llvm_ad_spectral, mitsuba 3.9.1):

  * A Python mi.Sensor subclass works under llvm_ad_spectral with no special
    handling. Registration via mi.register_sensor is enough.
  * It is CORRECT: the difference from the built-in `perspective` sensor is pure
    Monte Carlo noise from a different sampling pattern, not bias. mean|rel|
    falls as 1/sqrt(spp) (2.33e-2 at 64 spp -> 2.84e-3 at 4096) and the image
    mean ratio converges to 1.0000006.
  * It is NOT slower. Wall-time ratio sits around 1.0x, within timing scatter.
    Ray generation is a negligible share of path-tracing cost, which is why
    tracing several refracting surfaces there should stay affordable.

CONCLUSION: Phase 2 can implement the compound lens as a Python mi.Sensor whose
sample_ray traces the element stack in Dr.Jit ops. The decoupled ray-batch
fallback is not needed. Keep the ray->ray lens trace a pure function so it stays
testable without rendering.
"""


if __name__ == "__main__":
    main()
    convergence()
    print(FINDINGS)
