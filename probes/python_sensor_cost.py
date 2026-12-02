"""Probe: is a Python-implemented sensor fast enough for Phase 2?

The question that decides Phase 2's shape. A compound lens needs a custom sensor
that traces rays sequentially through N refractive interfaces. Mitsuba's official
plugin guide (`docs/src/developer_guide/writing_plugin.rst`) is C++-only, and this
container has no cmake, so building a C++ plugin is a large detour. Python plugins
*are* registrable (`mi.register_sensor`, used in-tree by
`src/python/python/ad/loaders/ray_loader.py`) but are not the documented path.

The worry is per-ray Python callback overhead. The hypothesis is that there is
none: Dr.Jit-style Python runs once to *trace* a kernel, which then compiles to
LLVM, so cost should scale with the number of *interfaces* (trace length), not
with the number of *rays*.

This probe measures both scalings to tell those apart. Run:

    uv run python probes/python_sensor_cost.py
"""

from __future__ import annotations

import time

import mitsuba as mi

mi.set_variant("llvm_ad_spectral")

import drjit as dr  # noqa: E402  (must follow set_variant)


class ElementStackSensor(mi.Sensor):
    """A perspective sensor that then refracts through `n_elements` spherical caps.

    Deliberately not a physically meaningful lens — the geometry is a stand-in.
    The point is the *shape of the computation*: a sequential, per-interface
    refraction chain with masking for rays that miss or total-internal-reflect,
    which is structurally what Phase 2 needs.
    """

    def __init__(self, props):
        super().__init__(props)
        self.n_elements = props.get("n_elements", 0)
        self.m_to_world = mi.Transform4f(props.get("to_world", mi.ScalarTransform4f()))
        self._x_fov = props.get("x_fov", 45.0)
        # Interface curvature/spacing: arbitrary but distinct per element, so the
        # compiler cannot fold the chain into a single operation.
        self.radii = [1.0 + 0.1 * i for i in range(self.n_elements)]
        self.iors = [1.5 + 0.01 * i for i in range(self.n_elements)]

    def sample_ray(self, time, sample1, sample2, sample3, active=True):
        # Start from a normal perspective ray.
        scale = dr.tan(dr.deg2rad(self._x_fov * 0.5))
        d = mi.Vector3f((sample2.x - 0.5) * 2.0 * scale, (sample2.y - 0.5) * 2.0 * scale, 1.0)
        d = dr.normalize(d)
        o = mi.Point3f(0.0, 0.0, 0.0)
        weight = mi.Spectrum(1.0)

        # The Phase-2-shaped part: sequential refraction, fully masked.
        for radius, ior in zip(self.radii, self.iors, strict=True):
            # Intersect a sphere centred on the axis; keep the near root.
            centre = mi.Point3f(0.0, 0.0, radius * 2.0)
            oc = o - centre
            b = 2.0 * dr.dot(oc, d)
            c = dr.dot(oc, oc) - radius * radius
            disc = b * b - 4.0 * c
            hit = disc > 0.0
            t = (-b - dr.sqrt(dr.maximum(disc, 0.0))) * 0.5
            hit &= t > 0.0

            o_new = o + t * d
            n = dr.normalize(o_new - centre)
            # Fresnel refraction; cos_theta_t < 0 means it got through.
            cos_i = dr.dot(-d, n)
            _, cos_t, _, eta_ti = mi.fresnel(cos_i, mi.Float(ior))
            d_new = mi.refract(-d, n, cos_t, eta_ti)

            valid = hit & (dr.squared_norm(d_new) > 0.0)
            # Rays that miss or TIR are killed by zeroing throughput, not by
            # branching — this is what keeps the kernel vectorised.
            o = dr.select(valid, o_new, o)
            d = dr.select(valid, d_new, d)
            weight = dr.select(valid, weight, mi.Spectrum(0.0))

        wavelengths = mi.Spectrum(0.0)
        if mi.is_spectral:
            wavelengths, w_weight = mi.sample_rgb_spectrum(mi.sample_shifted(sample1))
            weight *= w_weight
        ray = mi.Ray3f(
            o=self.m_to_world @ o,
            d=self.m_to_world @ d,
            time=time,
            wavelengths=wavelengths,
        )
        return ray, weight

    def sample_ray_differential(self, time, sample1, sample2, sample3, active=True):
        ray, weight = self.sample_ray(time, sample1, sample2, sample3, active)
        return mi.RayDifferential3f(ray), weight

    def to_string(self):
        return f"ElementStackSensor[n_elements={self.n_elements}]"


mi.register_sensor("element_stack", lambda props: ElementStackSensor(props))


def scene(sensor_type: str, res: int, spp: int, n_elements: int = 0) -> mi.Scene:
    sensor: dict = {
        "type": sensor_type,
        "film": {"type": "hdrfilm", "width": res, "height": res, "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": spp},
    }
    if sensor_type == "element_stack":
        sensor["n_elements"] = n_elements
    return mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 4},
            "sensor": sensor,
            "light": {"type": "constant", "radiance": 1.0},
            "obj": {
                "type": "sphere",
                "radius": 0.6,
                "to_world": mi.ScalarTransform4f().translate([0.0, 0.0, 4.0]),
                "bsdf": {"type": "diffuse", "reflectance": 0.6},
            },
        }
    )


def timed(sc: mi.Scene, spp: int, runs: int = 3) -> float:
    """Best-of-N wall seconds, excluding the first (JIT compile) run."""
    mi.render(sc, spp=spp, seed=0)  # warm the kernel cache
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        img = mi.render(sc, spp=spp, seed=0)
        dr.eval(img)
        dr.sync_thread()
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    res, spp = 128, 16
    n_rays = res * res * spp

    base = timed(scene("perspective", res, spp), spp)
    print(f"{'sensor':<34}{'best of 3':>12}{'vs builtin':>12}")
    print("-" * 58)
    print(f"{'perspective (built-in C++)':<34}{base * 1e3:>10.1f}ms{'1.00x':>12}")
    for n in (0, 1, 4, 8, 16):
        t = timed(scene("element_stack", res, spp, n), spp)
        label = f"python sensor, {n} interfaces"
        print(f"{label:<34}{t * 1e3:>10.1f}ms{t / base:>11.2f}x")

    print(f"\n{n_rays:,} rays at {res}x{res}, {spp}spp")
    print("\nRay-count scaling of the 8-interface Python sensor")
    print("(if cost per ray is flat, the Python layer is trace-time only):")
    print(f"{'spp':>6}{'rays':>12}{'total':>12}{'ns/ray':>10}")
    for s in (4, 16, 64):
        t = timed(scene("element_stack", res, s, 8), s)
        rays = res * res * s
        print(f"{s:>6}{rays:>12,}{t * 1e3:>10.1f}ms{t / rays * 1e9:>9.1f}")


if __name__ == "__main__":
    main()
