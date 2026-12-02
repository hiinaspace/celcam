"""RGB -> spectral reflectance lift via Mitsuba's Jakob & Hanika ``srgb`` model.

Decision, scope and citations are recorded in
``docs/tasks/p1-01-rgb-to-spectral-lift.md`` and ``docs/CONVENTIONS.md``; read
those before reaching for this module in a later phase. Summary:

* This is a **provisional, D65-referenced opaque-reflectance prior** — a smooth
  metamer that reproduces the input linear sRGB triple under D65, not a
  measured pigment. Off-D65 colour is not a prediction this project can claim
  accuracy for (Phase 6 supplies measured spectra).
* **Reflectance only.** Do not reuse for transmission (cel carrier, backlit
  paint, RGBA alpha) — that is a distinct physical quantity and card ``p1-02``.
* **Input is linear sRGB in [0, 1]**, not gamma-encoded. That is the convention
  Mitsuba's own ``srgb`` plugin and (post-linearisation) ``bitmap`` texture use
  internally; an 8-bit swatch must be gamma-decoded by the caller before it
  reaches here. Texture loading is out of scope for this card.
* **Never pass ``unbounded=True``.** It defeats the energy guarantee the whole
  approach rests on — see :func:`lift_srgb_reflectance`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SpectralReflectance:
    """A lifted reflectance spectrum: J&H polynomial coefficients, callable.

    ``coeffs`` are exactly what Mitsuba's coefficient table (``data/srgb.coeff``,
    loaded through ``mitsuba.srgb_model_fetch``) returns for ``rgb`` — a
    quadratic in wavelength (nm) whose sigmoid *structurally* cannot leave
    [0, 1] (``include/mitsuba/render/srgb.h:16-19``). Stored as plain numpy
    rather than a Mitsuba/Dr.Jit type so this module is importable and
    unit-testable without a variant configured.
    """

    coeffs: FloatArray  # shape (3,): (c0, c1, c2) for c0*lambda^2 + c1*lambda + c2
    rgb: tuple[float, float, float]  # the input this was fit to, for provenance

    def __call__(self, wavelengths_nm: FloatArray | float) -> FloatArray:
        """Reflectance at the given wavelength(s), in nm. Vectorised numpy.

        A direct transcription of ``srgb_model_eval``
        (``include/mitsuba/render/srgb.h:9-22``), not a call into Mitsuba:
        evaluating thousands of points by round-tripping through Dr.Jit's LLVM
        JIT for each distinct coefficient triple measured at ~10ms/call
        (compilation dominated, not compute), which is fine for a handful of
        materials but not for the dense boundary walk ``f30_rgb_spectral_lift``
        needs. Verified to match ``mitsuba.srgb_model_eval`` to within 2e-6
        (float32 precision) over random and boundary colours — see
        ``tests/test_spectral_lift.py::test_numpy_eval_matches_mitsuba``. If
        that test ever fails, suspect this transcription before suspecting
        Mitsuba: it is required to track the reference formula exactly, not to
        approximate it.
        """
        c0, c1, c2 = self.coeffs
        wl = np.asarray(wavelengths_nm, dtype=np.float64)
        v = (c0 * wl + c1) * wl + c2
        with np.errstate(invalid="ignore"):
            general = np.maximum(0.0, 0.5 * v / np.sqrt(v * v + 1.0) + 0.5)
        if np.isinf(c2):
            # Mirrors the reference's isinf special case (avoids inf/inf = nan);
            # Mitsuba's actual fetch never returns a true infinity (pure black
            # and white come back as a large finite sentinel, +-8192), so this
            # branch is dead in practice but kept for fidelity to the formula.
            return np.full_like(wl, np.sign(c2) * 0.5 + 0.5)
        return general


def lift_srgb_reflectance(rgb: tuple[float, float, float]) -> SpectralReflectance:
    """Lift a linear sRGB triple to a J&H spectral reflectance.

    Goes through Mitsuba's actual ``srgb`` texture plugin (``mi.load_dict``),
    not the bare ``srgb_model_fetch`` — verified that the bare function performs
    *no* bounds validation at all (it happily returns coefficients for
    ``[1.5, 0, 0]``). All range enforcement lives in the plugin constructor
    (``SRGBReflectanceSpectrum``, ``src/spectra/srgb.cpp:55-56``), which throws for
    any component outside [0, 1] unless ``unbounded=True`` -- which this
    function never passes. That is the explicit, tested out-of-range policy:
    rely on Mitsuba's own throw, do not add a silent clamp in front of it.
    """
    import mitsuba as mi

    texture = mi.load_dict({"type": "srgb", "color": list(rgb)})
    coeffs = np.asarray(mi.traverse(texture)["value"], dtype=np.float64).reshape(3)
    return SpectralReflectance(coeffs=coeffs, rgb=(float(rgb[0]), float(rgb[1]), float(rgb[2])))
