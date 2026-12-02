"""A wavelength-selective diffusion gel, as transport rather than as a filter.

`p1-06`'s :mod:`celcam.scene.diffusion` sheet is spectrally flat by
construction -- ``sigma_t``, ``albedo`` and the Beckmann ``alpha`` are all
scalars -- so it diffuses hard and tints nothing. Measured, driving its spread
from 20 to 323 px^2 moves the film's layer ratios by less than one part in a
thousand. That makes it unable to produce the cyan bloom that *Dangerous Light*
attributes to frosted gels on the rostrum, which is the gap this module closes.

**The mechanism, and why the colour goes where it does.** A gel loaded with
particles small against the wavelength scatters by Rayleigh's law, `sigma_s`
proportional to `lambda^-4`. Scattering is *redistribution*, not absorption, so
the sheet takes blue out of the direct beam and spreads it into a halo: the halo
goes blue and the transmitted core goes correspondingly warm, with total energy
conserved. That is the same physics as a sunset, and it is the signature to test
for -- an overall blue *tint* would mean the implementation is absorbing rather
than scattering, which is a different and wrong thing.

**Selectivity and halo tightness are in tension, and this is the module's main
finding.** Particle size sets both at once. Sub-wavelength loading gives the
strong `lambda^-4` selectivity *and* a near-isotropic phase function, so the
scattered blue goes everywhere and mostly misses the lens: the image warms and
there is no tight halo. Particles at or above the wavelength forward-scatter into
a tight halo but are only weakly wavelength dependent. A gel that both tints
strongly and blooms tightly does not exist, so :data:`GELS` names consistent
pairs rather than exposing the exponent and the asymmetry as free knobs.

**This is a lens-path element, not a film effect.** It belongs here because it
is the one place the article's cyan bloom can honestly come from: the emulsion
cannot supply it. VISION3's halide grains have a size parameter of 3.5 at 450 nm
and 2.4 at 650 nm -- the Mie resonance region, not Rayleigh -- and the bundled
scatter radii are widest in *red* because the red-sensitive layer sits deepest in
the coating. See ``docs/tasks/p4-02-development-and-halation.md``.

Lengths are metres and ``sigma_*`` are in inverse metres, as in
:mod:`celcam.scene.diffusion`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Rayleigh. Kept as a parameter because a gel's character is set by how its
# loading compares to the wavelength: 4.0 is the sub-wavelength limit, 0.0 is a
# neutral Mie diffuser, and real filters sit across the range.
RAYLEIGH_EXPONENT = 4.0

# Named, *internally consistent* gels. The exponent and the anisotropy are not
# independent, and treating them as free knobs produces gels that cannot exist.
#
# Particle size sets both. Sub-wavelength particles scatter by Rayleigh's law --
# strong lambda^-4 selectivity, but a 1 + cos^2(theta) phase function whose
# asymmetry is essentially **zero**, so the scattered light goes everywhere.
# Particles at or above the wavelength are Mie scatterers: strongly forward
# peaked, and only weakly wavelength dependent. You can have selectivity or a
# tight halo, not both, and that is physics rather than a modelling limit.
#
# Measured in the p22 geometry, gel 150 mm in front of the lens, optical depth
# 1.2: the Rayleigh preset drops the frame's blue:red from 1.18 to 0.34 and its
# mean from 83 to 56. It behaves as a blue-*subtracting* filter, because
# isotropically scattered light misses the pupil entirely. That is the correct
# behaviour for such a gel, and it is not a bloom.
GELS: dict[str, tuple[float, float]] = {
    # name: (exponent, anisotropy)
    "rayleigh": (4.0, 0.0),
    "intermediate": (2.0, 0.5),
    "mie": (0.5, 0.85),
    "neutral": (0.0, 0.85),
}


def gel_preset(name: str) -> tuple[float, float]:
    """``(exponent, anisotropy)`` for a named gel, so the pair stays consistent."""
    if name not in GELS:
        raise ValueError(f"unknown gel {name!r}; expected one of {sorted(GELS)}")
    return GELS[name]


# Henyey-Greenstein asymmetry. This is not a detail: with **isotropic**
# scattering half of everything scattered goes backwards and leaves the image
# entirely, so a Rayleigh gel acts mostly as a blue-*subtracting* filter -- the
# whole frame warms and the halo merely warms less. Measured that way first, and
# the numbers said so: at sigma_s 30 the core's blue ratio fell 3.02 -> 1.91 and
# the halo's only to 2.57, with a third of the image's energy simply gone.
#
# Real gel particles are comparable to or larger than the wavelength and scatter
# strongly forward, which keeps the scattered light in the frame where it forms a
# halo. 0.85 is a usual forward-peaked value for such media.
#
# It is the *default* rather than a companion to the Rayleigh exponent, and the
# distinction was learned the hard way: pairing g=0.8 with lambda^-4 gave a
# beautiful blue halo on an isolated source and describes no gel that exists,
# since sub-wavelength particles do not forward-scatter. Use `GELS` and
# `gel_preset` rather than setting the two independently.
FORWARD_ANISOTROPY = 0.85

# Where sigma_s takes its quoted value. 550 nm is the photopic peak and the
# project's existing reference wavelength for coating design, so a gel quoted
# here is quoted where the eye and the green layer are most sensitive.
REFERENCE_WAVELENGTH_NM = 550.0

# The spectral grid the gel is tabulated on. It only has to resolve a smooth
# power law, so it is deliberately coarser than the film's 81-sample grid; the
# renderer interpolates between these.
_GRID_NM = np.linspace(360.0, 830.0, 48)


def rayleigh_sigma(
    sigma_s_per_m: float,
    *,
    exponent: float = RAYLEIGH_EXPONENT,
    reference_nm: float = REFERENCE_WAVELENGTH_NM,
    wavelengths_nm: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """``(wavelengths, sigma_s)`` for a power-law scatterer, normalised at ``reference_nm``.

    Returns the grid alongside the values so a caller can integrate or plot the
    same numbers the renderer will see, rather than reconstructing them.
    """
    if not math.isfinite(sigma_s_per_m) or sigma_s_per_m < 0.0:
        raise ValueError(f"sigma_s must be finite and >= 0, got {sigma_s_per_m!r}")
    if not math.isfinite(exponent):
        raise ValueError(f"exponent must be finite, got {exponent!r}")
    if not math.isfinite(reference_nm) or reference_nm <= 0.0:
        raise ValueError(f"reference wavelength must be positive, got {reference_nm!r}")
    grid = _GRID_NM if wavelengths_nm is None else np.asarray(wavelengths_nm, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2 or np.any(grid <= 0.0):
        raise ValueError("wavelength grid must be 1-D, positive and have at least two samples")
    return grid, sigma_s_per_m * (reference_nm / grid) ** exponent


def _irregular(wavelengths_nm: FloatArray, values: FloatArray) -> dict[str, Any]:
    return {
        "type": "irregular",
        "wavelengths": ", ".join(f"{w:g}" for w in wavelengths_nm),
        "values": ", ".join(f"{v:g}" for v in values),
    }


def gel_medium(
    sigma_s_per_m: float,
    *,
    sigma_a_per_m: float = 0.0,
    exponent: float = RAYLEIGH_EXPONENT,
    reference_nm: float = REFERENCE_WAVELENGTH_NM,
    anisotropy: float = FORWARD_ANISOTROPY,
) -> dict[str, Any] | None:
    """A ``homogeneous`` medium whose scattering follows a power law in wavelength.

    ``None`` when the gel is clear, so a caller can drop the key rather than
    attach a medium that does nothing.

    Absorption stays grey deliberately. A dye that absorbs is a *colour* filter
    and belongs in the artwork or a separate element; mixing the two here would
    make an energy-conserving diffuser and a subtractive filter share one knob,
    and only one of them produces a halo.
    """
    if not math.isfinite(sigma_a_per_m) or sigma_a_per_m < 0.0:
        raise ValueError(f"sigma_a must be finite and >= 0, got {sigma_a_per_m!r}")
    grid, sigma_s = rayleigh_sigma(sigma_s_per_m, exponent=exponent, reference_nm=reference_nm)
    sigma_t = sigma_s + sigma_a_per_m
    if not np.any(sigma_t > 0.0):
        return None
    # Mitsuba parameterises the medium as extinction and single-scattering
    # albedo, so the wavelength dependence has to be carried in *both*: sigma_t
    # rises toward the blue and the albedo falls wherever grey absorption is
    # present. Passing a spectral sigma_t with a scalar albedo would silently
    # make absorption wavelength-dependent too.
    medium: dict[str, Any] = {
        "type": "homogeneous",
        "sigma_t": _irregular(grid, sigma_t),
        "albedo": _irregular(grid, sigma_s / sigma_t),
    }
    if anisotropy != 0.0:
        medium["phase"] = {"type": "hg", "g": float(anisotropy)}
    return medium


def gel_object(
    *,
    z_m: float,
    thickness_m: float = 0.002,
    half_extent_m: float = 0.5,
    sigma_s_per_m: float = 0.0,
    sigma_a_per_m: float = 0.0,
    alpha: float = 0.0,
    exponent: float = RAYLEIGH_EXPONENT,
    reference_nm: float = REFERENCE_WAVELENGTH_NM,
    anisotropy: float = FORWARD_ANISOTROPY,
    interior_ior: float = 1.5,
) -> dict[str, Any]:
    """A gel slab for insertion into an existing scene's object dictionary.

    Unlike :func:`celcam.scene.diffusion.diffusion_sheet_scene`, which builds a
    whole scene around a sheet, this returns one object so a gel can be dropped
    into a rostrum scene between the artwork and the lens -- which is where a
    filter holder actually sits.

    ``alpha`` of zero gives a smooth dielectric surface, so the *only* diffusion
    is volumetric and its wavelength dependence is not mixed with a grey surface
    roughness. Raise it for a gel that is frosted as well as loaded.
    """
    if thickness_m <= 0.0 or half_extent_m <= 0.0:
        raise ValueError("gel thickness and extent must be positive")
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha!r}")
    bsdf: dict[str, Any] = (
        {"type": "dielectric", "int_ior": interior_ior, "ext_ior": 1.0}
        if alpha <= 0.0
        else {
            "type": "roughdielectric",
            "distribution": "beckmann",
            "alpha": float(alpha),
            "int_ior": interior_ior,
            "ext_ior": 1.0,
        }
    )
    import mitsuba as mi

    slab: dict[str, Any] = {
        "type": "cube",
        "to_world": mi.ScalarTransform4f()
        .translate([0.0, 0.0, z_m])
        .scale([half_extent_m, half_extent_m, thickness_m / 2.0]),
        "bsdf": bsdf,
    }
    medium = gel_medium(
        sigma_s_per_m,
        sigma_a_per_m=sigma_a_per_m,
        exponent=exponent,
        reference_nm=reference_nm,
        anisotropy=anisotropy,
    )
    if medium is not None:
        slab["interior"] = medium
    return slab


def scattering_ratio(
    low_nm: float = 450.0,
    high_nm: float = 650.0,
    *,
    exponent: float = RAYLEIGH_EXPONENT,
) -> float:
    """How much more the gel scatters at ``low_nm`` than at ``high_nm``.

    The single number that says what character a gel has: 4.35 at the Rayleigh
    exponent, 1.0 for a neutral diffuser. Reported into metrics so a run records
    the gel it used rather than only the coefficient.
    """
    if low_nm <= 0.0 or high_nm <= 0.0:
        raise ValueError("wavelengths must be positive")
    return float((high_nm / low_nm) ** exponent)
