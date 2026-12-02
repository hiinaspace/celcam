"""Build a textured-plane scene from cel artwork (p1-03).

Decision record: ``docs/tasks/p1-03-artwork-on-a-plane.md``. Summary, because
it is why this module is shaped the way it is:

* Mitsuba's ``bitmap`` texture, in a **spectral** variant with ``raw=false``
  (the default -- never set ``raw=true`` here, see below), fetches the
  enclosing texel(s), spectrally upsamples *each one* via the same
  ``srgb_model_fetch`` the p1-01 lift calls, and only then blends
  (``src/textures/bitmap.cpp:786-800``, comment: "Upsampling is nonlinear, so
  blending the RGB values first would be incorrect"). That is the physically
  right order this module exists to exercise, not reimplement.
* ``format="uint8"`` throws in spectral variants -- 8-bit storage cannot hold
  upsampling coefficients (``bitmap.cpp:223-227``). This module never sets
  ``format``; the default (``"auto"``, which for a spectral variant is the
  variant's own float precision -- ``bitmap.cpp:786`` doc comment above) lets
  an 8-bit source be promoted, which is the whole point of writing artwork as
  a real 8-bit PNG below rather than reaching for ``raw``.
* **Never ``raw=true``.** It disables *both* the sRGB->linear decode and the
  spectral upsample (``bitmap.cpp:85-90``), silently turning artwork into
  meaningless coefficients. This module hardcodes ``raw=False`` and never
  exposes a way to override it -- see ``tests/test_artwork.py`` for the
  regression guard.

**Linear vs encoded sRGB, stated explicitly.** ``artwork_bytes`` below takes
*linear* sRGB triples (the same convention ``celcam.spectral.lift`` consumes)
and gamma-*encodes* them to the 8-bit bytes a real image file would store --
the inverse of the decode Mitsuba's own PNG/bitmap loader applies on load
(``dr::srgb_to_linear``, confirmed applied to 8-bit sRGB-tagged bitmaps via
``Bitmap::convert`` inside ``load_bitmap()`` before the spectral upsample --
``bitmap.cpp:320-345``). Getting this backwards -- writing already-encoded
values and letting Mitsuba decode them *again* -- is the specific, plausible-
looking bug the task card calls out as a >2x error.

**Why a real 8-bit PNG file, not an in-memory float bitmap.** Passing a
pre-decoded linear ``mi.Bitmap`` object would skip the encode/decode boundary
entirely -- exactly the part this card exists to validate -- and would also
not be JSON-serialisable for ``SceneSpec.content_hash()``
(``celcam.scene.spec.canonicalise`` has no case for a native ``mi.Bitmap``).
Writing bytes to an actual file and referencing it by ``filename`` avoids
both problems and matches how real cel artwork will arrive in later phases.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)

FloatArray = NDArray[np.float64]

# Orthographic sensor placement shared by every scene this module builds.
# Distance from the plane is arbitrary (orthographic rays are parallel, so it
# does not affect the image) -- matches f31_transmission's slab-viewing setup.
_ORIGIN = [0.0, 0.0, 3.0]
_TARGET = [0.0, 0.0, 0.0]


def srgb_encode(linear: FloatArray) -> FloatArray:
    """Linear sRGB in [0, 1] -> gamma-encoded sRGB in [0, 1] (the OETF).

    The standard piecewise sRGB transfer function -- the exact inverse of the
    EOTF Mitsuba/Dr.Jit apply when decoding an 8-bit sRGB-tagged bitmap
    (``dr::srgb_to_linear``, ``drjit/color.h``). Used only to *build* synthetic
    test artwork here, not to interpret real files.

    Every texel this module's callers actually use has components that are
    exactly 0.0 or 1.0 (see ``docs/tasks/p1-03``'s choice of primary/secondary
    swatches), and both endpoints map to themselves under any monotonic gamma
    curve with either 8-bit quantisation. So the round-trip through this
    encode and Mitsuba's own decode is exact for this module's fixtures
    regardless of the precise curve shape -- deliberate, so the flat-patch and
    nearest-neighbour checks are Monte-Carlo-noise-limited, not
    encoding-error-limited. The full piecewise formula is implemented anyway,
    for correctness away from those endpoints and because a half-right
    gamma function would be a worse thing to leave lying around than not
    having one.
    """
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def write_artwork_png(texels: FloatArray, path: str | Path) -> Path:
    """Write an (h, w, 3) grid of *linear* sRGB texel colours as an 8-bit PNG.

    ``texels`` values are linear sRGB in [0, 1] -- the same convention
    ``celcam.spectral.lift.lift_srgb_reflectance`` consumes. Gamma-encoded
    here via :func:`srgb_encode`, then written as ordinary 8-bit pixels.
    Mitsuba's own PNG reader tags every file it reads as ``srgb_gamma=True``
    unconditionally (``src/core/bitmap.cpp:1785``), which is what makes the
    downstream ``bitmap`` texture (``raw=False``) decode it back to linear
    before spectrally upsampling -- see the module docstring.
    """
    import mitsuba as mi

    if texels.ndim != 3 or texels.shape[2] != 3:
        raise ValueError(f"expected an (h, w, 3) linear-RGB texel grid, got {texels.shape}")
    encoded = srgb_encode(texels)
    byte_data = np.clip(np.round(encoded * 255.0), 0, 255).astype(np.uint8)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bitmap = mi.Bitmap(np.ascontiguousarray(byte_data), pixel_format=mi.Bitmap.PixelFormat.RGB)
    bitmap.write(str(path))
    return path


def write_artwork_u8(byte_data: NDArray[np.uint8], path: str | Path) -> Path:
    """Write an ``(h, w, 3)`` uint8 grid of already sRGB-*encoded* texels as a PNG.

    The 8-bit twin of :func:`write_artwork_png` for callers that hold the final bytes
    (palette lookups, 0/1 masks) and so need no float64 encode round trip.
    """
    import mitsuba as mi

    if byte_data.dtype != np.uint8 or byte_data.ndim != 3 or byte_data.shape[2] != 3:
        raise ValueError(
            f"expected an (h, w, 3) uint8 grid, got {byte_data.dtype} {byte_data.shape}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bitmap = mi.Bitmap(np.ascontiguousarray(byte_data), pixel_format=mi.Bitmap.PixelFormat.RGB)
    bitmap.write(str(path))
    return path


def artwork_plane_scene(
    name: str,
    artwork_path: str | Path,
    bands: list[BandSpec],
    *,
    filter_type: Literal["nearest", "bilinear"] = "nearest",
    width: int,
    height: int,
    env_radiance: float = 1.0,
    spp: int = 4096,
) -> SceneSpec:
    """A single opaque diffuse plane, textured from ``artwork_path``, in a furnace.

    **Geometry, deliberately trivial.** The ``rectangle`` shape's default
    ``to_world`` (no scale, no translate) spans local *and* world x, y in
    ``[-1, 1]^2`` -- exactly the default orthographic sensor's fixed near-plane
    footprint (``src/sensors/orthographic.cpp``'s doc comment: "By default,
    this is the region $[-1, 1]^2$"). No scale factor sits between UV space
    and image space, so the texel <-> pixel mapping below is exact rather than
    approximate.

    **UV convention**, checked in source and then confirmed with an actual
    render (both, because the source alone left the sign ambiguous once the
    sensor's own camera-to-sample transform was folded in -- see the render in
    the p1-03 commit): ``src/shapes/rectangle.cpp``'s vertex texcoords put
    ``(u, v) = (0, 0)`` at local ``(x, y) = (-1, -1)`` and ``(1, 1)`` at
    ``(1, 1)``, i.e. ``u = (local_x + 1) / 2``. Combined with this project's
    own measured image handedness (``fixtures.geometry.IMAGE_X_SIGN == +1``:
    world +x maps to increasing image column) and the orthographic sensor's
    linear near-plane map, **image column increases monotonically with u**
    across the whole frame: column 0 is u=0, the last column approaches u=1.
    Callers pick ``width`` so specific pixels land at specific, known u values.

    **Furnace illumination.** A ``constant`` environment turns this into the
    same identity ``f01_white_furnace`` and ``f31_transmission`` use: for a
    diffuse plane with no self-occlusion, outgoing radiance is exactly
    ``reflectance(lambda) * env_radiance`` at every point on the plane,
    independent of view angle. That is what ties a rendered band value
    directly to a closed-form prediction from the artwork's texel colours,
    with no extra geometric factor (cosine, distance, solid angle) to carry.
    """
    return SceneSpec(
        name=name,
        description=f"opaque diffuse plane, {filter_type} bitmap filter, furnace-lit (p1-03)",
        film=FilmSpec(width=width, height=height, bands=bands),
        sensor=SensorSpec(type="orthographic", origin=_ORIGIN, target=_TARGET),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=2),
        objects={
            "plane": {
                "type": "rectangle",
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {
                        "type": "bitmap",
                        "filename": str(artwork_path),
                        "filter_type": filter_type,
                        # Never raw=true -- see the module docstring. Explicit
                        # rather than relying on the plugin default so a future
                        # edit here cannot silently flip it.
                        "raw": False,
                    },
                },
            },
            "env": {
                "type": "constant",
                "radiance": {"type": "uniform", "value": env_radiance},
            },
        },
    )
