"""The cel importer contract: authored cel artwork -> binary-coverage physical cel.

What a cel is, physically, and so what this module accepts:

* **An ink layer.** A line colour per pixel (black, or a colour trace) and a
  *binary* coverage. Ink sits on the camera side of the acetate.
* **Paint regions.** A paint-ID map (``0`` = unpainted, ``1..255`` = a region)
  and a *palette* mapping each ID to a declared sRGB value. Palette values are
  declared and **not measured**: they are reflectances chosen by the artist or
  the test author, converted with the repository's existing reflectance-lift
  convention (decode sRGB to linear, hand the linear triple to Mitsuba's
  ``bitmap`` texture with ``raw=False``, which spectrally upsamples it; see
  :mod:`celcam.scene.artwork`).
* **Carrier coverage.** ``paint or ink``. Everywhere else the cel is clear
  acetate, which is the analytic carrier of
  :func:`celcam.materials.late_cel_era_carrier_prior`. Nothing else in the cel
  is allowed to be translucent, because a photographed cel has no partial
  coverage: a cel point either holds opaque paint/ink or it does not.

Straight versus premultiplied alpha
-----------------------------------
Ink PNGs carry **straight** (unassociated) alpha: the RGB of a covered pixel is
the line colour and does not depend on how much of the pixel is covered. This is
what ``resvg``/Cairo/Inkscape write and what the importer expects by default.
``alpha="premultiplied"`` is accepted for sources that write associated alpha,
and is validated (a zero-alpha pixel with non-zero colour is rejected as
malformed). Because coverage is **binary**, ``alpha`` is 0 or 255 and the two
conventions are numerically identical on every accepted pixel. That is the
point of the binary rule: there is no partially covered edge texel whose colour
could be wrong by a premultiplication factor, so there is no dark or light
fringe to inspect.

Coverage is binary at the cel's own authoring resolution
--------------------------------------------------------
Physical antialiasing comes from the lens and the emulsion, not from the
artwork. So the importer **rejects soft alpha** (anything but 0 or 255) rather
than thresholding it. The one escape hatch is explicit:
``coverage = "threshold@0.5"`` declares "I know this source is antialiased;
cut it at alpha >= 0.5", and the number of cut pixels is recorded. A
checkerboard-looking preview is not an alpha channel: a PNG without an alpha
channel is rejected as an ink layer.

The cel must be authored at least :data:`MIN_AUTHORING_OVERSAMPLE` times finer
than the film plane (:func:`require_authoring_oversample`), so that a binary
edge is a sub-pixel structure to the camera and the optics, not the sampling
grid, set its antialiasing.

Orientation: arrays are image arrays, row 0 on top and column 0 on the left, as
a viewer shows the PNG. ``tests/test_cel_import.py`` pins the mapping to the
film plane with an asymmetric registration marker.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

#: Authoring pixels per film-plane pixel, per axis, across the framed field.
MIN_AUTHORING_OVERSAMPLE = 2.0

AlphaMode = Literal["straight", "premultiplied"]
UInt8Array = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]

_COVERAGE = re.compile(r"^(binary|threshold@0\.5)$")


class CelImportError(ValueError):
    """The artwork does not satisfy the cel contract."""


def srgb_decode(encoded: FloatArray) -> FloatArray:
    """sRGB EOTF: gamma-encoded [0, 1] -> linear [0, 1] (exact inverse of
    :func:`celcam.scene.artwork.srgb_encode`)."""
    x = np.clip(np.asarray(encoded, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _roundtrip_lut() -> UInt8Array:
    """byte -> byte of ``round(255 * srgb_encode(srgb_decode(byte / 255)))``."""
    from celcam.scene.artwork import srgb_encode

    cached = getattr(_roundtrip_lut, "_lut", None)
    if cached is None:
        encoded = srgb_encode(srgb_decode(np.arange(256, dtype=np.float64) / 255.0))
        cached = np.clip(np.round(encoded * 255.0), 0, 255).astype(np.uint8)
        _roundtrip_lut._lut = cached
    return cached


def parse_hex_colour(text: str) -> tuple[int, int, int]:
    """``#rrggbb`` -> 8-bit sRGB triple."""
    match = re.fullmatch(r"#([0-9a-fA-F]{6})", text.strip())
    if match is None:
        raise CelImportError(f"palette colour must be '#rrggbb', got {text!r}")
    value = match.group(1)
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def read_png(path: str | Path) -> UInt8Array:
    """Read an 8-bit PNG as raw bytes, ``(h, w)`` or ``(h, w, channels)``.

    Raw means no sRGB decode and no premultiplication: the bytes in the file.
    """
    import mitsuba as mi

    array = np.asarray(mi.Bitmap(str(path)))
    if array.dtype != np.uint8:
        raise CelImportError(f"{path}: expected an 8-bit PNG, got dtype {array.dtype}")
    return array


def write_png_rgba(array: UInt8Array, path: str | Path) -> Path:
    """Write an ``(h, w, 4)`` uint8 array as a PNG."""
    import mitsuba as mi

    if array.ndim != 3 or array.shape[2] not in (3, 4) or array.dtype != np.uint8:
        raise ValueError("expected an (h, w, 3|4) uint8 array")
    fmt = mi.Bitmap.PixelFormat.RGBA if array.shape[2] == 4 else mi.Bitmap.PixelFormat.RGB
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mi.Bitmap(np.ascontiguousarray(array), pixel_format=fmt).write(str(path))
    return path


_SHA_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file; memoised per process on the file's identity.

    The key is (resolved path, inode, size, mtime_ns, ctime_ns): ctime cannot be set by
    userspace, so replacing a file while preserving size and mtime still changes the key.
    """
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev)
    cached = _SHA_CACHE.get(key)
    if cached is None:
        cached = _SHA_CACHE[key] = hashlib.sha256(p.read_bytes()).hexdigest()
    return cached


def _binarise_alpha(alpha: UInt8Array, coverage: str, what: str) -> tuple[BoolArray, int]:
    """Apply the coverage declaration; return (binary coverage, soft-pixel count)."""
    if _COVERAGE.match(coverage) is None:
        raise CelImportError(
            f"{what}: coverage must be 'binary' or 'threshold@0.5', got {coverage!r}"
        )
    soft = (alpha != 0) & (alpha != 255)
    n_soft = int(np.count_nonzero(soft))
    if coverage == "binary":
        if n_soft:
            raise CelImportError(
                f"{what}: {n_soft} pixels have soft alpha (neither 0 nor 255). "
                "Cel coverage is binary at the authoring resolution and the importer "
                "will not silently threshold an antialiased edge. Re-author without "
                "antialiasing (e.g. shape-rendering=crispEdges) at a higher "
                "resolution, or declare coverage = 'threshold@0.5' to cut it "
                "explicitly."
            )
        return alpha == 255, 0
    # threshold@0.5: alpha >= 0.5 is covered. 127.5 / 255 = 0.5, so byte >= 128.
    return alpha >= 128, n_soft


def read_binary_mask(
    path: str | Path, *, coverage: str = "binary"
) -> tuple[BoolArray, dict[str, object]]:
    """Read a binary mask PNG (gray or RGB(A)); white / opaque = ``True``.

    Used for effects (T-light) masks. For an RGBA file the alpha channel must be
    255 everywhere (a mask is a luminance image, not a cutout). Luminance must be
    exactly 0 or 255 unless ``coverage = "threshold@0.5"``.
    """
    array = read_png(path)
    if array.ndim == 3:
        if array.shape[2] == 4 and np.any(array[..., 3] != 255):
            raise CelImportError(f"{path}: a mask must be opaque; it has transparent pixels")
        values = array[..., 0]
        if array.shape[2] >= 3 and (
            np.any(array[..., 1] != values) or np.any(array[..., 2] != values)
        ):
            raise CelImportError(f"{path}: a mask must be gray (R == G == B)")
    else:
        values = array
    binary, n_soft = _binarise_alpha(values, coverage, f"mask {path}")
    return binary, {"sha256": sha256_file(path), "soft_pixels": n_soft, "coverage": coverage}


def read_light_mask(
    path: str | Path, *, coverage: str = "binary"
) -> tuple[NDArray[Any], dict[str, object]]:
    """Read a T-light mask: binary as :func:`read_binary_mask`, or graded.

    ``coverage = "transmission"`` reads the byte / 255 as the *linear* transmission of the
    mask (no sRGB decode) and returns float32. Exposure is linear in it, so the average of
    a binary mask over the positions it takes while the shutter is open gives the streak
    that movement leaves, in one exposure.
    """
    if coverage != "transmission":
        return read_binary_mask(path, coverage=coverage)
    array = read_png(path)
    if array.dtype != np.uint8:
        raise CelImportError(f"{path}: a transmission mask must be an 8-bit PNG")
    if array.ndim == 3:
        if array.shape[2] == 4 and np.any(array[..., 3] != 255):
            raise CelImportError(f"{path}: a mask must be opaque; it has transparent pixels")
        if array.shape[2] >= 3 and np.any(array[..., 1:3] != array[..., :1]):
            raise CelImportError(f"{path}: a mask must be gray (R == G == B)")
        array = array[..., 0]
    info: dict[str, object] = {
        "sha256": sha256_file(path),
        "soft_pixels": int(np.count_nonzero((array != 0) & (array != 255))),
        "coverage": coverage,
    }
    return array.astype(np.float32) / np.float32(255.0), info


@dataclass(frozen=True)
class ImportedCel:
    """One validated cel: binary coverage plus declared paint and ink colours."""

    name: str
    ink_srgb: UInt8Array  # (h, w, 3) line colour; meaningful only where ink_coverage
    ink_coverage: BoolArray  # (h, w)
    paint_id: UInt8Array  # (h, w); 0 = unpainted
    palette: dict[int, tuple[int, int, int]]  # id -> declared sRGB (8-bit), NOT measured
    source_hashes: dict[str, str]
    soft_pixels_cut: int
    coverage_declaration: str
    alpha_mode: AlphaMode

    def __post_init__(self) -> None:
        h, w = self.ink_coverage.shape
        if self.ink_srgb.shape != (h, w, 3) or self.paint_id.shape != (h, w):
            raise CelImportError(f"cel {self.name!r}: layer shapes disagree")

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` in authoring pixels."""
        return self.ink_coverage.shape

    @property
    def paint_coverage(self) -> BoolArray:
        return self.paint_id != 0

    @property
    def coverage(self) -> BoolArray:
        """Carrier-opaque coverage: paint or ink. Everything else is clear acetate."""
        return self.paint_coverage | self.ink_coverage

    def surface_srgb(self) -> UInt8Array:
        """Visible colour (8-bit sRGB) of covered pixels: ink over paint. Zero where clear."""
        out = np.zeros((*self.shape, 3), dtype=np.uint8)
        for pid, rgb in self.palette.items():
            out[self.paint_id == pid] = rgb
        out[self.ink_coverage] = self.ink_srgb[self.ink_coverage]
        return out

    def reflectance_linear(self) -> FloatArray:
        """Linear-sRGB reflectance triples for the Mitsuba ``bitmap`` texture.

        The repository's lift convention: the *encoded* sRGB byte is the authored
        colour; decode it to linear; Mitsuba spectrally upsamples that linear
        triple (``celcam.scene.artwork``). Values where the cel is clear are 0 and
        are never sampled (the blend weight selects the carrier there).
        """
        return srgb_decode(self.surface_srgb().astype(np.float64) / 255.0)

    def reflectance_texels_u8(self) -> UInt8Array:
        """The 8-bit texel bytes that ``write_artwork_png(self.reflectance_linear())`` writes.

        Computed with an exact 256-entry LUT of the old decode -> encode -> round path
        instead of a float64 round trip over the whole sheet: the bytes are identical
        (pinned in ``tests/test_cel_import.py``), at a fraction of the time.
        """
        return _roundtrip_lut()[self.surface_srgb()]

    def to_synthetic_cel(
        self,
        carrier,
        *,
        size_m: tuple[float, float],
        center_m: tuple[float, float] = (0.0, 0.0),
    ):
        """The existing bitmap-paint-over-analytic-carrier cel for this artwork."""
        from celcam.benchmark.ordinary_rostrum import SyntheticCel

        return SyntheticCel(
            name=self.name,
            paint_bitmap=self.reflectance_linear(),
            paint_mask=self.coverage.astype(np.float64),
            carrier=carrier,
            size_m=size_m,
            center_m=center_m,
        )

    def provenance(self) -> dict[str, object]:
        return {
            "name": self.name,
            "authoring_shape_hw": list(self.shape),
            "source_sha256": dict(self.source_hashes),
            "palette_srgb8": {str(k): list(v) for k, v in sorted(self.palette.items())},
            "palette_note": "declared, not measured; reflectance-lift convention of "
            "celcam.scene.artwork",
            "coverage": self.coverage_declaration,
            "alpha": self.alpha_mode,
            "soft_pixels_cut": self.soft_pixels_cut,
            "painted_fraction": float(np.mean(self.paint_coverage)),
            "ink_fraction": float(np.mean(self.ink_coverage)),
            "clear_acetate_fraction": float(np.mean(~self.coverage)),
        }


def import_cel_arrays(
    name: str,
    ink_rgba: UInt8Array,
    paint_id: UInt8Array,
    palette: dict[int, tuple[int, int, int]],
    *,
    coverage: str = "binary",
    alpha: AlphaMode = "straight",
    source_hashes: dict[str, str] | None = None,
    paint_alpha: UInt8Array | None = None,
) -> ImportedCel:
    """Validate and build a cel from decoded arrays (the testable core)."""
    if ink_rgba.ndim != 3 or ink_rgba.shape[2] != 4:
        raise CelImportError(
            f"cel {name!r}: the ink layer needs an alpha channel (RGBA); a PNG without "
            "one has no coverage (a checkerboard preview is not an alpha channel)"
        )
    if alpha not in ("straight", "premultiplied"):
        raise CelImportError(f"alpha must be 'straight' or 'premultiplied', got {alpha!r}")
    ink_alpha = ink_rgba[..., 3]
    ink_cov, n_soft_ink = _binarise_alpha(ink_alpha, coverage, f"cel {name!r} ink layer")
    ink_rgb = ink_rgba[..., :3].astype(np.float64)
    if alpha == "premultiplied":
        bad = (ink_alpha == 0) & np.any(ink_rgba[..., :3] != 0, axis=-1)
        if np.any(bad):
            raise CelImportError(
                f"cel {name!r}: premultiplied ink has {int(bad.sum())} zero-alpha pixels "
                "with non-zero colour; that is not valid associated alpha"
            )
        a = np.maximum(ink_alpha.astype(np.float64), 1.0)[..., None] / 255.0
        ink_rgb = np.where(ink_cov[..., None], ink_rgb / a, 0.0)
    ink_srgb = np.clip(np.rint(ink_rgb), 0, 255).astype(np.uint8)

    ids = np.asarray(paint_id)
    if ids.ndim != 2 or ids.shape != ink_cov.shape:
        raise CelImportError(
            f"cel {name!r}: paint-ID map is {ids.shape} but the ink layer is {ink_cov.shape}"
        )
    n_soft_paint = 0
    if paint_alpha is not None:
        paint_cov, n_soft_paint = _binarise_alpha(
            paint_alpha, coverage, f"cel {name!r} paint-ID layer"
        )
        ids = np.where(paint_cov, ids, 0).astype(np.uint8)
    if 0 in palette:
        raise CelImportError("palette ID 0 is reserved for 'unpainted'")
    for pid, rgb in palette.items():
        if not 1 <= pid <= 255 or len(rgb) != 3 or not all(0 <= c <= 255 for c in rgb):
            raise CelImportError(f"bad palette entry {pid}: {rgb}")
    present = {int(v) for v in np.unique(ids)} - {0}
    missing = sorted(present - set(palette))
    if missing:
        raise CelImportError(
            f"cel {name!r}: paint IDs {missing} appear in the map but not in the palette"
        )
    return ImportedCel(
        name=name,
        ink_srgb=ink_srgb,
        ink_coverage=ink_cov,
        paint_id=ids.astype(np.uint8),
        palette=dict(palette),
        source_hashes=dict(source_hashes or {}),
        soft_pixels_cut=n_soft_ink + n_soft_paint,
        coverage_declaration=coverage,
        alpha_mode=alpha,
    )


_CEL_CACHE: dict[tuple[object, ...], ImportedCel] = {}


def _private_copy(cel: ImportedCel, name: str) -> ImportedCel:
    """A cel owning fresh copies of the cached arrays and dicts, so a caller cannot poison
    the cache by writing into an array (even after ``setflags(write=True)``) or a dict."""
    return dataclasses.replace(
        cel,
        name=name,
        ink_srgb=cel.ink_srgb.copy(),
        ink_coverage=cel.ink_coverage.copy(),
        paint_id=cel.paint_id.copy(),
        palette=dict(cel.palette),
        source_hashes=dict(cel.source_hashes),
    )


def import_cel(
    name: str,
    ink_png: str | Path,
    paint_id_png: str | Path,
    palette: dict[int, str | tuple[int, int, int]],
    *,
    coverage: str = "binary",
    alpha: AlphaMode = "straight",
) -> ImportedCel:
    """Import a cel from its two PNG files and a declared palette.

    ``ink_png`` is RGBA (straight alpha by default). ``paint_id_png`` stores the
    region ID in the red channel (and, if it has an alpha channel, that alpha must
    obey the same coverage declaration; ID bytes are not colours, so the gray
    channels must agree).

    Imports are memoised per process on the files' SHA-256 and the declaration, so a
    driver rendering many frames does not re-decode a held cel. The cached object is
    immutable; ``name`` is not part of the key and is replaced on a hit.
    """
    cache_key = (
        sha256_file(ink_png),
        sha256_file(paint_id_png),
        tuple(sorted((int(k), str(v)) for k, v in palette.items())),
        coverage,
        alpha,
    )
    hit = _CEL_CACHE.get(cache_key)
    if hit is not None:
        return _private_copy(hit, name)
    cel = _import_cel_uncached(name, ink_png, paint_id_png, palette, coverage, alpha)
    _CEL_CACHE[cache_key] = cel
    return _private_copy(cel, name)


def _import_cel_uncached(
    name: str,
    ink_png: str | Path,
    paint_id_png: str | Path,
    palette: dict[int, str | tuple[int, int, int]],
    coverage: str,
    alpha: AlphaMode,
) -> ImportedCel:
    ink = read_png(ink_png)
    ids_raw = read_png(paint_id_png)
    paint_alpha: UInt8Array | None = None
    if ids_raw.ndim == 2:
        ids = ids_raw
    else:
        ids = ids_raw[..., 0]
        if ids_raw.shape[2] >= 3 and (
            np.any(ids_raw[..., 1] != ids) or np.any(ids_raw[..., 2] != ids)
        ):
            raise CelImportError(
                f"{paint_id_png}: a paint-ID map must have R == G == B (it holds IDs, "
                "not colours)"
            )
        if ids_raw.shape[2] == 4:
            paint_alpha = ids_raw[..., 3]
    resolved = {
        int(k): (parse_hex_colour(v) if isinstance(v, str) else tuple(int(c) for c in v))
        for k, v in palette.items()
    }
    return import_cel_arrays(
        name,
        ink,
        ids,
        resolved,  # ty: ignore[invalid-argument-type]
        coverage=coverage,
        alpha=alpha,
        paint_alpha=paint_alpha,
        source_hashes={
            "ink": sha256_file(ink_png),
            "paint_id": sha256_file(paint_id_png),
        },
    )


def require_authoring_oversample(
    authoring_width_px: int,
    film_width_px: int,
    *,
    minimum: float = MIN_AUTHORING_OVERSAMPLE,
) -> float:
    """Reject a cel authored coarser than ``minimum`` x the film sampling.

    Both widths cover the same framed field, so their ratio is the authoring
    pixels per film pixel. Returns the ratio.
    """
    if authoring_width_px <= 0 or film_width_px <= 0:
        raise ValueError("widths must be positive")
    ratio = authoring_width_px / film_width_px
    if ratio < minimum:
        raise CelImportError(
            f"cel is authored {authoring_width_px} px across the field for a "
            f"{film_width_px} px film plane ({ratio:.2f}x); the contract requires at "
            f"least {minimum:g}x so that the optics, not the authoring grid, antialias "
            f"the edge. Re-author at >= {int(np.ceil(minimum * film_width_px))} px."
        )
    return ratio
