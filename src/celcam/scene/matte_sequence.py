"""Ingest an external frame sequence as backlit holdout mattes (p22-01).

Decision record: ``docs/tasks/p22-01-backlit-matte-sweep.md``. The parts that
are not obvious from the code:

* **8-bit source values are read as aperture coverage, not as sRGB-encoded
  radiance.** A silhouette animation frame is being used here as a *matte* — a
  geometric aperture in an otherwise opaque cel — and its antialiased edge
  texels are a rasteriser's partial-coverage output. Coverage is already linear
  in area by construction, so applying the sRGB EOTF to it would bend a
  geometric quantity through a display transfer function it never went through.
  This is the counterpart of the rule in ``celcam.scene.artwork``: *that* module
  handles artwork, where the bytes really are display-encoded reflectance and
  must be decoded; here they are not.

* **The grey edge is kept rather than thresholded.** A partially covered texel
  is a partial-density matte, which is a real thing a rostrum camera
  photographs. Hard-thresholding would throw away the only sub-pixel
  information the source carries and would alias badly under resampling.

* **Resampling is exact area averaging, not point sampling.** Each output texel
  is the area-weighted mean of the input texels it covers, so integrated
  transmitted flux over the fixed physical plate is conserved to float
  precision for any source/target size ratio — including the non-integer ones
  that arise mapping a 480x360 or 512x384 source onto the film grid. See
  :func:`axis_overlap_weights`.

* **Mattes are written as float32 EXR, not 8-bit PNG.** Area averaging produces
  a continuum of edge values, and a re-encode through 8 bits would quantise
  them at roughly 0.4% in the dark end for no benefit. ``docs/CONVENTIONS.md``
  already makes float32 EXR the storage rule, and the Phase 18-21 source plates
  established feeding an EXR straight to a ``bitmap`` texture. ``raw=False``
  still applies: the EXR is linear, so no decode happens, but the spectral
  upsample must.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

Polarity = Literal["bright-transmits", "dark-transmits"]
POLARITIES: tuple[Polarity, ...] = ("bright-transmits", "dark-transmits")

# Matte texels are sampled bilinearly rather than nearest. The plate sits at
# finite conjugate, so its texel grid is not in 1:1 register with the film grid
# even when the two have equal dimensions; nearest would alias the silhouette
# edge back into the image at a spatial frequency the lens never produced.
MATTE_FILTER_TYPE = "bilinear"

_FRAME_NUMBER = re.compile(r"(\d+)(?=\.[^.]+$)")


@dataclass(frozen=True)
class MatteFrame:
    """One ingested source frame, resampled onto the film grid."""

    index: int
    source_path: Path
    polarity: Polarity
    transmission: FloatArray  # (height, width), linear aperture coverage in [0, 1]
    source_shape: tuple[int, int]
    source_mean_coverage: float
    sha256: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.transmission.shape  # type: ignore[return-value]

    @property
    def mean_transmission(self) -> float:
        return float(np.mean(self.transmission))

    @property
    def open_fraction(self) -> float:
        """Fraction of the frame that transmits at all — the polarity readout."""
        return float(np.mean(self.transmission > 0.5))


def axis_overlap_weights(source: int, target: int) -> FloatArray:
    """``(target, source)`` area-overlap weights; every row sums to exactly 1.

    Output texel ``i`` spans ``[i, i+1) * source/target`` in input-texel units.
    Its weight on input texel ``j`` is the length of the overlap of that span
    with ``[j, j+1)``, normalised by the span length. Rows are renormalised by
    their own sum so the identity holds in float arithmetic and not merely in
    exact arithmetic — this is what makes the resample energy-conserving rather
    than approximately so.
    """
    if source < 1 or target < 1:
        raise ValueError(f"axis sizes must be positive, got {source} -> {target}")
    edges = np.linspace(0.0, float(source), target + 1)
    lo, hi = edges[:-1, None], edges[1:, None]
    index = np.arange(source, dtype=np.float64)[None, :]
    overlap = np.clip(np.minimum(hi, index + 1.0) - np.maximum(lo, index), 0.0, None)
    return overlap / np.sum(overlap, axis=1, keepdims=True)


def area_resample(field: FloatArray, *, height: int, width: int) -> FloatArray:
    """Area-weighted mean resample of a 2-D field onto a ``(height, width)`` grid.

    Conserves the field's area integral: the mean is preserved exactly (to float
    rounding), so transmitted flux through a fixed-size plate is unchanged. This
    is deliberately not an interpolating resample — an interpolator would
    overshoot at the silhouette edge and manufacture transmission above unity.
    """
    if field.ndim != 2:
        raise ValueError(f"expected a 2-D field, got shape {field.shape}")
    rows = axis_overlap_weights(field.shape[0], height)
    columns = axis_overlap_weights(field.shape[1], width)
    return rows @ np.asarray(field, dtype=np.float64) @ columns.T


def coverage_to_transmission(coverage: FloatArray, polarity: Polarity) -> FloatArray:
    """Map source coverage to aperture transmission under a declared polarity."""
    if polarity not in POLARITIES:
        raise ValueError(f"polarity must be one of {POLARITIES}, got {polarity!r}")
    clipped = np.clip(np.asarray(coverage, dtype=np.float64), 0.0, 1.0)
    return clipped if polarity == "bright-transmits" else 1.0 - clipped


def matte_sha256(transmission: FloatArray) -> str:
    """Content hash of the resampled matte, so arms can be proven identical.

    Hashes the float64 bytes in C order together with the shape, so two frames
    that differ only in dimensions cannot collide.
    """
    array = np.ascontiguousarray(transmission, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def source_frame_index(path: Path) -> int:
    """Trailing integer of a frame filename, e.g. ``frame_00417.png`` -> 417."""
    match = _FRAME_NUMBER.search(path.name)
    if match is None:
        raise ValueError(f"no frame number in {path.name!r}; expected e.g. frame_00001.png")
    return int(match.group(1))


def list_source_frames(frames_dir: Path, *, suffix: str = ".png") -> list[Path]:
    """Every frame file in the directory, ordered by its trailing frame number."""
    frames = sorted(
        (p for p in Path(frames_dir).iterdir() if p.suffix.lower() == suffix),
        key=source_frame_index,
    )
    if not frames:
        raise ValueError(f"no {suffix} frames in {frames_dir}")
    return frames


def read_source_coverage(path: Path) -> FloatArray:
    """Read a frame as linear aperture coverage in [0, 1].

    Colour frames are reduced by an unweighted channel mean rather than a
    luminance weighting: this is coverage, not light, so the three channels of
    an antialiased grey edge carry the same geometric information and weighting
    them by luminance would tilt the edge for no physical reason.
    """
    import mitsuba as mi

    raw = np.asarray(mi.Bitmap(str(path)))
    if raw.dtype != np.uint8:
        raise ValueError(f"expected an 8-bit source frame, got dtype {raw.dtype} for {path}")
    if raw.ndim == 2:
        return raw.astype(np.float64) / 255.0
    # Drop any alpha; these sources are opaque and an alpha channel here would
    # be a container artefact rather than matte information.
    channels = min(raw.shape[2], 3)
    return np.mean(raw[..., :channels].astype(np.float64), axis=-1) / 255.0


def ingest_matte_frame(
    path: Path,
    *,
    width: int,
    height: int,
    polarity: Polarity = "bright-transmits",
) -> MatteFrame:
    """Read one source frame and resample it onto the film grid as a matte."""
    coverage = read_source_coverage(Path(path))
    transmission = np.clip(
        area_resample(coverage_to_transmission(coverage, polarity), height=height, width=width),
        0.0,
        1.0,
    )
    return MatteFrame(
        index=source_frame_index(Path(path)),
        source_path=Path(path),
        polarity=polarity,
        transmission=transmission,
        source_shape=(int(coverage.shape[0]), int(coverage.shape[1])),
        source_mean_coverage=float(np.mean(coverage)),
        sha256=matte_sha256(transmission),
    )


def write_linear_rgb_exr(field: FloatArray, path: Path) -> Path:
    """Write a linear (height, width, 3) field as a float32 RGB EXR.

    **Why any synthetic scene texture in this phase is float, not an 8-bit PNG.**
    ``celcam.scene.artwork`` deliberately routes artwork through a real 8-bit
    sRGB PNG, because the encode/decode boundary is part of what "scanned cel
    artwork arrives as a file" means and is the thing that card exists to
    validate. A synthetic dark surround is not that, and 8 bits cannot carry it:
    p22-01's reflected field spans linear 0.017036..0.025000, which gamma-encodes
    onto sRGB codes 35..44 -- ten distinct levels, one step being 11.7% of the
    field's own contrast. Those ten levels arrive as plate albedo, before any
    rendering, and print as visible ring contours on a dark frame. Dithering the
    display write cannot remove them; only not quantising here can.
    """
    from celcam.imageio import SpectralImage, write_exr

    array = np.asarray(field, dtype=np.float64)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected a (height, width, 3) field, got {array.shape}")
    return write_exr(SpectralImage(array.astype(np.float32), ("R", "G", "B")), path)


def write_matte_opacity(frame: MatteFrame, path: Path) -> Path:
    """Write ``1 - transmission`` as a float32 EXR, for a ``mask`` BSDF's opacity.

    **Why the matte is a holdout and not an emitter.** Mitsuba ships no product
    texture, so an ``area`` emitter's ``radiance`` slot holds either a bitmap --
    spatial structure -- or a ``blackbody`` -- a lamp spectrum. Never both.
    Putting the matte pattern in the emitter therefore silently discards the
    lamp and leaves rgb2spec's near-flat white, which on a tungsten-balanced
    stock is a 2.3-stop error. See the p22-01 card.

    Making the matte an opacity instead puts the spatial structure where the
    physical rig puts it -- in the holdout cel -- and leaves the light box
    uniform, which is the one arrangement that lets a real lamp spectrum back
    into the scene. The consumer must set ``raw=True`` on this texture: opacity
    is geometric coverage, so it has to stay flat across wavelength, and the
    spectral upsample would tint the antialiased edge. That is the single
    legitimate inversion of the rule in ``celcam.scene.artwork``, and it is the
    same argument this module's own docstring makes for reading source bytes as
    coverage rather than decoding them as sRGB.
    """
    opacity = 1.0 - frame.transmission
    return write_linear_rgb_exr(np.repeat(opacity[..., None], 3, axis=-1), path)


def frame_statistics(frame: MatteFrame) -> dict[str, object]:
    """Recorded per-frame ingest diagnostics for ``metrics.json``."""
    return {
        "source_frame_index": frame.index,
        "source_path": str(frame.source_path),
        "source_shape_hw": list(frame.source_shape),
        "source_mean_coverage": frame.source_mean_coverage,
        "polarity": frame.polarity,
        "resampled_shape_hw": list(frame.shape),
        "mean_transmission": frame.mean_transmission,
        "open_fraction": frame.open_fraction,
        "max_transmission": float(np.max(frame.transmission)),
        "sha256": frame.sha256,
    }
