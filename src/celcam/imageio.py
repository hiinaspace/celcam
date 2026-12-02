"""EXR I/O with band identity preserved.

Mitsuba's ``specfilm`` writes spectral bands as anonymous ``ch0..chN`` EXR
channels — the band→wavelength mapping is dropped by the renderer. That is fine
for a throwaway preview and unacceptable for a regression suite, where a golden
image outlives everyone's memory of which channel was which.

So: writes here always name channels from the spec, and reads return the names
found in the file. A golden EXR is therefore self-describing, and comparing two
images with mismatched channel names is an error rather than a silent
misalignment.

Storage format is float32, not half. Half-float would quantise the very
highlight energy the charter says must survive to the film stage, and these
images are 64×64 — the disk saving is irrelevant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SpectralImage:
    """An image plus the identity of its channels."""

    data: np.ndarray  # (height, width, channels), float32
    channels: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.data.ndim != 3:
            raise ValueError(f"expected (h, w, c) array, got shape {self.data.shape}")
        if self.data.shape[2] != len(self.channels):
            raise ValueError(
                f"{self.data.shape[2]} channels in data but "
                f"{len(self.channels)} names: {self.channels}"
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.data.shape  # type: ignore[return-value]

    def channel(self, name: str) -> np.ndarray:
        try:
            return self.data[..., self.channels.index(name)]
        except ValueError:
            raise KeyError(f"no channel {name!r}; image has {list(self.channels)}") from None


def from_render(bitmap_or_array, channels: list[str]) -> SpectralImage:
    """Wrap a Mitsuba render result, attaching channel names from the spec."""
    data = np.asarray(bitmap_or_array, dtype=np.float32)
    if data.ndim == 2:  # single-channel films come back 2-D
        data = data[..., None]
    return SpectralImage(data=data, channels=tuple(channels))


def write_exr(image: SpectralImage, path: str | Path) -> Path:
    """Write a named-channel float32 EXR."""
    import mitsuba as mi

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    bitmap = mi.Bitmap(
        np.ascontiguousarray(image.data, dtype=np.float32),
        pixel_format=mi.Bitmap.PixelFormat.MultiChannel,
        channel_names=list(image.channels),
    )
    bitmap.write(str(path))
    return path


def read_exr(path: str | Path) -> SpectralImage:
    """Read an EXR back, preserving channel names and order."""
    import mitsuba as mi

    return _spectral_from_bitmap(mi.Bitmap(str(path)))


def read_exr_bytes(raw: bytes) -> SpectralImage:
    """Decode an EXR from bytes already in memory (so a caller can hash and decode the
    same bytes)."""
    import mitsuba as mi

    stream = mi.MemoryStream()
    stream.write(raw)
    stream.seek(0)
    return _spectral_from_bitmap(mi.Bitmap(stream))


def _spectral_from_bitmap(bitmap: Any) -> SpectralImage:
    names = [entry.name for entry in bitmap.struct_()]
    data = np.asarray(bitmap, dtype=np.float32)
    if data.ndim == 2:
        data = data[..., None]
    return SpectralImage(data=data, channels=tuple(names))
