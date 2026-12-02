"""Linear-light artistic bloom comparators for calibration studies.

The Eevee path ports the equations from Blender commit ``1449ae042ef``
(``effect_bloom_frag.glsl`` and ``eevee_bloom.c``).  The original shader was
written by Keijiro Takahashi for Kino/Bloom v2 (MIT) and integrated into
Blender by Clement Foucault.  This project is GPL-3.0-or-later; the attribution
is retained here because this is deliberately a source-faithful comparator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_BLOOM_STEP = 16


@dataclass(frozen=True)
class BloomSettings:
    threshold: float = 0.8
    knee: float = 0.5
    radius: float = 6.5
    intensity: float = 0.05
    clamp: float = 0.0


@dataclass(frozen=True)
class BloomResult:
    bloom: np.ndarray
    composite: np.ndarray
    iterations: int
    sample_scale: float


def bloom_iteration_count(height: int, width: int, radius: float) -> tuple[int, float]:
    """Return legacy Eevee's integer pyramid depth and fractional sample scale."""
    max_iter = radius - 8.0 + np.log2(min(height, width))
    integer = int(max_iter)  # C truncates toward zero.
    return max(1, min(integer, MAX_BLOOM_STEP)), float(0.5 + max_iter - integer)


def bright_pass(
    image: np.ndarray, threshold: float, knee: float, clamp: float = 0.0
) -> np.ndarray:
    """Legacy Eevee maximum-RGB soft-knee bright extraction equation."""
    source = np.clip(np.nan_to_num(image, nan=0.0, posinf=1e20, neginf=0.0), 0.0, 1e20)
    brightness = np.max(source, axis=-1)
    rq = np.clip(brightness - (threshold - knee), 0.0, 2.0 * knee)
    rq = (0.25 / max(1e-5, knee)) * rq * rq
    response = np.maximum(rq, brightness - threshold) / np.maximum(1e-5, brightness)
    result = source * response[..., None]
    if clamp > 0:
        result_brightness = np.maximum(1e-5, np.max(result, axis=-1))
        result *= (1.0 - np.maximum(0.0, result_brightness - clamp) / result_brightness)[
            ..., None
        ]
    return result


def _bilinear(image: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    y = np.clip(y, 0.0, h - 1.0)
    x = np.clip(x, 0.0, w - 1.0)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (y - y0)[..., None], (x - x0)[..., None]
    return (
        image[y0, x0] * (1 - fy) * (1 - fx)
        + image[y1, x0] * fy * (1 - fx)
        + image[y0, x1] * (1 - fy) * fx
        + image[y1, x1] * fy * fx
    )


def _sample_grid(source: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    # Normalized output pixel centers mapped to the source texture.
    y = (np.arange(height) + 0.5) * source.shape[0] / height - 0.5
    x = (np.arange(width) + 0.5) * source.shape[1] / width - 0.5
    return np.meshgrid(y, x, indexing="ij")


def downsample(source: np.ndarray, *, high_quality: bool) -> np.ndarray:
    """Port the four-corner legacy downsample, including first-pass Karis weights."""
    height, width = max(2, source.shape[0] // 2), max(2, source.shape[1] // 2)
    y, x = _sample_grid(source, height, width)
    samples = np.stack(
        [_bilinear(source, y + dy, x + dx) for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
    )
    if not high_quality:
        return np.mean(samples, axis=0)
    weights = 1.0 / (np.max(samples, axis=-1) + 1.0)
    return np.sum(samples * weights[..., None], axis=0) / np.sum(weights, axis=0)[..., None]


def upsample_tent(
    source: np.ndarray, shape: tuple[int, int], sample_scale: float
) -> np.ndarray:
    """Port the legacy high-quality 9-tap 1/2/1 tent upsampler."""
    y, x = _sample_grid(source, *shape)
    result = np.zeros((*shape, 3), dtype=np.float64)
    for dy, dx, weight in (
        (-1, -1, 1),
        (-1, 0, 2),
        (-1, 1, 1),
        (0, -1, 2),
        (0, 0, 4),
        (0, 1, 2),
        (1, -1, 1),
        (1, 0, 2),
        (1, 1, 1),
    ):
        result += weight * _bilinear(source, y + dy * sample_scale, x + dx * sample_scale)
    return result / 16.0


def eevee_bloom(image: np.ndarray, settings: BloomSettings = BloomSettings()) -> BloomResult:
    """Apply pinned legacy Eevee bloom to an unclipped linear RGB image."""
    iterations, sample_scale = bloom_iteration_count(
        int(image.shape[0]), int(image.shape[1]), settings.radius
    )
    levels = [
        downsample(
            bright_pass(image, settings.threshold, settings.knee, settings.clamp),
            high_quality=True,
        )
    ]
    for _ in range(1, iterations):
        levels.append(downsample(levels[-1], high_quality=False))
    accumulated = levels[-1]
    for base in reversed(levels[:-1]):
        accumulated = base + upsample_tent(accumulated, base.shape[:2], sample_scale)
    bloom = upsample_tent(accumulated, image.shape[:2], sample_scale) * settings.intensity
    return BloomResult(
        bloom=bloom, composite=image + bloom, iterations=iterations, sample_scale=sample_scale
    )


def _gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(4.0 * sigma)))
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (axis / sigma) ** 2)
    kernel /= np.sum(kernel)
    out = image.astype(np.float64, copy=True)
    for dimension in (0, 1):
        out = np.apply_along_axis(
            lambda row: np.convolve(np.pad(row, radius, mode="edge"), kernel, mode="valid"),
            dimension,
            out,
        )
    return out


def gaussian_bloom(
    image: np.ndarray, settings: BloomSettings = BloomSettings(), *, sigma: float = 8.0
) -> BloomResult:
    """Threshold-matched single-Gaussian control, deliberately not a Blender port."""
    extracted = bright_pass(image, settings.threshold, settings.knee, settings.clamp)
    bloom = _gaussian_blur(extracted, sigma) * settings.intensity
    return BloomResult(bloom=bloom, composite=image + bloom, iterations=1, sample_scale=sigma)
