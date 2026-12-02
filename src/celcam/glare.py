"""Current-Blender Ghost glare and explicit horizontal-streak controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from celcam.bloom import _bilinear, _gaussian_blur


@dataclass(frozen=True)
class GlareResult:
    glare: np.ndarray
    composite: np.ndarray


def _scaled_zero(image: np.ndarray, scale: float) -> np.ndarray:
    height, width = image.shape[:2]
    yy, xx = np.indices((height, width), dtype=np.float64)
    u = (xx + 0.5) / width
    v = (yy + 0.5) / height
    source_u = (u - 0.5) * scale + 0.5
    source_v = (v - 0.5) * scale + 0.5
    inside = (source_u >= 0) & (source_u <= 1) & (source_v >= 0) & (source_v <= 1)
    sampled = _bilinear(image, source_v * height - 0.5, source_u * width - 0.5)
    return sampled * inside[..., None]


def blender_ghost_glare(
    image: np.ndarray,
    *,
    threshold: float = 1.0,
    iterations: int = 3,
    color_modulation: float = 0.25,
) -> GlareResult:
    """Port current Blender compositor Ghost geometry at high quality.

    The highlight extractor uses the unsmoothed threshold boundary. Blender's
    adaptive HSV smoothing is intentionally omitted and recorded by callers;
    the ghost blur/scaling, attenuation, iteration and color modulators follow
    ``node_composite_glare.cc`` at the checked local source revision.
    """
    if not 2 <= iterations <= 5:
        raise ValueError("Blender Ghost iterations must be in [2, 5]")
    source = np.maximum(np.asarray(image, dtype=np.float64), 0.0)
    brightness = np.max(source, axis=-1)
    highlights = (
        source
        * (np.maximum(brightness - threshold, 0.0) / np.maximum(brightness, 1e-30))[..., None]
    )
    small = _gaussian_blur(highlights, 16.0)
    big = _gaussian_blur(highlights, 32.0)
    height, width = source.shape[:2]
    yy, xx = np.indices((height, width), dtype=np.float64)
    distance = np.hypot((xx + 0.5) / width - 0.5, (yy + 0.5) / height - 0.5) * 2.0
    base = _scaled_zero(small, 2.13) * np.maximum(0.0, 1.0 - distance * 2.13)[..., None]
    base += _scaled_zero(big, -0.97) * np.maximum(0.0, 1.0 - distance * 0.97)[..., None]
    modulation = 1.0 - color_modulation
    modulators = np.array(
        [
            [1, 1, 1],
            [1, modulation, modulation],
            [modulation, modulation, 1],
            [modulation, 1, modulation],
        ],
        dtype=np.float64,
    )
    accumulated = np.zeros_like(source)
    input_ghost = base
    for iteration in range(1, iterations):
        offset = 0.5 if iterations % 2 else 0.0
        iteration_sum = np.zeros_like(source)
        for index in range(4):
            progression = (iteration * 4 + index + offset) / (iterations * 4)
            scale = 2.1 * (1.0 - progression)
            if index % 2:
                scale = -0.99 / scale
            attenuator = np.maximum(0.0, 1.0 - distance * abs(scale)) / 4.0
            iteration_sum += (
                _scaled_zero(input_ghost, scale) * attenuator[..., None] * modulators[index]
            )
        accumulated += iteration_sum
        input_ghost = accumulated.copy()
    return GlareResult(accumulated, source + accumulated)


def horizontal_streak(
    image: np.ndarray, *, threshold: float = 1.0, radius: int = 64, intensity: float = 0.2
) -> GlareResult:
    """Explicit symmetric horizontal convolution; an artistic control, not optics."""
    source = np.maximum(np.asarray(image, dtype=np.float64), 0.0)
    brightness = np.max(source, axis=-1)
    highlights = (
        source
        * (np.maximum(brightness - threshold, 0.0) / np.maximum(brightness, 1e-30))[..., None]
    )
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-np.abs(axis) / max(radius / 5.0, 1.0))
    kernel[radius] = 0.0
    kernel /= np.sum(kernel)
    glare = np.apply_along_axis(
        lambda row: np.convolve(np.pad(row, radius), kernel, mode="valid"), 1, highlights
    )
    glare *= intensity
    return GlareResult(glare, source + glare)
