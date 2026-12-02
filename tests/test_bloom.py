"""Pinned legacy Eevee bloom equation tests."""

import numpy as np

from celcam.bloom import (
    BloomSettings,
    bloom_iteration_count,
    bright_pass,
    downsample,
    eevee_bloom,
    gaussian_bloom,
    upsample_tent,
)


def test_iteration_equation_matches_pinned_c_source() -> None:
    assert bloom_iteration_count(512, 512, 6.5) == (7, 1.0)
    assert bloom_iteration_count(64, 128, 6.5) == (4, 1.0)


def test_soft_knee_equation_matches_pinned_shader() -> None:
    image = np.array([[[0.4, 0.2, 0.1], [0.8, 0.4, 0.2], [1.8, 0.9, 0.2]]])
    result = bright_pass(image, threshold=0.8, knee=0.5)
    brightness = np.max(image, axis=-1)
    rq = np.clip(brightness - 0.3, 0, 1.0)
    rq = 0.5 * rq**2
    expected = image * (np.maximum(rq, brightness - 0.8) / brightness)[..., None]
    assert np.allclose(result, expected)


def test_downsample_constant_and_tent_kernel_preserve_constant() -> None:
    constant = np.full((16, 16, 3), [0.2, 0.7, 1.4])
    assert np.allclose(downsample(constant, high_quality=False), constant[0, 0])
    assert np.allclose(downsample(constant, high_quality=True), constant[0, 0])
    assert np.allclose(upsample_tent(constant, (31, 27), 0.5), constant[0, 0])


def test_comparators_share_source_and_expose_bloom_only() -> None:
    image = np.zeros((64, 64, 3))
    image[30:34, 30:34] = 4.0
    settings = BloomSettings()
    eevee = eevee_bloom(image, settings)
    gaussian = gaussian_bloom(image, settings)
    assert np.allclose(eevee.composite, image + eevee.bloom)
    assert np.allclose(gaussian.composite, image + gaussian.bloom)
    assert np.sum(eevee.bloom) > 0
    assert np.sum(gaussian.bloom) > 0
