from __future__ import annotations

import numpy as np

from celcam.film.gamut import (
    clip_stats,
    compress_chroma,
    gamut_report,
    srgb8,
)

Y = np.array([0.2126, 0.7152, 0.0722])


def test_compress_preserves_luminance_and_lands_in_gamut():
    rng = np.random.default_rng(0)
    rgb = rng.uniform(-0.2, 1.0, (500, 3))
    rgb[:, 1:] = np.abs(rgb[:, 1:])
    out = compress_chroma(rgb)
    y_in, y_out = rgb @ Y, out @ Y
    ok = y_in > 0
    assert np.allclose(y_in[ok], y_out[ok], atol=1e-12)
    assert out.min() >= -1e-12


def test_compress_leaves_in_gamut_pixels_untouched():
    rgb = np.array([[0.2, 0.5, 0.9], [0.0, 0.3, 1.0], [1.5, 0.2, 0.1]])
    assert np.array_equal(compress_chroma(rgb), rgb)


def test_compress_moves_toward_neutral_keeping_hue_line():
    rgb = np.array([[-0.05, 0.2, 0.4]])
    out = compress_chroma(rgb)[0]
    y = float(rgb[0] @ Y)
    t = y / (y - rgb[0].min())
    assert np.allclose(out, y + t * (rgb[0] - y))
    assert out[0] == 0.0 or abs(out[0]) < 1e-12


def test_clip_is_the_default_and_matches_a_plain_clamp():
    rgb = np.array([[[-0.05, 0.2, 0.4], [1.2, 0.5, 0.0]]])
    v = np.clip(rgb, 0, 1)
    enc = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    assert np.array_equal(srgb8(rgb), np.rint(enc * 255).astype(np.uint8))
    assert srgb8(rgb)[0, 0, 0] == 0
    assert srgb8(rgb, "compress")[0, 0, 0] == 0  # the mapped red is 0 too, others shifted
    assert srgb8(rgb, "compress")[0, 0, 1] != srgb8(rgb)[0, 0, 1]


def test_report_counts_clamped_fractions_per_channel():
    rgb = np.zeros((10, 10, 3))
    rgb[:5, :, 0] = -0.1
    rgb[:, :2, 2] = 2.0
    assert clip_stats(rgb)["low_below_0"]["R"] == 0.5
    assert clip_stats(rgb)["high_above_1"]["B"] == 0.2
    clip = gamut_report(rgb, "clip")
    assert clip["low_clip_within_bound"] is False
    assert gamut_report(rgb, "compress")["low_clip_within_bound"] is True
