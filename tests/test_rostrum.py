"""Phase 7 target structure and evidence-policy tests."""

from __future__ import annotations

import numpy as np

from celcam.benchmark.rostrum import HEIGHT, WIDTH, build_target


def test_rostrum_target_is_deterministic_and_bounded() -> None:
    first = build_target()
    second = build_target()
    assert first.shape == (HEIGHT, WIDTH, 3)
    assert np.array_equal(first, second)
    assert np.min(first) >= 0.0
    assert np.max(first) <= 1.0


def test_rostrum_target_contains_declared_instruments() -> None:
    target = build_target()
    patch_w = WIDTH // 12
    neutral = [
        np.mean(target[4 : HEIGHT // 4, 4 + i * patch_w : 4 + (i + 1) * patch_w])
        for i in range(6)
    ]
    assert np.all(np.diff(neutral) > 0)

    line_region = target[HEIGHT // 3 : HEIGHT // 2, 4 : WIDTH // 2 - 4, 0]
    assert np.min(line_region) == 0.02
    assert np.max(line_region) == 0.95

    matte = target[HEIGHT * 3 // 5 : HEIGHT - 5, WIDTH * 5 // 8 : WIDTH - 5]
    assert np.count_nonzero(np.all(matte == 1.0, axis=-1)) >= 10
    assert np.count_nonzero(np.all(matte == 0.0, axis=-1)) > matte.shape[0]

    overlap = target[
        HEIGHT * 3 // 5 + 6 : HEIGHT * 4 // 5,
        WIDTH // 4 : WIDTH * 5 // 12,
    ]
    assert np.all(overlap == np.array([0.12, 0.08, 0.18]))


def test_rostrum_rejects_too_small_targets() -> None:
    import pytest

    with pytest.raises(ValueError, match="at least"):
        build_target(32, 32)
