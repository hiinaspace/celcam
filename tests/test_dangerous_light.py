"""Phase 8 procedural artwork and matte tests."""

from __future__ import annotations

import numpy as np

from celcam.benchmark.dangerous_light import HEIGHT, WIDTH, build_artwork, build_light_matte


def test_dangerous_light_inputs_are_deterministic_and_bounded() -> None:
    for builder in (build_artwork, build_light_matte):
        first, second = builder(), builder()
        assert first.shape == (HEIGHT, WIDTH, 3)
        assert np.array_equal(first, second)
        assert np.min(first) >= 0.0
        assert np.max(first) <= 1.0


def test_holdout_matte_has_isolated_colored_apertures() -> None:
    matte = build_light_matte()
    assert np.count_nonzero(matte) > 0
    assert np.count_nonzero(np.all(matte == 0.0, axis=-1)) > 0.9 * WIDTH * HEIGHT
    assert np.max(matte[..., 0]) == 1.0
    assert np.max(matte[..., 2]) == 1.0
    assert not np.array_equal(matte[..., 0], matte[..., 2])
    # The central authored aperture is circular in square source pixels.
    lit = np.sum(matte, axis=-1) > 1.0
    rows, columns = np.nonzero(lit & (np.indices(lit.shape)[0] < 105))
    central = (columns > 65) & (columns < 95) & (rows > 65) & (rows < 95)
    assert np.ptp(columns[central]) == np.ptp(rows[central])
