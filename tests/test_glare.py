"""Current-Blender Ghost and horizontal-streak control tests."""

import numpy as np

from celcam.glare import blender_ghost_glare, horizontal_streak


def test_blender_ghosts_repeat_off_axis_source_toward_center() -> None:
    image = np.zeros((128, 128, 3), dtype=np.float64)
    image[30:34, 94:98] = 16.0
    result = blender_ghost_glare(image)
    assert np.sum(result.glare) > 0
    assert np.array_equal(result.composite, image + result.glare)
    assert np.count_nonzero(np.sum(result.glare, axis=-1) > 0.01 * np.max(result.glare)) > 16


def test_horizontal_streak_changes_x_but_not_y_support() -> None:
    image = np.zeros((65, 65, 3), dtype=np.float64)
    image[32, 32] = 8.0
    result = horizontal_streak(image, radius=16)
    support = np.sum(result.glare, axis=-1) > 0
    assert np.count_nonzero(support[32]) > 16
    assert np.count_nonzero(support[:32]) + np.count_nonzero(support[33:]) == 0
