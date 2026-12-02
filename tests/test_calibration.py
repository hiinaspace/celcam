from __future__ import annotations

import numpy as np
import pytest

from celcam.calibration import (
    LUX_PER_FOOTCANDLE,
    effective_t_stop,
    kodak_ei500_f2_reference,
    trapezoid_to_uniform_sample_sum,
)


def test_kodak_operational_reference_keeps_scene_and_film_exposure_distinct() -> None:
    result = kodak_ei500_f2_reference()
    assert result.scene_illuminance_lux == pytest.approx(10.0 * LUX_PER_FOOTCANDLE)
    assert result.shutter_time_s == pytest.approx(1.0 / 48.0)
    assert result.scene_illumination_time_lux_s == pytest.approx(2.2424813368)
    assert result.card_luminance_cd_m2 == pytest.approx(
        0.18 * result.scene_illuminance_lux / np.pi
    )
    assert result.ideal_film_exposure_lux_s == pytest.approx(
        0.18 * result.scene_illumination_time_lux_s / 16.0
    )


def test_effective_t_stop_is_derived_from_measured_throughput() -> None:
    assert effective_t_stop(2.0, 1.0) == 2.0
    assert effective_t_stop(2.0, 0.64) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        effective_t_stop(2.0, 1.01)


def test_quadrature_helper_declares_endpoint_weights() -> None:
    samples = np.ones((81, 3))
    trapezoid, sample_sum = trapezoid_to_uniform_sample_sum(samples, 5.0)
    np.testing.assert_array_equal(trapezoid, [400.0, 400.0, 400.0])
    np.testing.assert_array_equal(sample_sum, [81.0, 81.0, 81.0])
    np.testing.assert_allclose(trapezoid / sample_sum, 400.0 / 81.0)
