"""Fast p1-05 tests for independent blackbody functions and scene builders."""

from __future__ import annotations

import numpy as np
import pytest

from celcam.scene.lighting import blackbody_area_light, blackbody_backlight
from celcam.spectral.illuminants import (
    clamped_planck_radiance,
    integrate_planck_band,
    planck_radiance,
    wien_peak_nm,
)


def test_planck_regression_spot_values() -> None:
    """Keep two pinned source values stable; f34 supplies the independent check."""

    # These constants are copied from Mitsuba's pinned blackbody source as a
    # cheap local regression guard. This is not the fixture's oracle: f34 uses
    # the independent Planck equation and a rendered area emitter.
    assert planck_radiance(456.0, 5000.0) == pytest.approx(10997.9, rel=2e-5)
    assert planck_radiance(700.0, 5000.0) == pytest.approx(11812.0, rel=2e-5)


def test_planck_vectorises_and_wien_peak_is_in_nm() -> None:
    wavelengths = np.array([450.0, 550.0, 650.0])
    values = planck_radiance(wavelengths, 2856.0)
    assert values.shape == wavelengths.shape
    assert np.all(values > 0.0)
    assert wien_peak_nm(2856.0) == pytest.approx(1014.62, rel=1e-4)


def test_narrow_blackbody_range_truncates_band_integral() -> None:
    full = integrate_planck_band(3200.0, 450.0, 750.0)
    narrow = integrate_planck_band(
        3200.0, 450.0, 750.0, wavelength_min_nm=500.0, wavelength_max_nm=700.0
    )
    explicit = integrate_planck_band(3200.0, 500.0, 700.0)
    assert 0.0 < narrow < full
    assert narrow == pytest.approx(explicit, rel=1e-12)
    assert clamped_planck_radiance(450.0, 3200.0, wavelength_min_nm=500.0) == 0.0


def test_area_and_backlight_builders_preserve_absolute_spectrum() -> None:
    from celcam.determinism import configure

    configure()
    area = blackbody_area_light(2856.0, wavelength_min_nm=500.0, wavelength_max_nm=700.0)
    assert area == {
        "type": "area",
        "radiance": {
            "type": "blackbody",
            "temperature": 2856.0,
            "wavelength_min": 500.0,
            "wavelength_max": 700.0,
        },
    }
    backlight = blackbody_backlight(3200.0, position_m=(0.0, 0.0, -2.0), width_m=4.0)
    assert backlight["type"] == "rectangle"
    assert backlight["emitter"]["radiance"]["temperature"] == 3200.0
    assert np.asarray(backlight["to_world"].matrix)[0, 0] == pytest.approx(2.0)


@pytest.mark.parametrize("temperature", [0.0, -1.0])
def test_rejects_nonpositive_temperature(temperature: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        planck_radiance(550.0, temperature)
