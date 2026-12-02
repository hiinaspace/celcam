"""Scalar aperture-diffraction numeric tests."""

import numpy as np
import pytest

from celcam.optics.diffraction import (
    bin_psf_to_pitch,
    focal_sample_pitch_um,
    fraunhofer_psf,
    regular_pupil,
)


def test_pupils_are_centered_and_polygon_has_less_area() -> None:
    circle = regular_pupil(129)
    hexagon = regular_pupil(129, 6)
    assert np.array_equal(circle, np.flip(circle, axis=(0, 1)))
    assert np.array_equal(hexagon, np.flip(hexagon, axis=(0, 1)))
    assert 0 < np.sum(hexagon) < np.sum(circle)


@pytest.mark.parametrize("blades", [0, 4, 6, 8])
def test_fraunhofer_psf_has_unit_energy_and_symmetry(blades: int) -> None:
    psf = fraunhofer_psf(regular_pupil(65, blades), padding=5)
    assert np.sum(psf) == pytest.approx(1.0, abs=5e-15)
    assert np.max(np.abs(psf - np.flip(psf, axis=(0, 1)))) < 1e-12


def test_physical_pitch_scales_with_wavelength_and_f_number() -> None:
    base = focal_sample_pitch_um(550.0, 2.0, 7)
    assert focal_sample_pitch_um(650.0, 2.0, 7) / base == pytest.approx(650 / 550)
    assert focal_sample_pitch_um(550.0, 4.0, 7) / base == pytest.approx(2.0)


def test_detector_binning_conserves_cropped_energy() -> None:
    psf = fraunhofer_psf(regular_pupil(65, 6), padding=5)
    binned, captured = bin_psf_to_pitch(psf, 0.2, 10.0)
    assert np.sum(binned) == pytest.approx(captured, abs=5e-15)
    assert 0.98 < captured <= 1.0
    assert binned[binned.shape[0] // 2, binned.shape[1] // 2] > 0.8
