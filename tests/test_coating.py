import numpy as np

from celcam.optics.coating import SingleLayerCoating, uncoated_normal_reflectance


def test_quarter_wave_coating_has_closed_form_design_minimum() -> None:
    coating = SingleLayerCoating(film_index=np.sqrt(1.52), design_wavelength_nm=550.0)
    measured = coating.reflectance(550.0, 1.52)
    np.testing.assert_allclose(measured, 0.0, atol=1e-30)
    assert coating.reflectance(450.0, 1.52) > measured
    assert coating.reflectance(650.0, 1.52) > measured


def test_coating_reduces_ordinary_crown_reflection() -> None:
    coating = SingleLayerCoating()
    assert coating.reflectance(550.0, 1.52) < uncoated_normal_reflectance(1.0, 1.52)
