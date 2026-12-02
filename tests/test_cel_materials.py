from __future__ import annotations

import numpy as np
import pytest

from celcam.materials import (
    CelCarrier,
    PaintSurfaceProxy,
    SpectralPaint,
    fit_absorption_from_transmittance,
    late_cel_era_carrier_prior,
)
from celcam.spectral.transmission import SpectralAbsorption


def test_fit_absorption_round_trips_total_sheet_transmission() -> None:
    wavelengths = np.array([400.0, 500.0, 600.0, 700.0])
    measured = np.array([0.82, 0.86, 0.89, 0.90])
    absorption = fit_absorption_from_transmittance(
        wavelengths, measured, thickness_m=125e-6, eta=1.475, name="measured"
    )
    carrier = CelCarrier(125e-6, 1.475, absorption, 0.0, "test", "test")
    _, reconstructed = carrier.normal_response(wavelengths)
    np.testing.assert_allclose(reconstructed, measured, rtol=2e-15)


def test_transmission_above_lossless_fresnel_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="lossless slab limit"):
        fit_absorption_from_transmittance(
            np.array([500.0, 600.0]),
            np.array([0.99, 0.99]),
            thickness_m=125e-6,
            eta=1.475,
            name="impossible",
        )


def test_late_cel_era_prior_is_explicitly_a_proxy() -> None:
    carrier = late_cel_era_carrier_prior()
    assert carrier.thickness_m == 125e-6
    assert carrier.eta == 1.475
    assert "not measured" in carrier.uncertainty
    _, transmission = carrier.normal_response(np.array([450.0, 650.0]))
    np.testing.assert_allclose(transmission, 0.885, rtol=2e-15)
    assert carrier.bsdf_dict()["type"] == "thindielectric"


def test_nonzero_roughness_is_recorded_but_not_silently_misrendered() -> None:
    absorption = SpectralAbsorption(np.array([400.0, 700.0]), np.array([1.0, 1.0]), "test")
    carrier = CelCarrier(125e-6, 1.475, absorption, 0.01, "test", "test")
    with pytest.raises(NotImplementedError, match="paired-interface"):
        carrier.bsdf_dict()


def test_paint_surface_proxy_keeps_diffuse_input_and_names_coating() -> None:
    texture = {"type": "rgb", "value": [0.2, 0.3, 0.4]}
    diffuse = PaintSurfaceProxy("baseline", "lambertian").bsdf_dict(texture)
    smooth = PaintSurfaceProxy("smooth", "smooth_coated").bsdf_dict(texture)
    rough = PaintSurfaceProxy("rough", "rough_coated", roughness_alpha=0.1).bsdf_dict(texture)
    assert diffuse == {"type": "diffuse", "reflectance": texture}
    assert smooth["type"] == "plastic" and smooth["diffuse_reflectance"] is texture
    assert rough["type"] == "roughplastic" and rough["alpha"] == 0.1


def test_paint_surface_proxy_rejects_mislabeled_roughness() -> None:
    with pytest.raises(ValueError, match="only rough_coated"):
        PaintSurfaceProxy("bad", "lambertian", roughness_alpha=0.1)
    with pytest.raises(ValueError, match="requires positive"):
        PaintSurfaceProxy("bad", "rough_coated")


def test_paint_requires_energy_bounded_measured_spectra() -> None:
    wavelengths = np.array([400.0, 550.0, 700.0])
    paint = SpectralPaint(
        "sample",
        wavelengths,
        np.array([0.1, 0.3, 0.5]),
        np.array([0.02, 0.01, 0.0]),
        "spectrophotometer sample",
        "instrument repeatability 0.5%",
    )
    assert paint.opaque_bsdf_dict()["type"] == "diffuse"
    with pytest.raises(ValueError, match=r"R \+ T"):
        SpectralPaint(
            "impossible",
            wavelengths,
            np.array([0.8, 0.8, 0.8]),
            np.array([0.3, 0.3, 0.3]),
            "test",
            "test",
        )
