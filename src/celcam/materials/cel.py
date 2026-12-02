"""Thin-sheet carrier and paint models for late cel-era Japanese animation.

The carrier renders as one analytic thin surface. Mitsuba's ``thindielectric``
handles the two Fresnel interfaces and their incoherent internal reflections;
its spectral transmission multiplier accounts for absorption. No ray traverses
a 125 micrometre volume, avoiding the float32 ray-epsilon failure documented in
``docs/tasks/DEFERRED.md`` while leaving scene lengths in metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from celcam.optics.fresnel import normal_incidence_reflectance
from celcam.spectral.transmission import (
    SpectralAbsorption,
    slab_round_trip_response,
)


def _spectral_dict(wavelengths_nm: np.ndarray, values: np.ndarray) -> dict[str, str]:
    return {
        "type": "irregular",
        "wavelengths": ", ".join(f"{value:.17g}" for value in wavelengths_nm),
        "values": ", ".join(f"{value:.17g}" for value in values),
    }


def fit_absorption_from_transmittance(
    wavelengths_nm: np.ndarray,
    total_transmittance: np.ndarray,
    *,
    thickness_m: float,
    eta: float,
    name: str,
) -> SpectralAbsorption:
    """Fit Beer-Lambert absorption after removing two-interface Fresnel loss.

    Input transmission must include the sheet's interfaces, as an ordinary
    spectrophotometer measurement in air does. The inversion uses the same
    incoherent multiple-reflection slab equation as the forward model.
    """
    wavelengths = np.asarray(wavelengths_nm, dtype=np.float64)
    measured = np.asarray(total_transmittance, dtype=np.float64)
    if wavelengths.ndim != 1 or measured.shape != wavelengths.shape:
        raise ValueError("wavelength and transmittance arrays must be matching vectors")
    if thickness_m <= 0 or eta <= 0:
        raise ValueError("thickness and eta must be positive")
    if np.any(np.diff(wavelengths) <= 0):
        raise ValueError("wavelengths must be strictly increasing")
    rho = normal_incidence_reflectance(eta)
    lossless = (1.0 - rho) / (1.0 + rho)
    if np.any(~np.isfinite(measured)) or np.any(measured <= 0) or np.any(measured > lossless):
        raise ValueError(
            f"measured transmission must be in (0, {lossless:.6g}], the lossless slab limit"
        )

    # T(t) is monotone on t in [0, 1]. Bisection is transparent and avoids a
    # fragile quadratic root at the nearly lossless endpoint.
    low = np.zeros_like(measured)
    high = np.ones_like(measured)
    for _ in range(60):
        one_pass = (low + high) * 0.5
        predicted = (1.0 - rho) ** 2 * one_pass / (1.0 - (rho * one_pass) ** 2)
        low = np.where(predicted < measured, one_pass, low)
        high = np.where(predicted >= measured, one_pass, high)
    sigma = -np.log((low + high) * 0.5) / thickness_m
    return SpectralAbsorption(wavelengths, sigma, name=name)


@dataclass(frozen=True)
class CelCarrier:
    """A plane-parallel transparent cel carrier with explicit provenance."""

    thickness_m: float
    eta: float
    absorption: SpectralAbsorption
    roughness_alpha: float
    provenance: str
    uncertainty: str

    def __post_init__(self) -> None:
        if self.thickness_m <= 0 or self.eta <= 1.0:
            raise ValueError("carrier thickness must be positive and eta must exceed air")
        if self.roughness_alpha < 0:
            raise ValueError("roughness_alpha must be nonnegative")

    def normal_response(self, wavelengths_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return slab_round_trip_response(
            self.eta, self.absorption, self.thickness_m, wavelengths_nm
        )

    def bsdf_dict(self) -> dict[str, object]:
        """Return the epsilon-safe analytic thin-sheet BSDF.

        Mitsuba's analytic plugin is ideally smooth. Nonzero roughness is kept
        in the calibrated data model but rejected here until a paired-interface
        rough transmission model is validated; silently pretending a single
        rough interface is a slab would be worse than a clear limitation.
        """
        if self.roughness_alpha != 0:
            raise NotImplementedError(
                "rendered carrier roughness needs a validated paired-interface model"
            )
        wavelengths = self.absorption.wavelengths_nm
        _, desired_t = self.normal_response(wavelengths)
        rho = normal_incidence_reflectance(self.eta)
        lossless_t = (1.0 - rho) / (1.0 + rho)
        modulation = desired_t / lossless_t
        return {
            "type": "thindielectric",
            "int_ior": self.eta,
            "ext_ior": 1.0,
            "specular_transmittance": _spectral_dict(wavelengths, modulation),
        }


@dataclass(frozen=True)
class SpectralPaint:
    """Measured/fitted paint curves, independent of RGB metamer reconstruction."""

    name: str
    wavelengths_nm: np.ndarray
    reflectance: np.ndarray
    transmittance: np.ndarray
    provenance: str
    uncertainty: str

    def __post_init__(self) -> None:
        shape = self.wavelengths_nm.shape
        if (
            self.wavelengths_nm.ndim != 1
            or self.reflectance.shape != shape
            or self.transmittance.shape != shape
        ):
            raise ValueError("paint spectra must be matching vectors")
        if np.any(np.diff(self.wavelengths_nm) <= 0):
            raise ValueError("paint wavelengths must be strictly increasing")
        if np.any(self.reflectance < 0) or np.any(self.transmittance < 0):
            raise ValueError("paint spectra must be nonnegative")
        if np.any(self.reflectance + self.transmittance > 1.0 + 1e-12):
            raise ValueError("paint violates R + T <= 1")

    def opaque_bsdf_dict(self) -> dict[str, object]:
        """Diffuse front-side appearance for paint measured as opaque."""
        return {
            "type": "diffuse",
            "reflectance": _spectral_dict(self.wavelengths_nm, self.reflectance),
        }


@dataclass(frozen=True)
class PaintSurfaceProxy:
    """Declared synthetic surface response above a diffuse paint spectrum.

    This brackets the omitted dielectric response of reverse-painted cels. It
    does not model paint thickness, pigment scattering, or the complete
    carrier/paint interface stack and must not be labeled measured acrylic.
    """

    name: str
    family: Literal["lambertian", "smooth_coated", "rough_coated"]
    eta: float = 1.475
    roughness_alpha: float = 0.0
    provenance: str = "synthetic sensitivity proxy"
    uncertainty: str = "not measured from animation paint or carrier/paint samples"

    def __post_init__(self) -> None:
        if not self.name or self.eta <= 1.0 or self.roughness_alpha < 0.0:
            raise ValueError("paint surface name, eta, and roughness must be valid")
        if self.family != "rough_coated" and self.roughness_alpha != 0.0:
            raise ValueError("only rough_coated accepts nonzero roughness_alpha")
        if self.family == "rough_coated" and self.roughness_alpha <= 0.0:
            raise ValueError("rough_coated requires positive roughness_alpha")

    def bsdf_dict(self, diffuse_reflectance: dict[str, object]) -> dict[str, object]:
        if self.family == "lambertian":
            return {"type": "diffuse", "reflectance": diffuse_reflectance}
        common: dict[str, object] = {
            "int_ior": self.eta,
            "ext_ior": 1.0,
            "diffuse_reflectance": diffuse_reflectance,
            "nonlinear": False,
        }
        if self.family == "smooth_coated":
            return {"type": "plastic", **common}
        return {
            "type": "roughplastic",
            **common,
            "distribution": "ggx",
            "alpha": self.roughness_alpha,
        }


def late_cel_era_carrier_prior() -> CelCarrier:
    """A transparent CTA proxy for 1980s–1990s Japanese production cels.

    Geometry (125 um) and chemistry are period-targeted. Optical numbers are a
    generic clear-CTA proxy, not a measurement of Fujitac animation stock:
    n=1.475 is the middle of a published 1.47–1.48 range and 88.5% is the middle
    of its reported 87–90% visible total-transmission range.
    """
    wavelengths = np.array([380.0, 780.0])
    absorption = fit_absorption_from_transmittance(
        wavelengths,
        np.array([0.885, 0.885]),
        thickness_m=125e-6,
        eta=1.475,
        name="generic_clear_cta_proxy",
    )
    return CelCarrier(
        thickness_m=125e-6,
        eta=1.475,
        absorption=absorption,
        roughness_alpha=0.0,
        provenance=(
            "late Japanese cels: cellulose triacetate/Fujitac, commonly 117 or 125 um; "
            "generic CTA optical proxy: n 1.47-1.48 and visible T 87-90%"
        ),
        uncertainty=(
            "not measured from animation stock; neutral spectrum and perfectly smooth "
            "surface are provisional until a surviving cel is measured"
        ),
    )
