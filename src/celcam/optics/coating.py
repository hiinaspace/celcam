"""Simplified wavelength-dependent single-layer anti-reflection coatings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SingleLayerCoating:
    """Normal-incidence lossless dielectric film on a substrate.

    The sensor uses this exact wavelength dependence as a scale on the full
    angle-dependent Fresnel reflectance. That is a documented approximation:
    spectral coating behavior is physical at normal incidence, while its angular
    shift is deferred until polarization/complex thin-film amplitudes are needed.
    """

    film_index: float = 1.38
    design_wavelength_nm: float = 550.0

    def __post_init__(self) -> None:
        if self.film_index <= 1.0 or self.design_wavelength_nm <= 0.0:
            raise ValueError("coating index must exceed air and wavelength must be positive")

    @property
    def thickness_nm(self) -> float:
        return self.design_wavelength_nm / (4.0 * self.film_index)

    def reflectance(self, wavelength_nm: Any, substrate_index: Any) -> Any:
        """Normal-incidence power reflectance of air / film / substrate."""
        r01 = (1.0 - self.film_index) / (1.0 + self.film_index)
        r12 = (self.film_index - substrate_index) / (self.film_index + substrate_index)
        phase = 4.0 * np.pi * self.film_index * self.thickness_nm / wavelength_nm
        # |(r01 + r12 exp(i phase)) / (1 + r01 r12 exp(i phase))|^2,
        # expanded into real arithmetic so the same form works in Dr.Jit.
        cosine = np.cos(phase)
        numerator = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * cosine
        denominator = 1.0 + (r01 * r12) ** 2 + 2.0 * r01 * r12 * cosine
        return numerator / denominator


def uncoated_normal_reflectance(n1: Any, n2: Any) -> Any:
    return ((n2 - n1) / (n2 + n1)) ** 2
