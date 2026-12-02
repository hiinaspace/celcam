"""Typed access to the calibrated Kodak VISION3 500T profile.

The bundled JSON is an unmodified spektrafilm profile by Andrea Volpato,
licensed CC BY-SA 4.0. Its metadata, full license, and original numeric precision
are retained under ``celcam/data``. This module is project code (GPL); the profile
remains a separately licensed calibration payload.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import numpy as np

from celcam.scene.spec import BandSpec
from celcam.spectral.quadrature import integrate_against, weighted_kernel

CHANNELS = ("red", "green", "blue")
EXPOSURE_QUADRATURE = "trapezoid_over_wavelength_nm"


@dataclass(frozen=True)
class FilmStock:
    """Measured/digitised inputs needed by the negative forward model."""

    identifier: str
    name: str
    wavelengths_nm: np.ndarray
    log_sensitivity: np.ndarray
    log_exposure: np.ndarray
    density_curves: np.ndarray
    channel_density: np.ndarray
    base_density: np.ndarray
    midscale_neutral_density: np.ndarray
    density_curves_layers: np.ndarray
    profile_version: str
    source_commit: str
    stage: str
    reference_illuminant: str
    viewing_illuminant: str
    densitometer: str
    log_sensitivity_density_over_min: float

    def __post_init__(self) -> None:
        n = self.wavelengths_nm.size
        expected = {
            "log_sensitivity": (n, 3),
            "channel_density": (n, 3),
            "base_density": (n,),
            "midscale_neutral_density": (n,),
            "density_curves": (self.log_exposure.size, 3),
            "density_curves_layers": (self.log_exposure.size, 3, 3),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                actual = getattr(self, name).shape
                raise ValueError(f"{name} has shape {actual}, expected {shape}")
        if np.any(np.diff(self.wavelengths_nm) <= 0) or np.any(np.diff(self.log_exposure) <= 0):
            raise ValueError("profile axes must be strictly increasing")

    @property
    def sensitivity(self) -> np.ndarray:
        """Linear layer sensitivity, with no per-channel normalisation."""
        return np.nan_to_num(10.0**self.log_sensitivity)

    def bands(self) -> list[BandSpec]:
        """Renderer bands whose pixels are the three layer exposures."""
        return [
            BandSpec(
                name=f"film_{channel}",
                wavelengths=self.wavelengths_nm.tolist(),
                values=self.sensitivity[:, index].tolist(),
            )
            for index, channel in enumerate(CHANNELS)
        ]

    def exposure_kernel(
        self, wavelengths_nm: np.ndarray, scale: np.ndarray | None = None
    ) -> np.ndarray:
        """The ``(N, 3)`` trapezoid-weighted sensitivity kernel for a grid.

        ``scale`` folds any additional per-wavelength factor -- a printer SPD, a
        viewing illuminant -- into the kernel rather than into the spectral field.
        Scaling the field costs a full ``(..., N)`` temporary per call, 127 MiB at
        512x384x81; scaling the kernel costs 81x3 floats once.
        """
        wavelengths_nm = np.asarray(wavelengths_nm, dtype=np.float64)
        response = np.stack(
            [
                np.interp(
                    wavelengths_nm,
                    self.wavelengths_nm,
                    self.sensitivity[:, channel],
                    left=0,
                    right=0,
                )
                for channel in range(3)
            ],
            axis=-1,
        )
        if scale is not None:
            response = response * np.asarray(scale, dtype=np.float64)[:, None]
        return weighted_kernel(response, wavelengths_nm)

    def expose_spectrum(
        self, wavelengths_nm: np.ndarray, spectral_exposure: np.ndarray
    ) -> np.ndarray:
        """Integrate spectral exposure against all three measured sensitivities.

        ``spectral_exposure`` may have any leading dimensions; its last axis must
        match ``wavelengths_nm``. Values are spectral radiant exposure in
        J m^-2 nm^-1, making the result J m^-2 up to the profile's published
        relative sensitivity scale.
        """
        wavelengths_nm = np.asarray(wavelengths_nm, dtype=np.float64)
        spectral_exposure = np.asarray(spectral_exposure, dtype=np.float64)
        if wavelengths_nm.ndim != 1 or spectral_exposure.shape[-1] != wavelengths_nm.size:
            raise ValueError("spectral exposure's last axis must match a 1-D wavelength axis")
        if np.any(np.diff(wavelengths_nm) <= 0):
            raise ValueError("wavelengths_nm must be strictly increasing")
        # Trapezoid, exactly as EXPOSURE_QUADRATURE declares, but contracted
        # rather than broadcast: the obvious form allocates a (..., N, 3)
        # temporary, 364 MiB at 512x384x81, and costs 350 ms against 12 ms for
        # the identical matrix product. See celcam.spectral.quadrature.
        return integrate_against(spectral_exposure, self.exposure_kernel(wavelengths_nm))


def _array(data: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(data[key], dtype=np.float64)


def _load_profile(filename: str) -> FilmStock:
    resource = files("celcam").joinpath(f"data/profiles/{filename}.json")
    payload = json.loads(resource.read_text(encoding="utf-8"))
    info, data, metadata = payload["info"], payload["data"], payload["metadata"]
    return FilmStock(
        identifier=info["stock"],
        name=info["name"],
        wavelengths_nm=_array(data, "wavelengths"),
        log_sensitivity=_array(data, "log_sensitivity"),
        log_exposure=_array(data, "log_exposure"),
        density_curves=_array(data, "density_curves"),
        channel_density=_array(data, "channel_density"),
        base_density=_array(data, "base_density"),
        midscale_neutral_density=_array(data, "midscale_neutral_density"),
        density_curves_layers=_array(data, "density_curves_layers"),
        profile_version=metadata["version"],
        source_commit="3bb2c2d2801ff68b92019cf1dbcbb133d60832bc",
        stage=info["stage"],
        reference_illuminant=info["reference_illuminant"],
        viewing_illuminant=info["viewing_illuminant"],
        densitometer=info["densitometer"],
        log_sensitivity_density_over_min=float(info["log_sensitivity_density_over_min"]),
    )


def load_vision3_500t() -> FilmStock:
    """Load the bundled, unmodified spektrafilm 0.3.2 negative profile."""
    return _load_profile("kodak_vision3_500t")


def load_kodak_2383() -> FilmStock:
    """Load the bundled, unmodified spektrafilm 0.3.2 print-film profile."""
    return _load_profile("kodak_2383")
