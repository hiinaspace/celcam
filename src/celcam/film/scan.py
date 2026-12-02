"""Explicit spectral viewing and linear-sRGB endpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from celcam.film.illuminants import K75P_SPD, sampled
from celcam.spectral.cie import XYZ_TO_LINEAR_SRGB, cie_observer_and_illuminant
from celcam.spectral.quadrature import integrate_against, weighted_kernel

ViewingEndpoint = Literal["d65_scan", "k75p_projector", "custom"]

_LN10 = float(np.log(10.0))

_BRADFORD = np.array(
    [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
)


@dataclass(frozen=True)
class DisplayImage:
    xyz: np.ndarray
    linear_srgb: np.ndarray
    endpoint: ViewingEndpoint = "d65_scan"
    chromatically_adapted: bool = False

    @property
    def srgb(self) -> np.ndarray:
        """IEC 61966-2-1 encoding, without clipping or gamut mapping."""
        value = self.linear_srgb
        return np.where(
            value <= 0.0031308,
            12.92 * value,
            1.055 * np.sign(value) * np.abs(value) ** (1.0 / 2.4) - 0.055,
        )


def scan_spectral_density(
    spectral_density: np.ndarray,
    wavelengths_nm: np.ndarray,
    viewing_spd: np.ndarray | None = None,
    *,
    endpoint: Literal["d65_scan", "k75p_projector"] = "d65_scan",
    chromatic_adaptation: bool = False,
) -> DisplayImage:
    """View transmission density and return display-linear sRGB.

    This endpoint is deliberately simple and explicit: CIE 1931 2-degree
    observer, named D65 scanner or K75P projector light, illuminant-Y-normalized
    XYZ, linear sRGB matrix, no flare, sharpening, tone curve, gamut mapping, or
    clipping. Chromatic adaptation is off unless explicitly requested.
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=np.float64)
    density = np.asarray(spectral_density, dtype=np.float64)
    if density.shape[-1] != wavelengths_nm.size:
        raise ValueError("density's last axis must match wavelengths")
    xbar, ybar, zbar, d65 = cie_observer_and_illuminant(wavelengths_nm)
    if viewing_spd is not None and endpoint != "d65_scan":
        raise ValueError(
            "custom viewing_spd and a named non-D65 endpoint are mutually exclusive"
        )
    if viewing_spd is not None:
        illuminant = np.asarray(viewing_spd, dtype=np.float64)
        result_endpoint: ViewingEndpoint = "custom"
    elif endpoint == "k75p_projector":
        illuminant = sampled(K75P_SPD, wavelengths_nm)
        result_endpoint = endpoint
    else:
        illuminant = d65
        result_endpoint = endpoint
    if (
        illuminant.shape != wavelengths_nm.shape
        or np.any(illuminant < 0)
        or not np.all(np.isfinite(illuminant))
    ):
        raise ValueError("viewing SPD must be a finite nonnegative wavelength vector")
    leading_axes = tuple(range(density.ndim - 1))
    valid = np.all(np.isfinite(density), axis=leading_axes) & np.isfinite(illuminant)
    if np.count_nonzero(valid) < 2:
        raise ValueError("density needs at least two jointly valid spectral samples")
    observer = np.stack((xbar, ybar, zbar), axis=-1)
    # The illuminant and the trapezoid weights are both per-wavelength scalars, so
    # they fold into the observer once instead of scaling a (..., N) field and then
    # a (..., N, 3) broadcast of it. Same integral, no large temporary; see
    # celcam.spectral.quadrature for the measurement.
    kernel = weighted_kernel(
        illuminant[valid][:, None] * observer[valid], wavelengths_nm[valid]
    )
    # Same two avoided copies as the printer: select only when something is
    # actually invalid, and take the exponential rather than the general power.
    selected = density if bool(np.all(valid)) else density[..., valid]
    xyz = integrate_against(np.exp(-selected * _LN10), kernel)
    norm = np.trapezoid(illuminant[valid] * ybar[valid], wavelengths_nm[valid])
    if norm <= 0:
        raise ValueError("viewing SPD has no visible luminance")
    xyz /= norm
    if chromatic_adaptation:
        source_white = np.array(
            [
                np.trapezoid(illuminant[valid] * observer[valid, index], wavelengths_nm[valid])
                / norm
                for index in range(3)
            ]
        )
        d65_norm = np.trapezoid(d65[valid] * ybar[valid], wavelengths_nm[valid])
        target_white = np.array(
            [
                np.trapezoid(d65[valid] * observer[valid, index], wavelengths_nm[valid])
                / d65_norm
                for index in range(3)
            ]
        )
        source_cone = _BRADFORD @ source_white
        target_cone = _BRADFORD @ target_white
        adaptation = np.linalg.inv(_BRADFORD) @ np.diag(target_cone / source_cone) @ _BRADFORD
        xyz = np.einsum("ij,...j->...i", adaptation, xyz)
    rgb = np.einsum("ij,...j->...i", XYZ_TO_LINEAR_SRGB, xyz)
    return DisplayImage(
        xyz=xyz,
        linear_srgb=rgb,
        endpoint=result_endpoint,
        chromatically_adapted=chromatic_adaptation,
    )
