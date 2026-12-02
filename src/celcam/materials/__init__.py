"""Calibrated or provenance-bearing scene material models."""

from celcam.materials.cel import (
    CelCarrier,
    PaintSurfaceProxy,
    SpectralPaint,
    fit_absorption_from_transmittance,
    late_cel_era_carrier_prior,
)

__all__ = [
    "CelCarrier",
    "PaintSurfaceProxy",
    "SpectralPaint",
    "fit_absorption_from_transmittance",
    "late_cel_era_carrier_prior",
]
