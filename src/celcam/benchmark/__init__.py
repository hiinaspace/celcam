"""Integrated, human-readable camera-department benchmarks."""

from celcam.benchmark.aperture_diffraction import run_aperture_diffraction
from celcam.benchmark.backlit_matte_sequence import run_backlit_matte_sequence
from celcam.benchmark.backlit_matte_sweep import run_backlit_matte_sweep
from celcam.benchmark.calibration_audit import run_calibration_audit
from celcam.benchmark.dangerous_light import run_dangerous_light
from celcam.benchmark.dangerous_light_still import run_dangerous_light_still
from celcam.benchmark.flare_controls import run_flare_controls
from celcam.benchmark.ghost_ranking import run_ghost_ranking
from celcam.benchmark.highlight_optics import run_highlight_optics
from celcam.benchmark.masked_ocean_shimmer import run_masked_ocean_shimmer
from celcam.benchmark.ocean_shimmer_shot import run_ocean_shimmer_shot
from celcam.benchmark.ordinary_rostrum import (
    build_chart,
    build_synthetic_cel,
    run_ordinary_rostrum,
    validate_binary_mask,
)
from celcam.benchmark.paint_surface_envelope import run_paint_surface_envelope
from celcam.benchmark.petal_effects import run_petal_effects
from celcam.benchmark.rostrum import build_target, run_rostrum
from celcam.benchmark.rostrum_envelope import run_rostrum_envelope
from celcam.benchmark.selected_shimmer_motion import run_selected_shimmer_motion
from celcam.benchmark.shimmer_composite import run_shimmer_composite
from celcam.benchmark.shimmer_density import run_shimmer_density
from celcam.benchmark.shimmer_mixtures import run_shimmer_mixtures
from celcam.benchmark.shimmer_source_geometry import run_shimmer_source_geometry
from celcam.benchmark.static_shimmer import run_static_shimmer
from celcam.benchmark.temporal_ocean_shimmer import run_temporal_ocean_shimmer
from celcam.benchmark.water_shimmer import run_water_shimmer

__all__ = [
    "build_chart",
    "build_synthetic_cel",
    "build_target",
    "run_aperture_diffraction",
    "run_backlit_matte_sequence",
    "run_backlit_matte_sweep",
    "run_calibration_audit",
    "run_dangerous_light",
    "run_dangerous_light_still",
    "run_flare_controls",
    "run_ghost_ranking",
    "run_highlight_optics",
    "run_masked_ocean_shimmer",
    "run_ocean_shimmer_shot",
    "run_ordinary_rostrum",
    "run_paint_surface_envelope",
    "run_petal_effects",
    "run_rostrum",
    "run_rostrum_envelope",
    "run_selected_shimmer_motion",
    "run_shimmer_composite",
    "run_shimmer_density",
    "run_shimmer_mixtures",
    "run_shimmer_source_geometry",
    "run_static_shimmer",
    "run_temporal_ocean_shimmer",
    "run_water_shimmer",
    "validate_binary_mask",
]
