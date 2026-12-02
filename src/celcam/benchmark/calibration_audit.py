"""Bounded film/camera calibration audit probe (non-production).

This module intentionally uses a deterministic neutral ramp instead of changing
the Phase 13 camera constants.  It reports calibration comparisons and writes
shared-transform bracket panels so display normalization cannot hide exposure
differences.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from celcam.determinism import configure
from celcam.film import (
    EXPOSURE_QUADRATURE,
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    invert_profile_midscale_neutral,
    load_kodak_2383,
    load_vision3_500t,
    midscale_negative,
    scan_spectral_density,
)
from celcam.optics.film_format import LEGACY_10UM_PITCH
from celcam.scene.artwork import write_artwork_png


def _neutral_ramp(size: int = 96) -> np.ndarray:
    # Profile-coordinate equal-layer exposures, deliberately spanning both the
    # recovered bundled midscale (~-0.25 logH) and Phase 13's +0.5 target.
    values = np.logspace(-1.5, 1.0, 9)
    ramp = np.empty((size, size, 3), dtype=np.float64)
    width = size // values.size
    for index, value in enumerate(values):
        ramp[:, index * width : (index + 1) * width] = value
    ramp[:, 9 * width :] = values[-1]
    return ramp


def _json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    return value


def _density_metrics(array: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(array)
    values = array[finite]
    return {
        "mean": float(np.mean(values)) if values.size else float("nan"),
        "p01": float(np.percentile(values, 1)) if values.size else float("nan"),
        "p99": float(np.percentile(values, 99)) if values.size else float("nan"),
        "min": float(np.min(values)) if values.size else float("nan"),
        "max": float(np.max(values)) if values.size else float("nan"),
        "nonfinite_fraction": float(np.mean(~finite)),
    }


def _rgb_metrics(array: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(array)
    values = array[finite]
    return {
        "mean": float(np.mean(values)) if values.size else float("nan"),
        "p01": float(np.percentile(values, 1)) if values.size else float("nan"),
        "p99": float(np.percentile(values, 99)) if values.size else float("nan"),
        "nonfinite_fraction": float(np.mean(~finite)),
        "clipped_low_fraction": float(np.mean(array < 0.0)),
        "clipped_high_fraction": float(np.mean(array > 1.0)),
        "out_of_gamut_fraction": float(np.mean((array < 0.0) | (array > 1.0))),
    }


def _contact_sheet(directory: Path, panel_paths: list[str]) -> Path:
    """Write a compact SVG index with one shared-transform panel per cell."""
    cells = []
    for index, path in enumerate(panel_paths):
        x = (index % 3) * 220
        y = (index // 3) * 150
        label = Path(path).stem.replace("_shared", "")
        cells.append(
            f'<text x="{x + 8}" y="{y + 16}" font-size="12">{label}</text>'
            f'<image x="{x + 8}" y="{y + 22}" width="192" height="96" '
            f'href="{Path(path).name}"/>'
        )
    index = directory / "index.svg"
    index.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="660" height="310">'
        + "".join(cells)
        + "</svg>\n",
        encoding="utf-8",
    )
    return index


def run_calibration_audit(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Write the non-production calibration audit JSON and text report."""
    configure()
    directory = out_dir or Path("/tmp/celcam-calibration-audit")
    directory.mkdir(parents=True, exist_ok=True)
    negative_stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    profile_midscale = midscale_negative(negative_stock)
    neutral_inversion = invert_profile_midscale_neutral(negative_stock)
    developed_midscale = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(np.full((1, 1, 3), 10.0**0.5))
    logh_vs_profile = developed_midscale.spectral_density - profile_midscale.spectral_density
    finite_profile_delta = logh_vs_profile[np.isfinite(logh_vs_profile)]

    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    # Operational EI-500 reference math, deliberately separate from the
    # profile-coordinate exposure scale: 180-degree shutter at 24 fps is 1/48s.
    footcandles = 10.0
    lux = footcandles * 10.7639104167
    shutter_s = 1.0 / (2.0 * 24.0)
    modeled_f_number = 2.0
    operational_fc_s = footcandles * shutter_s
    operational_lux_s = lux * shutter_s

    profile_integrals = np.trapezoid(
        negative_stock.sensitivity, negative_stock.wavelengths_nm, axis=0
    )
    profile_normalization_gap = profile_integrals / np.mean(profile_integrals)

    ramp = _neutral_ramp()
    stop_labels = ("minus1", "nominal", "plus1")
    stop_deltas = (-1.0, 0.0, 1.0)
    stop_factors = tuple(2.0**delta for delta in stop_deltas)
    ramp_exposure = np.stack([ramp * factor for factor in stop_factors], axis=0)
    negative = [
        NegativePipeline(
            negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
        ).process_exposure(x)
        for x in ramp_exposure
    ]
    printed = [PrintPipeline(print_stock, timing.light).process(x) for x in negative]
    endpoints = {}
    for endpoint, adapted in (("k75p", True), ("d65", False)):
        arrays = [
            scan_spectral_density(
                item.spectral_density,
                item.wavelengths_nm,
                endpoint="k75p_projector" if endpoint == "k75p" else "d65_scan",
                chromatic_adaptation=adapted,
            ).linear_srgb
            for item in printed
        ]
        endpoints[endpoint] = arrays
    patch_metrics = {}
    patch_width = ramp.shape[1] // 9
    for endpoint, arrays in endpoints.items():
        patch_metrics[endpoint] = {
            label: [
                np.mean(array[:, index * patch_width : (index + 1) * patch_width], axis=(0, 1))
                for index in range(9)
            ]
            for label, array in zip(("minus1", "nominal", "plus1"), arrays, strict=True)
        }
    endpoint_scales = {
        endpoint: 1.0
        / max(float(np.percentile(np.concatenate([x.ravel() for x in arrays]), 99.5)), 1e-12)
        for endpoint, arrays in endpoints.items()
    }
    panel_paths = []
    for endpoint, arrays in endpoints.items():
        for label, array in zip(stop_labels, arrays, strict=True):
            path = directory / f"{endpoint}_{label}_shared.png"
            write_artwork_png(np.clip(array * endpoint_scales[endpoint], 0.0, 1.0), path)
            panel_paths.append(str(path))
    contact_sheet = _contact_sheet(directory, panel_paths)

    payload = {
        "audit": "phase14_calibration_audit_probe_v1",
        "production_constants_changed": False,
        "profile": {
            "negative": negative_stock.identifier,
            "version": negative_stock.profile_version,
            "source_commit": negative_stock.source_commit,
            "measurement_metadata": {
                "densitometer": negative_stock.densitometer,
                "log_sensitivity_density_over_min": (
                    negative_stock.log_sensitivity_density_over_min
                ),
                "status_m_spectral_responsivities_bundled": False,
                "exposure_quadrature": EXPOSURE_QUADRATURE,
                "upstream_sample_sum_conversion_for_uniform_5nm_grid": 5.0,
            },
            "neutral_inversion": {
                "layer_density": neutral_inversion.layer_density,
                "layer_logH": neutral_inversion.layer_log_exposure,
                "layer_logH_spread": neutral_inversion.layer_log_exposure_spread,
                "finite_wavelength_count": neutral_inversion.finite_wavelength_count,
                "spectral_rms_density": neutral_inversion.spectral_rms_density,
                "spectral_max_abs_density": neutral_inversion.spectral_max_abs_density,
                "spectral_fit_convention": neutral_inversion.spectral_fit_convention,
            },
            "logH_target": 0.5,
            "equal_layer_control": {
                "description": (
                    "synthetic profile-coordinate equal-layer exposure, not reflectance"
                ),
                "logH": 0.5,
                "linear_layer_exposure": 10.0**0.5,
            },
            "stored_bridge_datum": {
                "midscale_neutral_density": negative_stock.midscale_neutral_density,
                "log_exposure_axis": {
                    "min": float(np.min(negative_stock.log_exposure)),
                    "max": float(np.max(negative_stock.log_exposure)),
                },
                "upstream_0184_flow": (
                    "documented upstream RGB=0.184 filming path; not reproduced here"
                ),
                "upstream_parity_reproduced": False,
            },
            "developed_negative_vs_bundled_midscale": {
                "finite_wavelength_count": int(finite_profile_delta.size),
                "mean_signed_spectral_density": float(np.mean(finite_profile_delta)),
                "rms_spectral_density": float(np.sqrt(np.mean(finite_profile_delta**2))),
                "max_abs_spectral_density": float(np.max(np.abs(finite_profile_delta))),
                "mean_abs_spectral_density": float(np.mean(np.abs(finite_profile_delta))),
                "nonfinite_fraction": float(np.mean(~np.isfinite(logh_vs_profile))),
            },
            "sensitivity_integral_relative_to_mean": profile_normalization_gap,
            "camera_profile_sensitivity_normalization_gap": {
                "note": (
                    "bundled layers are intentionally not normalized; this is diagnostic only"
                ),
                "relative_integrals": profile_normalization_gap,
            },
        },
        "internal_k75p_proxy_printer_setup_unchanged": {
            "cmy_cc": timing.light.cmy_cc,
            "exposure": timing.light.exposure,
            "target_xyz": timing.target_xyz,
            "achieved_xyz": timing.achieved_xyz,
            "log_xyz_residual": timing.log_xyz_residual,
            "iterations": timing.iterations,
        },
        "operational_ei500_reference": {
            "temperature_k": 3200.0,
            "frame_rate_fps": 24.0,
            "shutter_angle_deg": 180.0,
            "modeled_lens_f_number": modeled_f_number,
            "illuminance_footcandles": footcandles,
            "illuminance_lux": lux,
            "shutter_seconds": shutter_s,
            "footcandle_seconds": operational_fc_s,
            "lux_seconds": operational_lux_s,
            "f2_table_condition": modeled_f_number,
            "note": (
                "scene illumination-time only; f/2 is a separate table condition, "
                "not an extra division"
            ),
        },
        "camera_throughput": {
            "modeled_lens_f_number": modeled_f_number,
            "effective_t_stop": None,
            "note": "compound-lens rendered throughput has no validated T-stop calibration",
        },
        "measurement_gaps": {
            "status_a_observer_curves": (
                "not bundled; XYZ proxy uses CIE 1931 2-degree integration"
            ),
            "apd_availability": "not bundled; no public APD measurement path is claimed",
        },
        "display_transform": {
            "per_endpoint_99_5_scales": endpoint_scales,
            "shared_across_three_brackets_per_endpoint": True,
            "shared_across_endpoints": False,
            "warning": "ordinary-rostrum preview helper still performs per-image normalization",
        },
        "stages": {
            "negative_spectral_density_nominal": _density_metrics(negative[1].spectral_density),
            "print_spectral_density_nominal": _density_metrics(printed[1].spectral_density),
            "k75p_linear_srgb_nominal": _rgb_metrics(endpoints["k75p"][1]),
            "d65_linear_srgb_nominal": _rgb_metrics(endpoints["d65"][1]),
        },
        "stop_factors": dict(zip(stop_labels, stop_factors, strict=True)),
        "profile_coordinate_ramp_logH": [
            float(np.log10(np.mean(ramp[:, index * patch_width : (index + 1) * patch_width])))
            for index in range(9)
        ],
        "patch_metrics": patch_metrics,
        "panels": panel_paths,
        "contact_sheet": str(contact_sheet),
    }
    payload = _json(payload)
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report = directory / "report.txt"
    report.write_text(
        "Phase 14 calibration audit (non-production)\n"
        "profile logH=.5 vs bundled midscale max spectral residual: "
        f"{payload['profile']['developed_negative_vs_bundled_midscale']['max_abs_spectral_density']:.6g}\n"
        "Internal K75P proxy printer: "
        f"exposure={timing.light.exposure:.8g}, CMY={timing.light.cmy_cc}\n"
        f"EI500 operational reference: {operational_fc_s:.8g} fc*s, 180deg/24fps; "
        "f/2 table condition\n"
        f"shared bracket display scales: {endpoint_scales}\n"
        "Status-A/APD: unavailable in bundled inputs; "
        "current XYZ result is a diagnostic proxy.\n",
        encoding="utf-8",
    )
    return metrics, report
