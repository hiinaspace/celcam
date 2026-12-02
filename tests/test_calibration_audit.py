"""Focused tests for the non-production Phase 14 calibration audit."""

from __future__ import annotations

import json

import numpy as np

from celcam.benchmark.calibration_audit import run_calibration_audit


def test_calibration_audit_is_json_reported_and_shared_transform(tmp_path) -> None:
    metrics, report = run_calibration_audit(tmp_path)
    payload = json.loads(metrics.read_text())
    assert payload["production_constants_changed"] is False
    transform = payload["display_transform"]
    assert transform["shared_across_three_brackets_per_endpoint"] is True
    assert transform["shared_across_endpoints"] is False
    assert set(transform["per_endpoint_99_5_scales"]) == {"k75p", "d65"}
    assert len(payload["panels"]) == 6
    assert payload["contact_sheet"].endswith("index.svg")
    assert payload["stop_factors"] == {"minus1": 0.5, "nominal": 1.0, "plus1": 2.0}
    assert all((tmp_path / path.split("/")[-1]).exists() for path in payload["panels"])
    assert (tmp_path / "index.svg").exists()
    assert "Status-A/APD" in report.read_text()


def test_operational_reference_is_separate_from_profile_scale(tmp_path) -> None:
    metrics, _ = run_calibration_audit(tmp_path)
    payload = json.loads(metrics.read_text())
    reference = payload["operational_ei500_reference"]
    assert reference["shutter_seconds"] == 1.0 / 48.0
    assert np.isclose(reference["footcandle_seconds"], 10.0 / 48.0)
    assert reference["f2_table_condition"] == 2.0
    assert "not an extra division" in reference["note"]
    assert payload["camera_throughput"]["effective_t_stop"] is None
    ramp = payload["profile_coordinate_ramp_logH"]
    assert min(ramp) <= -1.5
    assert max(ramp) >= 1.0
    assert any(abs(value - 0.5) < 0.2 for value in ramp)


def test_density_and_rgb_metrics_have_separate_semantics(tmp_path) -> None:
    metrics, _ = run_calibration_audit(tmp_path)
    payload = json.loads(metrics.read_text())
    density = payload["stages"]["negative_spectral_density_nominal"]
    rgb = payload["stages"]["k75p_linear_srgb_nominal"]
    assert "min" in density and "max" in density
    assert "out_of_gamut_fraction" not in density
    assert "out_of_gamut_fraction" in rgb
    bridge = payload["profile"]["developed_negative_vs_bundled_midscale"]
    assert bridge["finite_wavelength_count"] == 76
    assert bridge["mean_signed_spectral_density"] > 0.0
    assert bridge["rms_spectral_density"] > 0.0
    assert bridge["max_abs_spectral_density"] > 0.0
    assert bridge["mean_abs_spectral_density"] > 0.0
    inversion = payload["profile"]["neutral_inversion"]
    assert inversion["spectral_rms_density"] < 0.02
    assert inversion["layer_logH_spread"] < 0.03
    assert inversion["finite_wavelength_count"] == 76
    metadata = payload["profile"]["measurement_metadata"]
    assert metadata == {
        "densitometer": "status_M",
        "log_sensitivity_density_over_min": 0.2,
        "status_m_spectral_responsivities_bundled": False,
        "exposure_quadrature": "trapezoid_over_wavelength_nm",
        "upstream_sample_sum_conversion_for_uniform_5nm_grid": 5.0,
    }
