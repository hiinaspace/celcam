"""Structural tests for the Phase 15 rostrum envelope."""

from __future__ import annotations

import numpy as np

from celcam.benchmark.rostrum_envelope import CASES, GHOST_PATH, _envelope_contact_sheet


def test_cases_are_one_factor_at_a_time_and_cover_required_families() -> None:
    assert CASES[0].name == "nominal" and CASES[0].scene == {}
    families = {case.family for case in CASES}
    assert {
        "lamp_temperature",
        "lamp_angle",
        "emitter_extent",
        "illumination_imbalance",
        "carrier_count",
        "carrier_spacing",
        "aperture",
        "focus",
        "ghost_flare",
    } <= families
    for case in CASES[1:]:
        assert len(case.scene) <= 1
        assert case.rationale and case.value


def test_ranges_are_symmetric_where_declared_and_ghost_is_named() -> None:
    by_name = {case.name: case for case in CASES}
    assert (
        np.mean(
            [
                by_name["lamp_2800k"].scene["lamp_temperature_k"],
                by_name["lamp_3600k"].scene["lamp_temperature_k"],
            ]
        )
        == 3200
    )
    assert (
        np.mean(
            [
                by_name["lamp_angle_25deg"].scene["lamp_angle_deg"],
                by_name["lamp_angle_45deg"].scene["lamp_angle_deg"],
            ]
        )
        == 35
    )
    assert by_name["ghost_g06_09"].ghost
    assert GHOST_PATH == (6, 9)


def test_contact_sheet_has_two_endpoint_columns_and_repeats_reference(tmp_path) -> None:
    path = tmp_path / "index.svg"
    _envelope_contact_sheet(tmp_path, path)
    svg = path.read_text()
    assert svg.count("K75P fixed") == 1
    assert svg.count("D65 fixed") == 1
    family_count = len({case.family for case in CASES[1:]})
    assert svg.count("REFERENCE — nominal") == family_count
    assert "compare each CASE only to the REFERENCE immediately above it" in svg
