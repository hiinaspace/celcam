"""Structural tests for the Phase 13 synthetic-cel rostrum benchmark."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from celcam.benchmark.ordinary_rostrum import (
    CARRIER_FILM_REGIONS,
    CHART_COLORS,
    CHART_REGIONS,
    FOREGROUND_FILM_BOUNDS,
    MIN_POSITIVE_TONE_LOG10_Y_SEPARATION,
    PROJECTED_CHART_BOUNDS,
    SECOND_FILM_BOUNDS,
    SOURCE_CHART_BOUNDS,
    _project_region,
    _scene,
    build_chart,
    build_synthetic_cel,
    run_ordinary_rostrum,
    validate_binary_mask,
)
from celcam.determinism import configure
from celcam.film import load_vision3_500t
from celcam.materials import late_cel_era_carrier_prior


@pytest.fixture(autouse=True)
def _variant() -> None:
    configure()


def test_chart_is_deterministic_and_contains_binary_regions() -> None:
    first = build_chart(128)
    second = build_chart(128)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    paint, foreground, second_cel = first
    assert paint.shape == (128, 128, 3)
    assert np.all((foreground == 0) | (foreground == 1))
    assert np.all((second_cel == 0) | (second_cel == 1))
    assert np.count_nonzero(foreground == 0) > 0
    assert np.count_nonzero(second_cel == 1) > 0
    assert any(np.all(paint == value, axis=-1).sum() > 20 for value in (0.03, 0.18, 0.90))
    assert np.count_nonzero(np.all(paint == [0.04, 0.04, 0.04], axis=-1)) > 20
    assert np.count_nonzero(np.all(paint == [0.01, 0.01, 0.01], axis=-1)) > 20
    assert np.mean(second_cel) < 0.01
    boxes = [CHART_REGIONS[name] for name in ("neutral_3", "neutral_18", "neutral_90")]
    boxes.extend(CHART_COLORS)
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        for ox0, oy0, ox1, oy1 in boxes[index + 1 :]:
            assert min(x1, ox1) <= max(x0, ox0) or min(y1, oy1) <= max(y0, oy0)


def test_nonbinary_masks_are_rejected() -> None:
    with pytest.raises(ValueError, match="binary"):
        validate_binary_mask(np.array([[0.0, 0.5], [1.0, 0.0]]))


def test_spatial_cel_uses_one_surface_blend_and_zero_to_carrier(tmp_path) -> None:
    paint = np.full((8, 8, 3), 0.18)
    mask = np.zeros((8, 8), dtype=np.float64)
    mask[2:6, 2:6] = 1.0
    obj = build_synthetic_cel(
        "test_cel",
        paint,
        mask,
        late_cel_era_carrier_prior(),
        paint_path=tmp_path / "paint.png",
        mask_path=tmp_path / "mask.png",
    )
    assert obj["type"] == "rectangle"
    bsdf = obj["bsdf"]
    assert bsdf["type"] == "blendbsdf"
    assert bsdf["bsdf_0"]["type"] == "thindielectric"
    assert bsdf["bsdf_1"]["type"] == "diffuse"
    assert bsdf["weight"]["raw"] is True


def test_scene_has_exact_symmetric_front_lamps_and_declared_stack(tmp_path) -> None:
    paint, foreground, second = build_chart(128)
    from celcam.scene.artwork import write_artwork_png

    paint_path = write_artwork_png(paint, tmp_path / "paint.png")
    foreground_path = write_artwork_png(
        np.repeat(foreground[..., None], 3, axis=-1), tmp_path / "foreground.png"
    )
    second_path = write_artwork_png(
        np.repeat(second[..., None], 3, axis=-1), tmp_path / "second.png"
    )
    spec = _scene(
        paint_path,
        foreground_path,
        second_path,
        load_vision3_500t().bands(),
        size=128,
        spp=16,
    )
    assert spec.sensor.type == "compound_lens"
    assert set(spec.objects) == {
        "receiver",
        "foreground_cel",
        "second_cel",
        "lamp_left",
        "lamp_right",
    }
    lamps = [spec.objects[name] for name in ("lamp_left", "lamp_right")]
    positions = [np.array(lamp["to_world"].matrix)[:3, 3] for lamp in lamps]
    expected_x = 1.2 * np.tan(np.deg2rad(35.0))
    assert np.allclose(
        sorted(abs(position[0]) for position in positions), [expected_x, expected_x]
    )
    assert all(np.isclose(position[1], 0.0) for position in positions)
    receiver_z = spec.objects["receiver"]["to_world"].matrix[2, 3]
    artwork_z = receiver_z - 0.018
    assert all(np.isclose(position[2], artwork_z - 1.2) for position in positions)
    assert np.isclose(positions[0][0], -positions[1][0])
    for lamp in lamps:
        matrix = np.array(lamp["to_world"].matrix)[:3, :3]
        assert np.isclose(np.linalg.norm(matrix[:, 0]), 0.3)
        assert np.isclose(np.linalg.norm(matrix[:, 1]), 0.2)
        assert lamp["emitter"]["radiance"]["type"] == "blackbody"
    foreground_matrix = np.array(spec.objects["foreground_cel"]["to_world"].matrix)[:3, :3]
    second_matrix = np.array(spec.objects["second_cel"]["to_world"].matrix)[:3, :3]
    assert np.isclose(np.linalg.norm(foreground_matrix[:, 0]), 0.26)
    assert np.isclose(np.linalg.norm(foreground_matrix[:, 1]), 0.26)
    assert np.isclose(np.linalg.norm(second_matrix[:, 0]), 0.08)
    assert np.isclose(np.linalg.norm(second_matrix[:, 1]), 0.30)


def test_carrier_gate_uses_rendered_roi_means() -> None:
    source = inspect.getsource(run_ordinary_rostrum)
    assert '"carrier_region_ordered": raw_region_means[0]' in source
    assert "carrier_transmission" not in source


def test_camera_neutral_uses_one_scalar_and_non_tautological_gates() -> None:
    source = inspect.getsource(run_ordinary_rostrum)
    assert "invert_profile_midscale_neutral" in source
    assert "meter_matches_500t_midscale" not in source
    assert "camera_neutral_scalar_is_log_layer_least_squares" in source
    assert "neutral_positive_tone_k75p" in source
    assert "neutral_positive_tone_d65" in source
    assert "phase13_shutter_scale" in source
    assert "fixed_scales" in source
    assert np.isclose(MIN_POSITIVE_TONE_LOG10_Y_SEPARATION, 0.10)


def test_shadow_rois_share_marker_x_and_use_rendered_spread() -> None:
    first = CHART_REGIONS["shadow_6mm"]
    second = CHART_REGIONS["shadow_12mm"]
    assert np.isclose((first[0] + first[2]) / 2, (second[0] + second[2]) / 2)
    source = inspect.getsource(run_ordinary_rostrum)
    assert "_shadow_spread" in source
    assert '"shadow_spread_from_marker_px"' in source


def test_chart_roi_mapping_is_explicit_and_inset() -> None:
    mapped = _project_region(CHART_REGIONS["neutral_18"], inset=0.15)
    assert SOURCE_CHART_BOUNDS[0] < CHART_REGIONS["neutral_18"][0]
    assert PROJECTED_CHART_BOUNDS[0] < mapped[0] < mapped[2] < PROJECTED_CHART_BOUNDS[2]
    assert PROJECTED_CHART_BOUNDS[1] < mapped[1] < mapped[3] < PROJECTED_CHART_BOUNDS[3]
    assert _project_region((0.10, 0.06, 0.90, 0.92)) == PROJECTED_CHART_BOUNDS


def test_carrier_roi_centers_have_declared_sheet_counts() -> None:
    foreground = FOREGROUND_FILM_BOUNDS
    second = SECOND_FILM_BOUNDS
    none = CARRIER_FILM_REGIONS["none"]
    one = _project_region(CHART_REGIONS["carrier_one"])
    two = _project_region(CHART_REGIONS["carrier_two"])

    def center(region: tuple[float, float, float, float]) -> tuple[float, float]:
        return ((region[0] + region[2]) / 2, (region[1] + region[3]) / 2)

    def inside(point: tuple[float, float], bounds: tuple[float, float, float, float]) -> bool:
        return bounds[0] < point[0] < bounds[2] and bounds[1] < point[1] < bounds[3]

    assert not inside(center(none), foreground)
    assert inside(center(one), foreground) and not inside(center(one), second)
    assert inside(center(two), foreground) and inside(center(two), second)
