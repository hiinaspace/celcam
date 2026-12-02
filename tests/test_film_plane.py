"""The film pitch comes from a declared format, never from a literal."""

from __future__ import annotations

import math

import numpy as np
import pytest

from celcam.film import NegativePipeline, load_vision3_500t
from celcam.optics.film_format import (
    ACADEMY_35,
    FORMATS,
    LEGACY_10UM_PITCH,
    LEGACY_20MM_DIAGONAL,
    STANDARD_16,
    SUPER_16,
    SUPER_35,
    FilmFormat,
    film_format,
)
from celcam.optics.film_plane import film_extents_mm, film_pixel_pitch_um
from celcam.scene.spec import SensorSpec


def _old_pitch(diagonal_mm: float, width: int, height: int) -> float:
    """The pre-p23-04 ``film_pixel_pitch_um(diagonal, w, h)``, verbatim."""
    aspect = width / height
    film_height_mm = diagonal_mm / math.sqrt(1.0 + aspect * aspect)
    return aspect * film_height_mm / width * 1000.0


class TestLegacyReproducesExactly:
    @pytest.mark.parametrize(
        ("width", "height"),
        [(512, 384), (96, 96), (256, 256), (512, 512), (2048, 1536), (64, 32)],
    )
    def test_bit_for_bit(self, width: int, height: int) -> None:
        assert film_pixel_pitch_um(LEGACY_20MM_DIAGONAL, width, height) == _old_pitch(
            20.0, width, height
        )

    def test_sensor_diagonal_is_the_old_literal(self) -> None:
        assert LEGACY_20MM_DIAGONAL.sensor_diagonal_mm(512, 512) == 20.0
        assert LEGACY_20MM_DIAGONAL.sensor_diagonal_mm(512, 384) == 20.0

    def test_extents_reproduce_the_diagonal_and_aspect(self) -> None:
        width_mm, height_mm = film_extents_mm(LEGACY_20MM_DIAGONAL, 512, 384)
        assert math.hypot(width_mm, height_mm) == pytest.approx(20.0, rel=1e-12)
        assert width_mm / height_mm == pytest.approx(512 / 384, rel=1e-12)

    def test_ten_micron_legacy_is_ten_microns_at_any_size(self) -> None:
        for width, height in ((512, 384), (96, 96), (1, 1)):
            assert film_pixel_pitch_um(LEGACY_10UM_PITCH, width, height) == 10.0

    def test_legacy_formats_are_not_period(self) -> None:
        assert not LEGACY_20MM_DIAGONAL.period
        assert not LEGACY_10UM_PITCH.period
        assert all(f.period for f in (ACADEMY_35, SUPER_35, STANDARD_16, SUPER_16))


class TestPitchTable:
    """p23-04's table, as exact arithmetic."""

    def test_twenty_mm(self) -> None:
        assert film_pixel_pitch_um(LEGACY_20MM_DIAGONAL, 512, 384) == pytest.approx(31.25)
        assert film_pixel_pitch_um(LEGACY_20MM_DIAGONAL, 2048, 1536) == pytest.approx(7.8125)

    def test_super_35(self) -> None:
        assert SUPER_35.height_px(2048) == 1536
        assert film_pixel_pitch_um(SUPER_35, 2048, 1536) == pytest.approx(24.892 / 2048 * 1000)
        assert film_pixel_pitch_um(SUPER_35, 2048, 1536) == pytest.approx(12.15, abs=0.005)
        assert film_pixel_pitch_um(SUPER_35, 512, 384) == pytest.approx(48.62, abs=0.005)

    def test_academy(self) -> None:
        assert ACADEMY_35.gate_width_mm == pytest.approx(21.95, abs=0.005)
        assert ACADEMY_35.gate_height_mm == pytest.approx(16.00, abs=0.005)
        assert ACADEMY_35.diagonal_mm == pytest.approx(27.16, abs=0.005)
        assert ACADEMY_35.height_px(1024) == 747
        assert film_pixel_pitch_um(ACADEMY_35, 1024, 747) == pytest.approx(21.431, abs=5e-4)

    def test_pitch_halves_when_resolution_doubles(self) -> None:
        """A fixed negative resampled, which is what ``apply_grain`` assumes."""
        for fmt in (ACADEMY_35, SUPER_35, STANDARD_16, SUPER_16):
            coarse = fmt.pitch_um(1024, fmt.height_px(1024))
            fine = fmt.pitch_um(2048, fmt.height_px(2048))
            assert coarse == pytest.approx(2.0 * fine, rel=1e-12)

    def test_sensor_diagonal_matches_extents(self) -> None:
        width, height = 1024, ACADEMY_35.height_px(1024)
        width_mm, height_mm = ACADEMY_35.extents_mm(width, height)
        assert width_mm == pytest.approx(ACADEMY_35.gate_width_mm, rel=1e-12)
        # Height is within half a pixel of the gate: the stated aspect tolerance.
        assert abs(height_mm - ACADEMY_35.gate_height_mm) <= 0.5 * width_mm / width
        assert ACADEMY_35.sensor_diagonal_mm(width, height) == pytest.approx(
            math.hypot(width_mm, height_mm), rel=1e-12
        )


class TestNoSilentFormat:
    def test_aspect_mismatch_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="does not match"):
            ACADEMY_35.pitch_um(512, 512)

    def test_inscribe_is_the_explicit_escape(self) -> None:
        pitch = ACADEMY_35.pitch_um(512, 512, crop="inscribe")
        assert pitch == pytest.approx(ACADEMY_35.gate_height_mm / 512 * 1000)

    def test_pipeline_without_a_format_is_an_error(self) -> None:
        stock = load_vision3_500t()
        with pytest.raises(TypeError):
            NegativePipeline(stock)  # ty: ignore[missing-argument]
        with pytest.raises(TypeError, match="declared FilmFormat"):
            NegativePipeline(stock, 10.0)  # ty: ignore[invalid-argument-type]

    def test_pitch_functions_refuse_a_number(self) -> None:
        with pytest.raises(TypeError):
            film_pixel_pitch_um(20.0, 512, 384)  # ty: ignore[invalid-argument-type]

    def test_compound_lens_sensor_spec_needs_a_diagonal(self) -> None:
        with pytest.raises(ValueError, match="film_diagonal_mm"):
            SensorSpec(type="compound_lens", lens_file="x.dat")

    def test_pipeline_derives_pitch_from_each_exposure(self) -> None:
        pipeline = NegativePipeline(load_vision3_500t(), ACADEMY_35, halation=None, grain=None)
        assert pipeline.pitch_um(np.zeros((747, 1024, 3))) == pytest.approx(
            2.0 * pipeline.pitch_um(np.zeros((1493, 2048, 3)))
        )
        with pytest.raises(ValueError):
            pipeline.process_exposure(np.ones((10, 10, 3)))

    @pytest.mark.parametrize(("width", "height"), [(0, 384), (512, -3)])
    def test_degenerate_geometry_is_an_error(self, width: int, height: int) -> None:
        with pytest.raises(ValueError):
            film_pixel_pitch_um(LEGACY_20MM_DIAGONAL, width, height)

    def test_format_needs_provenance_and_positive_gate(self) -> None:
        with pytest.raises(ValueError):
            FilmFormat("x", 1.0, 1.0, "")
        with pytest.raises(ValueError):
            FilmFormat("x", 0.0, 1.0, "p")

    def test_lookup_by_name(self) -> None:
        assert film_format("academy-35") is ACADEMY_35
        assert set(FORMATS) >= {"academy_35", "super_35", "standard_16", "super_16"}
        with pytest.raises(ValueError):
            film_format("imax")
