"""Pure helpers behind the p22-01 backlit-matte sweep. No rendering.

The renderer-grounded claims (that the matte reaches the frame edge, that the
convergence gate selects an spp) are the benchmark's own checks; this file
guards the arithmetic underneath them, above all the bloom-kernel width, which
is the one place p22 had to depart from a p16-01 convention.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from celcam.benchmark.backlit_matte_sweep import (
    FIELD_MARGIN,
    FILM_FORMAT,
    REFLECTED_FIELD_LEVEL,
    REFLECTED_FIELD_VIGNETTE,
    FrameScan,
    _scene,
    build_reflected_field,
    eevee_impulse_sigma,
    object_field_half_extents,
    scan_source_frames,
    select_review_frames,
)
from celcam.benchmark.shimmer_mixtures import _halation_spec
from celcam.bloom import BloomSettings, bright_pass, eevee_bloom
from celcam.determinism import configure
from celcam.film.negative import apply_halation
from celcam.scene.gel import FORWARD_ANISOTROPY, GELS


def _second_moment(image: np.ndarray) -> float:
    energy = np.maximum(np.sum(image, axis=-1), 0.0)
    total = max(float(np.sum(energy)), 1e-30)
    yy, xx = np.indices(energy.shape)
    cx, cy = float(np.sum(xx * energy) / total), float(np.sum(yy * energy) / total)
    return float(np.sum(((xx - cx) ** 2 + (yy - cy) ** 2) * energy) / total)


def _p16_sigma(image: np.ndarray, settings: BloomSettings) -> float:
    """The p16-01 image-space estimator, for comparison only."""
    difference = _second_moment(eevee_bloom(image, settings).bloom) - _second_moment(
        bright_pass(image, settings.threshold, settings.knee)
    )
    return float(np.sqrt(max(difference / 2.0, 0.25)))


class TestKernelWidth:
    """Why p22 measures Eevee's kernel from an impulse instead of from the image."""

    settings = BloomSettings()

    def test_reproduces_the_p16_estimator_on_a_compact_source(self) -> None:
        """The repair must agree with p16 inside p16's own regime, or it is a new
        measurement rather than a fix."""
        height, width = 96, 128
        compact = np.zeros((height, width, 3))
        compact[height // 2 - 2 : height // 2 + 2, width // 2 - 2 : width // 2 + 2] = 4.0
        impulse = eevee_impulse_sigma(height, width, self.settings)
        # Measured: 13.79 px (impulse) against 13.83 px (p16 on a 4 px aperture),
        # a 0.3% difference. The bound is 2%, which is far inside the gap to the
        # next case below and does not depend on which seed or subject was used.
        assert impulse == pytest.approx(_p16_sigma(compact, self.settings), rel=0.02)

    def test_p16_estimator_degenerates_on_an_inverted_source(self) -> None:
        """A polarity-inverted silhouette is bright at the periphery, and blurring
        such a source *reduces* its radial second moment about the centroid, so the
        p16 difference goes negative and clamps to its floor."""
        height, width = 96, 128
        yy, xx = np.indices((height, width))
        inverted = np.zeros((height, width, 3))
        inverted[np.hypot(xx - width / 2, yy - height / 2) > min(height, width) * 0.35] = 4.0
        assert _p16_sigma(inverted, self.settings) == pytest.approx(0.5)
        assert eevee_impulse_sigma(height, width, self.settings) > 5.0

    def test_impulse_width_does_not_depend_on_the_subject(self) -> None:
        """The property that makes the reported width meaningful frame to frame."""
        first = eevee_impulse_sigma(96, 128, self.settings)
        second = eevee_impulse_sigma(96, 128, BloomSettings(intensity=0.2, threshold=1.5))
        assert first == pytest.approx(second, rel=1e-12)

    def test_width_grows_with_resolution(self) -> None:
        """Eevee's pyramid depth follows log2(min(h, w)), so the kernel is not a
        fixed pixel count and a width quoted at one resolution does not transfer."""
        assert eevee_impulse_sigma(192, 256, self.settings) > eevee_impulse_sigma(
            96, 128, self.settings
        )


class TestPlateGeometry:
    def test_object_field_matches_the_film_aspect(self) -> None:
        half_x, half_y = object_field_half_extents(512, 384)
        assert half_x / half_y == pytest.approx(512 / 384)

    def test_object_field_diagonal_is_the_film_diagonal_over_magnification(self) -> None:
        from celcam.benchmark.backlit_matte_sweep import OBJECT_DISTANCE_M
        from celcam.fixtures.lens import DATA
        from celcam.optics.paraxial import finite_conjugate
        from celcam.optics.prescription import parse_pbrt_lens

        magnification = abs(
            finite_conjugate(parse_pbrt_lens(DATA), OBJECT_DISTANCE_M).transverse_magnification
        )
        half_x, half_y = object_field_half_extents(512, 384)
        diagonal = 2.0 * np.hypot(half_x, half_y)
        assert diagonal == pytest.approx(
            FILM_FORMAT.sensor_diagonal_mm(512, 384) * 1e-3 / magnification * FIELD_MARGIN
        )

    def test_margin_crops_rather_than_letterboxes(self) -> None:
        """The plate is larger than the imaged field, never smaller: a smaller
        plate would put its own unlit edge inside the frame."""
        assert FIELD_MARGIN > 1.0


class TestReflectedField:
    def test_shape_and_level(self) -> None:
        field = build_reflected_field(128, 96)
        assert field.shape == (96, 128, 3)
        # The band, not the endpoint: no pixel *centre* lands exactly on the
        # optical axis of an even-sized grid, so the peak sits one half-pixel of
        # vignette below the declared level (measured 0.0249993 at 128x96).
        assert float(np.max(field)) <= REFLECTED_FIELD_LEVEL
        assert float(np.min(field)) >= REFLECTED_FIELD_LEVEL - REFLECTED_FIELD_VIGNETTE
        assert float(np.max(field)) == pytest.approx(REFLECTED_FIELD_LEVEL, rel=1e-4)

    def test_is_neutral(self) -> None:
        field = build_reflected_field(32, 24)
        np.testing.assert_allclose(field[..., 0], field[..., 2], atol=0)

    def test_is_never_zero(self) -> None:
        """A literal zero would put print black on the profile's clamp instead
        of on the stock, and every dark-frame comparison would measure the clamp."""
        assert float(np.min(build_reflected_field(64, 48))) > 0.0


class TestHalationScale:
    def test_zero_scale_is_an_exact_pass_through(self) -> None:
        """``halation_0x`` in the sweep must mean *no* halation, not a small one."""
        rng = np.random.default_rng(2204)
        exposure = np.abs(rng.normal(1e-3, 3e-4, (24, 32, 3)))
        np.testing.assert_array_equal(
            apply_halation(exposure, 10.0, _halation_spec(0.0)), exposure
        )

    def test_scale_is_monotonic_in_spatial_spread(self) -> None:
        exposure = np.zeros((48, 48, 3))
        exposure[24, 24] = 1.0
        spreads = [
            float(np.count_nonzero(apply_halation(exposure, 10.0, _halation_spec(s)) > 1e-9))
            for s in (0.0, 0.5, 1.0, 2.0)
        ]
        assert spreads == sorted(spreads)


class TestFrameSelection:
    @staticmethod
    def _scans(means: list[float], edges: list[float]) -> list[FrameScan]:
        return [
            FrameScan(
                index=i, path=Path(f"frame_{i:05d}.png"), mean_transmission=m, edge_density=e
            )
            for i, (m, e) in enumerate(zip(means, edges, strict=True))
        ]

    def test_picks_the_coverage_extremes_and_the_busiest_frame(self) -> None:
        scans = self._scans([0.10, 0.90, 0.50, 0.05, 0.55], [1.0, 1.0, 9.0, 1.0, 1.0])
        chosen = {scan.index for scan in select_review_frames(scans, 5)}
        assert 1 in chosen  # most open
        assert 3 in chosen  # least open
        assert 2 in chosen  # most silhouette perimeter

    def test_returns_exactly_the_requested_count_without_duplicates(self) -> None:
        scans = self._scans([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [1.0] * 7)
        chosen = select_review_frames(scans, 4)
        assert len(chosen) == 4
        assert len({scan.index for scan in chosen}) == 4

    def test_selection_is_ordered_and_deterministic(self) -> None:
        scans = self._scans([0.1, 0.9, 0.5, 0.05, 0.55, 0.2], [1.0, 2.0, 9.0, 1.0, 1.0, 1.0])
        first = [scan.index for scan in select_review_frames(scans, 5)]
        assert first == sorted(first)
        assert first == [scan.index for scan in select_review_frames(scans, 5)]

    def test_degenerate_input_still_fills_the_request(self) -> None:
        """Every frame identical: the rule collapses, padding must still deliver."""
        scans = self._scans([0.4] * 6, [1.0] * 6)
        assert len(select_review_frames(scans, 4)) == 4

    def test_empty_and_nonpositive_are_errors(self) -> None:
        with pytest.raises(ValueError, match="no scanned frames"):
            select_review_frames([], 3)
        with pytest.raises(ValueError, match="review frame count must be positive"):
            select_review_frames(self._scans([0.5], [1.0]), 0)


class TestScan:
    @pytest.fixture(autouse=True)
    def _variant(self) -> None:
        configure()

    def test_stride_subsamples_and_polarity_inverts(self, tmp_path) -> None:
        import mitsuba as mi

        for index in range(1, 10):
            coverage = np.full((12, 16), index / 10.0)
            byte = np.clip(np.round(coverage * 255.0), 0, 255).astype(np.uint8)
            mi.Bitmap(
                np.ascontiguousarray(np.repeat(byte[..., None], 3, axis=-1)),
                pixel_format=mi.Bitmap.PixelFormat.RGB,
            ).write(str(tmp_path / f"frame_{index:05d}.png"))
        frames = sorted(tmp_path.glob("*.png"))
        bright = scan_source_frames(frames, stride=3, polarity="bright-transmits")
        assert [scan.index for scan in bright] == [1, 4, 7]
        dark = scan_source_frames(frames, stride=3, polarity="dark-transmits")
        for a, b in zip(bright, dark, strict=True):
            assert a.mean_transmission + b.mean_transmission == pytest.approx(1.0, abs=2e-3)

    def test_nonpositive_stride_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="scan stride must be at least 1"):
            scan_source_frames([], stride=0, polarity="bright-transmits")


class TestGelAnisotropyPlumbing:
    """``_scene`` silently built a gel that could not exist: exponent without
    the anisotropy that particle size pairs it with. See celcam.scene.gel."""

    @pytest.fixture(autouse=True)
    def _variant(self) -> None:
        configure()

    @staticmethod
    def _scene_kwargs(**overrides):
        base: dict = dict(
            opacity_path=Path("opacity.exr"),
            paint_path=Path("paint.exr"),
            bands=[],
            name="test_gel_plumbing",
            width=64,
            height=48,
            spp=16,
            focus_offset_mm=0.0,
            ghost=False,
            emissive=True,
            seed=0,
        )
        base.update(overrides)
        return base

    def test_a_gel_presets_anisotropy_reaches_the_built_scene(self) -> None:
        for exponent, anisotropy in GELS.values():
            spec = _scene(
                **self._scene_kwargs(
                    gel_sigma_s=600.0, gel_exponent=exponent, gel_anisotropy=anisotropy
                )
            )
            interior = spec.objects["gel"]["interior"]
            if anisotropy == 0.0:
                # rayleigh: gel_medium omits the phase key entirely rather than
                # emitting an isotropic one -- see celcam.scene.gel.gel_medium.
                assert "phase" not in interior
            else:
                assert interior["phase"]["g"] == pytest.approx(anisotropy)

    def test_gel_sigma_s_zero_ignores_anisotropy_entirely(self) -> None:
        """The regression this guards: p22-01/p22-02 never passed a non-zero
        gel_sigma_s, so no gel object has ever been built by an accepted
        benchmark. Their reproducibility depends on gel_anisotropy being inert
        at gel_sigma_s=0.0, which content_hash() equality proves directly."""
        baseline = _scene(
            **self._scene_kwargs(gel_sigma_s=0.0, gel_anisotropy=FORWARD_ANISOTROPY)
        )
        assert "gel" not in baseline.objects
        assert baseline.integrator.type == "path"
        assert baseline.integrator.max_depth == 8
        # Genuinely non-default anisotropies (FORWARD_ANISOTROPY is 0.85, the
        # _scene default), so this is not comparing the default against itself.
        for anisotropy in (0.0, 0.3, 0.99):
            spec = _scene(**self._scene_kwargs(gel_sigma_s=0.0, gel_anisotropy=anisotropy))
            assert "gel" not in spec.objects
            assert spec.integrator.type == "path"
            assert spec.integrator.max_depth == 8
            assert spec.content_hash() == baseline.content_hash()
