"""Matte ingest for p22-01. No rendering anywhere in this file.

Two halves: the pure resample/polarity/hash arithmetic, which needs nothing but
numpy, and ``TestFileBoundary``, which needs a Mitsuba variant only because
image IO lives there. The claims that need a renderer to test — that the matte
EXR actually reaches the emitter and spectrally upsamples — belong to the
benchmark's own checks, not here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.scene.matte_sequence import (
    area_resample,
    axis_overlap_weights,
    coverage_to_transmission,
    ingest_matte_frame,
    list_source_frames,
    matte_sha256,
    read_source_coverage,
    source_frame_index,
    write_matte_opacity,
)


@pytest.mark.parametrize(
    ("source", "target"), [(1, 1), (8, 8), (360, 384), (480, 512), (512, 96)]
)
def test_overlap_weight_rows_are_a_partition_of_unity(source: int, target: int) -> None:
    weights = axis_overlap_weights(source, target)
    assert weights.shape == (target, source)
    assert np.all(weights >= 0.0)
    # Rows are explicitly normalised by their own sum, so the only residual is
    # rounding when that normalised row is summed again here. Observed maximum
    # over these cases is 1.11e-16 (half an eps) at source=512; the bound is
    # 4 eps, which leaves room for the widest source axis this ingest sees
    # without admitting a real partition-of-unity failure.
    np.testing.assert_allclose(
        np.sum(weights, axis=1), 1.0, rtol=0, atol=4 * np.finfo(np.float64).eps
    )


def test_overlap_weights_are_the_identity_at_equal_size() -> None:
    np.testing.assert_allclose(axis_overlap_weights(16, 16), np.eye(16), atol=1e-15)


@pytest.mark.parametrize("size", [0, -3])
def test_overlap_weights_reject_nonpositive_axes(size: int) -> None:
    with pytest.raises(ValueError, match="axis sizes must be positive"):
        axis_overlap_weights(size, 4)


@pytest.mark.parametrize(
    ("shape", "height", "width"),
    [
        ((360, 480), 384, 512),  # non-integer ratio, both axes upsampled
        ((384, 512), 96, 128),  # exact 4x reduction
        ((375, 500), 384, 512),  # coprime-ish ratio, the awkward case
        ((64, 64), 64, 64),  # identity
        ((7, 5), 3, 11),  # tiny, mixed direction
    ],
)
def test_area_resample_conserves_the_mean(
    shape: tuple[int, int], height: int, width: int
) -> None:
    """The conservation claim: transmitted flux over a fixed plate is unchanged."""
    rng = np.random.default_rng(2201)
    field = rng.random(shape)
    resampled = area_resample(field, height=height, width=width)
    assert resampled.shape == (height, width)
    assert np.mean(resampled) == pytest.approx(np.mean(field), rel=1e-12)


def test_area_resample_does_not_overshoot() -> None:
    """An interpolating resample would ring past 1.0 at a silhouette edge."""
    field = np.zeros((64, 64))
    field[16:48, 16:48] = 1.0
    resampled = area_resample(field, height=41, width=97)
    assert resampled.min() >= 0.0
    assert resampled.max() <= 1.0


def test_area_resample_keeps_partial_edge_coverage() -> None:
    """A half-covered output texel reads 0.5, not 0 or 1."""
    field = np.zeros((4, 4))
    field[:, :2] = 1.0
    resampled = area_resample(field, height=1, width=1)
    assert resampled.shape == (1, 1)
    assert resampled[0, 0] == pytest.approx(0.5)


def test_area_resample_rejects_non_2d() -> None:
    with pytest.raises(ValueError, match="expected a 2-D field"):
        area_resample(np.zeros((4, 4, 3)), height=2, width=2)


def test_polarity_inverts_and_is_declared() -> None:
    coverage = np.array([[0.0, 0.25, 1.0]])
    np.testing.assert_allclose(
        coverage_to_transmission(coverage, "bright-transmits"), [[0.0, 0.25, 1.0]]
    )
    np.testing.assert_allclose(
        coverage_to_transmission(coverage, "dark-transmits"), [[1.0, 0.75, 0.0]]
    )
    with pytest.raises(ValueError, match="polarity must be one of"):
        coverage_to_transmission(coverage, "whichever")  # ty: ignore[invalid-argument-type]


def test_polarity_clips_out_of_range_coverage() -> None:
    coverage = np.array([[-0.5, 1.5]])
    np.testing.assert_allclose(
        coverage_to_transmission(coverage, "bright-transmits"), [[0.0, 1.0]]
    )


def test_sha256_is_content_addressed_and_shape_sensitive() -> None:
    rng = np.random.default_rng(7)
    field = rng.random((8, 12))
    assert matte_sha256(field) == matte_sha256(field.copy())
    assert matte_sha256(field) != matte_sha256(field.reshape(12, 8))
    perturbed = field.copy()
    perturbed[3, 4] += 1e-15
    assert matte_sha256(field) != matte_sha256(perturbed)


def test_frame_index_parsing() -> None:
    assert source_frame_index(Path("frame_00417.png")) == 417
    assert source_frame_index(Path("/tmp/x/frame_1.png")) == 1
    with pytest.raises(ValueError, match="no frame number"):
        source_frame_index(Path("frame.png"))


def test_source_frames_are_ordered_numerically_not_lexicographically(tmp_path) -> None:
    for index in (1, 2, 10, 100):
        (tmp_path / f"frame_{index:05d}.png").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("ignored")
    assert [source_frame_index(p) for p in list_source_frames(tmp_path)] == [1, 2, 10, 100]


def test_empty_frame_directory_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"no \.png frames"):
        list_source_frames(tmp_path)


class TestFileBoundary:
    """The half that touches Mitsuba's image IO. Still no rendering."""

    @pytest.fixture(autouse=True)
    def _variant(self) -> None:
        configure()

    @staticmethod
    def _write_silhouette(path: Path, coverage: np.ndarray) -> None:
        import mitsuba as mi

        byte = np.clip(np.round(coverage * 255.0), 0, 255).astype(np.uint8)
        mi.Bitmap(
            np.ascontiguousarray(np.repeat(byte[..., None], 3, axis=-1)),
            pixel_format=mi.Bitmap.PixelFormat.RGB,
        ).write(str(path))

    def test_source_bytes_are_read_as_linear_coverage_not_srgb(self, tmp_path) -> None:
        """Mid grey must read 0.5, not the 0.21 an sRGB decode would give."""
        self._write_silhouette(tmp_path / "frame_00001.png", np.full((4, 4), 128 / 255))
        coverage = read_source_coverage(tmp_path / "frame_00001.png")
        np.testing.assert_allclose(coverage, 128 / 255, atol=1e-12)

    def test_ingest_conserves_mean_transmission_through_the_file(self, tmp_path) -> None:
        rng = np.random.default_rng(2202)
        source = rng.random((360, 480))
        path = tmp_path / "frame_00042.png"
        self._write_silhouette(path, source)
        frame = ingest_matte_frame(path, width=512, height=384)
        # Compared against the quantised bytes actually on disk, not the float
        # source above: 8-bit quantisation is the file format's error, and the
        # resample's own error is what this asserts.
        quantised = read_source_coverage(path)
        assert frame.index == 42
        assert frame.shape == (384, 512)
        assert frame.mean_transmission == pytest.approx(float(np.mean(quantised)), rel=1e-12)

    def test_polarity_changes_the_matte_hash(self, tmp_path) -> None:
        rng = np.random.default_rng(2203)
        path = tmp_path / "frame_00007.png"
        self._write_silhouette(path, rng.random((36, 48)))
        bright = ingest_matte_frame(path, width=24, height=18)
        dark = ingest_matte_frame(path, width=24, height=18, polarity="dark-transmits")
        assert bright.sha256 != dark.sha256
        assert bright.mean_transmission + dark.mean_transmission == pytest.approx(1.0)

    def test_opacity_exr_is_the_holdout_complement_and_is_neutral(self, tmp_path) -> None:
        """A ``mask`` BSDF's opacity is 1 - transmission: paint where light is not.

        Neutral across channels because opacity is geometric coverage. The
        consumer sets ``raw=True`` so it stays flat across wavelength too; an
        unequal channel here would tint the antialiased edge no matter what the
        consumer did.
        """
        from celcam.imageio import read_exr

        path = tmp_path / "frame_00003.png"
        coverage = np.zeros((16, 16))
        coverage[4:12, 4:12] = 1.0
        self._write_silhouette(path, coverage)
        frame = ingest_matte_frame(path, width=16, height=16)
        image = read_exr(write_matte_opacity(frame, tmp_path / "matte.exr"))
        assert image.channels == ("R", "G", "B")
        np.testing.assert_allclose(image.channel("R"), image.channel("B"), atol=0)
        np.testing.assert_allclose(image.channel("R"), image.channel("G"), atol=0)
        np.testing.assert_allclose(
            image.channel("G"), 1.0 - frame.transmission, rtol=1e-6, atol=1e-7
        )
        # The aperture is fully open, the surround fully painted: a holdout.
        assert float(np.min(image.channel("G"))) == pytest.approx(0.0)
        assert float(np.max(image.channel("G"))) == pytest.approx(1.0)

    def test_float_exr_keeps_contrast_an_8bit_png_would_destroy(self, tmp_path) -> None:
        """The p22-01 reflected-field regression, as a claim about the file.

        The field spans linear 0.017036..0.025000. Gamma-encoded to 8 bits that
        is sRGB codes 35..44 — ten levels — and those levels print as ring
        contours on a dark frame. Asserted against the *observed* worst
        round-trip error of 4.7e-10, which is float32 storage of a float64
        field, four orders below the 8-bit step and six below the contrast.
        """
        from celcam.imageio import read_exr
        from celcam.scene.artwork import srgb_encode
        from celcam.scene.matte_sequence import write_linear_rgb_exr

        yy, xx = np.indices((48, 64))
        value = 0.025 - 0.008 * np.clip(
            (((xx + 0.5) / 64 - 0.5) ** 2 + ((yy + 0.5) / 48 - 0.5) ** 2) / 0.5, 0.0, 1.0
        )
        field = np.repeat(value[..., None], 3, axis=-1)
        contrast = field.max() - field.min()

        # What the 8-bit path would have given. The exact count depends on how
        # far into the corner the grid reaches: 10 levels at the 512x384 the
        # benchmark renders, 9 on this 64x48 stand-in.
        codes = np.clip(np.round(srgb_encode(field[..., 0]) * 255), 0, 255)
        assert np.unique(codes).size <= 12

        image = read_exr(write_linear_rgb_exr(field, tmp_path / "field.exr"))
        back = np.stack([image.channel(c) for c in ("R", "G", "B")], axis=-1)
        assert np.max(np.abs(back - field)) < 1e-6 * contrast

    def test_linear_rgb_exr_rejects_wrong_shape(self, tmp_path) -> None:
        from celcam.scene.matte_sequence import write_linear_rgb_exr

        with pytest.raises(ValueError, match=r"expected a \(height, width, 3\) field"):
            write_linear_rgb_exr(np.zeros((4, 4)), tmp_path / "bad.exr")

    def test_float_source_frames_are_rejected(self, tmp_path) -> None:
        import mitsuba as mi

        path = tmp_path / "frame_00001.exr"
        mi.Bitmap(
            np.zeros((4, 4, 3), dtype=np.float32), pixel_format=mi.Bitmap.PixelFormat.RGB
        ).write(str(path))
        with pytest.raises(ValueError, match="expected an 8-bit source frame"):
            read_source_coverage(path)
