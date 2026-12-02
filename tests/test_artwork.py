"""Fast unit tests for the p1-03 artwork-on-a-plane scene builder.

No rendering -- these exercise ``celcam.scene.artwork`` directly. The
render-grounded physics claims (does the texture path actually match p1-01's
lift, does a hard edge blend spectra rather than RGB) live in
``f32_artwork_plane`` (``celcam validate``), with their measurements recorded
in ``probes/artwork_plane_noise.py``; this file is the tight loop guarding the
pure-function behaviour and the "never raw=true" contract underneath it.
"""

from __future__ import annotations

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.scene.artwork import artwork_plane_scene, srgb_encode, write_artwork_png
from celcam.scene.build import to_dict
from celcam.scene.spec import BandSpec


@pytest.fixture(autouse=True)
def _variant() -> None:
    configure()


class TestSrgbEncode:
    def test_endpoints_are_exact(self) -> None:
        # 0 and 1 map to themselves under any monotonic gamma curve -- the
        # property f32_artwork_plane's tolerances rely on (see that fixture's
        # module comment): the texels it uses are always exactly 0.0 or 1.0.
        black = np.zeros((1, 1, 3))
        white = np.ones((1, 1, 3))
        assert srgb_encode(black) == pytest.approx(0.0)
        assert srgb_encode(white) == pytest.approx(1.0)

    def test_monotone_and_bounded(self) -> None:
        linear = np.linspace(0.0, 1.0, 50).reshape(1, 50, 1).repeat(3, axis=2)
        encoded = srgb_encode(linear)
        assert np.all(encoded >= 0.0) and np.all(encoded <= 1.0)
        assert np.all(np.diff(encoded[0, :, 0]) >= 0.0)

    def test_clamps_out_of_range_input(self) -> None:
        assert srgb_encode(np.array([[[1.5, -0.5, 0.5]]]))[0, 0, 0] == pytest.approx(1.0)
        assert srgb_encode(np.array([[[1.5, -0.5, 0.5]]]))[0, 0, 1] == pytest.approx(0.0)


class TestWriteArtworkPng:
    def test_round_trips_primary_colours(self, tmp_path) -> None:
        import mitsuba as mi

        texels = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        path = write_artwork_png(texels, tmp_path / "art.png")
        assert path.exists()

        bitmap = mi.Bitmap(str(path))
        # A real 8-bit PNG is tagged sRGB by Mitsuba's own reader
        # (src/core/bitmap.cpp:1785) -- this is what makes the downstream
        # bitmap texture (raw=False) decode it rather than treat it as
        # already-linear.
        assert bool(bitmap.srgb_gamma()) is True

        raw_bytes = np.array(bitmap, dtype=np.float64) / 255.0
        assert raw_bytes[0, 0] == pytest.approx([1.0, 0.0, 0.0])
        assert raw_bytes[0, 1] == pytest.approx([0.0, 1.0, 0.0])

    def test_rejects_wrong_shape(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="h, w, 3"):
            write_artwork_png(np.zeros((2, 2)), tmp_path / "bad.png")


class TestArtworkPlaneScene:
    def test_never_sets_raw_true(self, tmp_path) -> None:
        """Regression guard: raw=true would silently disable both the sRGB
        decode and the spectral upsample (bitmap.cpp:85-90), turning artwork
        into meaningless coefficients. See the p1-03 card and
        celcam.scene.artwork's module docstring for why this is a hard rule.
        """
        texels = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        path = write_artwork_png(texels, tmp_path / "art.png")
        for filter_type in ("nearest", "bilinear"):
            spec = artwork_plane_scene(
                f"regression_{filter_type}",
                path,
                [BandSpec.flat("flat", 400.0, 700.0)],
                filter_type=filter_type,
                width=4,
                height=4,
            )
            scene_dict = to_dict(spec)
            reflectance = scene_dict["plane"]["bsdf"]["reflectance"]
            assert reflectance["type"] == "bitmap"
            assert reflectance["raw"] is False
            # format="uint8" throws in spectral variants (bitmap.cpp:223-227);
            # never set it explicitly, and definitely never as a workaround for
            # raw (see the card's "two verified traps").
            assert "format" not in reflectance

    def test_uses_orthographic_sensor_matching_plane_extent(self, tmp_path) -> None:
        # The exact texel<->pixel mapping the fixture depends on requires the
        # rectangle's default [-1,1]^2 extent to line up with the sensor's own
        # fixed footprint -- which only holds for a square film (aspect=1);
        # see artwork_plane_scene's docstring.
        texels = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        path = write_artwork_png(texels, tmp_path / "art.png")
        spec = artwork_plane_scene(
            "regression_ortho",
            path,
            [BandSpec.flat("flat", 400.0, 700.0)],
            width=8,
            height=8,
        )
        assert spec.sensor.type == "orthographic"
        assert "to_world" not in spec.objects["plane"]
