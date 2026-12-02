"""Fast unit tests — no rendering, milliseconds, safe to run on every save.

These cover the parts a delegated agent is most likely to touch and most likely
to break quietly: unit conversions, spec validation, band arithmetic and metric
behaviour. The physics lives in ``celcam validate``; this is the tight loop.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from celcam import units
from celcam.imageio import SpectralImage
from celcam.metrics import CheckLog, compare_images, rel_error
from celcam.scene.spec import BandSpec, FilmSpec, SceneSpec, canonicalise


class TestUnits:
    def test_mm_roundtrip(self) -> None:
        assert units.to_mm(units.mm(50.0)) == pytest.approx(50.0)

    def test_aperture_radius_from_fstop(self) -> None:
        # 50 mm at f/2 has a 25 mm entrance pupil diameter, so a 12.5 mm radius.
        radius = units.fstop_to_aperture_radius(units.mm(50.0), 2.0)
        assert units.to_mm(radius) == pytest.approx(12.5)

    def test_rejects_nonpositive_fstop(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            units.fstop_to_aperture_radius(0.05, 0.0)


class TestBandSpec:
    def test_flat_band_area(self) -> None:
        assert BandSpec.flat("b", 400.0, 700.0).area == pytest.approx(300.0)

    def test_triangular_band_area(self) -> None:
        # Base 2*half_width, height 1 -> area = half_width.
        assert BandSpec.triangular("b", 550.0, 50.0).area == pytest.approx(50.0)

    def test_mean_radiance_inverts_area(self) -> None:
        band = BandSpec.flat("b", 500.0, 600.0)
        assert band.mean_radiance(band.area * 3.0) == pytest.approx(3.0)

    def test_rejects_mismatched_lengths(self) -> None:
        with pytest.raises(ValidationError, match="wavelengths but"):
            BandSpec(name="b", wavelengths=[400.0, 500.0, 600.0], values=[1.0, 1.0])

    def test_rejects_descending_wavelengths(self) -> None:
        with pytest.raises(ValidationError, match="ascending"):
            BandSpec(name="b", wavelengths=[600.0, 400.0], values=[1.0, 1.0])

    def test_rejects_band_outside_renderable_range(self) -> None:
        # Energy outside 360-830 nm is invisible to the renderer, so a band that
        # extends past it would silently under-report rather than warn.
        with pytest.raises(ValidationError, match="outside the renderer"):
            BandSpec.flat("uv", 200.0, 400.0)


class TestFilmSpec:
    def test_channel_names_follow_declaration_order(self) -> None:
        film = FilmSpec(
            width=4,
            height=4,
            bands=[
                BandSpec.flat("narrow", 540.0, 560.0),
                BandSpec.flat("wide", 400.0, 700.0),
                BandSpec.flat("tri", 500.0, 600.0),
            ],
        )
        # Deliberately non-alphabetical: the renderer emits declaration order,
        # and only the EXR container sorts. See f21.
        assert film.channel_names == ["narrow", "wide", "tri"]

    def test_rgb_film_when_no_bands(self) -> None:
        assert FilmSpec(width=4, height=4).channel_names == ["R", "G", "B"]


class TestSceneSpec:
    def _spec(self, **kwargs) -> SceneSpec:
        base = {
            "name": "t",
            "film": FilmSpec(width=4, height=4),
            "objects": {"e": {"type": "constant"}},
        }
        return SceneSpec(**{**base, **kwargs})

    def test_content_hash_is_stable(self) -> None:
        assert self._spec().content_hash() == self._spec().content_hash()

    def test_content_hash_changes_with_seed(self) -> None:
        assert self._spec().content_hash() != self._spec(seed=7).content_hash()

    def test_rejects_object_without_type(self) -> None:
        with pytest.raises(ValidationError, match="plugin dict"):
            self._spec(objects={"bad": {"radius": 1.0}})

    def test_hashes_native_mitsuba_transforms(self) -> None:
        """A fixture-built scene must be hashable, not just a TOML-loaded one.

        Regression: ``objects`` carries native Mitsuba plugin values, and
        ``model_dump(mode="json")`` raised ``PydanticSerializationError`` on a
        ``ScalarTransform4f``. Every fixture manifest silently lost its scene
        provenance as a result.
        """
        import mitsuba as mi

        # Not relying on a render test having set the variant first: this file is
        # also run with `-m "not render"` by pre-commit, where nothing else does.
        from celcam.determinism import configure

        configure()

        def spec_at(x: float) -> SceneSpec:
            return self._spec(
                objects={
                    "r": {
                        "type": "rectangle",
                        "to_world": mi.ScalarTransform4f().translate([x, 0.0, 0.0]),
                    }
                }
            )

        assert spec_at(1.0).content_hash() == spec_at(1.0).content_hash()
        # The transform's matrix is content: moving the geometry must move the hash.
        assert spec_at(1.0).content_hash() != spec_at(2.0).content_hash()
        assert "__transform4x4__" in str(spec_at(1.0).manifest_dict())

    def test_canonicalise_refuses_unknown_types(self) -> None:
        # Falling back to repr() would embed an object address and make the hash
        # unstable across runs, defeating the reproducibility check it feeds.
        with pytest.raises(TypeError, match="canonicalise"):
            canonicalise({"bad": object()})

    def test_rejects_unknown_field(self) -> None:
        # extra="forbid" turns a typo into an error instead of a silently
        # ignored parameter, which matters most for delegated edits.
        with pytest.raises(ValidationError):
            self._spec(smaple_count=16)


class TestMetrics:
    def test_rel_error_basic(self) -> None:
        assert rel_error(1.1, 1.0) == pytest.approx(0.1)

    def test_check_records_margin(self) -> None:
        log = CheckLog()
        assert log.check("x", 1.05, 1.0, tol=0.1)
        assert log.entries[0]["margin"] == pytest.approx(0.5)

    def test_zero_tolerance_exact_match_is_zero_margin(self) -> None:
        log = CheckLog()
        log.check_absolute("x", 0.0, 0.0, tol=0.0)
        assert log.entries[0]["margin"] == 0.0
        assert log.passed

    def test_failure_is_recorded_not_raised(self) -> None:
        log = CheckLog()
        assert not log.check("x", 2.0, 1.0, tol=0.01)
        assert not log.passed
        assert len(log.failures) == 1

    def test_compare_images_aligns_channels_by_name(self) -> None:
        # The exact hazard from Phase 0: a fresh render carries declaration order,
        # a golden read from EXR carries alphabetical order. Same image, permuted.
        data = np.zeros((2, 2, 3), np.float32)
        data[..., 0], data[..., 1], data[..., 2] = 10.0, 20.0, 30.0
        rendered = SpectralImage(data=data, channels=("narrow", "wide", "tri"))
        permuted = SpectralImage(data=data[..., [0, 2, 1]], channels=("narrow", "tri", "wide"))
        assert compare_images(rendered, permuted).rel_mse == pytest.approx(0.0)

    def test_compare_images_rejects_different_channel_sets(self) -> None:
        a = SpectralImage(data=np.zeros((2, 2, 1), np.float32), channels=("x",))
        b = SpectralImage(data=np.zeros((2, 2, 1), np.float32), channels=("y",))
        with pytest.raises(ValueError, match="channel mismatch"):
            compare_images(a, b)


class TestSpectralImage:
    def test_rejects_channel_count_mismatch(self) -> None:
        with pytest.raises(ValueError, match="channels in data"):
            SpectralImage(data=np.zeros((2, 2, 2), np.float32), channels=("only_one",))

    def test_channel_lookup_error_names_available(self) -> None:
        image = SpectralImage(data=np.zeros((2, 2, 1), np.float32), channels=("a",))
        with pytest.raises(KeyError, match="no channel"):
            image.channel("missing")
