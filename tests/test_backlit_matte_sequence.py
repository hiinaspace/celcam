"""Pure logic for the p22-02 clip. No rendering and no ffmpeg anywhere here.

The claims that need a renderer — that the arms share plates, that the cadence
survives encoding — belong to the benchmark's own mechanical checks.
"""

from __future__ import annotations

import numpy as np
import pytest

from celcam.benchmark.backlit_matte_sequence import (
    BASE_SCALE,
    DEFAULT_GHOSTS,
    DEFOCUS_WEIGHT,
    EXPOSURE_SCALE,
    FOCUS_OFFSET_MM,
    GRAIN,
    HALATION_SCALE,
    SOURCE_FPS,
    Arm,
    _role_totals,
    registration_offsets,
    shift_bilinear,
)


class TestFrozenTuple:
    def test_the_tuple_is_the_one_p22_01_froze(self) -> None:
        """A guard, not a tautology: these are the numbers the card records.

        If someone edits the module constants without editing the card, this is
        what says so.
        """
        assert (FOCUS_OFFSET_MM, DEFOCUS_WEIGHT, EXPOSURE_SCALE) == (2.0, 0.5, 2.0)
        assert (BASE_SCALE, HALATION_SCALE) == (1.0, 1.0)

    def test_the_negatives_own_grain_is_on(self) -> None:
        """A physical model, not the codec's synthesis. See the p22-02 card.

        Measured at 4.14 code values RMS against AV1's 1.31 ceiling, for 35 ms of
        a 358 ms chain. Recorded here so turning it off is a visible decision.
        """
        assert GRAIN is True

    def test_fifteen_fps_is_an_exact_decimation_of_the_source(self) -> None:
        """The reason 15 fps was chosen over 12."""
        assert pytest.approx(30000.0 / 1001.0, rel=1e-12) == SOURCE_FPS
        # 14.985014985..., not 14.985: the source is 30000/1001, so the nominal
        # "15 fps" is itself only nominal. What matters is the *stride*, which is
        # exactly 2, and the encoder is told 15 so the declared cadence check has
        # something to compare against.
        assert pytest.approx(15000.0 / 1001.0, rel=1e-12) == SOURCE_FPS / 2.0
        # 12 fps would need a non-integer stride, which is the whole objection.
        assert pytest.approx(2.4975, rel=1e-4) == SOURCE_FPS / 12.0
        assert not float(SOURCE_FPS / 12.0).is_integer()


class TestShift:
    def test_zero_shift_is_the_identity(self) -> None:
        rng = np.random.default_rng(2211)
        field = rng.random((16, 24))
        np.testing.assert_allclose(shift_bilinear(field, 0.0, 0.0), field, atol=1e-15)

    def test_integer_shift_translates_exactly(self) -> None:
        field = np.zeros((8, 8))
        field[3, 4] = 1.0
        shifted = shift_bilinear(field, 2.0, -1.0)
        assert shifted[5, 3] == pytest.approx(1.0)
        assert np.sum(shifted) == pytest.approx(1.0)

    def test_half_pixel_shift_splits_evenly(self) -> None:
        field = np.zeros((8, 8))
        field[3, 4] = 1.0
        shifted = shift_bilinear(field, 0.5, 0.0)
        assert shifted[3, 4] == pytest.approx(0.5)
        assert shifted[4, 4] == pytest.approx(0.5)

    def test_a_uniform_field_survives_any_shift(self) -> None:
        """Edge replication, not wrap: sliding a cel reveals more of the same cel."""
        field = np.full((12, 12), 0.37)
        for dy, dx in ((0.3, -0.7), (-2.4, 1.1), (0.0, 0.5)):
            np.testing.assert_allclose(shift_bilinear(field, dy, dx), 0.37, atol=1e-12)

    def test_shift_stays_within_the_input_range(self) -> None:
        """Bilinear, so it must not overshoot the way an interpolator would."""
        rng = np.random.default_rng(2212)
        field = rng.random((32, 32))
        shifted = shift_bilinear(field, 0.4, -0.6)
        assert shifted.min() >= field.min() - 1e-12
        assert shifted.max() <= field.max() + 1e-12

    def test_shift_rejects_non_2d(self) -> None:
        with pytest.raises(ValueError, match="expected a 2-D field"):
            shift_bilinear(np.zeros((4, 4, 3)), 0.5, 0.5)


class TestRegistration:
    def test_zero_amplitude_is_a_perfectly_registered_cel(self) -> None:
        assert registration_offsets(5, 0.0, 0) == [(0.0, 0.0)] * 5

    def test_offsets_are_deterministic_in_the_seed(self) -> None:
        assert registration_offsets(8, 0.25, 3) == registration_offsets(8, 0.25, 3)
        assert registration_offsets(8, 0.25, 3) != registration_offsets(8, 0.25, 4)

    def test_offsets_do_not_accumulate(self) -> None:
        """Independent per frame, not a walk: a walk would drift the whole clip.

        Over 4096 frames the mean of an independent draw stays near zero, while a
        random walk's endpoint would be about sqrt(n) times the step.
        """
        offsets = np.array(registration_offsets(4096, 0.25, 11))
        assert offsets.shape == (4096, 2)
        # Standard error of the mean is 0.25/sqrt(4096) = 0.0039; 4 sigma.
        assert np.all(np.abs(offsets.mean(axis=0)) < 4 * 0.25 / np.sqrt(4096))
        np.testing.assert_allclose(offsets.std(axis=0), 0.25, rtol=0.05)

    def test_negative_amplitude_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="nonnegative"):
            registration_offsets(4, -1.0, 0)


class TestArms:
    def test_arms_share_plates_when_they_share_registration(self) -> None:
        """Only registration forces a re-render; the ghost setting is a sum."""
        assert Arm("baseline").plate_key == Arm("no_ghost", ghosts=False).plate_key
        assert Arm("jitter_1px", jitter_px=1.0).plate_key != Arm("baseline").plate_key

    def test_ghosts_are_off_by_default(self) -> None:
        """A decision about the shot, recorded so a silent flip is visible."""
        assert DEFAULT_GHOSTS is False

    def test_an_unrendered_ghost_is_fine_when_no_arm_wants_one(self) -> None:
        """The normal case: ghosts off, so the pass was never shot.

        It used to be shot anyway and thrown away, which was half of every
        clip's GPU time.
        """
        direct = np.full((2, 2, 3), 4.0)
        plates = {role: (direct, None) for role in ("reflected", "light", "defocused")}
        totals = _role_totals(plates, ghosts=False)
        for role in plates:
            np.testing.assert_allclose(totals[role], direct)

    def test_asking_for_a_ghost_that_was_never_rendered_raises(self) -> None:
        """A bug, not a fallback: silently dropping it would look like a look change."""
        direct = np.full((2, 2, 3), 4.0)
        with pytest.raises(ValueError, match="no ghost plate"):
            _role_totals({"light": (direct, None)}, ghosts=True)

    def test_dropping_the_ghost_changes_only_the_ghost_term(self) -> None:
        direct = np.full((2, 2, 3), 4.0)
        ghost = np.full((2, 2, 3), 0.5)
        plates = {role: (direct, ghost) for role in ("reflected", "light", "defocused")}
        with_ghost = _role_totals(plates, ghosts=True)
        without = _role_totals(plates, ghosts=False)
        for role in plates:
            np.testing.assert_allclose(with_ghost[role] - without[role], ghost)
            np.testing.assert_allclose(without[role], direct)
