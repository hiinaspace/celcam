"""Pure-logic tests for p22-06 (the falling-petal gel/de-remjet benchmark).

No rendering here -- see ``docs/tasks/p22-06-petal-effects-benchmark.md``
acceptance section for the render-backed probe/smoke/production commands.
This module pins the arithmetic that the benchmark's checks depend on:
gel-axis configuration, the resolution ladder's derived pitch, the pure-
arithmetic antihalation impulse response (check ``f``'s non-rendered sibling,
per the task card), and the code-value helper.
"""

from __future__ import annotations

import numpy as np

from celcam.benchmark.petal_effects import (
    GEL_NOMINAL_MATERIAL,
    GEL_TAU_LEVELS,
    GEL_TAU_NOMINAL,
    OPAQUE_GEL_CONFIG,
    RESOLUTION_LADDER,
    GelConfig,
    _code_values,
    _dilate,
    _sigma_s_for_tau,
    gel_axis_configs,
)
from celcam.film.negative import ANTIHALATION_STATES, HalationSpec, apply_halation
from celcam.optics.film_format import LEGACY_20MM_DIAGONAL
from celcam.optics.film_plane import film_pixel_pitch_um
from celcam.scene.gel import GELS, scattering_ratio


def test_dilate_grows_a_single_pixel_by_the_given_radius() -> None:
    mask = np.zeros((11, 11), dtype=bool)
    mask[5, 5] = True
    grown = _dilate(mask, 3)
    assert grown[5, 5]
    assert grown[2, 5] and grown[8, 5] and grown[5, 2] and grown[5, 8]
    assert not grown[1, 5]
    assert int(np.sum(grown)) == 7 * 7


def test_dilate_zero_radius_is_identity() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    mask[0, 0] = True
    assert np.array_equal(_dilate(mask, 0), mask)


def test_code_values_are_8bit_and_monotone() -> None:
    rgb = np.array([[[0.0, 0.18, 1.0]]])
    values = _code_values(rgb)
    assert values.shape == rgb.shape
    assert values[0, 0, 0] == 0.0
    assert values[0, 0, 2] == 255.0
    assert 0.0 < values[0, 0, 1] < 255.0
    # sRGB-encoded 0.18 is well above linear midtone: monotone in the input.
    brighter = _code_values(np.array([[[0.0, 0.5, 1.0]]]))
    assert brighter[0, 0, 1] > values[0, 0, 1]


def test_gel_axis_configs_is_off_plus_six_gel_bearing() -> None:
    configs = gel_axis_configs()
    assert configs[0].label == "off"
    assert not configs[0].is_gel_on
    gel_on = [c for c in configs if c.is_gel_on]
    assert len(gel_on) == 6
    # Four materials at the nominal tau...
    at_nominal = [c for c in gel_on if c.tau == GEL_TAU_NOMINAL]
    assert {c.material for c in at_nominal} == set(GELS)
    # ...plus the two non-nominal depth points on the nominal material only,
    # tau=1.20 not repeated (it is already the "intermediate" material entry).
    depth_only = [c for c in gel_on if c.material == GEL_NOMINAL_MATERIAL]
    assert {c.tau for c in depth_only} == set(GEL_TAU_LEVELS)
    assert len(configs) == 7


def test_sigma_s_for_tau_matches_the_card_table() -> None:
    # tau = sigma_s * GEL_THICKNESS_M (2mm): tau 0.40/1.20/3.00 is
    # sigma_s 200/600/1500 per metre, per the task card's physics section.
    assert abs(_sigma_s_for_tau(0.40) - 200.0) < 1e-9
    assert abs(_sigma_s_for_tau(1.20) - 600.0) < 1e-9
    assert abs(_sigma_s_for_tau(3.00) - 1500.0) < 1e-9


def test_gel_config_reads_exponent_and_anisotropy_from_the_named_preset() -> None:
    intermediate = GelConfig("intermediate", "intermediate", GEL_TAU_NOMINAL)
    exponent, anisotropy = GELS["intermediate"]
    assert intermediate.exponent == exponent
    assert intermediate.anisotropy == anisotropy
    off = GelConfig("off", None, None)
    assert off.sigma_s_per_m == 0.0
    assert not off.is_gel_on


def test_opaque_gel_config_uses_the_nominal_material_at_a_deeply_opaque_tau() -> None:
    assert OPAQUE_GEL_CONFIG.material == GEL_NOMINAL_MATERIAL
    assert OPAQUE_GEL_CONFIG.tau is not None
    assert OPAQUE_GEL_CONFIG.sigma_s_per_m == _sigma_s_for_tau(OPAQUE_GEL_CONFIG.tau)
    # tau=60 at 2mm thickness is sigma_t*thickness=60, exp(-60) is zero to
    # every bit of a float64 -- deeply beyond the Fresnel-bound antihalation
    # numbers this card is otherwise measuring in the low single percent.
    assert OPAQUE_GEL_CONFIG.tau == 60.0


def test_resolution_ladder_pitches_match_film_pixel_pitch_um() -> None:
    # docs/CONVENTIONS.md: the film pitch follows from the diagonal and the
    # rendered aspect, not a hand-written constant. The three ladder rungs are
    # pinned here so a change to the petal FILM_FORMAT or the ladder sizes cannot
    # silently drift from the card's own stated 31.25/15.625/7.8125 um/px.
    expected = (31.25, 15.625, 7.8125)
    for (width, height), pitch in zip(RESOLUTION_LADDER, expected, strict=True):
        assert abs(film_pixel_pitch_um(LEGACY_20MM_DIAGONAL, width, height) - pitch) < 1e-9


def test_antihalation_ladder_is_monotone_in_energy_beyond_3px_pure_arithmetic() -> None:
    """The non-rendered sibling of check ``f``: an impulse through ``apply_halation``.

    Reproduces the card's physics-section table at the accepted clip's own
    31.25 um/px pitch: energy beyond r=3px rises monotonically
    remjet -> half_suppressed -> none, and stays a low-contrast, sub-2% effect
    at this pitch (0.432 / 0.713 / 1.124 % measured there). This does not
    require a render: ``apply_halation`` is deterministic given an exposure
    array and a ``HalationSpec``.
    """
    size = 41
    pixel_size_um = 31.25
    impulse = np.zeros((size, size, 3), dtype=np.float64)
    impulse[size // 2, size // 2] = 1.0e6
    yy, xx = np.indices((size, size))
    radius = np.hypot(xx - size // 2, yy - size // 2)
    outside_3px = radius > 3.0

    fractions = []
    for state in ("remjet", "half_suppressed", "none"):
        spec = HalationSpec(halation_strength=ANTIHALATION_STATES[state])
        result = apply_halation(impulse, pixel_size_um, spec)
        total = float(np.sum(result))
        outside = float(np.sum(result[outside_3px]))
        fractions.append(outside / total)

    assert fractions[0] < fractions[1] < fractions[2]
    # Low-contrast at this pitch: all three stay under a few percent, matching
    # the card's "0.432/0.713/1.124%"-scale table rather than a large effect.
    assert all(0.0 < f < 0.10 for f in fractions)


def test_scattering_ratio_predicts_mie_bluer_than_neutral() -> None:
    # check c's direction, tied to gel.py's closed form rather than hardcoded:
    # mie (exponent 0.5) must scatter blue relative to red more than neutral
    # (exponent 0.0, a flat/grey diffuser) does.
    mie_exponent, _ = GELS["mie"]
    neutral_exponent, _ = GELS["neutral"]
    assert scattering_ratio(exponent=neutral_exponent) == 1.0
    assert scattering_ratio(exponent=mie_exponent) > scattering_ratio(exponent=neutral_exponent)


def test_mie_and_neutral_share_anisotropy_but_not_exponent() -> None:
    # The only pair in GELS sharing an anisotropy -- exactly why check c uses
    # them, and exactly why check a's mie/neutral comparison is an equality
    # rather than an ordering.
    mie_exponent, mie_g = GELS["mie"]
    neutral_exponent, neutral_g = GELS["neutral"]
    assert mie_g == neutral_g
    assert mie_exponent != neutral_exponent
