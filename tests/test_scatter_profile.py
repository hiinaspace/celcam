"""The 5219 datasheet-fit emulsion-scatter profile and the unchanged default."""

from __future__ import annotations

import json
from importlib.resources import files

import numpy as np
import pytest

from celcam.film.negative import (
    SCATTER_PROFILES,
    HalationSpec,
    apply_halation,
    film_stage_mtf,
    halation_spec_for_scatter_profile,
)

FIT = "kodak_5219_datasheet_fit"


def _digitised() -> dict:
    return json.loads(
        files("celcam").joinpath("data/kodak_5219_mtf_digitized.json").read_text()
    )


def _mtf50(spec: HalationSpec, channel: int) -> float:
    f = np.linspace(0.05, 200, 40000)
    m = film_stage_mtf(spec, channel, f)
    i = int(np.nonzero(m < 0.5)[0][0])
    return float(np.interp(0.5, [m[i], m[i - 1]], [f[i], f[i - 1]]))


def test_profiles_are_declared():
    assert SCATTER_PROFILES == ("model_default", FIT)


def test_default_is_unchanged():
    spec = HalationSpec()
    assert spec.scatter_amount == 1.0
    assert spec.scatter_core_um == (2.2, 2.0, 1.6)
    assert spec.scatter_tail_um == (9.3, 9.7, 9.1)
    assert spec.scatter_tail_weight == (0.78, 0.65, 0.67)
    assert halation_spec_for_scatter_profile("model_default") == spec
    # Film-stage MTF50 recorded in R3 (halation included).
    for channel, expected in enumerate((23.7, 26.77, 28.18)):
        assert _mtf50(spec, channel) == pytest.approx(expected, abs=0.02)


def test_default_pipeline_is_bit_identical():
    rng = np.random.default_rng(3)
    image = rng.random((24, 20, 3))
    base = apply_halation(image, 10.0, HalationSpec())
    named = apply_halation(image, 10.0, halation_spec_for_scatter_profile("model_default"))
    assert np.array_equal(base, named)


def test_fit_changes_only_scatter_fields():
    default, fit = HalationSpec(), halation_spec_for_scatter_profile(FIT)
    for field in (
        "halation_sigma_um",
        "halation_strength",
        "halation_bounces",
        "bounce_decay",
        "renormalize_halation",
    ):
        assert getattr(fit, field) == getattr(default, field), field
    assert fit.scatter_core_um != default.scatter_core_um
    assert fit.scatter_amount == 1.0


def test_unknown_profile_is_an_error():
    with pytest.raises(ValueError, match="unknown scatter profile"):
        halation_spec_for_scatter_profile("sharp")


def test_fit_matches_digitised_points_in_the_band_it_can_reach():
    """30-80 cyc/mm within 3 sigma of the digitisation; below that the model form
    (<= 100 %, no adjacency term) cannot follow the 104-106 % plateau, so it must only
    stay below the curve's ceiling and within 14 points of it."""
    spec = halation_spec_for_scatter_profile(FIT)
    for channel, name in enumerate("RGB"):
        for row in _digitised()["table"]:
            f = row["f_cyc_per_mm"]
            if not 5 <= f <= 80:
                continue
            point = row[name]
            model = float(film_stage_mtf(spec, channel, f)) * 100.0
            if f >= 30:
                assert abs(model - point["response_pct"]) <= 3 * point["sigma_pct"], (name, f)
            else:
                assert model <= 100.0
                assert point["response_pct"] - model <= 14.0, (name, f)


def test_fit_mtf50_is_within_5_percent_of_the_datasheet_trace():
    spec = halation_spec_for_scatter_profile(FIT)
    fit = json.loads(files("celcam").joinpath("data/kodak_5219_scatter_fit.json").read_text())
    trace = fit["mtf50_cyc_per_mm"]["datasheet_trace_absolute_50pct"]
    for channel, name in enumerate("RGB"):
        assert _mtf50(spec, channel) == pytest.approx(trace[name], rel=0.05)
