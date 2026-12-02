"""Lens-front filters wired into shots: declarations, per-plate application, refilm (R7)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from celcam.film import load_vision3_500t
from celcam.optics.front_filter import CrossScreenDecl, FogFilterDecl
from celcam.shot import load_shot
from celcam.shot.front import build_plate_filters, declared_filters, front_filter_geometry
from celcam.shot.plates import combine_plates
from celcam.shot.refilm import front_filter_overrides, parse_cross, refilm
from celcam.shot.spec import ShotSpec
from test_refilm import WIDTH, _linear, _shot_dir, _variant  # noqa: F401
from test_tframe import _geom

HERO = __import__("test_tframe").HERO


def _spec_with(lens_filters=(), neon_filters=()) -> ShotSpec:
    data = load_shot(HERO).spec.model_dump(mode="json")
    data["lens"]["front_filters"] = list(lens_filters)
    data["t_passes"][2]["front_filters"] = list(neon_filters)
    return ShotSpec.model_validate(data)


FOG = {"kind": "fog", "optical_depth": 0.4}
CROSS = {"kind": "cross_screen", "line_pitch_mm": 2.0, "groove_width_um": 50.0}


def test_declarations_parse_and_default_to_none():
    assert load_shot(HERO).spec.lens.front_filters == []
    spec = _spec_with([FOG], [CROSS])
    assert isinstance(spec.lens.front_filters[0], FogFilterDecl)
    assert isinstance(spec.t_passes[2].front_filters[0], CrossScreenDecl)
    assert spec.content_hash() != load_shot(HERO).spec.content_hash()
    with pytest.raises(ValueError):
        _spec_with([{"kind": "fog", "nonsense": 1}])


def test_lens_filters_reach_every_plate_and_pass_filters_only_their_pass():
    spec = _spec_with([FOG], [CROSS])
    declared = declared_filters(spec)
    assert [d.kind for d in declared["main"]] == ["fog"]
    assert [d.kind for d in declared["headlight"]] == ["fog"]
    assert [d.kind for d in declared["neon"]] == ["fog", "cross_screen"]
    _, g = _geom("academy_35")
    chains = build_plate_filters(spec, g, load_vision3_500t())
    assert set(chains) == {"main", "headlight", "windows", "neon"}
    assert build_plate_filters(load_shot(HERO).spec, g, load_vision3_500t()) == {}
    fg = front_filter_geometry(g)
    assert fg.pupil_diameter_mm == g.aperture_diameter_mm


def test_a_filter_on_one_pass_changes_only_that_plate_and_empty_is_identical():
    spec = _spec_with([], [FOG])
    _, g = _geom("academy_35")
    chains = build_plate_filters(spec, g, load_vision3_500t())
    assert set(chains) == {"neon"}
    rng = np.random.default_rng(1)
    plates = {n: rng.random((40, 56, 3)) for n in ("main", "headlight", "windows", "neon")}
    total0, _ = combine_plates(plates)
    total1, _ = combine_plates(plates, filters={}, pitch_um=343.0, geometry=g)
    np.testing.assert_array_equal(total0, total1)
    _, used2 = combine_plates(plates, filters=chains, pitch_um=343.0, geometry=g)
    for n in ("main", "headlight", "windows"):
        np.testing.assert_array_equal(used2[n], plates[n])
    assert not np.array_equal(used2["neon"], plates["neon"])
    assert used2["neon"].sum() <= plates["neon"].sum() * 1.0000001  # energy is not created


def test_parse_cross_and_overrides():
    passes, decl = parse_cross("4pt:pitch_mm=2,groove_um=15,passes=headlight+neon")
    assert passes == ["headlight", "neon"]
    assert (decl.line_pitch_mm, decl.groove_width_um, len(decl.orientations_deg)) == (
        2.0,
        15.0,
        2,
    )
    with pytest.raises(ValueError):
        parse_cross("5pt:pitch_mm=2")
    spec = load_shot(HERO).spec
    names = ["main", "headlight", "windows", "neon"]
    assert front_filter_overrides(spec, names) is None
    out = front_filter_overrides(spec, names, fog=2, cross=["4pt:passes=neon"])
    assert [d.kind for d in out["main"]] == ["fog"]
    assert [d.kind for d in out["neon"]] == ["fog", "cross_screen"]
    with pytest.raises(ValueError, match="unknown pass"):
        front_filter_overrides(spec, names, cross=["4pt:passes=nope"])


def test_refilm_front_filter_overrides_change_only_the_named_plate(tmp_path):
    shot, _ = _shot_dir(tmp_path)
    base = refilm(shot, {"compress": tmp_path / "base"})
    same = refilm(shot, {"compress": tmp_path / "same"}, front_filters={})
    np.testing.assert_array_equal(_linear(base), _linear(same))
    fogged = refilm(shot, {"compress": tmp_path / "fog"}, fog=1)
    assert not np.array_equal(_linear(base), _linear(fogged))
    meta = json.loads((tmp_path / "fog" / "metrics.json").read_text())
    assert set(meta["front_filters"]) == {"main", "headlight", "windows", "neon"}
    kern = meta["front_filters"]["neon"][0]["kernels"][0]
    assert kern["kind"] == "fog" and 0.0 < kern["kernel_sum_per_layer"][0] <= 1.0 + 1e-9
    # Same seed: the grain field is identical, so the only difference is the filter.
    star = refilm(
        shot, {"compress": tmp_path / "x"}, cross=["4pt:pitch_mm=2,groove_um=50,passes=neon"]
    )
    meta = json.loads((tmp_path / "x" / "metrics.json").read_text())
    assert set(meta["front_filters"]) == {"neon"}
    assert meta["front_filters"]["neon"][0]["kernels"][0]["accounting"]["coherent_fraction"] > 0
    assert WIDTH == 64
    assert not np.array_equal(_linear(base), _linear(star))
