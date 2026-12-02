"""Frame-relative T-light controls: resolver, round trips, exclusivity (R7)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from celcam.optics.film_format import film_format
from celcam.shot import load_shot
from celcam.shot.scene import solve_geometry, stack_z, t_scene
from celcam.shot.spec import DiffusionDecl, GelDecl, TPass
from celcam.shot.tframe import (
    alpha_from_spread_frame,
    blur_diameter_um,
    defocus_mm_from_frame,
    exit_pupil,
    frame_from_defocus_mm,
    gate_width_mm,
    resolve_tpass,
    sheet_sigma_um,
    spread_frame_from_alpha,
)

HERO = Path(__file__).resolve().parents[1] / "shots" / "night_street.toml"
WIDTH = 256


def _geom(format_name: str):
    spec = load_shot(HERO, format_override=format_name).spec
    fmt = film_format(format_name)
    z = stack_z(spec)[spec.lens.focus_layer]
    return spec, solve_geometry(spec, fmt, WIDTH, fmt.height_px(WIDTH), z)


def _tp(**kw) -> TPass:
    return TPass(name="p", mask="m.png", gel=GelDecl(srgb="#ffffff"), exposure_ratio=1.0, **kw)


def test_exit_pupil_is_a_plausible_paraxial_image_of_the_stop():
    _, g = _geom("academy_35")
    xp = exit_pupil(g)
    assert 0.5 * g.aperture_diameter_mm < xp.diameter_mm < 3.0 * g.aperture_diameter_mm
    assert 0.5 * g.image_distance_m * 1e3 < xp.to_film_mm < 3.0 * g.image_distance_m * 1e3


def test_same_frame_fraction_is_same_fraction_of_the_gate_on_both_formats():
    frac = 0.01
    offsets = {}
    for name in ("academy_35", "standard_16"):
        _, g = _geom(name)
        mm = defocus_mm_from_frame(frac, g)
        offsets[name] = mm
        assert blur_diameter_um(mm, g) / (gate_width_mm(g) * 1e3) == pytest.approx(
            frac, rel=1e-4
        )
        d = DiffusionDecl(spread_frame=frac)
        alpha = alpha_from_spread_frame(frac, d, g)
        assert sheet_sigma_um(d, alpha, g) / (gate_width_mm(g) * 1e3) == pytest.approx(
            frac, rel=1e-4
        )
    # The film offset is film-plane: the small frame needs about half of the big one's.
    assert offsets["standard_16"] / offsets["academy_35"] == pytest.approx(
        10.26 / 21.95, rel=0.1
    )


def test_absolute_and_relative_forms_round_trip():
    for name in ("academy_35", "standard_16"):
        _, g = _geom(name)
        assert defocus_mm_from_frame(frame_from_defocus_mm(0.5, g), g) == pytest.approx(
            0.5, abs=2e-6
        )
        d = DiffusionDecl()
        assert alpha_from_spread_frame(
            spread_frame_from_alpha(0.004, d, g), d, g
        ) == pytest.approx(0.004, abs=2e-9)


def test_hero_passes_resolve_to_the_owner_selected_half_softening_at_academy():
    spec, g = _geom("academy_35")
    by = {tp.name: resolve_tpass(tp, g) for tp in spec.t_passes}
    assert by["headlight"][0].defocus_mm == 0.6
    # The base shot moved to s = 0.5 in packet v3 (51bc84b).
    assert by["neon"][0].defocus_mm == 0.25
    assert by["neon"][0].diffusion.alpha == 0.002
    assert by["windows"][0] == spec.t_passes[1]  # absolute pass: untouched
    rec = by["neon"][1]
    assert rec["declared_defocus_frame"] == spec.t_passes[2].defocus_frame
    assert rec["resolved_defocus_mm"] == 0.25 and rec["resolved_diffusion_alpha"] == 0.002
    assert rec["resolved_blur_diameter_um"] > 0 and rec["predicted_sheet_sigma_um"] > 0
    # 16 mm resolves to about half the film offset (same fraction of a smaller frame).
    spec16, g16 = _geom("standard_16")
    assert resolve_tpass(spec16.t_passes[2], g16)[0].defocus_mm < 0.3


def test_absolute_and_relative_forms_are_mutually_exclusive():
    with pytest.raises(ValidationError, match="not both"):
        _tp(defocus_mm=0.5, defocus_frame=0.01)
    with pytest.raises(ValidationError, match="not both"):
        DiffusionDecl(alpha=0.004, spread_frame=0.004)
    assert _tp(defocus_frame=0.01).defocus_mm == 0.0
    assert DiffusionDecl(spread_frame=0.004).spread_frame == 0.004
    # A dumped spec (defaults filled in) validates again.
    spec = load_shot(HERO).spec
    assert type(spec).model_validate(spec.model_dump(mode="json")) == spec


def test_scene_builder_refuses_an_unresolved_pass():
    spec, g = _geom("academy_35")
    with pytest.raises(ValueError, match="resolved"):
        t_scene(
            spec,
            g,
            [],
            _tp(defocus_frame=0.01),
            opacity_png=None,
            spp=1,
            seed=0,
            sheet_hw=(0.1, 0.1),
            name="x",
        )
