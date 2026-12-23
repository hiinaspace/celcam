"""Draft previews must be the preview, evaluated faster."""

from __future__ import annotations

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.film import HalationSpec
from celcam.film.negative import apply_halation
from celcam.shot import draft
from celcam.shot.preview import build_plates, film_chain
from shot_fixture import AUTH_H, AUTH_W, make_loaded, render_raw

WIDTH = 96


@pytest.fixture(scope="module", autouse=True)
def _variant():
    configure("llvm_ad_spectral")


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CELCAM_DRAFT_CACHE", str(tmp_path / "draft"))


def test_film_blur_matches_apply_halation():
    exposure = np.random.default_rng(3).random((90, 121, 3)) ** 6
    for pitch in (10.0, 43.0):
        got = draft.film_blur(exposure, pitch, HalationSpec())
        ref = apply_halation(exposure, pitch, HalationSpec())
        # The halo blurs an already blurred frame there and the raw frame's reflection
        # here, so only the border can differ.
        assert got[20:-20, 20:-20] == pytest.approx(ref[20:-20, 20:-20], rel=2e-3)
        assert got.mean() == pytest.approx(ref.mean(), rel=1e-3)


def _glow_shot(tmp):
    from test_preview import _shot

    loaded = _shot(tmp)
    film = loaded.spec.film.model_copy(update={"grain": True, "halation": True})
    return loaded.model_copy(update={"spec": loaded.spec.model_copy(update={"film": film})})


def test_draft_matches_the_preview(tmp_path):
    loaded = _glow_shot(tmp_path)
    built = build_plates(loaded, WIDTH)
    ref, *_ = film_chain(built.plates, loaded.spec, built.geometry, 7)
    for _ in range(2):  # cold, then from the layer cache (stored as float16)
        got = draft.draft_frame(loaded, WIDTH, seed=7)
        for name, plate in built.plates.items():
            # Layers are stored as float16 (5e-4 per value); where a cel edge covers most of
            # a pixel the small remainder magnifies it. Measured worst pixel: 2.2e-3.
            assert got.plates[name] == pytest.approx(plate, rel=4e-3, abs=1e-6 * plate.max())
        # One 8-bit step near mid grey is about 0.004 in linear light.
        assert np.abs(got.linear - ref)[4:-4, 4:-4].max() < 0.012
        assert np.abs(got.linear - ref).mean() < 0.001


def test_raised_layer_frames_and_blurs_like_the_tracer(tmp_path):
    """The tracer cuts a raised sheet down and perspective enlarges it again; the preview once
    did only the first half, and kept the sheet sharp."""
    mark = np.zeros((AUTH_H, AUTH_W), dtype=bool)
    mark[: AUTH_H // 3, : AUTH_W // 3] = True
    loaded = make_loaded(tmp_path, {"mid": np.zeros_like(mark), "top": mark})
    layers = list(loaded.spec.layers)
    layers[2] = layers[2].model_copy(update={"elevation_mm": 250.0})
    lens = loaded.spec.lens.model_copy(update={"focus_layer": "mid", "f_number": 4.0})
    spec = loaded.spec.model_copy(update={"layers": layers, "lens": lens})
    loaded = loaded.model_copy(update={"spec": spec})
    traced = np.asarray(render_raw(loaded, tmp_path, width=64, spp=256))[..., 1]
    for plate in (
        build_plates(loaded, 64).plates["main"][..., 1],
        draft.draft_plates(loaded, 64)[0]["main"][..., 1],
    ):
        a, b = (p / np.median(p[-20:, -20:]) for p in (plate, traced))
        # Edge position and width along a row and a column through the mark.
        for ea, eb in (
            (a[4:10].mean(0), b[4:10].mean(0)),
            (a[:, 4:10].mean(1), b[:, 4:10].mean(1)),
        ):
            for level in (0.3, 0.5, 0.7):
                assert np.argmax(ea > level) == pytest.approx(np.argmax(eb > level), abs=1)


def test_defocused_light_grows_like_the_tracer(tmp_path):
    """Racking the film off focus enlarges the glow as well as softening it."""
    from celcam.film import load_vision3_500t
    from celcam.render import render
    from celcam.scene.cel_import import write_png_rgba
    from celcam.shot.run import Timings, render_layers
    from celcam.shot.scene import t_scene, write_opacity_png
    from celcam.shot.spec import GelDecl, TPass
    from celcam.shot.tframe import resolve_tpass

    mask = np.zeros((AUTH_H, AUTH_W), dtype=bool)
    for frac in (0.12, 0.88):
        at = round(AUTH_W * frac)
        mask[AUTH_H // 3 : -(AUTH_H // 3), at - AUTH_W // 100 : at + AUTH_W // 100] = True
    write_png_rgba(np.repeat(mask[..., None] * np.uint8(255), 3, axis=-1), tmp_path / "t.png")
    tp = TPass(
        name="t", mask="t.png", gel=GelDecl(srgb="#ffffff"), exposure_ratio=4.0,
        defocus_frame=0.03,
    )  # fmt: skip
    loaded = make_loaded(tmp_path, {})
    spec = loaded.spec.model_copy(update={"t_passes": [tp]})
    loaded = loaded.model_copy(update={"spec": spec})
    plates, geom = draft.draft_plates(loaded, WIDTH)
    scene = t_scene(
        spec, geom, load_vision3_500t().bands(), resolve_tpass(tp, geom)[0],
        opacity_png=write_opacity_png(mask, tmp_path / "o.png"), spp=1024, seed=1,
        sheet_hw=(geom.field_w_m / 2, geom.field_w_m / 2 * AUTH_H / AUTH_W), name="t",
    )  # fmt: skip
    traced = render_layers(scene, 1024, 1, render, Timings({}), "t").sum(axis=-1)

    def separation(plate):
        line = plate.sum(axis=0)
        x, half = np.arange(WIDTH) + 0.5, WIDTH // 2
        left, right = (np.average(x[s], weights=line[s]) for s in (np.s_[:half], np.s_[half:]))
        return right - left

    got, ref = separation(plates["t"].sum(axis=-1)), separation(traced)
    assert ref > 0.76 * WIDTH + 1.0  # the effect is there to be matched
    assert got == pytest.approx(ref, abs=0.25)


def test_graded_light_mask_exposes_like_the_tracer(tmp_path):
    """A mask averaged over a move gives the average of the exposures at each position."""
    from celcam.film import load_vision3_500t
    from celcam.render import render
    from celcam.scene.cel_import import read_light_mask, write_png_rgba
    from celcam.shot.run import Timings, render_layers
    from celcam.shot.scene import t_scene, write_opacity_png
    from celcam.shot.spec import GelDecl, TPass

    levels = np.zeros((AUTH_H, AUTH_W), np.uint8)
    for i, v in enumerate((255, 128, 32)):
        levels[:, AUTH_W * (2 * i + 1) // 7 : AUTH_W * (2 * i + 2) // 7] = v
    write_png_rgba(np.repeat(levels[..., None], 3, axis=-1), tmp_path / "t.png")
    mask, info = read_light_mask(tmp_path / "t.png", coverage="transmission")
    assert mask.dtype == np.float32
    assert info["soft_pixels"] == int(np.count_nonzero((levels == 128) | (levels == 32)))

    tp = TPass(
        name="t", mask="t.png", coverage="transmission",
        gel=GelDecl(srgb="#ffffff"), exposure_ratio=4.0,
    )  # fmt: skip
    loaded = make_loaded(tmp_path, {})
    spec = loaded.spec.model_copy(update={"t_passes": [tp]})
    loaded = loaded.model_copy(update={"spec": spec})
    plates, geom = draft.draft_plates(loaded, WIDTH)
    scene = t_scene(
        spec, geom, load_vision3_500t().bands(), tp,
        opacity_png=write_opacity_png(mask, tmp_path / "o.png"), spp=1024, seed=1,
        sheet_hw=(geom.field_w_m / 2, geom.field_w_m / 2 * AUTH_H / AUTH_W), name="t",
    )  # fmt: skip
    traced = render_layers(scene, 1024, 1, render, Timings({}), "t").sum(axis=-1)
    for plate in (
        traced,
        plates["t"].sum(axis=-1),
        build_plates(loaded, WIDTH).plates["t"].sum(axis=-1),
    ):
        mid = plate[plate.shape[0] // 3 : -(plate.shape[0] // 3)]
        bar = [
            mid[:, round(WIDTH * (2 * i + 1.5) / 7) + np.arange(-2, 3)].mean() for i in range(3)
        ]
        # The outer bars are equally far from the axis, so lens shading cancels between them.
        assert bar[2] / bar[0] == pytest.approx(32 / 255, rel=0.05)
        assert bar[1] / bar[0] == pytest.approx(128 / 255, rel=0.08)


def test_edited_artwork_is_not_served_from_the_cache(tmp_path):
    from celcam.scene.cel_import import read_png, write_png_rgba

    loaded = _glow_shot(tmp_path)
    before = draft.draft_plates(loaded, WIDTH)[0]["main"]
    write_png_rgba(np.full_like(read_png(tmp_path / "bg.png"), 60), tmp_path / "bg.png")
    after = draft.draft_plates(loaded, WIDTH)[0]["main"]
    assert after.mean() < 0.6 * before.mean()


def test_double_exposure_mixes_main_plates_by_share(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = make_loaded(tmp_path / "a", {}, bg_srgb=(40, 40, 40))
    b = make_loaded(tmp_path / "b", {}, bg_srgb=(200, 200, 200))
    pa, pb = (draft.draft_plates(s, WIDTH)[0]["main"] for s in (a, b))
    mix = draft.draft_frame(a, WIDTH, exposures=[(b, 0.25)]).plates["main"]
    assert mix == pytest.approx(0.75 * pa + 0.25 * pb)
    with pytest.raises(ValueError, match="more than 1"):
        draft.draft_frame(a, WIDTH, exposures=[(b, 1.5)])


def test_cache_is_pruned_oldest_first(tmp_path):
    import os

    root = draft.cache_dir()
    for i in range(4):
        np.save(root / f"{i}.npy", np.zeros(1000, np.uint8))
        os.utime(root / f"{i}.npy", (i, i))
    draft.prune_cache(limit=2500)
    assert sorted(p.name for p in root.glob("*.npy")) == ["2.npy", "3.npy"]
