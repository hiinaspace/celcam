"""The cel importer contract: binary coverage, declared palette, no silent thresholding."""

from __future__ import annotations

import numpy as np
import pytest

from celcam.scene.cel_import import (
    CelImportError,
    import_cel,
    import_cel_arrays,
    parse_hex_colour,
    read_binary_mask,
    require_authoring_oversample,
    srgb_decode,
    write_png_rgba,
)

PALETTE = {1: (200, 40, 40), 2: (110, 30, 50)}


def _arrays(h=16, w=24):
    ink = np.zeros((h, w, 4), dtype=np.uint8)
    ink[4, 2:10] = (10, 10, 20, 255)  # a line of ink
    ids = np.zeros((h, w), dtype=np.uint8)
    ids[6:12, 3:9] = 1
    ids[10:12, 3:9] = 2
    return ink, ids


def test_binary_cel_imports_with_ink_over_paint_and_clear_elsewhere():
    ink, ids = _arrays()
    ink[8, 4] = (255, 255, 255, 255)  # ink over paint wins
    cel = import_cel_arrays("c", ink, ids, PALETTE)
    assert cel.coverage[4, 5] and cel.coverage[7, 5] and not cel.coverage[0, 0]
    srgb = cel.surface_srgb()
    assert tuple(srgb[7, 5]) == PALETTE[1]
    assert tuple(srgb[10, 5]) == PALETTE[2]
    assert tuple(srgb[8, 4]) == (255, 255, 255)
    assert cel.provenance()["clear_acetate_fraction"] == pytest.approx(
        1.0 - cel.coverage.mean()
    )


def test_reflectance_uses_the_repository_lift_convention():
    """Encoded byte -> linear (sRGB EOTF) -> Mitsuba's bitmap texture upsamples it."""
    ink, ids = _arrays()
    cel = import_cel_arrays("c", ink, ids, PALETTE)
    linear = cel.reflectance_linear()
    expected = srgb_decode(np.array(PALETTE[1]) / 255.0)
    np.testing.assert_allclose(linear[7, 5], expected, rtol=0, atol=1e-12)
    assert linear[0, 0].tolist() == [0.0, 0.0, 0.0]


def test_soft_alpha_is_rejected_not_thresholded():
    ink, ids = _arrays()
    ink[5, 12] = (10, 10, 20, 128)  # an antialiased edge texel
    with pytest.raises(CelImportError, match="soft alpha"):
        import_cel_arrays("c", ink, ids, PALETTE)


def test_soft_alpha_is_cut_only_when_declared_and_counted():
    ink, ids = _arrays()
    ink[5, 12] = (10, 10, 20, 128)  # >= 0.5 -> covered
    ink[5, 13] = (10, 10, 20, 127)  # < 0.5 -> clear
    cel = import_cel_arrays("c", ink, ids, PALETTE, coverage="threshold@0.5")
    assert cel.ink_coverage[5, 12] and not cel.ink_coverage[5, 13]
    assert cel.soft_pixels_cut == 2
    assert cel.provenance()["coverage"] == "threshold@0.5"


def test_unknown_coverage_declaration_is_rejected():
    ink, ids = _arrays()
    with pytest.raises(CelImportError, match="coverage must be"):
        import_cel_arrays("c", ink, ids, PALETTE, coverage="threshold@0.3")


def test_ink_without_alpha_channel_is_rejected():
    ink, ids = _arrays()
    with pytest.raises(CelImportError, match="alpha channel"):
        import_cel_arrays("c", ink[..., :3], ids, PALETTE)


def test_premultiplied_alpha_is_validated():
    ink, ids = _arrays()
    cel = import_cel_arrays("c", ink, ids, PALETTE, alpha="premultiplied")
    straight = import_cel_arrays("c", ink, ids, PALETTE, alpha="straight")
    # binary alpha: both conventions agree on every accepted pixel
    assert np.array_equal(cel.surface_srgb(), straight.surface_srgb())
    ink[0, 0] = (9, 0, 0, 0)  # colour with zero alpha is not valid associated alpha
    with pytest.raises(CelImportError, match="premultiplied"):
        import_cel_arrays("c", ink, ids, PALETTE, alpha="premultiplied")


def test_paint_ids_must_be_in_the_declared_palette():
    ink, ids = _arrays()
    ids[0, 0] = 9
    with pytest.raises(CelImportError, match="not in the palette"):
        import_cel_arrays("c", ink, ids, PALETTE)
    with pytest.raises(CelImportError, match="reserved"):
        import_cel_arrays("c", ink, ids, {0: (0, 0, 0), **PALETTE})


def test_png_round_trip_and_hashes(tmp_path):
    ink, ids = _arrays()
    rgba_ids = np.zeros((*ids.shape, 4), dtype=np.uint8)
    for c in range(3):
        rgba_ids[..., c] = ids
    rgba_ids[..., 3] = np.where(ids > 0, 255, 0)
    write_png_rgba(ink, tmp_path / "i.png")
    write_png_rgba(rgba_ids, tmp_path / "p.png")
    cel = import_cel("c", tmp_path / "i.png", tmp_path / "p.png", {1: "#c82828", 2: "#6e1e32"})
    assert np.array_equal(cel.paint_id, ids)
    assert set(cel.source_hashes) == {"ink", "paint_id"}
    # a coloured preview is not an ID map
    rgba_ids[..., 1] = 7
    write_png_rgba(rgba_ids, tmp_path / "p2.png")
    with pytest.raises(CelImportError, match="R == G == B"):
        import_cel("c", tmp_path / "i.png", tmp_path / "p2.png", {1: "#c82828", 2: "#6e1e32"})


def test_binary_mask_reader_rejects_soft_values(tmp_path):
    m = np.zeros((8, 8, 4), dtype=np.uint8)
    m[..., 3] = 255
    m[2:4, 2:4, :3] = 255
    write_png_rgba(m, tmp_path / "m.png")
    mask, info = read_binary_mask(tmp_path / "m.png")
    assert mask.sum() == 4 and info["soft_pixels"] == 0
    m[5, 5, :3] = 100
    write_png_rgba(m, tmp_path / "soft.png")
    with pytest.raises(CelImportError, match="soft alpha"):
        read_binary_mask(tmp_path / "soft.png")
    mask, info = read_binary_mask(tmp_path / "soft.png", coverage="threshold@0.5")
    assert info["soft_pixels"] == 1 and not mask[5, 5]


def test_authoring_must_be_at_least_twice_the_film_sampling():
    assert require_authoring_oversample(1536, 768) == 2.0
    with pytest.raises(CelImportError, match="at least 2x"):
        require_authoring_oversample(1536, 769)


def test_hex_colours():
    assert parse_hex_colour("#c82828") == (200, 40, 40)
    with pytest.raises(CelImportError):
        parse_hex_colour("c82828")


def test_reflectance_texels_u8_matches_the_float_round_trip_bytes(tmp_path):
    """The LUT texture path writes the same bytes the old float64 encode path did."""
    from celcam.scene.artwork import srgb_encode
    from celcam.scene.cel_import import ImportedCel

    rng = np.random.default_rng(0)
    h, w = 64, 80
    ink = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    cov = rng.random((h, w)) < 0.3
    ids = rng.integers(0, 4, (h, w), dtype=np.uint8)
    palette = {1: (0, 0, 0), 2: (255, 255, 255), 3: (13, 200, 77)}
    cel = ImportedCel("t", ink, cov, ids, palette, {}, 0, "binary", "straight")
    old = np.clip(np.round(srgb_encode(cel.reflectance_linear()) * 255.0), 0, 255).astype(
        np.uint8
    )
    assert np.array_equal(cel.reflectance_texels_u8(), old)
    # every possible byte, not just the random ones
    allv = np.arange(256, dtype=np.uint8)
    full = ImportedCel(
        "a",
        np.repeat(allv[None, :, None], 3, axis=2),
        np.ones((1, 256), bool),
        np.zeros((1, 256), np.uint8),
        {},
        {},
        0,
        "binary",
        "straight",
    )
    old = np.clip(np.round(srgb_encode(full.reflectance_linear()) * 255.0), 0, 255).astype(
        np.uint8
    )
    assert np.array_equal(full.reflectance_texels_u8(), old)
