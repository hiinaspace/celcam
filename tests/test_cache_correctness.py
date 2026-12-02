"""Caches never return another frame's or another file's data (tier-A review fixes)."""

from __future__ import annotations

import gc
import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.imageio import SpectralImage, read_exr, write_exr
from celcam.scene.cel_import import (
    import_cel,
    import_cel_arrays,
    sha256_file,
    write_png_rgba,
)
from celcam.shot import load_shot
from celcam.shot.plates import plate_cache_key
from celcam.shot.refilm import refilm
from celcam.shot.run import _cached_bg, _cached_mask, run_shot
from celcam.shot.scene import _cached_asset, _cel_texture_files


@pytest.fixture(scope="module", autouse=True)
def _variant():
    configure("llvm_ad_spectral")


def _arr(v: int) -> np.ndarray:
    return np.full((4, 4, 3), v, np.uint8)


def test_overwrite_sequence_never_returns_another_key(tmp_path):
    """A->x, B->y, B->x, A->z: z must hold A (it used to receive B)."""
    d = tmp_path
    _cached_asset(("A",), d / "x.png", lambda: _arr(10))
    _cached_asset(("B",), d / "y.png", lambda: _arr(20))
    _cached_asset(("B",), d / "x.png", lambda: _arr(20))
    _cached_asset(("A",), d / "z.png", lambda: _arr(10))
    assert (d / "z.png").read_bytes() == _fresh(tmp_path, 10)
    assert (d / "x.png").read_bytes() == (d / "y.png").read_bytes() == _fresh(tmp_path, 20)


def _fresh(tmp_path: Path, v: int) -> bytes:
    from celcam.scene.artwork import write_artwork_u8

    p = tmp_path / f"fresh{v}.png"
    write_artwork_u8(_arr(v), p)
    return p.read_bytes()


def test_destination_is_not_written_through_to_the_cache(tmp_path):
    p = _cached_asset(("K",), tmp_path / "a.png", lambda: _arr(5))
    before = _fresh(tmp_path, 5)
    try:
        with open(p, "wb") as f:  # a hostile caller scribbling on its asset
            f.write(b"junk")
    except PermissionError:
        pass
    q = _cached_asset(("K",), tmp_path / "b.png", lambda: _arr(5))
    assert q.read_bytes() == before


def _palette_cel(tmp: Path, palette: dict, name="c"):
    ink = np.zeros((8, 8, 4), np.uint8)
    ids = np.zeros((8, 8, 4), np.uint8)
    ids[2:6, 2:6] = (1, 1, 1, 255)
    write_png_rgba(ink, tmp / "i.png")
    write_png_rgba(ids, tmp / "p.png")
    return import_cel(name, tmp / "i.png", tmp / "p.png", palette)


def _asset_key(work: Path, path: Path) -> str:
    """plate_cache_key of a scene whose only work asset is ``path``."""
    payload = f'{{"x": "{path}"}}'
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("celcam.shot.plates._manifest_payload", lambda scene: payload)
        return plate_cache_key(None, work)


def test_palette_only_change_gives_different_textures_like_a_fresh_process(tmp_path):
    work = tmp_path / "work"
    assets = work / "assets"
    a = _palette_cel(tmp_path, {1: "#c82828"})
    pa, ma = _cel_texture_files(a, assets)
    ka = _asset_key(work, pa)
    bytes_a = pa.read_bytes()
    cov_a = ma.read_bytes()  # the dest is reused below; snapshot before it is overwritten
    b = _palette_cel(tmp_path, {1: "#2828c8"})
    pb, mb = _cel_texture_files(b, assets)  # same dest path, new palette
    kb = _asset_key(work, pb)
    assert pb.read_bytes() != bytes_a and kb != ka
    pa2, _ = _cel_texture_files(a, assets)  # and back again
    assert pa2.read_bytes() == bytes_a and _asset_key(work, pa2) == ka
    assert cov_a == mb.read_bytes()  # coverage is palette-independent


def test_coverage_only_change_gives_different_coverage_texture(tmp_path):
    ink = np.zeros((8, 8, 4), np.uint8)
    ids = np.zeros((8, 8, 4), np.uint8)
    ids[2:6, 2:6] = (1, 1, 1, 255)
    write_png_rgba(ink, tmp_path / "i.png")
    write_png_rgba(ids, tmp_path / "p.png")
    a = import_cel("c", tmp_path / "i.png", tmp_path / "p.png", {1: "#c82828"})
    ids[2:6, 2:4] = 0
    write_png_rgba(ids, tmp_path / "p2.png")
    b = import_cel("c", tmp_path / "i.png", tmp_path / "p2.png", {1: "#c82828"})
    d = tmp_path / "assets"
    ba = _cel_texture_files(a, d)[1].read_bytes()
    bb = _cel_texture_files(b, d)[1].read_bytes()
    ba2 = _cel_texture_files(a, d)[1].read_bytes()
    assert ba != bb
    assert ba == ba2


def test_array_built_cels_are_keyed_by_content_not_id(tmp_path):
    seen = []
    for i in range(6):  # ids get recycled as cels die
        ink = np.zeros((6, 6, 4), np.uint8)
        ids = np.zeros((6, 6), np.uint8)
        ids[i : i + 2, 1:4] = 1
        cel = import_cel_arrays("c", ink, ids, {1: (200, 40, 40)})
        _, m = _cel_texture_files(cel, tmp_path / f"f{i}")
        seen.append(m.read_bytes())
        del cel
        gc.collect()
    assert len(set(seen)) == 6
    # in-place mutation of the same cel's arrays is reflected too
    cel = import_cel_arrays("c", ink, ids, {1: (200, 40, 40)})
    m1 = _cel_texture_files(cel, tmp_path / "g1")[1].read_bytes()
    cel.paint_id.flags.writeable = True
    cel.paint_id[0, 0] = 1
    m2 = _cel_texture_files(cel, tmp_path / "g2")[1].read_bytes()
    assert m1 != m2


def test_import_cache_hits_cannot_be_poisoned(tmp_path):
    a = _palette_cel(tmp_path, {1: "#c82828"}, name="a")
    pristine = (a.paint_id.copy(), a.ink_coverage.copy(), a.ink_srgb.copy())
    # a caller may even force the arrays writable and scribble on them
    for arr in (a.paint_id, a.ink_coverage, a.ink_srgb):
        arr.setflags(write=True)
        arr[...] = 0 if arr.dtype != np.bool_ else True
    a.palette[1] = (0, 0, 0)  # dicts are private to the caller
    a.source_hashes["ink"] = "bogus"
    b = _palette_cel(tmp_path, {1: "#c82828"}, name="b")
    assert b.palette[1] == (200, 40, 40)
    assert b.source_hashes["ink"] == sha256_file(tmp_path / "i.png")
    assert np.array_equal(b.paint_id, pristine[0])
    assert np.array_equal(b.ink_coverage, pristine[1])
    assert np.array_equal(b.ink_srgb, pristine[2])
    assert not np.shares_memory(a.paint_id, b.paint_id)


def test_background_and_mask_caches_hand_out_copies(tmp_path):
    bg = np.full((6, 6, 3), 90, np.uint8)
    write_png_rgba(bg, tmp_path / "bg.png")
    arr = _cached_bg(tmp_path / "bg.png")
    arr.setflags(write=True)
    arr[...] = 1
    assert (_cached_bg(tmp_path / "bg.png") == 90).all()
    m = np.zeros((6, 6, 4), np.uint8)
    m[..., 3] = 255
    m[1:3, 1:3] = 255
    write_png_rgba(m, tmp_path / "m.png")
    mask, info = _cached_mask(tmp_path / "m.png", "binary")
    pristine = mask.copy()
    mask.setflags(write=True)
    mask[...] = ~mask
    info["sha256"] = "bogus"
    again, info2 = _cached_mask(tmp_path / "m.png", "binary")
    assert np.array_equal(again, pristine) and info2["sha256"] != "bogus"


def test_dest_chmod_and_overwrite_cannot_reach_the_blob_store(tmp_path):
    p = _cached_asset(("S",), tmp_path / "a.png", lambda: _arr(7))
    good = p.read_bytes()
    assert p.stat().st_ino != _blob_of(("S",)).stat().st_ino  # a copy, not a hard link
    p.chmod(0o644)
    with open(p, "r+b") as f:
        f.write(b"junk")
    assert _cached_asset(("S",), tmp_path / "b.png", lambda: _arr(7)).read_bytes() == good


def _blob_of(key):
    from celcam.shot.scene import _blob

    return _blob(key, lambda: _arr(7))


def test_same_size_same_mtime_replacement_is_rehashed(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"A" * 100)
    st = p.stat()
    h1 = sha256_file(p)
    q = tmp_path / "g.bin"
    q.write_bytes(b"B" * 100)
    os.utime(q, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(q, p)  # new inode, same size, same mtime
    assert sha256_file(p) != h1
    # in-place rewrite keeping size and mtime
    st = p.stat()
    h2 = sha256_file(p)
    with open(p, "r+b") as f:
        f.write(b"C" * 100)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert sha256_file(p) != h2


# --- diagnostics=False -> refilm ------------------------------------------------------

HERO = Path(__file__).resolve().parents[1] / "shots" / "night_street.toml"
WIDTH = 96


def _fake(value=0.01):
    def render(scene, seed):
        w, h = scene.film.width, scene.film.height
        names = tuple(f"film_{c}" for c in ("red", "green", "blue"))
        img = SpectralImage(np.full((h, w, 3), value, np.float32), names)
        return types.SimpleNamespace(image=img, seconds=0.0, spec=scene, seed=seed)

    return render


def _run(out, value=0.01, **kw):
    loaded = load_shot(HERO, format_override="academy_35")
    run_shot(
        loaded,
        out,
        width=WIDTH,
        spp=2,
        variant="llvm_ad_spectral",
        render_fn=_fake(value),
        seed=0,
        display_gamut="compress",
        **kw,
    )


def test_diagnostics_off_keeps_refilm_inputs_and_refilm_works(tmp_path):
    out = tmp_path / "fresh"
    _run(out, diagnostics=False)
    assert (out / "negative_exposure_main.exr").exists()
    assert not (out / "DIGITAL_COMPARATOR_flat_composite.png").exists()
    res = refilm(out, {"compress": tmp_path / "re"})
    assert res is not None


def test_refilm_rejects_stale_plates_in_reused_dir(tmp_path):
    out = tmp_path / "reused"
    _run(out, value=0.01, diagnostics=True)
    _run(out, value=0.02, diagnostics=False)  # reuse dir; plates now differ
    refilm(out, {"compress": tmp_path / "ok"})
    # an interrupted later run left a different EXR next to this run's metrics
    other = tmp_path / "other"
    _run(other, value=0.05, diagnostics=False)
    (out / "negative_exposure_main.exr").write_bytes(
        (other / "negative_exposure_main.exr").read_bytes()
    )
    with pytest.raises(ValueError, match="plate hash"):
        refilm(out, {"compress": tmp_path / "bad"})
    (out / "negative_exposure_main.exr").unlink()
    with pytest.raises(FileNotFoundError):
        refilm(out, {"compress": tmp_path / "bad2"})
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["outputs"]["negative_exposure_plate_sha256"]) >= {"main", "sum"}


def test_legacy_metrics_without_plate_hashes_are_refused_unless_opted_in(tmp_path):
    out = tmp_path / "legacy"
    _run(out, diagnostics=False)
    m = json.loads((out / "metrics.json").read_text())
    del m["outputs"]["negative_exposure_plate_sha256"]
    (out / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="no sha256"):
        refilm(out, {"compress": tmp_path / "no"})
    assert refilm(out, {"compress": tmp_path / "yes"}, allow_unverified=True) is not None


def test_plate_is_hashed_and_decoded_from_the_same_bytes(tmp_path, monkeypatch):
    """A swap between the hash check and the decode cannot go unnoticed: the file is read
    exactly once and the decode sees those bytes."""
    from celcam.shot import refilm as rf

    out = tmp_path / "o"
    _run(out, diagnostics=False)
    want = read_exr(out / "negative_exposure_main.exr").data.astype(np.float64)
    other = tmp_path / "other.exr"
    write_exr(SpectralImage(np.full(want.shape, 5.0, np.float32), ("R", "G", "B")), other)
    real_hash = rf.hashlib.sha256

    def swapping_sha256(data=b""):
        (out / "negative_exposure_main.exr").write_bytes(other.read_bytes())
        return real_hash(data)

    monkeypatch.setattr(rf.hashlib, "sha256", swapping_sha256)
    metrics = json.loads((out / "metrics.json").read_text())
    good = real_hash((out / "negative_exposure_main.exr").read_bytes()).hexdigest()
    assert metrics["outputs"]["negative_exposure_plate_sha256"]["main"] == good
    got = rf._plate(out, "main", good)
    assert np.array_equal(got, want)  # the verified bytes, not the swapped file


@pytest.mark.render
def test_production_gpu_accumulation_path_matches_per_chunk_render(tmp_path, monkeypatch):
    """render_fn=None (render_chunked, float64 accumulation) vs one real mi.render per chunk."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    import celcam.shot.run as run_mod
    from shot_fixture import f_marker, make_loaded, render_raw

    monkeypatch.setattr(run_mod, "MAX_WAVEFRONT", 2 * 32 * 24)  # force several chunks
    loaded = make_loaded(tmp_path, {"marker": f_marker()})
    prod = render_raw(loaded, tmp_path, width=32, spp=8, seed=3, render_fn=None)
    from celcam.render import render

    ref = render_raw(loaded, tmp_path, width=32, spp=8, seed=3, render_fn=render)
    assert prod.shape == ref.shape and np.isfinite(prod).all()
    # The CPU (llvm) renderer is not bit-reproducible run to run (atomic scatter order),
    # so the bounds are statistical: a dropped, doubled or mis-weighted chunk moves the total
    # by >= 1/chunks; run-to-run noise measured at ~2e-3 of the peak pixel.
    assert abs(prod.sum() / ref.sum() - 1) < 1e-3
    assert np.abs(prod - ref).max() <= 2e-2 * np.abs(ref).max()


def test_editing_an_imported_cel_never_reuses_or_poisons_textures(tmp_path):
    """Textures are keyed on the cel's current pixels, not its source-file hashes."""
    assets = tmp_path / "work" / "assets"
    pristine = _palette_cel(tmp_path, {1: "#c82828"})
    p0, _ = _cel_texture_files(pristine, assets)
    bytes0 = p0.read_bytes()
    edited = _palette_cel(tmp_path, {1: "#c82828"})
    edited.paint_id.setflags(write=True)
    edited.paint_id[0, 0] = 1  # paint one more pixel, same source files
    pe, _ = _cel_texture_files(edited, assets)
    assert pe.read_bytes() != bytes0  # the edit shows up, no stale texture
    again = _palette_cel(tmp_path, {1: "#c82828"})
    pa, _ = _cel_texture_files(again, assets)
    assert pa.read_bytes() == bytes0  # and a pristine re-import isn't poisoned


def test_null_plate_hash_counts_as_missing(tmp_path):
    out = tmp_path / "nullhash"
    _run(out, diagnostics=False)
    m = json.loads((out / "metrics.json").read_text())
    for k in m["outputs"]["negative_exposure_plate_sha256"]:
        m["outputs"]["negative_exposure_plate_sha256"][k] = None
    (out / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="no sha256"):
        refilm(out, {"compress": tmp_path / "no"})
