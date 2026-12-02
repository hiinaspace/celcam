"""The R7 sparkle shot: derived spec, pinhole masks (deterministic, small, in-frame)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from celcam.scene.cel_import import read_binary_mask
from celcam.shot import load_shot

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "shots" / "night_street_sparkles.toml"
sys.path.insert(0, str(REPO / "assets/shots/night_street"))


@pytest.mark.parametrize("fmt", ["standard_16", "academy_35"])
def test_sparkles_spec_and_mask(fmt):
    import make_sparkles

    loaded = load_shot(SPEC, format_override=fmt)
    tp = {p.name: p for p in loaded.spec.t_passes}["sparkles"]
    assert tp.defocus_mm == 0.0 and tp.diffusion is None and tp.exposure_ratio >= 400.0
    mask, _ = read_binary_mask(loaded.asset(tp.mask))
    h, w = mask.shape
    assert len(make_sparkles.PINHOLES) == 8
    for x, y in make_sparkles.PINHOLES.values():
        assert mask[int(y * h / make_sparkles.H), int(x * w / make_sparkles.W)]
    assert 1e-5 < mask.mean() < 1e-4
    # Packet v3 changed the base shot to s = 0.5 too (51bc84b).
    base = load_shot(REPO / "shots/night_street.toml", format_override=fmt).spec
    neon = {p.name: p for p in loaded.spec.t_passes}["neon"]
    ref = {p.name: p for p in base.t_passes}["neon"]
    assert neon.defocus_frame == pytest.approx(ref.defocus_frame, rel=1e-8)
    assert neon.diffusion.spread_frame == pytest.approx(ref.diffusion.spread_frame, rel=1e-8)


def test_mask_generator_is_deterministic():
    import make_sparkles

    a = make_sparkles.sparkle_mask(200, 300)
    assert np.array_equal(a, make_sparkles.sparkle_mask(200, 300))
    assert a.any()
