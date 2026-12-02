"""run_shot plate cache: reuse across output directories via --cache-dir (R7)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.imageio import SpectralImage
from celcam.shot import load_shot
from celcam.shot.run import run_shot

HERO = Path(__file__).resolve().parents[1] / "shots" / "night_street.toml"
WIDTH = 96


@pytest.fixture(scope="module", autouse=True)
def _variant():
    configure("llvm_ad_spectral")


class FakeRender:
    """Constant-plate renderer that counts the full-size (non-metering) renders."""

    def __init__(self) -> None:
        self.big: list[str] = []

    def __call__(self, scene, seed):
        w, h = scene.film.width, scene.film.height
        if w == WIDTH:
            self.big.append(scene.name)
        names = tuple(f"film_{c}" for c in ("red", "green", "blue"))
        img = SpectralImage(np.full((h, w, 3), 0.01, np.float32), names)
        return types.SimpleNamespace(image=img, seconds=0.0, spec=scene, seed=seed)


def _run(loaded, out, **kw):
    fake = FakeRender()
    run_shot(
        loaded,
        out,
        width=WIDTH,
        spp=2,
        variant="llvm_ad_spectral",
        render_fn=fake,
        seed=0,
        display_gamut="compress",
        **kw,
    )
    return fake.big, json.loads((out / "metrics.json").read_text())


def test_cache_dir_reuses_unchanged_passes_across_output_directories(tmp_path):
    loaded = load_shot(HERO, format_override="academy_35")
    first, m1 = _run(loaded, tmp_path / "a")
    assert first == ["shot_main", "t_headlight", "t_windows", "t_neon"]
    cache = tmp_path / "a" / "work" / "cache"
    # Same declaration, another directory: every plate is a hit, nothing is rendered.
    again, m2 = _run(loaded, tmp_path / "b", cache_dir=cache)
    assert again == []
    assert set(m2["exposure"]["cache_hits"]) == {"main", "t_headlight", "t_windows", "t_neon"}
    assert m2["exposure"]["passes"][2]["plate_key"] == m1["exposure"]["passes"][2]["plate_key"]
    # Without --cache-dir the new directory renders everything again.
    fresh, _ = _run(loaded, tmp_path / "c")
    assert len(fresh) == 4


def test_only_the_pass_whose_resolved_parameters_changed_is_rerendered(tmp_path):
    loaded = load_shot(HERO, format_override="academy_35")
    _run(loaded, tmp_path / "a")
    passes = list(loaded.spec.t_passes)
    neon = passes[2]
    assert neon.diffusion is not None
    passes[2] = neon.model_copy(
        update={"diffusion": neon.diffusion.model_copy(update={"spread_frame": 0.0094})}
    )
    changed = loaded.model_copy(
        update={"spec": loaded.spec.model_copy(update={"t_passes": passes})}
    )
    big, m = _run(changed, tmp_path / "b", cache_dir=tmp_path / "a" / "work" / "cache")
    assert big == ["t_neon"]
    neon_rec = m["exposure"]["passes"][2]
    assert neon_rec["declared_spread_frame"] == 0.0094
    assert neon_rec["resolved_diffusion_alpha"] > 0.004
    assert neon_rec["predicted_sheet_sigma_um"] > 0 and neon_rec["gate_width_mm"] > 20
