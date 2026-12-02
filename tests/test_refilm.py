"""refilm: per-pass exposure scales, sweeps and the plate-filter hook (R7), on tiny plates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.imageio import SpectralImage, write_exr
from celcam.optics.film_format import film_format
from celcam.shot.plates import combine_plates
from celcam.shot.refilm import parse_scales, parse_sweep, refilm, sweep_refilm

HERO = Path(__file__).resolve().parents[1] / "shots" / "night_street.toml"
WIDTH = 64


@pytest.fixture(scope="module", autouse=True)
def _variant():
    configure("llvm_ad_spectral")


RATIOS = {"headlight": 24.0, "windows": 12.0, "neon": 32.0}


def _shot_dir(tmp: Path) -> tuple[Path, dict[str, np.ndarray]]:
    fmt = film_format("academy_35")
    h = fmt.height_px(WIDTH)
    rng = np.random.default_rng(3)
    plates = {"main": np.full((h, WIDTH, 3), 0.02) * (1 + 0.1 * rng.random((h, WIDTH, 3)))}
    for i, name in enumerate(RATIOS):
        p = np.zeros((h, WIDTH, 3))
        p[4 + 3 * i : 10 + 3 * i, 8:30] = 0.01 * (i + 1)
        plates[name] = p
    # What the EXRs hold is float32: use the rounded values as ground truth.
    plates = {k: v.astype(np.float32).astype(np.float64) for k, v in plates.items()}
    shot = tmp / "shot"
    shot.mkdir()
    for name, p in plates.items():
        write_exr(
            SpectralImage(p.astype(np.float32), ("R", "G", "B")),
            shot / f"negative_exposure_{name}.exr",
        )
    (shot / "print_k75p.png").write_bytes(b"x")
    metrics = {
        "outputs": {
            "negative_exposure_plate_sha256": {
                n: hashlib.sha256(
                    (shot / f"negative_exposure_{n}.exr").read_bytes()
                ).hexdigest()
                for n in plates
            }
        },
        "spec_file": str(HERO),
        "format": {"name": "academy_35"},
        "render": {"seed": 7, "film_pitch_um": fmt.pitch_um(WIDTH, h)},
        "exposure": {"passes": [{"name": n, "exposure_ratio": r} for n, r in RATIOS.items()]},
    }
    (shot / "metrics.json").write_text(json.dumps(metrics))
    return shot, plates


def _linear(res: dict) -> np.ndarray:
    return res["_linear"]


def test_parsers():
    assert parse_scales(["neon=0.5", "headlight=2"]) == {"neon": 0.5, "headlight": 2.0}
    assert parse_sweep("neon=0.5,1,2") == ("neon", [0.5, 1.0, 2.0])
    with pytest.raises(ValueError):
        parse_scales(["neon"])


def test_pass_scale_two_is_the_plate_doubled(tmp_path):
    shot, plates = _shot_dir(tmp_path)
    scaled = refilm(shot, {"compress": tmp_path / "a"}, pass_scales={"neon": 2.0})
    doubled = refilm(
        shot,
        {"compress": tmp_path / "b"},
        plates={**plates, "neon": 2.0 * plates["neon"]},
    )
    np.testing.assert_array_equal(_linear(scaled), _linear(doubled))
    unit = refilm(shot, {"compress": tmp_path / "c"})
    assert not np.array_equal(_linear(unit), _linear(scaled))
    meta = json.loads((tmp_path / "a" / "metrics.json").read_text())
    assert meta["effective_exposure_ratio"]["neon"] == 64.0
    assert meta["effective_exposure_ratio"]["headlight"] == 24.0
    assert meta["pass_exposure_scale"]["main"] == 1.0


def test_total_is_the_sum_of_linear_scaled_plates():
    a, b = np.full((2, 2, 3), 1.0), np.full((2, 2, 3), 3.0)
    total, used = combine_plates({"main": a, "neon": b}, scales={"neon": 0.5})
    np.testing.assert_allclose(total, 1.0 + 1.5)
    np.testing.assert_allclose(used["neon"], 1.5)
    with pytest.raises(ValueError, match="unknown"):
        combine_plates({"main": a}, scales={"neon": 2.0})


def test_sweep_writes_one_directory_per_value_with_effective_ratio(tmp_path):
    shot, _ = _shot_dir(tmp_path)
    out = tmp_path / "sweep"
    written = sweep_refilm(shot, out, ("neon", [0.5, 1.0, 2.0]), pass_scales={"headlight": 0.5})
    assert sorted(p.name for p in out.iterdir()) == ["neon_x0.5", "neon_x1", "neon_x2"]
    assert set(written) == {"x0.5", "x1", "x2"}
    ratios = []
    for tag in ("x0.5", "x1", "x2"):
        d = out / f"neon_{tag}"
        assert (d / "print_k75p.png").exists()
        meta = json.loads((d / "metrics.json").read_text())
        ratios.append(meta["effective_exposure_ratio"]["neon"])
        assert meta["effective_exposure_ratio"]["headlight"] == 12.0
    assert ratios == [16.0, 32.0, 64.0]
    with pytest.raises(ValueError, match="unknown pass"):
        sweep_refilm(shot, out, ("nope", [1.0]))


def test_default_chain_is_the_shots_declared_film(tmp_path):
    shot, _ = _shot_dir(tmp_path)
    refilm(shot, {"compress": tmp_path / "d"})
    meta = json.loads((tmp_path / "d" / "metrics.json").read_text())
    assert meta["grain_structure"] == "dye_cloud"
    assert meta["print_mtf"] == "kodak_2383_datasheet"


def test_plate_filter_hook_acts_on_one_plate_before_the_sum(tmp_path):
    shot, plates = _shot_dir(tmp_path)

    seen = {}

    class Half:
        def __call__(self, plate, pitch_um, geometry):
            seen["pitch"] = pitch_um
            seen["geometry"] = geometry
            return 0.5 * plate

    filtered = refilm(shot, {"compress": tmp_path / "e"}, plate_filters={"neon": [Half()]})
    scaled = refilm(shot, {"compress": tmp_path / "f"}, pass_scales={"neon": 0.5})
    np.testing.assert_array_equal(_linear(filtered), _linear(scaled))
    assert seen["pitch"] == pytest.approx(
        film_format("academy_35").pitch_um(WIDTH, plates["main"].shape[0])
    )
    assert seen["geometry"].fmt.name == "academy_35"
    meta = json.loads((tmp_path / "e" / "metrics.json").read_text())
    assert meta["plate_filters"] == {"neon": ["Half"]}
