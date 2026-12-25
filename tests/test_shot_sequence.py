"""Overlapped rendering: same pixels as one process, one trace at a time, resumable."""

import fcntl
import json
import time
from pathlib import Path

import numpy as np
import pytest

from celcam.determinism import configure
from celcam.imageio import read_exr
from celcam.shot.run import run_shot
from celcam.shot.sequence import render_sequence, run_overlapped
from celcam.shot.spec import load_shot
from shot_fixture import f_marker, make_loaded

VARIANT = "llvm_ad_spectral"


SHOT = """
name = "fixture"
seed = 40
[film]
format = "standard_16"
[stock]
id = "kodak_vision3_500t"
stand_in_for = "test"
[lens]
f_number = 5.6
focus_layer = "fig"
[stand]
field_width_mm = 304.8
[[layers]]
kind = "background"
name = "bg"
image = "bg.png"
[[layers]]
kind = "cel"
name = "fig"
ink = "fig_ink.png"
paint_id = "fig_paint.png"
palette = { 1 = "#0a0a0a" }
"""


def _agreement(a: Path, b: Path) -> float:
    """Fraction of values equal to 0.1%. The multi-threaded CPU backend is not exactly
    repeatable: one process rendering a frame twice can differ in a few percent of the
    values, so equality cannot be asked for. Another seed agrees almost nowhere."""
    x, y = read_exr(a).data, read_exr(b).data
    return float(np.mean(np.isclose(x, y, rtol=1e-3, atol=1e-9)))


def _trace(task: tuple[str, int]) -> None:
    """Stands in for a render: fails if two processes are ever inside the gate at once."""
    from celcam import render

    directory, index = task
    with render._trace_gate, open(f"{directory}/card", "w") as card:
        fcntl.flock(card, fcntl.LOCK_EX | fcntl.LOCK_NB)
        time.sleep(0.05)
    if index == 2 and Path(directory, "fail").exists():
        raise ValueError("frame 2 is broken")
    Path(directory, f"done{index}").touch()


def test_only_one_process_traces_at_a_time(tmp_path):
    tasks = [(str(tmp_path), i) for i in range(9)]
    assert run_overlapped(_trace, tasks, jobs=3, variant=VARIANT, thread_count=1) == 9


def test_failure_is_raised_and_stops_new_frames(tmp_path):
    (tmp_path / "fail").touch()
    tasks = [(str(tmp_path), i) for i in range(40)]
    with pytest.raises(ValueError, match="frame 2 is broken"):
        run_overlapped(_trace, tasks, jobs=2, variant=VARIANT, thread_count=1)
    assert len(list(tmp_path.glob("done*"))) < 10


def test_keep_going_stops_new_frames(tmp_path):
    answers = iter([True, True, True])
    tasks = [(str(tmp_path), i) for i in range(40)]
    done = run_overlapped(
        _trace,
        tasks,
        jobs=2,
        variant=VARIANT,
        thread_count=1,
        keep_going=lambda: next(answers, False),
    )
    assert done == 3 == len(list(tmp_path.glob("done*")))


def test_pixels_match_one_process_and_finished_frames_are_skipped(tmp_path):
    configure(VARIANT)
    make_loaded(tmp_path, {"fig": f_marker()})  # writes the artwork
    shot = tmp_path / "shot.toml"
    shot.write_text(SHOT)
    rows = [{"shot": str(shot), "seed": None, "exposures": []} for _ in range(3)]
    out = tmp_path / "out"
    options = {"width": 64, "spp": 4, "variant": VARIANT}
    assert render_sequence(rows, out, jobs=2, thread_count=1, **options) == 3

    loaded = load_shot(shot)
    for i in range(3):
        alone = tmp_path / f"alone{i}"
        run_shot(loaded, alone, seed=40 + i, diagnostics=False, **options)
        for name in ("print_k75p_linear.exr", "negative_exposure_sum.exr"):
            assert _agreement(out / f"f{i:04d}" / name, alone / name) > 0.9
        assert json.loads((out / f"f{i:04d}/metrics.json").read_text())["render"]["seed"] == (
            40 + i
        )
        assert not (out / f"f{i:04d}/work").exists()
    name = "print_k75p_linear.exr"
    assert _agreement(out / "f0000" / name, out / "f0001" / name) < 0.5

    (out / "f0001/metrics.json").unlink()
    seen: list[int] = []
    render_sequence(
        rows,
        out,
        jobs=2,
        thread_count=1,
        on_done=lambda task, seconds: seen.append(task.index),
        **options,
    )
    assert seen == [1]


def test_extra_exposures_are_refused(tmp_path):
    rows = [{"shot": "a.toml", "seed": None, "exposures": [("b.toml", 0.3)]}]
    with pytest.raises(ValueError, match="extra exposures"):
        render_sequence(rows, tmp_path, width=64, spp=1, variant=VARIANT)
