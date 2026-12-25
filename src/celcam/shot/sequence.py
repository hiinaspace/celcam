"""Full renders of many frames, with CPU and tracing work overlapped.

A traced frame is part transport (the graphics card) and part single-threaded CPU work:
decoding artwork before, and film development and file writes after. In one process each
waits for the other. Here a few processes each render whole frames through the unchanged
:func:`celcam.shot.run.run_shot` and share one lock (:func:`celcam.render.set_trace_gate`),
so one traces while the others prepare or develop. Frames do not depend on each other or
on which process made them, so the output is that of a one-process run.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

#: A worker is replaced after this many frames: decoded artwork is memoised per process,
#: which would grow without limit over a loop whose background or masks change every frame.
FRAMES_PER_WORKER = 12
_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")


def _start_worker(gate: Any, variant: str, thread_count: int | None) -> None:
    """At least two Dr.Jit threads: with one, Mitsuba's EXR writer waits forever for a
    helper thread that does not exist."""
    from celcam.determinism import configure
    from celcam.render import set_trace_gate

    configure(variant, thread_count=None if thread_count is None else max(2, thread_count))
    set_trace_gate(gate)


def _timed(fn: Callable[[Any], object], task: Any) -> float:
    start = time.perf_counter()
    fn(task)
    return time.perf_counter() - start


def run_overlapped(
    fn: Callable[[Any], object],
    tasks: Iterable[Any],
    *,
    jobs: int,
    variant: str,
    thread_count: int | None = None,
    keep_going: Callable[[], bool] = lambda: True,
    on_done: Callable[[Any, float], None] = lambda task, seconds: None,
) -> int:
    """Call ``fn(task)`` for each task on ``jobs`` processes that trace one at a time.

    ``fn`` must be importable by a fresh process (a module-level function). ``keep_going``
    is asked before each task starts; once false, frames under way are finished and no more
    start. After a failure the frames under way are also finished, then it is raised.
    Returns the number of tasks completed.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1, got {jobs}")
    context = get_context("spawn")
    queue = iter(tasks)
    running: dict[Future[float], Any] = {}
    failure: BaseException | None = None
    done = 0
    # Read by the numerical libraries when a worker starts, so set around the whole pool.
    before = {name: os.environ.get(name) for name in _THREAD_VARS}
    os.environ.update(dict.fromkeys(_THREAD_VARS, "1"))
    try:
        with ProcessPoolExecutor(
            jobs,
            mp_context=context,
            initializer=_start_worker,
            initargs=(context.Lock(), variant, thread_count),
            max_tasks_per_child=FRAMES_PER_WORKER,
        ) as pool:
            exhausted = False
            while True:
                while not exhausted and failure is None and len(running) < jobs:
                    if not keep_going():
                        exhausted = True
                        break
                    try:
                        task = next(queue)
                    except StopIteration:
                        exhausted = True
                        break
                    running[pool.submit(_timed, fn, task)] = task
                if not running:
                    break
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    task = running.pop(future)
                    error = future.exception()
                    if error is None:
                        done += 1
                        on_done(task, future.result())
                    elif failure is None:
                        failure = error
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    if failure is not None:
        raise failure
    return done


@dataclass(frozen=True)
class FrameTask:
    """One frame of a sequence, in plain values a worker process can receive."""

    index: int
    shot: str
    out: str
    width: int
    spp: int
    variant: str
    seed: int | None = None
    pass_spp: dict[str, int] = field(default_factory=dict)


def render_frame(task: FrameTask) -> None:
    """Render one frame, keeping the print, the exposures and ``metrics.json``."""
    from celcam.shot.run import run_shot
    from celcam.shot.spec import load_shot

    out = Path(task.out)
    loaded = load_shot(Path(task.shot))
    run_shot(
        loaded,
        out,
        width=task.width,
        spp=task.spp,
        variant=task.variant,
        seed=loaded.spec.seed + task.index if task.seed is None else task.seed,
        pass_spp=task.pass_spp,
        diagnostics=False,
    )
    # Raw plates and derived textures, about 270 MB a frame; the exposure EXRs stay.
    shutil.rmtree(out / "work", ignore_errors=True)


def render_sequence(
    rows: Sequence[dict[str, Any]],
    out: Path,
    *,
    width: int,
    spp: int,
    variant: str,
    jobs: int = 3,
    thread_count: int | None = None,
    keep_going: Callable[[], bool] = lambda: True,
    on_done: Callable[[FrameTask, float], None] = lambda task, seconds: None,
) -> int:
    """Render every unfinished frame of an exposure sheet into ``out/f0000`` and so on.

    ``rows`` come from :func:`celcam.shot.draft.read_sheet`, with its grain-seed rule. A
    frame with a ``metrics.json`` is finished and is skipped, so a stopped run resumes.
    """
    if any(row.get("exposures") for row in rows):
        raise ValueError("a traced sequence does not support extra exposures on a frame")
    tasks = [
        FrameTask(i, row["shot"], str(out / f"f{i:04d}"), width, spp, variant, row.get("seed"))
        for i, row in enumerate(rows)
        if not (out / f"f{i:04d}" / "metrics.json").exists()
    ]
    return run_overlapped(
        render_frame,
        tasks,
        jobs=jobs,
        variant=variant,
        thread_count=thread_count,
        keep_going=keep_going,
        on_done=on_done,
    )
