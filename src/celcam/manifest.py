"""Experiment manifests.

Charter requirement: "a simple experiment manifest so agent runs preserve
parameters, versions, seed, metrics, and output paths". This is what lets a
supervisor reproduce or audit a delegated agent's result without having been
present for it.

Runs are written under :data:`RUN_ROOT`, which is deliberately **outside the
repository**. The remote-control server for this project spawns a fresh git
worktree per session, so anything written inside the working tree dies with the
session — and gitignored render output would vanish exactly when someone wanted
to inspect why a fixture failed.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUN_ROOT = Path(os.environ.get("CELCAM_RUN_ROOT", "/work/cel-runs"))

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_provenance() -> dict[str, Any]:
    """Commit, dirtiness and worktree path.

    ``dirty`` matters more than usual here: a metric produced from an uncommitted
    tree cannot be reproduced from the SHA alone, and with worktree-per-session
    the tree may not even exist tomorrow.
    """
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "dirty_files": status.splitlines() if status else [],
        "worktree": str(REPO_ROOT),
    }


def environment_provenance() -> dict[str, Any]:
    import drjit as dr
    import mitsuba as mi
    import numpy as np

    from celcam.env import llvm_backend_version

    lock = REPO_ROOT / "uv.lock"
    lock_hash = None
    if lock.exists():
        import hashlib

        lock_hash = hashlib.sha256(lock.read_bytes()).hexdigest()[:16]

    llvm = llvm_backend_version()
    return {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mitsuba": mi.__version__,
        "drjit": dr.__version__,
        "numpy": np.__version__,
        "variant": mi.variant(),
        "llvm_backend": ".".join(str(p) for p in llvm) if llvm else None,
        "thread_count": dr.thread_count(),
        "uv_lock_sha256": lock_hash,
    }


def _json_default(obj: Any) -> Any:
    """Coerce the non-JSON types that reach a manifest.

    numpy scalars are the common case: any measurement read out of an image
    arrives as ``float32`` and would otherwise abort the write *after* the render
    has already been done. Losing a slow fixture's result to a serialisation
    error is a bad trade, so this is deliberately permissive — anything unknown
    degrades to its repr rather than raising.
    """
    import numpy as np

    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


@dataclass
class Manifest:
    """One experiment run. Write once, at the end, with metrics attached."""

    run_id: str
    fixture: str
    # Single-render provenance, used by `celcam render`. A fixture usually renders
    # several scenes (a sweep), which these two cannot represent — it records
    # `renders` instead. Populating neither leaves a manifest that cannot
    # reconstruct its own experiment, which is the whole point of writing one.
    scene_hash: str | None = None
    scene_spec: dict[str, Any] | None = None
    # One entry per render performed, in call order: resolved spec, its content
    # hash, and the seed actually used (which may override `spec.seed`).
    renders: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    passed: bool | None = None
    wall_seconds: float | None = None
    notes: str = ""

    @property
    def directory(self) -> Path:
        return RUN_ROOT / self.run_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "fixture": self.fixture,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "passed": self.passed,
            "wall_seconds": self.wall_seconds,
            "scene_hash": self.scene_hash,
            "scene_spec": self.scene_spec,
            "renders": self.renders,
            "metrics": self.metrics,
            "checks": self.checks,
            "outputs": self.outputs,
            "notes": self.notes,
            "git": git_provenance(),
            "env": environment_provenance(),
        }

    def write(self) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "manifest.json"
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=False, default=_json_default)
        path.write_text(payload + "\n")
        return path


def new_run_id(fixture: str) -> str:
    """Sortable, collision-resistant, human-legible run id."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{fixture}-{os.getpid():d}"


class Timer:
    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self._start
