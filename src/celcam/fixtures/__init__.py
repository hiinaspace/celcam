"""The fixture registry — the thing ``celcam validate`` runs.

A fixture is a named, deterministic, self-grading experiment. It renders
something small, compares what came out against a *closed-form prediction* or a
committed golden, and records every quantity it measured.

Fixtures are Python rather than declarative TOML because most of the interesting
ones are parametric sweeps ("irradiance across three distances must fall as
1/d²"), and expressing sweeps-plus-relations declaratively would mean inventing
a small language. Scene specs stay typed and serialisable
(:class:`celcam.scene.spec.SceneSpec`), and :meth:`FixtureContext.render` records
every one it renders — spec, content hash and effective seed — so a manifest can
reconstruct a sweep and not just its last scene.

**The tolerance rule.** A fixture's tolerance is a physics claim: "this
prediction should hold this closely, and the residual has this cause". Every
tolerance below carries a comment saying what sets it — Monte Carlo noise, pixel
footprint, or truncation. Loosening one to make a failing test pass destroys the
only thing this harness is for. If a prediction and the renderer disagree, one
of them is wrong; find out which.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from celcam.imageio import SpectralImage, write_exr
from celcam.metrics import CheckLog
from celcam.render import RenderResult, render
from celcam.scene.spec import SceneSpec


@dataclass
class FixtureContext:
    """Handed to each fixture: somewhere to render, log and save."""

    out_dir: Path
    log: CheckLog = field(default_factory=CheckLog)
    metrics: dict[str, Any] = field(default_factory=dict)
    outputs: list[Path] = field(default_factory=list)
    renders: list[dict[str, Any]] = field(default_factory=list)
    render_seconds: float = 0.0
    save_images: bool = True

    def render(self, spec: SceneSpec, seed: int | None = None) -> RenderResult:
        result = render(spec, seed=seed)
        self.render_seconds += result.seconds
        # Recorded per render, not per fixture: a sweep renders several scenes,
        # and a manifest naming only one of them cannot reproduce the run. The
        # effective seed is stored separately because a sweep overrides it.
        self.renders.append(
            {
                "scene_hash": spec.content_hash(),
                "seed": result.seed,
                "scene_spec": spec.manifest_dict(),
            }
        )
        return result

    def save(self, image: SpectralImage, name: str) -> Path | None:
        """Persist an image for human inspection. Never load-bearing for a check."""
        if not self.save_images:
            return None
        path = write_exr(image, self.out_dir / f"{name}.exr")
        self.outputs.append(path)
        return path


@dataclass(frozen=True)
class FixtureDef:
    name: str
    description: str
    func: Callable[[FixtureContext], None]
    slow: bool = False

    def __call__(self, ctx: FixtureContext) -> None:
        self.func(ctx)


REGISTRY: dict[str, FixtureDef] = {}


def fixture(
    name: str, description: str, slow: bool = False
) -> Callable[[Callable[[FixtureContext], None]], Callable[[FixtureContext], None]]:
    """Register a fixture. ``slow`` marks anything over a few seconds."""

    def decorator(
        func: Callable[[FixtureContext], None],
    ) -> Callable[[FixtureContext], None]:
        if name in REGISTRY:
            raise ValueError(f"duplicate fixture name {name!r}")
        REGISTRY[name] = FixtureDef(name=name, description=description, func=func, slow=slow)
        return func

    return decorator


def all_fixtures() -> list[FixtureDef]:
    _load()
    return [REGISTRY[k] for k in sorted(REGISTRY)]


def get(name: str) -> FixtureDef:
    _load()
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown fixture {name!r}; known: {sorted(REGISTRY)}") from None


_LOADED = False


def _load() -> None:
    global _LOADED
    if _LOADED:
        return
    from celcam.fixtures import (  # noqa: F401
        benchmark,
        calibration,
        diffusion,
        emitters,
        film,
        geometry,
        ghosts,
        harness,
        lens,
        materials,
        optics,
        radiometry,
        scene,
        spectral,
    )

    _LOADED = True
