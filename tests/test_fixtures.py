"""Pytest wrapper around the fixture suite.

``celcam validate`` is the gate; this makes it reachable from ``pytest`` too, so
pre-commit and any future CI run the same physics checks rather than a parallel
set that can drift.
"""

from __future__ import annotations

import pytest

from celcam.determinism import configure
from celcam.fixtures import all_fixtures
from celcam.runner import run_fixture


@pytest.fixture(scope="session", autouse=True)
def _variant() -> None:
    configure()


@pytest.mark.render
@pytest.mark.parametrize("definition", all_fixtures(), ids=lambda d: d.name)
def test_fixture_passes(definition) -> None:
    outcome = run_fixture(definition, save_images=False)
    if not outcome.passed:
        detail = outcome.error or "\n".join(
            f"{c['name']}: measured={c['measured']!r} expected={c['expected']!r} "
            f"tol={c['tol']!r} — {c['note']}"
            for c in outcome.failures
        )
        pytest.fail(f"{definition.name} failed:\n{detail}")


@pytest.mark.render
def test_manifest_records_every_render_and_its_seed() -> None:
    """A manifest that cannot name the scenes it rendered is not reproducible.

    Regression: ``run_fixture`` left ``scene_spec``/``scene_hash`` unset, so every
    fixture manifest recorded environment and checks but not *what was rendered* —
    while three docstrings claimed otherwise. A sweep needs one entry per render,
    and a seed override has to be recorded or the run cannot be replayed.
    """
    import json
    from pathlib import Path

    from celcam.fixtures import FixtureContext, FixtureDef
    from celcam.fixtures.harness import _reference_scene

    def two_renders(ctx: FixtureContext) -> None:
        spec = _reference_scene()
        ctx.render(spec)
        ctx.render(spec, seed=4242)

    outcome = run_fixture(
        FixtureDef(
            name="manifest_probe", description="manifest completeness", func=two_renders
        ),
        save_images=False,
    )
    assert outcome.manifest_path is not None
    recorded = json.loads(Path(outcome.manifest_path).read_text())["renders"]

    assert len(recorded) == 2, "one entry per render, not one per fixture"
    # Same scene both times, so the hash must match; only the seed differs.
    assert recorded[0]["scene_hash"] == recorded[1]["scene_hash"]
    assert [e["seed"] for e in recorded] == [_reference_scene().seed, 4242]
    assert recorded[0]["scene_spec"]["objects"], "spec must carry the scene, not just its hash"


@pytest.mark.render
def test_harness_detects_a_deliberate_error() -> None:
    """The suite must be able to fail.

    A harness nobody has watched fail is not known to work — it could be
    reporting success because every check silently short-circuits. This injects a
    wrong prediction and asserts the machinery notices, so the green results
    above mean something.
    """
    from celcam.fixtures import FixtureContext, FixtureDef
    from celcam.fixtures.radiometry import cosine_falloff

    def broken(ctx: FixtureContext) -> None:
        cosine_falloff(ctx)
        # Lambert's law with the cosine left out — the classic error this suite
        # exists to catch.
        ctx.log.check("deliberately_wrong", 1.0, 2.0, tol=1e-6, note="injected")

    outcome = run_fixture(
        FixtureDef(name="broken", description="injected failure", func=broken),
        save_images=False,
        write_manifest=False,
    )
    assert not outcome.passed
    assert any(c["name"] == "deliberately_wrong" for c in outcome.failures)
