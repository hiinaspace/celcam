"""Fixture execution and reporting — what ``celcam validate`` actually does."""

from __future__ import annotations

import traceback
from dataclasses import dataclass

from celcam.fixtures import FixtureContext, FixtureDef, all_fixtures, get
from celcam.manifest import Manifest, Timer, new_run_id


@dataclass
class FixtureOutcome:
    name: str
    passed: bool
    seconds: float
    manifest_path: str | None
    checks: list[dict]
    error: str | None = None

    @property
    def failures(self) -> list[dict]:
        return [c for c in self.checks if not c.get("passed")]

    @property
    def worst_margin(self) -> float:
        """Closest approach to a tolerance, as a fraction of it.

        Surfaced because a check sitting at 0.95 of its tolerance is a failure
        that has not happened yet, and only reporting pass/fail hides that.
        """
        margins = [float(c["margin"]) for c in self.checks if c.get("margin") is not None]
        return max(margins) if margins else 0.0


def run_fixture(
    definition: FixtureDef, save_images: bool = True, write_manifest: bool = True
) -> FixtureOutcome:
    run_id = new_run_id(definition.name)
    manifest = Manifest(run_id=run_id, fixture=definition.name)
    ctx = FixtureContext(out_dir=manifest.directory, save_images=save_images)

    error: str | None = None
    with Timer() as timer:
        try:
            definition(ctx)
        except Exception:
            error = traceback.format_exc()

    passed = error is None and ctx.log.passed

    manifest.passed = passed
    manifest.wall_seconds = timer.seconds
    manifest.checks = ctx.log.entries
    manifest.metrics = ctx.metrics
    manifest.renders = ctx.renders
    manifest.outputs = [str(p) for p in ctx.outputs]
    manifest.notes = error or ""

    manifest_path = str(manifest.write()) if write_manifest else None

    return FixtureOutcome(
        name=definition.name,
        passed=passed,
        seconds=timer.seconds,
        manifest_path=manifest_path,
        checks=ctx.log.entries,
        error=error,
    )


def run_all(
    names: list[str] | None = None,
    skip_slow: bool = False,
    save_images: bool = True,
) -> list[FixtureOutcome]:
    definitions = [get(n) for n in names] if names else all_fixtures()
    if skip_slow:
        definitions = [d for d in definitions if not d.slow]
    return [run_fixture(d, save_images=save_images) for d in definitions]


def format_report(outcomes: list[FixtureOutcome], verbose: bool = False) -> str:
    lines: list[str] = []
    width = max((len(o.name) for o in outcomes), default=10)

    lines.append(f"{'fixture'.ljust(width)}  {'result':>6}  {'time':>7}  {'worst':>7}")
    lines.append("-" * (width + 26))
    for outcome in outcomes:
        status = "PASS" if outcome.passed else "FAIL"
        margin = f"{outcome.worst_margin:.2f}x" if outcome.checks else "-"
        lines.append(
            f"{outcome.name.ljust(width)}  {status:>6}  {outcome.seconds:6.2f}s  {margin:>7}"
        )

    failed = [o for o in outcomes if not o.passed]
    if failed:
        lines.append("")
        lines.append("FAILURES")
        lines.append("=" * 60)
        for outcome in failed:
            lines.append(f"\n{outcome.name}")
            if outcome.error:
                lines.append(f"  raised:\n{_indent(outcome.error, 4)}")
            for check in outcome.failures:
                lines.append(f"  ✗ {check['name']}")
                lines.append(
                    f"      measured  {check['measured']!r}\n"
                    f"      expected  {check['expected']!r}\n"
                    f"      error     {check.get('rel_err', check.get('abs_err'))!r}"
                    f"  (tolerance {check['tol']!r})"
                )
                if check.get("note"):
                    lines.append(f"      {check['note']}")
            if outcome.manifest_path:
                lines.append(f"  manifest: {outcome.manifest_path}")

    if verbose:
        lines.append("")
        lines.append("ALL CHECKS")
        lines.append("=" * 60)
        for outcome in outcomes:
            lines.append(f"\n{outcome.name}")
            for check in outcome.checks:
                mark = "✓" if check["passed"] else "✗"
                lines.append(
                    f"  {mark} {check['name']}: measured={check['measured']!r} "
                    f"expected={check['expected']!r} margin={check.get('margin', 0):.3f}x"
                )

    passed_count = sum(1 for o in outcomes if o.passed)
    lines.append("")
    lines.append(f"{passed_count}/{len(outcomes)} fixtures passed")
    return "\n".join(lines)


def _indent(text: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + line for line in text.splitlines())
