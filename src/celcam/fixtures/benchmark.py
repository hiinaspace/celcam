"""Phase 7 integrated rostrum-camera benchmark fixture."""

from __future__ import annotations

import json

from celcam.benchmark import (
    run_dangerous_light,
    run_dangerous_light_still,
    run_highlight_optics,
    run_ordinary_rostrum,
    run_rostrum,
    run_water_shimmer,
)
from celcam.fixtures import FixtureContext, fixture


@fixture(
    name="f70_rostrum_suite",
    description="Style-neutral target crosses scene, negative, print, and display stages",
    slow=True,
)
def rostrum_suite(ctx: FixtureContext) -> None:
    result = run_rostrum(ctx.out_dir, render_fn=ctx.render)
    payload = json.loads(result.metrics.read_text(encoding="utf-8"))
    for name, passed in payload["checks"].items():
        ctx.log.check_absolute(
            name,
            float(passed),
            1.0,
            tol=0.0,
            note="Phase 7 release gate; human-review items are recorded separately",
        )
    ctx.metrics.update(payload["diagnostics"])
    ctx.metrics["evidence_policy"] = payload["evidence_policy"]
    ctx.metrics["human_review"] = payload["human_review"]
    ctx.outputs.extend(sorted(ctx.out_dir.glob("*.png")))
    ctx.outputs.extend((result.index, result.metrics))


@fixture(
    name="f71_dangerous_light",
    description="Reflected, sharp-matte, and physically diffused exposures add before film",
    slow=True,
)
def dangerous_light(ctx: FixtureContext) -> None:
    # The standalone review plate defaults to 1024 spp. This release fixture uses
    # 256 spp because its checks are structural/monotonic and multi-seed probing
    # found the diffusion-spread ordering remains wide; keep the daily CPU gate
    # practical while reserving the cleaner plate for human review.
    result = run_dangerous_light(ctx.out_dir, spp=256, render_fn=ctx.render)
    payload = json.loads(result.metrics.read_text(encoding="utf-8"))
    for name, passed in payload["checks"].items():
        ctx.log.check_absolute(
            name,
            float(passed),
            1.0,
            tol=0.0,
            note="Phase 8 physical release gate; visual-review questions are diagnostics",
        )
    ctx.metrics.update(payload["diagnostics"])
    ctx.metrics["human_review"] = payload["human_review"]
    ctx.outputs.extend(sorted(ctx.out_dir.glob("*.png")))
    ctx.outputs.extend((result.index, result.metrics))


@fixture(
    name="f72_water_shimmer",
    description="Moving transmitted-light matte has measurable coherent temporal behavior",
    slow=True,
)
def water_shimmer(ctx: FixtureContext) -> None:
    result = run_water_shimmer(ctx.out_dir, spp=96, render_fn=ctx.render)
    payload = json.loads(result.metrics.read_text(encoding="utf-8"))
    for name, passed in payload["checks"].items():
        ctx.log.check_absolute(
            name,
            float(passed),
            1.0,
            tol=0.0,
            note="Phase 9 objective temporal gate; human motion judgment stays separate",
        )
    ctx.metrics.update(payload["diagnostics"])
    ctx.metrics["human_review"] = payload["human_review"]
    ctx.outputs.extend(sorted(ctx.out_dir.glob("*.png")))
    ctx.outputs.extend((result.index, result.player, result.metrics))


@fixture(
    name="f73_transmitted_highlight_optics",
    description="Small-hole defocus, named ghosts, halation, and same-negative re-exposure",
    slow=True,
)
def transmitted_highlight_optics(ctx: FixtureContext) -> None:
    # The standalone review plate defaults to 8192 spp at 192 px. The release
    # fixture halves sampling because its footprint checks integrate energy over
    # each spot; use the standalone command when judging aperture character.
    result = run_highlight_optics(ctx.out_dir, spp=256, render_fn=ctx.render)
    payload = json.loads(result.metrics.read_text(encoding="utf-8"))
    for name, passed in payload["checks"].items():
        ctx.log.check_absolute(
            name,
            float(passed),
            1.0,
            tol=0.0,
            note="Phase 11 objective optics/exposure gate; aesthetic reading stays separate",
        )
    ctx.metrics.update(payload["diagnostics"])
    ctx.metrics["human_review"] = payload["human_review"]
    ctx.outputs.extend(sorted(ctx.out_dir.glob("*.png")))
    ctx.outputs.extend((result.index, result.metrics))


@fixture(
    name="f74_integrated_dangerous_light",
    description="Compound-lens direct, defocused, ghost, halation, and print stages integrate",
    slow=True,
)
def integrated_dangerous_light(ctx: FixtureContext) -> None:
    result = run_dangerous_light_still(
        ctx.out_dir,
        resolution=96,
        spp_levels=(256,),
        seeds=(0, 1),
        render_fn=ctx.render,
        require_convergence=False,
    )
    payload = json.loads(result.metrics.read_text(encoding="utf-8"))
    for name, passed in payload["checks"].items():
        if name == "convergence_thresholds_met":
            continue
        ctx.log.check_absolute(
            name,
            float(passed),
            1.0,
            tol=0.0,
            note=(
                "Phase 12 structural release gate; production convergence is a separate GPU run"
            ),
        )
    ctx.metrics.update(payload["diagnostics"])
    ctx.metrics["human_review"] = payload["human_review"]
    ctx.outputs.extend(sorted(ctx.out_dir.glob("*.png")))
    ctx.outputs.extend((result.index, result.metrics))


@fixture(
    name="f75_ordinary_rostrum",
    description="Front-lit synthetic cel chart crosses compound lens and photo chain",
    slow=True,
)
def ordinary_rostrum(ctx: FixtureContext) -> None:
    result = run_ordinary_rostrum(ctx.out_dir, resolution=128, spp=256, render_fn=ctx.render)
    payload = json.loads(result.metrics.read_text(encoding="utf-8"))
    for name, passed in payload["checks"].items():
        ctx.log.check_absolute(
            name,
            float(passed),
            1.0,
            tol=0.0,
            note="Phase 13 structural rostrum gate; MTF and human review stay diagnostic",
        )
    ctx.metrics.update(payload["diagnostics"])
    ctx.metrics["human_review"] = payload["human_review"]
    ctx.outputs.extend(sorted(ctx.out_dir.glob("*.png")))
    ctx.outputs.extend((result.index, result.metrics))
