"""``celcam`` command line.

The contract this exists to satisfy is the charter's Phase 0 gate: *a coding
agent can change one subsystem, run a short command, and get a numeric pass/fail
plus inspectable images.* That command is ``celcam validate``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from celcam.determinism import DEFAULT_VARIANT, configure, env_thread_override
from celcam.film.negative import GrainMode

app = typer.Typer(
    add_completion=False,
    help="Physically modeled cel-animation photography.",
    no_args_is_help=True,
)


def _setup(variant: str = DEFAULT_VARIANT) -> None:
    configure(variant, thread_count=env_thread_override())


@app.command()
def doctor(
    variant: str = typer.Option(DEFAULT_VARIANT, help="Variant to verify."),
) -> None:
    """Verify the environment. Exits non-zero if anything is wrong.

    Run this first when anything behaves strangely — particularly if renders are
    unexpectedly slow, which is what a missing LLVM backend looks like.
    """
    from celcam.env import collect, format_report

    report = collect(variant)
    typer.echo(format_report(report))
    raise typer.Exit(0 if report.ok else 1)


@app.command("list")
def list_fixtures() -> None:
    """List the fixtures ``validate`` will run."""
    from celcam.fixtures import all_fixtures

    _setup()
    for definition in all_fixtures():
        tag = " [slow]" if definition.slow else ""
        typer.echo(f"{definition.name}{tag}\n    {definition.description}")


@app.command()
def validate(
    fixture: list[str] = typer.Argument(None, help="Fixtures to run; default all."),
    fast: bool = typer.Option(False, "--fast", help="Skip fixtures marked slow."),
    verbose: bool = typer.Option(False, "-v", help="Show every check, not just failures."),
    no_images: bool = typer.Option(False, "--no-images", help="Skip writing EXRs."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Run the fixture suite and report numeric pass/fail. THE gate command."""
    from celcam.runner import format_report, run_all

    _setup(variant)
    outcomes = run_all(
        names=list(fixture) if fixture else None,
        skip_slow=fast,
        save_images=not no_images,
    )
    typer.echo(format_report(outcomes, verbose=verbose))
    raise typer.Exit(0 if all(o.passed for o in outcomes) else 1)


@app.command()
def rostrum(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    spp: int = typer.Option(512, help="Scene samples per pixel."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 7 camera chart, metrics, and human-review sheet."""
    from celcam.benchmark import run_rostrum

    _setup(variant)
    result = run_rostrum(out, spp=spp)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("dangerous-light")
def dangerous_light(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    spp: int = typer.Option(1024, help="Samples per camera pass."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 8 multi-pass transmitted-light exposure ladder."""
    from celcam.benchmark import run_dangerous_light

    _setup(variant)
    result = run_dangerous_light(out, spp=spp)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("water-shimmer")
def water_shimmer(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    spp: int = typer.Option(256, help="Samples per temporal frame."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 9 transmitted-light water-shimmer frame strip."""
    from celcam.benchmark import run_water_shimmer

    _setup(variant)
    result = run_water_shimmer(out, spp=spp)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"player {result.player}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("dangerous-light-still")
def dangerous_light_still(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(1024, min=64, help="Square output resolution."),
    spp_level: list[int] = typer.Option(
        [512, 2048, 8192],
        "--spp-level",
        min=1,
        help="Convergence SPP level; repeat for a ladder.",
    ),
    seed: list[int] = typer.Option(
        [0, 1, 2, 3], "--seed", min=0, help="Convergence seed; repeat at least twice."
    ),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 12 integrated compound-lens dangerous-light still."""
    from celcam.benchmark import run_dangerous_light_still

    _setup(variant)
    result = run_dangerous_light_still(
        out, resolution=resolution, spp_levels=spp_level, seeds=seed
    )
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("ordinary-rostrum")
def ordinary_rostrum(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(512, min=128, help="Square output resolution."),
    spp: int = typer.Option(2048, min=1, help="Samples per camera render."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 13 ordinary front-lit synthetic-cel chart."""
    from celcam.benchmark import run_ordinary_rostrum

    _setup(variant)
    result = run_ordinary_rostrum(out, resolution=resolution, spp=spp)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("calibration-audit")
def calibration_audit(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
) -> None:
    """Write the non-production Phase 14 film/camera calibration audit."""
    from celcam.benchmark import run_calibration_audit

    metrics, report = run_calibration_audit(out)
    typer.echo(f"metrics {metrics}")
    typer.echo(f"report {report}")


@app.command("aperture-diffraction")
def aperture_diffraction(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
) -> None:
    """Generate the Phase 19 isolated physical aperture-diffraction report."""
    from celcam.benchmark import run_aperture_diffraction

    result = run_aperture_diffraction(out)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("rostrum-envelope")
def rostrum_envelope(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=128, help="Square output resolution."),
    spp: int = typer.Option(512, min=1, help="Samples per camera path."),
    seed: int = typer.Option(23, min=0, help="Declared renderer seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 15 synthetic rostrum operational envelope."""
    from celcam.benchmark import run_rostrum_envelope

    _setup(variant)
    result = run_rostrum_envelope(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("paint-surface-envelope")
def paint_surface_envelope(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=128, help="Square output resolution."),
    spp: int = typer.Option(1024, min=4, help="Samples per full material render."),
    seed: int = typer.Option(41, min=0, help="Declared full-render seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 17 synthetic paint-surface sensitivity envelope."""
    from celcam.benchmark import run_paint_surface_envelope

    _setup(variant)
    result = run_paint_surface_envelope(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("highlight-optics")
def highlight_optics(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    spp: int = typer.Option(8192, help="Samples per optical pass."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 11 transmitted-highlight decomposition chart."""
    from celcam.benchmark import run_highlight_optics

    _setup(variant)
    result = run_highlight_optics(out, spp=spp)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("static-shimmer")
def static_shimmer(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(2048, min=4, help="Samples per direct optical pass."),
    seed: int = typer.Option(181, min=0, help="Declared source and renderer seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 18 static glint-field/direct-bokeh gate."""
    from celcam.benchmark import run_static_shimmer

    _setup(variant)
    result = run_static_shimmer(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("ghost-ranking")
def ghost_ranking(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(128, min=64, help="Square isolated chart resolution."),
    spp: int = typer.Option(512, min=4, help="Samples per named ghost path."),
    seed: int = typer.Option(211, min=0, help="Declared source and renderer seed."),
    candidate_count: int = typer.Option(8, min=1, max=45, help="Top paths to render."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Rank and isolate Phase 18 named compound-lens ghost candidates."""
    from celcam.benchmark import run_ghost_ranking

    _setup(variant)
    result = run_ghost_ranking(
        out,
        resolution=resolution,
        spp=spp,
        seed=seed,
        candidate_count=candidate_count,
    )
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("shimmer-composite")
def shimmer_composite(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(8192, min=4, help="Samples per direct or named path."),
    seed: int = typer.Option(223, min=0, help="Declared renderer seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Compose the Phase 18 static physical shimmer plate."""
    from celcam.benchmark import run_shimmer_composite

    _setup(variant)
    result = run_shimmer_composite(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("flare-controls")
def flare_controls(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(8192, min=4, help="Focused direct-source samples per pixel."),
    seed: int = typer.Option(227, min=0, help="Declared renderer seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Compare canonical-sun Blender/bloom/streak artistic controls."""
    from celcam.benchmark import run_flare_controls

    _setup(variant)
    result = run_flare_controls(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("ocean-shimmer-shot")
def ocean_shimmer_shot(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(2048, min=4, help="Samples per background or glint pass."),
    seed: int = typer.Option(241, min=0, help="Declared renderer seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render Phase 19 static overhead and horizon ocean-shimmer shots."""
    from celcam.benchmark import run_ocean_shimmer_shot

    _setup(variant)
    result = run_ocean_shimmer_shot(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("masked-ocean-shimmer")
def masked_ocean_shimmer(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(2048, min=4, help="Samples per background or glint pass."),
    seed: int = typer.Option(347, min=0, help="Declared renderer seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render Phase 19 masked, dense, focused-only ocean shimmer."""
    from celcam.benchmark import run_masked_ocean_shimmer

    _setup(variant)
    result = run_masked_ocean_shimmer(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("temporal-ocean-shimmer")
def temporal_ocean_shimmer(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(1024, min=4, help="Samples per background or glint pass."),
    seed: int = typer.Option(401, min=0, help="Declared renderer seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render Phase 20 fixed-support radiance-only shimmer cadence."""
    from celcam.benchmark import run_temporal_ocean_shimmer

    _setup(variant)
    result = run_temporal_ocean_shimmer(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"player {result.player}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("shimmer-source-geometry")
def shimmer_source_geometry(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Generate the Phase 21 physical source-size and source-family report."""
    from celcam.benchmark import run_shimmer_source_geometry

    _setup(variant)
    result = run_shimmer_source_geometry(out)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("shimmer-mixtures")
def shimmer_mixtures(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(1024, min=4, help="Samples per background or glint pass."),
    seed: int = typer.Option(421, min=0, help="Declared renderer/assignment seed."),
    reference_frame: Path = typer.Option(
        None, "--reference-frame", help="Optional extracted native reference PNG."
    ),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 21 reference-conditioned source-mixture sweep."""
    from celcam.benchmark import run_shimmer_mixtures

    _setup(variant)
    result = run_shimmer_mixtures(
        out,
        resolution=resolution,
        spp=spp,
        seed=seed,
        reference_frame=reference_frame,
    )
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("shimmer-density")
def shimmer_density(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(1024, min=4, help="Samples per background or glint pass."),
    seed: int = typer.Option(509, min=0, help="Declared renderer/placement seed."),
    reference_frame: Path = typer.Option(
        None, "--reference-frame", help="Optional extracted native reference PNG."
    ),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 21 density/envelope and energy-policy sweep."""
    from celcam.benchmark import run_shimmer_density

    _setup(variant)
    result = run_shimmer_density(
        out,
        resolution=resolution,
        spp=spp,
        seed=seed,
        reference_frame=reference_frame,
    )
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("selected-shimmer-motion")
def selected_shimmer_motion(
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    resolution: int = typer.Option(256, min=64, help="Square output resolution."),
    spp: int = typer.Option(1024, min=4, help="Samples per glint frame."),
    seed: int = typer.Option(617, min=0, help="Declared renderer/modulation seed."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render selected 2800/3500-point shimmer GIFs at reference cadence."""
    from celcam.benchmark import run_selected_shimmer_motion

    _setup(variant)
    result = run_selected_shimmer_motion(out, resolution=resolution, spp=spp, seed=seed)
    typer.echo(f"wrote {result.index}")
    typer.echo(f"player {result.player}")
    typer.echo(f"metrics {result.metrics}")
    for endpoint, values in result.gifs.items():
        for density, path in values.items():
            typer.echo(f"gif {endpoint} {density}: {path}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("backlit-matte-sweep")
def backlit_matte_sweep(
    frames_dir: Path = typer.Option(
        ...,
        "--frames-dir",
        help="External directory of 8-bit source frames. Never inside the repository.",
    ),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    width: int = typer.Option(512, min=64, help="Film width in pixels."),
    height: int = typer.Option(384, min=64, help="Film height in pixels."),
    spp_level: list[int] = typer.Option(
        [512, 2048, 8192],
        "--spp-level",
        min=1,
        help="Convergence SPP level; repeat for a ladder.",
    ),
    seed: list[int] = typer.Option(
        [0, 1, 2, 3], "--seed", min=0, help="Convergence seed; repeat at least twice."
    ),
    frame: list[int] = typer.Option(
        None,
        "--frame",
        min=0,
        help="Explicit source frame number; repeat. Overrides selection.",
    ),
    review_frames: int = typer.Option(
        6, min=1, help="Review stills to select when --frame is absent."
    ),
    scan_stride: int = typer.Option(15, min=1, help="Select from every Nth source frame."),
    polarity: str = typer.Option(
        "bright-transmits", help="Which source tone is the open aperture."
    ),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Sweep the Phase 22 backlit holdout-matte stills before rendering a clip."""
    from celcam.benchmark import run_backlit_matte_sweep
    from celcam.scene.matte_sequence import POLARITIES

    if polarity not in POLARITIES:
        raise typer.BadParameter(f"polarity must be one of {POLARITIES}")
    _setup(variant)
    result = run_backlit_matte_sweep(
        out,
        frames_dir=frames_dir,
        width=width,
        height=height,
        spp_levels=spp_level,
        seeds=seed,
        frame_indices=frame or None,
        review_frames=review_frames,
        scan_stride=scan_stride,
        polarity=polarity,
    )
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("petal-effects")
def petal_effects(
    frames_dir: Path = typer.Option(
        ...,
        "--frames-dir",
        help="External directory of 8-bit source frames. Never inside the repository.",
    ),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    width: int = typer.Option(512, min=64, help="Film width in pixels."),
    height: int = typer.Option(384, min=64, help="Film height in pixels."),
    spp_level: list[int] = typer.Option(
        [512, 2048, 8192],
        "--spp-level",
        min=1,
        help="Convergence SPP level; repeat for a ladder.",
    ),
    seed: list[int] = typer.Option(
        [0, 1], "--seed", min=0, help="Convergence seed; repeat at least twice."
    ),
    frame: list[int] = typer.Option(
        None,
        "--frame",
        min=0,
        help="Explicit source frame number; repeat. Defaults to the 3 petal frames "
        "(5426, 5441, 5456) plus the control frame (5501).",
    ),
    endpoint: list[str] = typer.Option(
        None, "--endpoint", help="Viewing endpoint; repeat. Defaults to both."
    ),
    resolution_ladder: bool = typer.Option(
        True,
        "--resolution-ladder/--no-resolution-ladder",
        help="Render the gel-free halation resolution ladder on frame 5441.",
    ),
    probe_only: bool = typer.Option(
        False,
        "--probe-only",
        help="Print the convergence tables and exit; render nothing else.",
    ),
    require_convergence: bool = typer.Option(
        True,
        "--require-convergence/--no-convergence",
        help="Raise if no SPP level meets the declared convergence thresholds.",
    ),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """The falling-petal regime: gel and de-remjet halation, isolated and composite (p22-06)."""
    from celcam.benchmark import run_petal_effects

    _setup(variant)
    result = run_petal_effects(
        out,
        frames_dir=frames_dir,
        width=width,
        height=height,
        spp_levels=spp_level,
        seeds=seed,
        frame_indices=frame or None,
        endpoint_names=endpoint or None,
        resolution_ladder=resolution_ladder,
        probe_only=probe_only,
        require_convergence=require_convergence,
    )
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")
    for name, hypothesis in result.hypotheses.items():
        typer.echo(f"  {hypothesis['outcome']}  {name}")


@app.command("backlit-matte-sequence")
def backlit_matte_sequence(
    frames_dir: Path = typer.Option(
        ...,
        "--frames-dir",
        help="External directory of 8-bit source frames. Never inside the repository.",
    ),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    width: int = typer.Option(512, min=64, help="Film width in pixels."),
    height: int = typer.Option(384, min=64, help="Film height in pixels."),
    spp: int = typer.Option(
        512, min=1, help="Samples per pixel; 512 is what the p22-01 ladder selected."
    ),
    start_frame: int = typer.Option(
        3835, min=0, help="First source frame; 3835 is the measured quiet passage."
    ),
    frame_count: int = typer.Option(150, min=1, help="Output frames; 150 is 10 s at 15 fps."),
    source_step: int = typer.Option(
        2, min=1, help="Source frames per output frame; 2 gives 15 fps from 29.97."
    ),
    fps: float = typer.Option(15.0, min=1.0, help="Declared output frame rate."),
    jitter_px: list[float] = typer.Option(
        None,
        "--jitter-px",
        help="Extra registration-jitter comparison arms, RMS film pixels; repeat. "
        "The baseline already carries the accepted 0.25 px.",
    ),
    endpoint: list[str] = typer.Option(
        None,
        "--endpoint",
        help="Viewing endpoint; repeat for both. Defaults to k75p alone.",
    ),
    lut: bool = typer.Option(
        True,
        "--lut/--no-lut",
        help="Run the density-to-display stage through a LUT; the residual is "
        "measured against the exact path and checked every run.",
    ),
    lut_size: int = typer.Option(
        None, min=2, help="LUT samples per axis; defaults to the measured 96."
    ),
    polarity: str = typer.Option(
        "bright-transmits", help="Which source tone is the open aperture."
    ),
    ghosts: bool = typer.Option(
        False, "--ghosts/--no-ghosts", help="Render the lens ghost passes; off by default."
    ),
    seed: int = typer.Option(0, min=0, help="Render and registration seed."),
    workers: int = typer.Option(
        None, min=1, help="Film-chain workers; defaults to the measured optimum of 4."
    ),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render the Phase 22 backlit holdout-matte clip at the frozen p22-01 tuple."""
    from celcam.benchmark import run_backlit_matte_sequence
    from celcam.benchmark.backlit_matte_sequence import DEFAULT_ENDPOINTS
    from celcam.scene.matte_sequence import POLARITIES

    if polarity not in POLARITIES:
        raise typer.BadParameter(f"polarity must be one of {POLARITIES}")
    _setup(variant)
    result = run_backlit_matte_sequence(
        out,
        frames_dir=frames_dir,
        width=width,
        height=height,
        spp=spp,
        start_frame=start_frame,
        frame_count=frame_count,
        source_step=source_step,
        fps=fps,
        jitter_amplitudes_px=[a for a in (jitter_px or []) if a > 0.0],
        endpoints=endpoint or DEFAULT_ENDPOINTS,
        lut_size=(lut_size if lut else None) if lut else None,
        polarity=polarity,
        ghosts=ghosts,
        seed=seed,
        workers=workers,
    )
    typer.echo(f"wrote {result.index}")
    typer.echo(f"metrics {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")


@app.command("calibrate")
def calibrate(
    film_format: str = typer.Option(..., "--format", help="Declared film format name."),
    width: int = typer.Option(..., "--width", help="Render width; height follows the gate."),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    spp: int = typer.Option(1024, help="Samples per pixel per pass."),
    passes: int = typer.Option(2, help="Independent seeds; their spread is the MC error."),
    backend: str = typer.Option(DEFAULT_VARIANT, "--backend", help="Mitsuba variant."),
    field_width_mm: float = typer.Option(
        None,
        "--field-width-mm",
        help="Artwork field width imaged by the film width (a shot's stand.field_width_mm); "
        "default is the legacy 2 m object distance.",
    ),
    f_number: float = typer.Option(
        None, "--f-number", help="Stop down to this f-number (a shot's lens.f_number)."
    ),
) -> None:
    """Measure pitch, MTF50, grain and halation in film units for one format."""
    import json

    from celcam.benchmark.format_calibration import run_format_calibration
    from celcam.manifest import RUN_ROOT, new_run_id
    from celcam.optics.film_format import film_format as lookup

    _setup(backend)
    fmt = lookup(film_format)
    directory = out or RUN_ROOT / new_run_id(f"calibrate-{fmt.name}-{width}")
    result = run_format_calibration(
        fmt,
        width,
        directory,
        spp=spp,
        passes=passes,
        field_width_mm=field_width_mm,
        f_number=f_number,
    )
    p = result.payload
    typer.echo(f"wrote {result.metrics}\n      {result.contact_sheet}")
    typer.echo(
        json.dumps(
            {k: p[k] for k in ("ruler", "edge_lens", "edge_after_negative", "halation_point")}
            | {
                "grain_metered_patch": p["grain"][1]["layers"],
                "grain_synthetic_d1": p["grain_synthetic_d1"],
                "monte_carlo_sem": p["monte_carlo_sem"],
            },
            indent=1,
            default=float,
        )
    )
    raise typer.Exit(0 if abs(p["ruler"]["pitch_error"]) <= 0.01 else 1)


@app.command("calibrate-compare")
def calibrate_compare(
    first: Path = typer.Argument(..., help="metrics.json or its directory."),
    second: Path = typer.Argument(..., help="metrics.json or its directory, other width."),
) -> None:
    """Cross-resolution oracle: film-unit metrics of one format must agree."""
    import json

    from celcam.benchmark.format_calibration import compare_calibrations

    def load(path: Path) -> dict:
        path = path / "metrics.json" if path.is_dir() else path
        return json.loads(path.read_text(encoding="utf-8"))

    checks = compare_calibrations(load(first), load(second))
    failed = False
    for name, check in checks.items():
        status = {True: "PASS", False: "FAIL", None: "SKIP"}[check["pass"]]
        failed |= check["pass"] is False
        detail = check.get("skipped") or (
            f"{check.get('a', ''):.4g} vs {check.get('b', ''):.4g}  " if "a" in check else ""
        ) + (
            f"abs {check['absolute']:.4f} <= {check['tolerance']}"
            if "absolute" in check
            else f"rel {check['relative']:.4f} <= {check['tolerance']}"
        )
        typer.echo(f"  {status}  {name:36s} {detail}")
    raise typer.Exit(1 if failed else 0)


@app.command()
def render(
    scene: Path = typer.Argument(..., help="Scene TOML."),
    out: Path = typer.Option(None, "--out", "-o", help="Output EXR path."),
    spp: int = typer.Option(None, help="Override sample count."),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Render a scene TOML to EXR, writing a manifest alongside it."""
    from celcam.imageio import write_exr
    from celcam.manifest import Manifest, new_run_id
    from celcam.render import render as do_render
    from celcam.scene.spec import SceneSpec

    _setup(variant)
    spec = SceneSpec.from_toml(scene)
    if spp is not None:
        spec = spec.model_copy(
            update={"sampler": spec.sampler.model_copy(update={"sample_count": spp})}
        )

    manifest = Manifest(run_id=new_run_id(spec.name), fixture=spec.name)
    result = do_render(spec)

    destination = out or (manifest.directory / f"{spec.name}.exr")
    write_exr(result.image, destination)

    manifest.scene_hash = spec.content_hash()
    manifest.scene_spec = spec.manifest_dict()
    manifest.wall_seconds = result.seconds
    manifest.outputs = [str(destination)]
    manifest.metrics = {"mean": result.mean}
    manifest.passed = True
    path = manifest.write()

    typer.echo(f"wrote {destination} in {result.seconds:.2f}s")
    typer.echo(f"manifest {path}")


@app.command()
def compare(
    actual: Path = typer.Argument(...),
    reference: Path = typer.Argument(...),
) -> None:
    """Compare two EXRs and print the metrics the harness grades on."""
    from celcam.imageio import read_exr
    from celcam.metrics import compare_images

    result = compare_images(read_exr(actual), read_exr(reference))
    for key, value in result.as_dict().items():
        typer.echo(f"{key:>16}  {value}")


@app.command()
def bless(
    variant: str = typer.Option(DEFAULT_VARIANT),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
) -> None:
    """Regenerate the committed golden image.

    This overwrites a checked-in reference, so it asks first. Blessing is a claim
    that the *new* image is correct — say why in the commit message.
    """
    from celcam.fixtures.harness import GOLDEN_DIR, _reference_scene
    from celcam.imageio import write_exr
    from celcam.render import render as do_render

    _setup(variant)
    target = GOLDEN_DIR / "f22_reference.exr"
    if target.exists() and not yes:
        typer.confirm(f"Overwrite the existing golden at {target}?", abort=True)

    result = do_render(_reference_scene())
    write_exr(result.image, target)
    typer.echo(f"blessed {target} ({result.seconds:.2f}s)")
    typer.echo("Commit it with a message explaining why the new image is correct.")


@app.command()
def shot(
    spec: Path = typer.Argument(..., help="Shot TOML."),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory."),
    width: int = typer.Option(384, min=32, help="Render width in pixels."),
    spp: int = typer.Option(64, min=1, help="Samples per pixel for each pass."),
    variant: str = typer.Option(DEFAULT_VARIANT),
    film_format: str = typer.Option(
        None, "--format", help="Film format name; replaces [film].format in the spec."
    ),
    seed: int = typer.Option(None, help="Override the spec seed."),
    hard_t: bool = typer.Option(
        False, "--hard-t", help="A/B: every T-light pass with defocus 0 and no diffusion."
    ),
    display_gamut: str = typer.Option(
        "clip",
        help="'clip' (default, silent clamp) or 'compress' (constant-Y chroma reduction).",
    ),
    cache_dir: Path = typer.Option(
        None,
        "--cache-dir",
        help="Plate cache to read and extend instead of <out>/work/cache. Plates are keyed by "
        "scene hash, spp and seed, so a pass whose resolved scene is unchanged is reused.",
    ),
) -> None:
    """Render one declared single-frame shot (cel stack + T-light passes)."""
    from celcam.shot import load_shot
    from celcam.shot.run import run_shot
    from celcam.shot.spec import with_hard_t_light

    _setup(variant)
    loaded = load_shot(spec, format_override=film_format)
    if hard_t:
        loaded = with_hard_t_light(loaded)
    if display_gamut not in ("clip", "compress"):
        raise typer.BadParameter("display_gamut must be 'clip' or 'compress'")
    result = run_shot(
        loaded,
        out,
        width=width,
        spp=spp,
        variant=variant,
        seed=seed,
        display_gamut=display_gamut,  # type: ignore[arg-type]
        cache_dir=cache_dir,
    )
    typer.echo(f"print      {result.print_png}")
    typer.echo(f"comparator {result.comparator_png}")
    typer.echo(f"viewer     {result.viewer}")
    typer.echo(f"metrics    {result.metrics}")
    for name, passed in result.checks.items():
        typer.echo(f"  {'PASS' if passed else 'FAIL'}  {name}")
    raise typer.Exit(0 if all(result.checks.values()) else 1)


@app.command()
def refilm(
    shot_dir: Path = typer.Argument(..., help="A finished `celcam shot` output directory."),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory."),
    pass_scale: list[str] = typer.Option(
        [], "--pass-scale", help="NAME=VALUE linear exposure scale of one pass (repeatable)."
    ),
    sweep: str = typer.Option(
        None, "--sweep", help="NAME=V1,V2,..: one print per exposure scale of that pass."
    ),
    scatter_profile: str = typer.Option("model_default"),
    grain_structure: str = typer.Option(None, help="Default: the shot's [film] declaration."),
    print_mtf: str = typer.Option(None, help="Default: the shot's [film] declaration."),
    fog: int = typer.Option(
        None, "--fog", min=1, max=3, help="Add a Fog 1/2/3 to every exposure."
    ),
    cross: list[str] = typer.Option(
        [],
        "--cross",
        help="Add a cross screen, e.g. "
        "4pt:pitch_mm=2,groove_um=50,passes=headlight+windows+neon "
        "(no passes= means every exposure). Repeatable.",
    ),
    no_front_filters: bool = typer.Option(
        False, "--no-front-filters", help="Ignore the shot's declared front filters."
    ),
    display_gamut: str = typer.Option("compress", help="'clip' or 'compress'."),
    allow_unverified: bool = typer.Option(
        False,
        "--allow-unverified",
        help="Use plates of a legacy run whose metrics.json records no plate sha256.",
    ),
) -> None:
    """Re-run film, print and scan from a shot's cached exposure plates (no render)."""
    from celcam.shot.refilm import parse_scales, parse_sweep, sweep_refilm
    from celcam.shot.refilm import refilm as run_refilm

    if display_gamut not in ("clip", "compress"):
        raise typer.BadParameter("display_gamut must be 'clip' or 'compress'")
    _setup(DEFAULT_VARIANT)
    scales = parse_scales(pass_scale)
    common: dict[str, Any] = dict(
        scatter_profile=scatter_profile,
        grain_structure=grain_structure,
        print_mtf=print_mtf,
        fog=fog,
        cross=cross,
        drop_front_filters=no_front_filters,
        allow_unverified=allow_unverified,
    )
    if sweep:
        written = sweep_refilm(
            shot_dir,
            out,
            parse_sweep(sweep),
            display_gamut=display_gamut,  # type: ignore[arg-type]
            pass_scales=scales,
            **common,
        )
        for tag, path in written.items():
            typer.echo(f"{tag:>8}  {path / 'print_k75p.png'}")
    else:
        run_refilm(
            shot_dir,
            {display_gamut: out},  # type: ignore[dict-item]
            pass_scales=scales,
            **common,
        )
        typer.echo(f"print  {out / 'print_k75p.png'}")


@app.command()
def preview(
    spec: Path = typer.Argument(..., help="Shot TOML."),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory."),
    width: int = typer.Option(1024, min=32, help="Render width in pixels."),
    seed: int = typer.Option(None, help="Override the spec seed (grain)."),
    grain: GrainMode = typer.Option(
        GrainMode.exact,
        "--grain",
        help="Exact tracer grain, fitted fast tiles, or off; respects [film].grain=false.",
    ),
    film_format: str = typer.Option(
        None, "--format", help="Film format name; replaces [film].format in the spec."
    ),
    display_gamut: str = typer.Option("clip", help="'clip' or 'compress'."),
    compare: Path = typer.Option(
        None,
        "--compare",
        help="A `celcam shot` output directory of the same shot: print per-plate exposure "
        "ratios and print-level error (CIEDE2000, SSIM, glow profile).",
    ),
    no_plates: bool = typer.Option(
        False, "--no-plates", help="Skip writing the negative_exposure_*.exr plates."
    ),
) -> None:
    """Quick preview of a shot: 2D exposure plates + the real film chain, no ray tracing.

    CPU only (the film chain is numpy). Writes print_k75p.png, metrics.json and, unless
    --no-plates, plates that `celcam refilm` accepts.
    """
    import json

    from celcam.shot import load_shot
    from celcam.shot.preview import run_preview
    from celcam.shot.preview_metrics import compare_to_traced

    if display_gamut not in ("clip", "compress"):
        raise typer.BadParameter("display_gamut must be 'clip' or 'compress'")
    _setup(DEFAULT_VARIANT)
    loaded = load_shot(spec, format_override=film_format)
    result = run_preview(
        loaded,
        out,
        width=width,
        seed=seed,
        display_gamut=display_gamut,  # type: ignore[arg-type]
        write_plates=not no_plates,
        grain_mode=grain,
    )
    typer.echo(f"print    {result.print_png}")
    typer.echo("seconds  " + json.dumps({k: round(v, 2) for k, v in result.seconds.items()}))
    if compare is not None:
        report = compare_to_traced(loaded, result.directory, result.plates, compare)
        typer.echo(json.dumps(report, indent=2))


@app.command("shot-sequence")
def shot_sequence(
    sheet: Path = typer.Argument(..., help="Exposure sheet (.json), as for `celcam draft`."),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory."),
    width: int = typer.Option(384, min=32, help="Render width in pixels."),
    spp: int = typer.Option(64, min=1, help="Samples per pixel for each pass."),
    jobs: int = typer.Option(
        3, min=1, help="Processes. One traces at a time; the others do CPU work."
    ),
    variant: str = typer.Option(DEFAULT_VARIANT),
) -> None:
    """Trace every unfinished frame of a sheet, overlapping CPU and tracing work."""
    from celcam.shot.draft import read_sheet
    from celcam.shot.sequence import render_sequence

    done = render_sequence(
        read_sheet(sheet),
        out,
        width=width,
        spp=spp,
        variant=variant,
        jobs=jobs,
        thread_count=env_thread_override(),
        on_done=lambda task, s: typer.echo(f"frame {task.index} {s:.1f} s"),
    )
    typer.echo(f"{done} frames rendered into {out}")


@app.command()
def draft(
    specs: list[Path] = typer.Argument(
        ..., help="Shot TOMLs, one per film frame in order, or one exposure sheet (.json)."
    ),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory."),
    width: int = typer.Option(512, min=32, help="Render width in pixels."),
    fps: int = typer.Option(24, min=1),
    jobs: int = typer.Option(4, min=1, help="Worker processes, one core each."),
) -> None:
    """Draft a still or a whole loop on the CPU, for choosing before tracing.

    The preview's look from cached layers and tables. Trust it for exposure, glow, colour and
    timing; not for fine texture, where the trace adds its own noise.
    """
    import json

    from celcam.shot.draft import read_sheet, render_loop

    if len(specs) == 1 and specs[0].suffix == ".json":
        rows = read_sheet(specs[0])
    else:
        rows: list[dict[str, Any]] = [
            {"shot": str(p), "seed": None, "exposures": []} for p in specs
        ]
        if len(rows) > 1:
            # Per-frame TOMLs already carry their own grain seeds.
            from celcam.shot import load_shot

            for row in rows:
                row["seed"] = load_shot(Path(str(row["shot"]))).spec.seed
    typer.echo(json.dumps(render_loop(rows, out, width=width, fps=fps, jobs=jobs), indent=2))


@app.command("shot-pack")
def shot_pack(
    root: Path = typer.Argument(
        ..., help="Directory holding one `celcam shot` output per variant."
    ),
    variants: str = typer.Option(..., help="Comma-separated variant directory names."),
) -> None:
    """Fixed 1:1 owner crops of named regions and a pins.json for a set of hero renders."""
    from celcam.shot.pack import make_pack

    pins = make_pack(root, variants.split(","))
    typer.echo(f"wrote {root / 'pins.json'} ({len(pins['variants'])} variants)")


@app.command("shot-convergence")
def shot_convergence(
    spec: Path = typer.Argument(..., help="Shot TOML."),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory."),
    width: int = typer.Option(1024, min=32),
    spps: str = typer.Option("512,2048,8192", help="Comma-separated sample counts."),
    seeds: str = typer.Option("0,1,2,3", help="Comma-separated seeds."),
    variant: str = typer.Option(DEFAULT_VARIANT),
    film_format: str = typer.Option(None, "--format"),
) -> None:
    """Grain-off seed-to-seed convergence of the T-light effect and the dark walls."""
    import json

    from celcam.shot import load_shot
    from celcam.shot.convergence import run_convergence

    _setup(variant)
    loaded = load_shot(spec, format_override=film_format)
    result = run_convergence(
        loaded,
        out,
        width=width,
        spps=tuple(int(v) for v in spps.split(",")),
        seeds=tuple(int(v) for v in seeds.split(",")),
        variant=variant,
    )
    for spp, row in result["rows"].items():
        typer.echo(f"spp {spp:>5}  " + json.dumps({k: v for k, v in row.items()}))
    typer.echo(f"selected spp: {result['selected_spp']}")


if __name__ == "__main__":
    app()
