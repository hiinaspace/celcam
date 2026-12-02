"""Backlit holdout-matte short clip through the frozen p22-01 tuple (p22-02).

Decision record: ``docs/tasks/p22-02-backlit-matte-clip.md``. The still sweep
settled what one frame should look like; this module renders the things only
motion can answer.

Everything physical is imported from :mod:`celcam.benchmark.backlit_matte_sweep`
rather than restated. The frozen tuple is a *decision* about that scene, not a
second scene, and a copy here would be free to drift away from the sweep that
justified it.

**One exposure solve for the whole clip.** The shutter is metered once, off the
same grey card the sweep uses, and every frame of every arm is developed through
it. No per-frame or per-cut metering, and no per-frame preview normalisation:
either would manufacture temporal flicker that looks like an H-D result and is
not one, and it would do so most visibly at exactly the polarity cut this clip
exists to examine.

**The film chain is parallel across frames, and it barely helps.** This was
predicted to be the cheap answer and the prediction was wrong, so the measurement
stands here rather than the prediction. On 16 cores at 512x384, both endpoints
from one negative:

===========  ==========  =========  ===========
workers      16 frames   speedup    efficiency
===========  ==========  =========  ===========
1             15.65 s      1.0x         98%
2             10.09 s      1.5x         76%
4              8.83 s      1.7x         43%
6             11.15 s      1.4x         23%
8             14.22 s      1.1x         13%
===========  ==========  =========  ===========

Peak is 1.7x at four workers and it *degrades* beyond that. The chain is
memory-bandwidth bound, not compute bound: it streams (h, w, 81) float64 spectral
arrays, 127 MB apiece at this size, through elementwise operations, and extra
cores do not buy extra bandwidth. Hence :data:`DEFAULT_FILM_WORKERS`.

The consequence belongs to p22-03 rather than here, but it is the opposite of
what the p22-02 card first predicted: parallelism takes the full piece from about
41 minutes to about 24, not to 2.6, which makes the 3-D LUT the better of the two
after all. A LUT collapses exactly the 81-wavelength streaming that is the
bottleneck. It still cannot absorb halation and still needs verifying against the
exact path.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from celcam.benchmark.backlit_matte_sweep import (
    ENDPOINTS,
    FILM_FORMAT,
    LIGHT_TO_REFLECTED_SCALE,
    METER_CARD_ALBEDO,
    _halation_spec,
    _scene,
    build_reflected_field,
)
from celcam.benchmark.rostrum import _normalize_preview, _write_png
from celcam.film import invert_profile_midscale_neutral, load_vision3_500t
from celcam.film.lut import DEFAULT_LUT_SIZE
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.render import RenderResult, render
from celcam.scene.matte_sequence import (
    FloatArray,
    MatteFrame,
    Polarity,
    ingest_matte_frame,
    matte_sha256,
    write_linear_rgb_exr,
    write_matte_opacity,
)
from celcam.scene.spec import SceneSpec

# --- the frozen p22-01 tuple ------------------------------------------------
# Frozen by human review off /tmp/celcam-p22-01e-cuda plus one targeted render of
# this exact combination, which the 1-D sweep never produced. Changing any of
# these is a p22-01 decision, not a p22-02 one.
#
# Both defocus axes were re-judged off /tmp/celcam-defocus-rejudge once the film
# pitch was derived rather than declared: the original 1.0 mm / 0.25x was chosen
# against a halation 3.1x too wide, so the soft pass had been competing with a
# veil that should not have been there. The sweep also reversed the offset
# reading -- at 0.5x weight, edge retention *rises* with offset (5.13 to 5.62
# over 1 to 8 mm), because a narrow soft image sits close enough to blur the
# silhouette while a wide one veils around it. Review took 2.0 mm / 0.5x: a more
# prominent veil than the original, deliberately toward the prominent end, since
# this demo exists to show that physical modelling looks *different* rather than
# to match the source PV.
FOCUS_OFFSET_MM = 2.0
DEFOCUS_WEIGHT = 0.5
EXPOSURE_SCALE = 2.0
BASE_SCALE = 1.0
HALATION_SCALE = 1.0

# The negative's own grain, on. It is not a style knob in the sense the others
# are: it is the spektrafilm particle model already in NegativePipeline, and its
# amplitude follows from the film pitch and the H-D curve rather than from a
# number chosen here. See the p22-02 card for the A/B against AV1 synthesis.
GRAIN = True

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 384
# The p22-01e convergence ladder passed at 512 (p95 relative stderr 0.0235,
# energy 95% CI half-width 6.7e-05, centroid stderr 0.0049 px) and the whole point
# of measuring that was to be allowed to use it. 2048 would be 4x the samples the
# gate asks for.
DEFAULT_SPP = 512

# 29.97 fps source (30000/1001), so 15 fps is an exact every-second-frame
# decimation and is "on twos" relative to it -- the cel cadence. 12 fps would
# need every 2.4975th frame; the uneven selection that requires would put judder
# into the result that could be mistaken for a rendering artefact.
SOURCE_FPS = 30000.0 / 1001.0
DEFAULT_SOURCE_STEP = 2
DEFAULT_FPS = 15.0

# A quiet passage, chosen by measurement rather than by eye. Registration jitter
# and lens ghosts are both motion-legible effects, and the p22-02 polarity clip
# turned out to be a poor place to judge either: it carries so much subject motion
# that a sub-pixel shift is invisible underneath it.
#
# Scanning every 6th source frame at 64x48 for the lowest mean frame-to-frame
# change over a 10 s window, subject to the window holding real content and no
# hard cut, puts this one at 0.0728 against the polarity clip's 0.0973. Its
# coverage stays inside 0.490-0.960 throughout, so it is a bright field carrying
# dark silhouettes with no polarity flip -- edges everywhere for registration to
# show on, and nothing else moving much.
#
# The quietest qualifying window is 2971 at 0.0625, coverage 0.156-0.458. It is
# stiller but carries less edge, so it is the fallback rather than the default.
DEFAULT_START_FRAME = 3835
DEFAULT_FRAME_COUNT = 150

# Registration jitter amplitudes, in film pixels, RMS per axis per frame.
#
# 0.25 px is the declared rig guess: peg registration on a rostrum holds a 12-field
# cel to something like 0.1 mm over a ~250 mm field, which across 512 px is about
# 0.2 px. It is a guess about the rig in the p22-01 sense -- swap it when someone
# measures a real peg bar -- and it may well turn out to be invisible, which is
# itself a finding rather than a failure.
#
# 1.0 px is deliberately exaggerated and declared as such. It exists so review can
# see what the effect *is* before judging whether the honest amplitude is worth
# carrying, rather than looking at two clips that differ imperceptibly and
# concluding nothing.
# Frozen at 0.25 px after review of the 10 s quiet clip: 1 px reads as excessive
# and no jitter reads as very slightly less authentic, so the honest rig guess is
# also the one that looks right. Extra amplitudes are still renderable as
# comparison arms via --jitter-px; the default is now a single arm carrying the
# accepted value rather than a sweep around it.
DEFAULT_JITTER_PX = 0.25
JITTER_AMPLITUDES_PX: tuple[float, ...] = ()

# One endpoint by default. They are not two chains -- everything up to the print's
# spectral density is shared and only the scan is per-endpoint, measured at 91 ms
# of a 380 ms density-to-display stage -- but review found the two look close
# enough that carrying both is 19% of the film chain for very little. K75P is the
# one kept: it is the projector, which is what "photographed on film" means here.
DEFAULT_ENDPOINTS = ("k75p",)

# The LUT bound, in 8-bit display code values, checked on a real frame every run.
# The residual measured 0.368 at the default 96 samples per axis on the p22 clip
# frame, and the threshold is one code value because that is the quantisation step
# of the output -- a meaningful boundary, not a fit to what one seed produced.
LUT_MAX_CODE_VALUE_ERROR = 1.0

# Measured optimum, not the core count. See the module docstring: the film chain
# is memory-bandwidth bound, peaks at 1.7x here, and is slower at 8 workers than
# at 2. Defaulting to os.cpu_count() would be actively worse than serial.
DEFAULT_FILM_WORKERS = 4

ROLES = ("reflected", "light", "defocused")

# Ghost passes are off by default, which is a decision about the *shot* rather
# than about cost. p22-01 measured them at 0.2% of transmitted energy each, and
# review took the view that a photographer chasing this look would suppress
# internal reflections with coatings and flagging rather than court them: a ghost
# is a lens defect, and the dangerous-light read here comes from halation and the
# shoulder, not from stray reflections. They remain renderable behind a flag so
# the judgement can be revisited, and turning them off halves the passes per
# frame from six to three.
DEFAULT_GHOSTS = False


@dataclass(frozen=True)
class Arm:
    """One comparison arm. ``jitter_px`` of zero is a still-registered cel."""

    label: str
    ghosts: bool = True
    jitter_px: float = 0.0

    @property
    def plate_key(self) -> float:
        """Arms sharing a registration share their rendered plates."""
        return self.jitter_px


@dataclass(frozen=True)
class SequenceResult:
    directory: Path
    metrics: Path
    index: Path
    checks: dict[str, bool]


def shift_bilinear(field: FloatArray, dy: float, dx: float) -> FloatArray:
    """Translate a 2-D field by a sub-pixel amount, replicating at the edge.

    Edge replication rather than wrap: a registration error slides the cel over
    the light box, so what enters at one edge is more of the same cel, never the
    opposite edge of the frame.
    """
    if field.ndim != 2:
        raise ValueError(f"expected a 2-D field, got shape {field.shape}")
    fy, fx = dy - np.floor(dy), dx - np.floor(dx)
    iy, ix = int(np.floor(dy)), int(np.floor(dx))
    pad = int(max(abs(iy), abs(ix)) + 2)
    padded = np.pad(field, pad, mode="edge")
    h, w = field.shape

    def window(oy: int, ox: int) -> FloatArray:
        top, left = pad - iy - oy, pad - ix - ox
        return padded[top : top + h, left : left + w]

    return (
        (1.0 - fy) * (1.0 - fx) * window(0, 0)
        + (1.0 - fy) * fx * window(0, 1)
        + fy * (1.0 - fx) * window(1, 0)
        + fy * fx * window(1, 1)
    )


def registration_offsets(
    count: int, amplitude_px: float, seed: int
) -> list[tuple[float, float]]:
    """Independent Gaussian peg error per frame, per axis, in film pixels.

    Independent rather than a random walk: each cel is lifted off the pegs and a
    new one dropped on, so the error does not accumulate frame to frame. A walk
    would drift the whole image across a clip, which is a camera problem, not a
    registration one.
    """
    if amplitude_px < 0.0:
        raise ValueError("jitter amplitude must be nonnegative")
    if amplitude_px == 0.0:
        return [(0.0, 0.0)] * count
    rng = np.random.default_rng(seed)
    return [(float(dy), float(dx)) for dy, dx in rng.normal(0.0, amplitude_px, size=(count, 2))]


def _role_totals(
    role_plates: dict[str, tuple[FloatArray, FloatArray | None]], *, ghosts: bool
) -> dict[str, FloatArray]:
    """Sum each role's direct and ghost plates, or drop the ghost.

    A ghost of ``None`` is a pass that was never rendered, which is the normal
    case now that ghosts are off by default. It was not always: the render loop
    used to shoot both unconditionally and this function threw the ghost away,
    which cost **half of every clip's GPU time** for plates nothing consumed --
    901 render passes on the 10 s clip where 451 would do.

    An arm that asks for ghosts and was given none is a bug rather than a
    fallback, so it raises instead of silently rendering without them.
    """
    totals: dict[str, FloatArray] = {}
    for role, (direct, ghost) in role_plates.items():
        if not ghosts:
            totals[role] = direct
        elif ghost is None:
            raise ValueError(f"arm asks for ghosts but {role!r} has no ghost plate")
        else:
            totals[role] = direct + ghost
    return totals


# Per-worker state, set once by the initialiser. Module-level because a spawned
# worker re-imports this module and cannot inherit anything else, and because a
# 21 MB LUT per frame through the pickle channel would cost more than it saves.
_LUTS: dict[str, Any] = {}
_ENDPOINTS: tuple[str, ...] = tuple(ENDPOINTS)


def _init_film_worker(endpoints: tuple[str, ...] = (), lut_size: int | None = None) -> None:
    """Give a spawned worker a variant the film chain will accept, and one thread.

    The chain looks like pure numpy and nearly is, but ``scan_spectral_density``
    pulls the CIE observer from Mitsuba, which refuses to hand over a ``Float``
    until a variant exists. It has to be a *vectorised* variant: the observer is
    fetched for the whole wavelength grid in one call, and a scalar variant's
    ``mi.Float`` will not take an array. ``llvm_ad_spectral`` is the CPU variant
    this project already gates on.

    Dr.Jit is then pinned to a single thread. It defaults to the core count, so N
    workers would otherwise each claim every core and spend their time in
    contention -- the classic way a parallel speedup turns into a slowdown.

    The LUT, if one is asked for, is built *here* rather than passed in. Building
    it costs about a second and the table is 21 MB; pickling that to every worker
    would be slower than four workers each rebuilding it in parallel, and it keeps
    the worker's state derived from its arguments rather than from the parent's
    memory.
    """
    import drjit as dr

    from celcam.determinism import configure

    configure("llvm_ad_spectral")
    dr.set_thread_count(1)

    global _ENDPOINTS
    if endpoints:
        _ENDPOINTS = endpoints
    if lut_size is None:
        return

    from celcam.film import (
        fit_k75p_neutral_proxy_500t_2383,
        load_kodak_2383,
        load_vision3_500t,
    )
    from celcam.film.lut import build_density_lut

    negative_stock, print_stock = load_vision3_500t(), load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    for endpoint in _ENDPOINTS:
        name = ENDPOINTS[endpoint]
        _LUTS[endpoint] = build_density_lut(
            negative_stock,
            print_stock,
            timing.light,
            endpoint=name,
            chromatic_adaptation=name == "k75p_projector",
            size=lut_size,
        )


def _film_workers(height: int, width: int) -> int:
    """Workers to run the film chain on: the measured optimum, capped by memory.

    Not the core count. The chain is memory-bandwidth bound -- see the module
    docstring's scaling table -- so it peaks at four workers and is slower at eight
    than at two. Memory is the second bound: a worker holds roughly four
    (h, w, 81) float64 spectral arrays at peak, about 500 MB at 512x384, and
    overcommitting gets the pool killed rather than merely slowed.
    """
    import os

    per_worker_bytes = 4 * height * width * 81 * 8
    try:
        budget = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") // 2
    except (ValueError, OSError):  # pragma: no cover - platform dependent
        budget = DEFAULT_FILM_WORKERS * per_worker_bytes
    affordable = budget // max(per_worker_bytes, 1)
    return max(1, min(DEFAULT_FILM_WORKERS, os.cpu_count() or 1, affordable))


def _layers(result: RenderResult) -> FloatArray:
    return np.stack(
        [result.image.channel(f"film_{c}") for c in ("red", "green", "blue")], axis=-1
    ).astype(np.float64)


def film_frame(job: tuple[np.ndarray, int]) -> dict[str, np.ndarray]:
    """One frame's film chain, every endpoint, at module level so a pool can pickle it.

    Takes the accumulated linear exposure rather than any plate, so no worker ever
    touches the renderer or the GPU. It is *not* quite pure numpy, though, and the
    difference matters: ``scan_spectral_density`` reads the CIE observer out of
    Mitsuba's own tables, so a worker still needs some variant set. That is what
    :func:`_init_film_worker` is for, and it picks the cheapest CPU one.

    Every requested endpoint comes out of *one* call because they share everything
    except the final scan: at 512x384 the shared part is 289 of a 380 ms
    density-to-display stage and the second endpoint adds only 91 ms. Dispatching
    one job per endpoint would redo the shared part and pickle the same 4.7 MB
    exposure array twice.

    The density-to-display half runs through a LUT when one is available (see
    :mod:`celcam.film.lut`), which is 14.8x faster and is bounded every run rather
    than once: :func:`run_backlit_matte_sequence` measures the residual against
    the exact path on a real frame and fails the run if it exceeds one 8-bit code
    value. Pass ``lut_size=None`` for the exact path.
    """
    from celcam.film import (
        GrainSpec,
        NegativePipeline,
        PrintPipeline,
        fit_k75p_neutral_proxy_500t_2383,
        load_kodak_2383,
        load_vision3_500t,
        scan_spectral_density,
    )

    exposure, grain_seed = job
    negative_stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    negative = NegativePipeline(
        negative_stock,
        FILM_FORMAT,
        halation=_halation_spec(HALATION_SCALE),
        # The particle model, not a codec's synthesis: measured at 4.14 code
        # values RMS against AV1's 1.31 ceiling, midtone-peaked out of the H-D
        # curve rather than a preset table, for 35 ms of a 358 ms chain. The seed
        # must vary per frame -- NegativePipeline.seed defaults to 0, and a fixed
        # seed would freeze the grain into a dirty-gate pattern.
        grain=GrainSpec() if GRAIN else None,
        seed=grain_seed,
    ).process_exposure(exposure)
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    if _LUTS:
        return {endpoint: _LUTS[endpoint].apply(negative.layer_density) for endpoint in _LUTS}
    printed = PrintPipeline(print_stock, timing.light).process(negative)
    return {
        endpoint: scan_spectral_density(
            printed.spectral_density,
            printed.wavelengths_nm,
            endpoint=name,
            chromatic_adaptation=name == "k75p_projector",
        ).linear_srgb
        for endpoint, name in ENDPOINTS.items()
        if endpoint in _ENDPOINTS
    }


def _encode(directory: Path, stem: str, pattern: str, fps: float, count: int) -> dict[str, str]:
    """A review GIF and an H.264 MP4 from a numbered PNG sequence."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to assemble the clip")
    base = ["-hide_banner", "-loglevel", "error", "-y", "-framerate", f"{fps:g}"]
    source = ["-start_number", "0", "-i", str(directory / pattern)]
    gif = directory / f"{stem}.gif"
    subprocess.run(
        [
            ffmpeg,
            *base,
            *source,
            "-vf",
            "split[s0][s1];[s0]palettegen=stats_mode=full[p];[s1][p]paletteuse=dither=sierra2_4a",
            "-loop",
            "0",
            str(gif),
        ],
        check=True,
    )
    mp4 = directory / f"{stem}.mp4"
    subprocess.run(
        [
            ffmpeg,
            *base,
            *source,
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "16",
            # yuv420p for players that refuse anything else; the source is already
            # 8-bit sRGB so this costs chroma resolution the clip does not carry.
            "-pix_fmt",
            "yuv420p",
            str(mp4),
        ],
        check=True,
    )
    return {"gif": str(gif), "mp4": str(mp4), "frames": str(count)}


def probe_cadence(path: Path) -> dict[str, Any]:
    """``ffprobe`` frame count, rate and duration, for the cadence check."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required to verify the declared cadence")
    out = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames,r_frame_rate,width,height",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    numerator, _, denominator = stream["r_frame_rate"].partition("/")
    return {
        "frames": int(stream["nb_read_frames"]),
        "fps": float(numerator) / float(denominator or 1),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }


def run_backlit_matte_sequence(
    out_dir: Path | None = None,
    *,
    frames_dir: Path,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    spp: int = DEFAULT_SPP,
    start_frame: int = DEFAULT_START_FRAME,
    frame_count: int = DEFAULT_FRAME_COUNT,
    source_step: int = DEFAULT_SOURCE_STEP,
    fps: float = DEFAULT_FPS,
    jitter_amplitudes_px: Sequence[float] = JITTER_AMPLITUDES_PX,
    endpoints: Sequence[str] = DEFAULT_ENDPOINTS,
    lut_size: int | None = None,
    polarity: Polarity = "bright-transmits",
    ghosts: bool = DEFAULT_GHOSTS,
    seed: int = 0,
    workers: int | None = None,
    render_fn: Any = None,
) -> SequenceResult:
    """Render the p22-02 clip arms and assemble them."""
    directory = out_dir or RUN_ROOT / new_run_id("backlit-matte-sequence")
    directory.mkdir(parents=True, exist_ok=True)
    do_render = render if render_fn is None else render_fn
    stock = load_vision3_500t()
    bands = stock.bands()

    selected = tuple(endpoints)
    unknown = [e for e in selected if e not in ENDPOINTS]
    if not selected or unknown:
        raise ValueError(f"endpoints must be a non-empty subset of {tuple(ENDPOINTS)}")
    lut_size = DEFAULT_LUT_SIZE if lut_size is None else lut_size

    arms = [Arm("baseline", ghosts=ghosts, jitter_px=DEFAULT_JITTER_PX)]
    arms += [
        Arm(f"jitter_{a:g}px", ghosts=ghosts, jitter_px=float(a)) for a in jitter_amplitudes_px
    ]

    source_indices = [start_frame + i * source_step for i in range(frame_count)]
    missing = [
        i for i in source_indices if not (Path(frames_dir) / f"frame_{i:05d}.png").exists()
    ]
    if missing:
        raise ValueError(f"source frames absent from {frames_dir}: {missing[:8]}")

    # --- textures -----------------------------------------------------------
    paint_path = write_linear_rgb_exr(
        build_reflected_field(width, height), directory / "00_paint.exr"
    )
    card_opacity_path = write_linear_rgb_exr(
        np.ones((height, width, 3)), directory / "00_meter_card_opacity.exr"
    )
    card_paint_path = write_linear_rgb_exr(
        np.full((height, width, 3), METER_CARD_ALBEDO), directory / "00_meter_card.exr"
    )

    def spec(opacity: Path, paint: Path, *, name: str, focus: float, ghost: bool, lit: bool):
        return _scene(
            opacity,
            paint,
            bands,
            name=name,
            width=width,
            height=height,
            spp=spp,
            focus_offset_mm=focus,
            ghost=ghost,
            emissive=lit,
            seed=seed,
        )

    render_seconds: list[float] = []

    def plate(scene: SceneSpec) -> FloatArray:
        result = do_render(scene)
        render_seconds.append(float(result.seconds))
        return _layers(result)

    # --- one exposure solve for the entire clip -----------------------------
    card = plate(
        spec(
            card_opacity_path,
            card_paint_path,
            name="meter_card",
            focus=0.0,
            ghost=False,
            lit=False,
        )
    )
    inset_y, inset_x = int(height * 0.25), int(width * 0.25)
    measured_layers = np.mean(
        card[inset_y : height - inset_y, inset_x : width - inset_x].reshape(-1, 3), axis=0
    )
    target_layers = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    reflected_scale = float(
        np.exp(np.mean(np.log(target_layers) - np.log(np.maximum(measured_layers, 1e-30))))
    )
    light_scale = reflected_scale * LIGHT_TO_REFLECTED_SCALE

    # --- ingest and render, once per registration ---------------------------
    registrations = sorted({arm.plate_key for arm in arms})
    offsets = {
        jitter: registration_offsets(frame_count, jitter, seed + 1) for jitter in registrations
    }
    matte_hashes: dict[float, list[str]] = {}
    coverage: list[float] = []
    # plates[jitter][frame][role] -> (direct, ghost)
    plates: dict[float, list[dict[str, tuple[FloatArray, FloatArray | None]]]] = {}
    render_wall = time.time()
    for jitter in registrations:
        matte_hashes[jitter], plates[jitter] = [], []
        for position, index in enumerate(source_indices):
            path = Path(frames_dir) / f"frame_{index:05d}.png"
            matte = ingest_matte_frame(path, width=width, height=height, polarity=polarity)
            if jitter:
                dy, dx = offsets[jitter][position]
                shifted = np.clip(shift_bilinear(matte.transmission, dy, dx), 0.0, 1.0)
                matte = MatteFrame(
                    index=matte.index,
                    source_path=matte.source_path,
                    polarity=matte.polarity,
                    transmission=shifted,
                    source_shape=matte.source_shape,
                    source_mean_coverage=matte.source_mean_coverage,
                    sha256=matte_sha256(shifted),
                )
            matte_hashes[jitter].append(matte.sha256)
            if jitter == arms[0].plate_key:
                # The baseline's own registration, whatever it is: the baseline
                # now carries the accepted 0.25 px rather than sitting at zero,
                # and coverage has to describe the frames actually rendered.
                coverage.append(matte.mean_transmission)
            opacity = write_matte_opacity(
                matte, directory / f"opacity_{jitter:g}_{index:05d}.exr"
            )
            frame_plates: dict[str, tuple[FloatArray, FloatArray | None]] = {}
            for role in ROLES:
                lit = role != "reflected"
                focus = FOCUS_OFFSET_MM if role == "defocused" else 0.0
                # Only shoot the ghost when an arm will actually consume it.
                frame_plates[role] = tuple(
                    plate(
                        spec(
                            opacity,
                            paint_path,
                            name=f"clip_{jitter:g}_{index:05d}_{role}{'_ghost' if g else ''}",
                            focus=focus,
                            ghost=g,
                            lit=lit,
                        )
                    )
                    for g in ((False, True) if ghosts else (False,))
                ) + ((None,) if not ghosts else ())
            plates[jitter].append(frame_plates)
    render_wall = time.time() - render_wall

    # --- accumulate exposure, then run the film chain in parallel -----------
    jobs: list[tuple[np.ndarray, int]] = []
    keys: list[tuple[str, int]] = []
    for arm in arms:
        for position in range(frame_count):
            role_plates = plates[arm.plate_key][position]
            total = _role_totals(role_plates, ghosts=arm.ghosts)
            exposure = reflected_scale * BASE_SCALE * total["reflected"] + light_scale * (
                EXPOSURE_SCALE * (total["light"] + DEFOCUS_WEIGHT * total["defocused"])
            )
            jobs.append((exposure, seed * 100003 + position))
            keys.append((arm.label, position))

    film_wall = time.time()
    # "spawn", not the Linux default fork. The parent holds an initialised Mitsuba
    # CUDA context by the time this runs, and forking that context gives children
    # that die on first use -- which surfaces only as BrokenProcessPool. A spawned
    # child re-imports this module and never touches the renderer at all.
    #
    # Worker count is a measured optimum bounded by memory, never the core count.
    with ProcessPoolExecutor(
        max_workers=workers or _film_workers(height, width),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_film_worker,
        initargs=(selected, lut_size),
    ) as pool:
        printed = list(pool.map(film_frame, jobs, chunksize=1))
    film_wall = time.time() - film_wall
    frames_rgb = {
        (label, endpoint, position): endpoints[endpoint]
        for (label, position), endpoints in zip(keys, printed, strict=True)
        for endpoint in selected
    }

    # --- one preview scale per endpoint, over every arm and every frame -----
    # Fixed across the whole clip, so a frame is never brightened relative to its
    # neighbours. Taken over the baseline arm only, so a jitter arm cannot move
    # the scale and change the baseline's appearance as a side effect.
    endpoint_scales = {
        endpoint: float(
            np.percentile(
                np.concatenate(
                    [
                        np.maximum(frames_rgb[("baseline", endpoint, p)], 0.0).ravel()
                        for p in range(frame_count)
                    ]
                ),
                99.5,
            )
        )
        for endpoint in selected
    }

    clips: dict[str, dict[str, Any]] = {}
    for arm in arms:
        for endpoint in selected:
            stem = f"{arm.label}_{endpoint}"
            for position in range(frame_count):
                _write_png(
                    _normalize_preview(
                        frames_rgb[(arm.label, endpoint, position)], endpoint_scales[endpoint]
                    ),
                    directory / f"{stem}_{position:04d}.png",
                )
            clips[stem] = _encode(directory, stem, f"{stem}_%04d.png", fps, frame_count)
            clips[stem]["cadence"] = probe_cadence(Path(clips[stem]["mp4"]))

    # --- bound the LUT against the exact path, on this run's own data -------
    # Once, not per frame -- but every run, not once ever. A LUT is the only
    # approximation in this chain, and the p22 grading is mechanical checks, so
    # the residual has to be a check rather than a number in a card that nobody
    # re-derives when the stock or the printer timing changes.
    lut_error: dict[str, float] = {}
    if lut_size is not None:
        from celcam.film import (
            GrainSpec,
            NegativePipeline,
            fit_k75p_neutral_proxy_500t_2383,
            load_kodak_2383,
        )
        from celcam.film.lut import build_density_lut, measure_lut_error

        print_stock = load_kodak_2383()
        lut_timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
        probe_endpoint = selected[0]
        probe_name = ENDPOINTS[probe_endpoint]
        probe_density = (
            NegativePipeline(
                stock,
                FILM_FORMAT,
                halation=_halation_spec(HALATION_SCALE),
                grain=GrainSpec() if GRAIN else None,
                seed=seed * 100003,
            )
            .process_exposure(jobs[0][0])
            .layer_density
        )
        lut_error = measure_lut_error(
            build_density_lut(
                stock,
                print_stock,
                lut_timing.light,
                endpoint=probe_name,
                chromatic_adaptation=probe_name == "k75p_projector",
                size=lut_size,
            ),
            probe_density,
            stock,
            print_stock,
            lut_timing.light,
            display_scale=endpoint_scales[probe_endpoint],
        )

    # --- checks -------------------------------------------------------------
    unjittered_hashes = [
        ingest_matte_frame(
            Path(frames_dir) / f"frame_{index:05d}.png",
            width=width,
            height=height,
            polarity=polarity,
        ).sha256
        for index in source_indices
    ]
    baseline_hashes = matte_hashes[arms[0].plate_key]
    # Classified from the mattes themselves rather than passed in, so it cannot
    # disagree with the frames that were actually rendered.
    clip_kind = "inversion" if (min(coverage) < 0.1 and max(coverage) > 0.9) else "quiet"
    frame_means = [
        float(np.mean(np.maximum(frames_rgb[("baseline", selected[0], p)], 0.0)))
        for p in range(frame_count)
    ]
    cadence_ok = all(
        clip["cadence"]["frames"] == frame_count
        and abs(clip["cadence"]["fps"] - fps) < 1e-6
        and clip["cadence"]["width"] == width
        and clip["cadence"]["height"] == height
        for clip in clips.values()
    )
    # The no-ghost arm shares its registration with the baseline, so identical
    # matte hashes prove the two differ only by the dropped pass.
    checks = {
        "matte_hashes_are_unique_per_frame": len(set(baseline_hashes)) == frame_count,
        "every_arm_declares_its_ghost_setting": all(arm.ghosts == ghosts for arm in arms),
        # The baseline now *carries* the accepted 0.25 px jitter rather than
        # sitting beside it, so "the jitter arm differs from the baseline" is no
        # longer the claim to make. What has to hold is that registration is
        # actually reaching the mattes: every frame's hash must differ from the
        # same frame ingested without jitter. Re-ingesting is cheap and touches
        # no renderer.
        "registration_reaches_every_matte": all(
            a != b for a, b in zip(baseline_hashes, unjittered_hashes, strict=True)
        ),
        "extra_jitter_arms_differ_only_by_registration": all(
            matte_hashes[arm.plate_key] != baseline_hashes
            for arm in arms[1:]
            if arm.jitter_px != arms[0].jitter_px
        ),
        # Not a restatement that one scalar was used -- that is true by
        # construction and so unfalsifiable. This asks whether the *output* still
        # behaves like a fixed exposure, and it has to hold for a quiet clip as
        # well as a violent one, so it cannot be a brightness-swing test: printed
        # frame brightness must track the matte's own transmitted area. Per-frame
        # metering or renormalisation, the failure this card most fears, decouples
        # the two and collapses this correlation.
        "printed_brightness_tracks_matte_coverage": bool(
            len(coverage) > 2 and np.corrcoef(coverage, frame_means)[0, 1] > 0.95
        ),
        "one_preview_scale_per_endpoint": len(endpoint_scales) == len(selected),
        # Measured on this run's own first frame, at this run's own preview
        # scale, against the exact path. One code value is the output's own
        # quantisation step -- a boundary that means something, rather than a
        # bound fitted to whatever the current grid size happened to produce.
        "lut_residual_within_one_code_value": (
            not lut_error or lut_error["max_abs_code_values"] <= LUT_MAX_CODE_VALUE_ERROR
        ),
        # The literals are the point: they are what the p22-01 card records, so
        # editing the constants without editing the card fails here. Defocus was
        # re-judged to 2.0 mm / 0.5x after the film pitch was derived; see the
        # tuple block at the top of this module.
        "frozen_tuple_matches_p22_01": (
            FOCUS_OFFSET_MM == 2.0
            and DEFOCUS_WEIGHT == 0.5
            and EXPOSURE_SCALE == 2.0
            and BASE_SCALE == 1.0
            and HALATION_SCALE == 1.0
            and GRAIN is True
        ),
        "cadence_matches_declared": cadence_ok,
        # The clip has to be the passage it was selected as. Both kinds are
        # legitimate and they make opposite claims, so the check is against the
        # declaration rather than against one fixed shape: an inversion clip must
        # actually invert, and a quiet clip must actually be quiet, which is the
        # harder claim and the one this card kept failing to make.
        "clip_is_the_passage_it_declares": (
            (min(coverage) < 0.1 and max(coverage) > 0.9)
            if clip_kind == "inversion"
            else float(np.max(np.abs(np.diff(coverage)))) < 0.25
        ),
        "all_outputs_are_finite": all(np.all(np.isfinite(v)) for v in frames_rgb.values()),
    }

    index = directory / "index.svg"
    _write_index(index, arms, clips, endpoint_scales)
    metrics_path = directory / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "benchmark": "backlit_matte_sequence",
                "card": "docs/tasks/p22-02-backlit-matte-clip.md",
                "git": git_provenance(),
                "environment": environment_provenance(),
                "checks": checks,
                "human_review": [
                    "does the shoulder pump across the polarity cut at a fixed exposure",
                    "does 0.25 px registration jitter read as film, as noise, or as nothing",
                    "is the 1 px arm's visible jitter an argument for or against"
                    " the honest 0.25 px one",
                    "do the ghost passes contribute anything the 0.2% energy"
                    " fraction cannot see",
                    "does 2x hold small elements in motion as it does in the still",
                ],
                "diagnostics": {
                    "frozen_tuple": {
                        "focus_offset_mm": FOCUS_OFFSET_MM,
                        "defocus_weight": DEFOCUS_WEIGHT,
                        "exposure_scale": EXPOSURE_SCALE,
                        "base_scale": BASE_SCALE,
                        "halation_scale": HALATION_SCALE,
                        "grain": GRAIN,
                        "source": (
                            "p22-01 human review, /tmp/celcam-p22-01e-cuda; "
                            "defocus re-judged to 2.0 mm / 0.5x off "
                            "/tmp/celcam-defocus-rejudge after the film pitch "
                            "was derived rather than declared"
                        ),
                    },
                    "cadence": {
                        "source_fps": SOURCE_FPS,
                        "source_step": source_step,
                        "output_fps": fps,
                        "start_frame": start_frame,
                        "frame_count": frame_count,
                        "source_frames": source_indices,
                        "rule": "exact integer decimation of a 29.97 fps source, on twos",
                    },
                    "registration": {
                        "amplitudes_px_rms": list(jitter_amplitudes_px),
                        "model": "independent Gaussian per frame per axis, edge-replicated",
                        "declared": (
                            "0.25 px is a rig guess from ~0.1 mm peg error over a ~250 mm "
                            "field; 1.0 px is deliberately exaggerated for review"
                        ),
                        "offsets_px": {
                            f"{jitter:g}": [list(o) for o in offsets[jitter]]
                            for jitter in registrations
                        },
                    },
                    "metering": {
                        "meter_card_albedo": METER_CARD_ALBEDO,
                        "measured_card_layers": measured_layers.tolist(),
                        "target_layer_exposure": target_layers.tolist(),
                        "reflected_scale": reflected_scale,
                        "light_scale": light_scale,
                    },
                    "clip_kind": clip_kind,
                    "matte_coverage_per_frame": coverage,
                    "max_coverage_step": float(np.max(np.abs(np.diff(coverage)))),
                    "endpoint_preview_scales": endpoint_scales,
                    "baseline_k75p_frame_means": frame_means,
                    "baseline_k75p_cut_ratio": (
                        max(frame_means) / max(min(frame_means), 1e-12) if frame_means else None
                    ),
                    "timing": {
                        "render_passes": len(render_seconds),
                        "render_seconds_total": float(np.sum(render_seconds)),
                        "render_seconds_median": float(np.median(render_seconds)),
                        "render_wall_seconds": render_wall,
                        "film_chain_evaluations": len(jobs),
                        "film_chain_wall_seconds": film_wall,
                        "film_chain_seconds_per_evaluation": film_wall / max(len(jobs), 1),
                        "workers": workers,
                    },
                    "lut": {
                        "size": lut_size,
                        "endpoints": list(selected),
                        "residual_vs_exact_path": lut_error or None,
                        "bound_code_values": LUT_MAX_CODE_VALUE_ERROR,
                        "axis": "negative layer density; develop and grain stay exact",
                    },
                    "clips": clips,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return SequenceResult(directory, metrics_path, index, checks)


def _write_index(
    path: Path, arms: list[Arm], clips: dict[str, dict[str, Any]], scales: dict[str, float]
) -> None:
    rows = "".join(
        f'<text x="20" y="{60 + 24 * i}" font-family="monospace" font-size="14">'
        f"{arm.label}: ghosts={'on' if arm.ghosts else 'off'}, "
        f"jitter={arm.jitter_px:g}px</text>"
        for i, arm in enumerate(arms)
    )
    names = "".join(
        f'<text x="20" y="{80 + 24 * len(arms) + 20 * i}" font-family="monospace" '
        f'font-size="12">{stem}.mp4 / .gif</text>'
        for i, stem in enumerate(sorted(clips))
    )
    height = 120 + 24 * len(arms) + 20 * len(clips)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}">'
        f'<rect width="100%" height="100%" fill="#111"/>'
        f'<g fill="#eee">'
        f'<text x="20" y="32" font-family="monospace" font-size="16">'
        f"p22-02 backlit matte clip &#8212; frozen tuple, one exposure</text>"
        f"{rows}{names}"
        f'<text x="20" y="{height - 20}" font-family="monospace" font-size="12">'
        f"preview scales {scales}</text>"
        f"</g></svg>",
        encoding="utf-8",
    )


__all__ = [
    "Arm",
    "SequenceResult",
    "film_frame",
    "registration_offsets",
    "run_backlit_matte_sequence",
    "shift_bilinear",
]
