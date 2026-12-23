"""Draft previews: :mod:`celcam.shot.preview` with everything reusable cached or tabulated.

``celcam preview`` is already free of ray tracing, but it re-reads and shrinks the 4096 px
artwork for every frame and lifts every pixel to 81 wavelengths twice. Here the plates are
the same closed forms and the film chain is the same model, evaluated differently:

* each layer is shrunk to film resolution once and kept on disk, keyed by the bytes of its
  source files, so held layers cost nothing across a loop or a second run;
* the film blurs (scatter, halation, print MTF) are sums of Gaussians, so each channel is
  one FFT pair with a summed transfer function;
* negative density -> print exposure and print density -> display are smooth functions of
  three numbers, read from trilinear tables. The print's H-D curve between them is exact.

``tests/test_draft.py`` pins the result to ``run_preview`` at the same width. What a draft
can and cannot be trusted for is measured in ``tools/preview_rank``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.film import (
    GrainSpec,
    HalationSpec,
    fit_k75p_neutral_proxy_500t_2383,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.film.negative import (
    NegativeImage,
    _gaussian_kernel,
    apply_grain,
    develop_layers,
    reconstruct_spectral_density,
)
from celcam.film.print import PrintPipeline, print_mtf_spec
from celcam.optics.film_format import film_format
from celcam.scene.cel_import import (
    import_cel,
    read_binary_mask,
    read_png,
    require_authoring_oversample,
    sha256_file,
)
from celcam.shot import preview as pv
from celcam.shot.front import build_plate_filters
from celcam.shot.plates import combine_plates
from celcam.shot.scene import elevation_scale, solve_geometry, stack_z
from celcam.shot.spec import LoadedShot
from celcam.shot.tframe import resolve_tpass

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]

CACHE_LIMIT_BYTES = 2 * 1024**3
_CACHE_VERSION = 2


# ------------------------------------------------------------------------ layer cache


def cache_dir() -> Path:
    root = Path(os.environ.get("CELCAM_DRAFT_CACHE", Path.home() / ".cache/celcam/draft"))
    root.mkdir(parents=True, exist_ok=True)
    tag = root / "CACHEDIR.TAG"
    if not tag.exists():
        tag.write_text("Signature: 8a477f597d28d172789f06886806bc55\n")
    return root


def prune_cache(limit: int = CACHE_LIMIT_BYTES) -> None:
    """Drop the least recently used layers once the cache is over ``limit`` bytes."""
    entries = []
    for path in cache_dir().glob("*.npy"):
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        entries.append((st.st_mtime, st.st_size, path))
    total = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if total <= limit:
            return
        path.unlink(missing_ok=True)
        total -= size


def _cached(key: tuple[object, ...], make: Any) -> Float32Array:
    name = hashlib.sha256(json.dumps([_CACHE_VERSION, *key], default=str).encode()).hexdigest()
    path = cache_dir() / f"{name[:32]}.npy"
    try:
        out = np.load(path)
        os.utime(path)
        return out.astype(np.float32)
    except (FileNotFoundError, ValueError, EOFError):
        pass
    # Rounded like the stored copy, so a cold and a cached frame are identical.
    out = np.asarray(make(), dtype=np.float32).astype(np.float16)
    # Write then rename: workers rendering neighbouring frames want the same held layers.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, out)
    tmp.replace(path)
    return out.astype(np.float32)


def _authoring_shape(path: Path) -> tuple[int, int]:
    """``(h, w)`` from the PNG header, without decoding it."""
    head = path.open("rb").read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    return int.from_bytes(head[20:24]), int.from_bytes(head[16:20])


def background_layer(path: Path, disc_px: float, height: int, width: int) -> Float32Array:
    def make() -> Float32Array:
        bg = read_png(path)
        if bg.ndim != 3 or (bg.shape[2] == 4 and np.any(bg[..., 3] != 255)):
            raise ValueError(f"{path}: the background must be an opaque RGB(A) PNG")
        lin = pv.box_downsample(pv._SRGB_DECODE[bg[..., :3]], height, width)
        return pv.defocus_sheet(lin, disc_px)

    return _cached(("bg", sha256_file(path), round(disc_px, 6), height, width), make)


def cel_layer(
    loaded: LoadedShot, layer: Any, disc_px: float, height: int, width: int
) -> Float32Array:
    """``(h, w, 4)``: premultiplied linear reflectance and area coverage."""
    ink, paint = loaded.asset(layer.ink), loaded.asset(layer.paint_id)
    palette = {int(i): v for i, v in layer.palette.items()}

    def make() -> Float32Array:
        cel = import_cel(
            layer.name, ink, paint, palette, coverage=layer.coverage, alpha=layer.alpha
        )
        premult = pv._SRGB_DECODE[cel.surface_srgb()] * cel.coverage[..., None]
        sheet = np.dstack(
            [
                pv.box_downsample(premult, height, width),
                pv.box_downsample(cel.coverage, height, width),
            ]
        )
        return pv.defocus_sheet(sheet, disc_px)

    key = (
        "cel", sha256_file(ink), sha256_file(paint), sorted(palette.items()),
        layer.coverage, layer.alpha, round(disc_px, 6), height, width,
    )  # fmt: skip
    return _cached(key, make)


def mask_layer(path: Path, coverage: str, height: int, width: int) -> Float32Array:
    def make() -> Float32Array:
        mask, _ = read_binary_mask(path, coverage=coverage)
        return pv.box_downsample(mask.astype(np.float32), height, width)

    return _cached(("mask", sha256_file(path), coverage, height, width), make)


# ------------------------------------------------------------------------- film tables


@lru_cache(maxsize=1)
def _stocks() -> tuple[Any, Any, Any]:
    stock, print_stock = load_vision3_500t(), load_kodak_2383()
    return stock, print_stock, fit_k75p_neutral_proxy_500t_2383(stock, print_stock).light


@dataclass(frozen=True)
class Table3:
    """Trilinear ``R^3 -> R^3`` table on a regular grid from 0 to ``upper``."""

    grid: Float32Array  # (n**3, 3)
    upper: Float32Array
    n: int

    def __call__(self, x: NDArray[Any]) -> Float32Array:
        n = self.n
        c = np.clip(x.reshape(-1, 3).astype(np.float32) / self.upper, 0, 1) * (n - 1)
        base = np.minimum(c.astype(np.int32), n - 2)
        f = c - base
        idx = (base[:, 0] * n + base[:, 1]) * n + base[:, 2]
        fr, fg, fb = f[:, :1], f[:, 1:2], f[:, 2:]
        g = self.grid

        def edge(off: int) -> Float32Array:
            lo = g[idx + off]
            return lo + (g[idx + off + 1] - lo) * fb

        a, b = edge(0), edge(n)
        lo = a + (b - a) * fg
        a, b = edge(n * n), edge(n * n + n)
        hi = a + (b - a) * fg
        return (lo + (hi - lo) * fr).reshape(x.shape)


def _grid(upper: FloatArray, n: int) -> FloatArray:
    axes = [np.linspace(0.0, u, n) for u in upper]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(n, n * n, 3)


@lru_cache(maxsize=1)
def film_tables(n: int = 48) -> tuple[Table3, Table3]:
    """(negative density -> log10 print exposure, print density -> linear sRGB)."""
    stock, print_stock, light = _stocks()
    # Grain can push a density a little past the curve's own maximum.
    up_neg = np.ptp(stock.density_curves, axis=0) * 1.15
    up_print = np.ptp(print_stock.density_curves, axis=0)
    density = _grid(up_neg, n)
    negative = NegativeImage(
        layer_exposure=density,
        layer_density=density,
        spectral_density=reconstruct_spectral_density(density, stock),
        wavelengths_nm=stock.wavelengths_nm,
    )
    log_exposure = np.log10(
        np.maximum(PrintPipeline(print_stock, light).expose(negative), 1e-30)
    )
    display = scan_spectral_density(
        reconstruct_spectral_density(_grid(up_print, n), print_stock),
        print_stock.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb
    return (
        Table3(log_exposure.reshape(-1, 3).astype(np.float32), up_neg.astype(np.float32), n),
        Table3(display.reshape(-1, 3).astype(np.float32), up_print.astype(np.float32), n),
    )


# -------------------------------------------------------------------------- film blurs


@lru_cache(maxsize=16)
def _halation_transfer(
    spec: HalationSpec, pitch_um: float, height: int, width: int
) -> tuple[int, FloatArray]:
    """Padding and per-channel transfer function of ``apply_halation`` as one filter."""

    def sigmas(c: int) -> list[float]:
        out = [spec.scatter_core_um[c], spec.scatter_tail_um[c]]
        if spec.halation_strength[c] > 0:
            out += [
                spec.halation_sigma_um[c] * math.sqrt(b + 1)
                for b in range(spec.halation_bounces)
            ]
        return [s / pitch_um for s in out]

    pad = max(_gaussian_kernel(s).size // 2 for c in range(3) for s in sigmas(c))
    pad = min(pad, height - 1, width - 1)
    sh, sw = pv._fast_len(height + 2 * pad), pv._fast_len(width + 2 * pad)

    def response(sigma: float) -> FloatArray:
        def axis(n: int, half: bool) -> FloatArray:
            taps = _gaussian_kernel(sigma)
            r = taps.size // 2
            line = np.zeros(n)
            np.add.at(line, np.arange(-r, r + 1) % n, taps)
            # Symmetric taps: the transform is real.
            return (np.fft.rfft(line) if half else np.fft.fft(line)).real

        return axis(sh, False)[:, None] * axis(sw, True)[None, :]

    decay = spec.bounce_decay ** np.arange(spec.halation_bounces, dtype=np.float64)
    if decay.size:
        decay /= decay.sum()
    out = np.empty((3, sh, sw // 2 + 1))
    for c in range(3):
        core, tail, *bounces = [response(s) for s in sigmas(c)]
        w = spec.scatter_tail_weight[c]
        h = (1 - spec.scatter_amount) + spec.scatter_amount * ((1 - w) * core + w * tail)
        strength = spec.halation_strength[c]
        if strength > 0:
            h = h * (1 + strength * sum(d * b for d, b in zip(decay, bounces, strict=True)))
            if spec.renormalize_halation:
                h /= 1 + strength
        out[c] = h
    return pad, out


def film_blur(exposure: FloatArray, pitch_um: float, spec: HalationSpec | None) -> FloatArray:
    """``apply_halation`` with one FFT pair per channel (reflect padding, as there)."""
    if spec is None:
        return exposure
    h, w = exposure.shape[:2]
    pad, transfer = _halation_transfer(spec, pitch_um, h, w)
    sh, sw = transfer.shape[1], (transfer.shape[2] - 1) * 2
    if sw < w + 2 * pad:
        sw += 1
    out = np.empty_like(exposure)
    for c in range(3):
        padded = np.pad(exposure[..., c], pad, mode="reflect")
        full = np.fft.irfft2(np.fft.rfft2(padded, (sh, sw)) * transfer[c], (sh, sw))
        out[..., c] = full[pad : pad + h, pad : pad + w]
    return np.maximum(out, 0.0)


# ------------------------------------------------------------------------------ frames


@dataclass
class DraftFrame:
    linear: Float32Array
    plates: dict[str, FloatArray]
    seconds: dict[str, float]


@lru_cache(maxsize=8)
def _shade(spec_json: str, height: int, width: int, strength: float) -> tuple[Any, Any]:
    from celcam.shot.spec import ShotSpec

    spec = ShotSpec.model_validate_json(spec_json)
    fmt = film_format(spec.film.format)
    geom = solve_geometry(spec, fmt, width, height, stack_z(spec)[spec.lens.focus_layer])
    vig = pv.vignette(geom, height, width, strength)
    shade = pv.lamp_irradiance(spec, geom, height, width) * vig
    cy, cx = pv._centre_slice(height, width)
    return shade / shade[cy, cx].mean(), vig / float(vig[cy, cx].mean())


def draft_plates(
    loaded: LoadedShot, width: int, cal: pv.PreviewCalibration | None = None
) -> tuple[dict[str, FloatArray], Any]:
    """The plates of :func:`celcam.shot.preview.build_plates`, from cached layers."""
    cal = cal or pv.PreviewCalibration()
    spec = loaded.spec
    stock, _, _ = _stocks()
    fmt = film_format(spec.film.format)
    height = fmt.height_px(width)
    bg = spec.layers[0]
    art_h, art_w = _authoring_shape(loaded.asset(bg.image))  # type: ignore[union-attr]
    require_authoring_oversample(art_w, width)
    if abs(height - width * art_h / art_w) > 0.5:
        raise ValueError(f"{art_w}x{art_h} artwork does not frame the {fmt.name} gate")
    geom = solve_geometry(spec, fmt, width, height, stack_z(spec)[spec.lens.focus_layer])
    scales = elevation_scale(spec, geom.object_distance_m)
    discs = {name: pv.raised_disc_px(k, geom) for name, k in scales.items()}

    rgb = background_layer(loaded.asset(bg.image), discs[bg.name], height, width)  # type: ignore[union-attr]
    for layer in spec.layers[1:]:
        cel = cel_layer(loaded, layer, discs[layer.name], height, width)
        rgb = cel[..., :3] + (1.0 - cel[..., 3:]) * (cal.acetate_roundtrip * rgb)
    temp = spec.stand.lamps.temperature_k
    rel = pv.rgb_to_layer_exposure(rgb, stock, temp).astype(np.float64)
    rel = pv.gaussian_blur(rel, cal.lens_sigma_um / geom.pitch_um)
    shade, vig = _shade(spec.model_dump_json(), height, width, cal.vignette)
    card = pv.metered_card_exposure(stock, temp, spec.stand.exposure_bias_stops)
    plates: dict[str, FloatArray] = {"main": cal.main_gain * rel * shade[..., None] * card}

    ref = _reference_level() * 2.0**spec.stand.exposure_bias_stops
    for declared in spec.t_passes:
        tp, _ = resolve_tpass(declared, geom)
        small = mask_layer(loaded.asset(tp.mask), tp.coverage, height, width)
        # Already at film resolution, so t_plate_shape only convolves.
        shape, _ = pv.t_plate_shape(
            small,  # ty: ignore[invalid-argument-type]
            tp,
            geom,
            height,
            width,
            cal.blur_scale,
            cal.lens_sigma_um,  # type: ignore[arg-type]
        )
        _, weights = pv.layer_weights(stock, tp.lamp_temperature_k, tp.gel)
        g = weights.sum(axis=1)
        gain = cal.t_gain * tp.exposure_ratio * ref
        if tp.diffusion is not None:
            gain *= cal.sheet_transmission
        plates[tp.name] = gain * (shape * vig)[..., None] * (g / g.mean())
    return plates, geom


@lru_cache(maxsize=1)
def _reference_level() -> float:
    from celcam.film import invert_profile_midscale_neutral

    return float(
        np.mean(10.0 ** invert_profile_midscale_neutral(_stocks()[0]).layer_log_exposure)
    )


def filtered_plates(
    plates: dict[str, FloatArray], loaded: LoadedShot, geom: Any
) -> dict[str, FloatArray]:
    """The plates behind the shot's lens-front filters (fog, cross screen)."""
    filters = build_plate_filters(loaded.spec, geom, _stocks()[0])
    return combine_plates(plates, filters=filters, pitch_um=geom.pitch_um, geometry=geom)[1]


def draft_develop(total: FloatArray, loaded: LoadedShot, seed: int) -> Float32Array:
    """Summed film exposure -> display-linear print. Same model as ``film_chain``, tabulated."""
    spec = loaded.spec
    stock, print_stock, _ = _stocks()
    pitch = film_format(spec.film.format).pitch_um(total.shape[1], total.shape[0], "exact")
    exposure = film_blur(total, pitch, HalationSpec() if spec.film.halation else None)
    density = develop_layers(exposure, stock)
    if spec.film.grain:
        grain = GrainSpec(structure=spec.film.grain_structure)
        density = apply_grain(density, stock, pitch, grain, seed=seed)
    to_print, to_display = film_tables()
    print_exposure = 10.0 ** to_print(density).astype(np.float64)
    print_exposure = film_blur(print_exposure, pitch, print_mtf_spec(spec.film.print_mtf))
    return to_display(develop_layers(print_exposure, print_stock))


def draft_frame(
    loaded: LoadedShot,
    width: int = 512,
    *,
    seed: int | None = None,
    exposures: Sequence[tuple[LoadedShot, float]] = (),
) -> DraftFrame:
    """One draft frame. ``exposures`` adds the main plates of other art states to
    ``loaded``'s own (a multiple exposure: ``loaded``'s main plate gets what is left of
    a weight of 1, so weights are shares of one normal exposure)."""
    t0 = time.perf_counter()
    plates, geom = draft_plates(loaded, width)
    if exposures:
        share = 1.0 - sum(w for _, w in exposures)
        if share < -1e-9:
            raise ValueError("exposure weights add up to more than 1")
        main = share * plates["main"]
        for other, weight in exposures:
            main = main + weight * draft_plates(other, width)[0]["main"]
        plates["main"] = main
    t1 = time.perf_counter()
    total = np.sum(list(filtered_plates(plates, loaded, geom).values()), axis=0)
    linear = draft_develop(total, loaded, loaded.spec.seed if seed is None else seed)
    t2 = time.perf_counter()
    return DraftFrame(linear, plates, {"plates": t1 - t0, "film": t2 - t1})


# ------------------------------------------------------------------------------- loops


def read_sheet(path: Path) -> list[dict[str, Any]]:
    """Exposure sheet: a JSON list, one entry per film frame, paths relative to the sheet.

    ``{"shot": "f00.toml", "seed": 12, "exposures": [["lit.toml", 0.3]]}``. ``seed`` (grain)
    defaults to the shot's own plus the frame number, so a held drawing keeps moving grain.
    """
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: an exposure sheet is a non-empty JSON list of frames")
    out = []
    for row in rows:
        out.append(
            {
                "shot": str(path.parent / row["shot"]),
                "seed": row.get("seed"),
                "exposures": [
                    (str(path.parent / p), float(w)) for p, w in row.get("exposures", [])
                ],
            }
        )
    return out


def _loop_frame(args: tuple[int, dict[str, Any], int, str]) -> float:
    index, row, width, out_dir = args
    from celcam.determinism import configure
    from celcam.film.gamut import srgb8
    from celcam.scene.cel_import import write_png_rgba
    from celcam.shot.spec import load_shot

    configure("llvm_ad_spectral", thread_count=1)
    t0 = time.perf_counter()
    loaded = load_shot(Path(row["shot"]))
    seed = loaded.spec.seed + index if row["seed"] is None else row["seed"]
    frame = draft_frame(
        loaded,
        width,
        seed=seed,
        exposures=[(load_shot(Path(p)), w) for p, w in row["exposures"]],
    )
    rgb = srgb8(np.asarray(frame.linear, dtype=np.float64), "clip")
    write_png_rgba(rgb, Path(out_dir) / f"f{index:04d}.png")
    return time.perf_counter() - t0


def render_loop(
    rows: Sequence[dict[str, Any]], out: Path, *, width: int = 512, fps: int = 24, jobs: int = 4
) -> dict[str, Any]:
    """Draft every frame on ``jobs`` single-threaded processes; join them with ffmpeg."""
    import shutil
    import subprocess
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    start = time.perf_counter()
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for stale in frames.glob("f[0-9]*.png"):
        stale.unlink()
    todo = [(i, dict(row), width, str(frames)) for i, row in enumerate(rows)]
    # The first frame alone fills the cache with everything the loop holds still.
    threads = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    os.environ.update(dict.fromkeys(threads, "1"))
    try:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            seconds = [pool.submit(_loop_frame, todo[0]).result()]
            seconds += pool.map(_loop_frame, todo[1:])
    finally:
        for name, value in threads.items():
            if value is None:
                os.environ.pop(name)
            else:
                os.environ[name] = value
    prune_cache()
    movie = None
    if shutil.which("ffmpeg"):
        movie = out / "loop.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-framerate", str(fps),
             "-i", str(frames / "f%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(movie)],
            check=True,
        )  # fmt: skip
    return {
        "frames": len(seconds),
        "movie": None if movie is None else str(movie),
        "wall_s": time.perf_counter() - start,
        "frame_s_median": float(np.median(seconds)),
    }
