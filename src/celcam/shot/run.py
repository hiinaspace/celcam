"""Render one shot: main pass + T-light passes, summed at film exposure, developed once.

Exposure bookkeeping (every quantity is linear film-layer exposure, ``(h, w, 3)``):

* ``card``   an 18% reflectance card under the same lamps/platen, metered at the
             centre; the shutter scale ``s`` solves the profile-neutral target in
             the least-squares-in-log sense (the ``ordinary_rostrum`` rule).
* ``main``   ``s * 2**bias * render(main)``.
* ``pass_i`` ``k_i * render(T_i)`` with ``k_i = ratio_i * ref / mean(open_i)`` where
             ``ref = mean(target_layers) * 2**bias`` is the metered card exposure
             and ``open_i`` the same pass rendered with no mask, no defocus and no
             diffusion. So ``exposure_ratio`` is the exposure of the full, sharp
             backlight in units of the main pass's 18% card; defocus, diffusion
             and the mask only redistribute that flux.
* ``total``  ``main + sum(pass_i)``, then halation, development, print, scan. Passes
             are never added in display space.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.film import (
    GrainSpec,
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    invert_profile_midscale_neutral,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.film.gamut import DisplayGamut, gamut_report, srgb8
from celcam.imageio import SpectralImage, write_exr
from celcam.manifest import environment_provenance, git_provenance
from celcam.optics.film_format import film_format
from celcam.render import RenderResult, render_chunked
from celcam.review.compare import ComparePanel, write_compare_viewer
from celcam.scene.cel_import import (
    ImportedCel,
    read_binary_mask,
    read_png,
    require_authoring_oversample,
    sha256_file,
    write_png_rgba,
)
from celcam.scene.matte_sequence import area_resample
from celcam.scene.spec import SamplerSpec, SceneSpec
from celcam.shot import comparator
from celcam.shot.checks import run_checks
from celcam.shot.front import build_plate_filters, filter_reports
from celcam.shot.plates import (
    PlateFilters,
    combine_plates,
    legacy_plate_cache_keys,
    plate_cache_key,
)
from celcam.shot.scene import (
    Geometry,
    main_scene,
    meter_scene,
    solve_geometry,
    stack_z,
    t_scene,
    write_opacity_png,
)
from celcam.shot.spec import LoadedShot
from celcam.shot.tframe import resolve_tpass

FloatArray = NDArray[np.float64]
RenderFn = Callable[[SceneSpec, int | None], RenderResult]

#: Largest wavefront (pixels x spp) per Mitsuba call; larger jobs are summed in chunks.
MAX_WAVEFRONT = 2**24
METER_WIDTH = 64
REGISTRATION_TOLERANCE_PX = 0.5


@dataclass
class Timings:
    seconds: dict[str, float]

    def add(self, key: str, value: float) -> None:
        self.seconds[key] = self.seconds.get(key, 0.0) + value


def render_layers(
    scene: SceneSpec,
    spp: int,
    seed: int,
    render_fn: RenderFn | None,
    timings: Timings,
    key: str,
) -> FloatArray:
    """Render to ``(h, w, 3)`` film-layer exposure, chunking the wavefront.

    With ``render_fn=None`` (the production path) the scene is built once and the chunks
    are summed on the GPU. A custom ``render_fn`` is called once per chunk, as before.
    """
    pixels = scene.film.width * scene.film.height
    chunk = max(1, min(spp, MAX_WAVEFRONT // pixels))
    plan: list[tuple[int, int]] = []  # (spp, seed) per chunk
    done = 0
    while done < spp:
        n = min(chunk, spp - done)
        # Mitsuba seeds are 32-bit; wrapping leaves every seed that used to work unchanged.
        plan.append((n, (seed * 1_000_000 + len(plan)) % 2**32))
        done += n
    names = [f"film_{c}" for c in ("red", "green", "blue")]
    if render_fn is None:
        image, seconds = render_chunked(scene, plan)
        timings.add(key, seconds)
        return np.stack([image.channel(c) for c in names], axis=-1).astype(np.float64)
    total: FloatArray | None = None
    for n, chunk_seed in plan:
        piece = scene.model_copy(update={"sampler": SamplerSpec(sample_count=n)})
        result = render_fn(piece, chunk_seed)
        timings.add(key, result.seconds)
        layers = np.stack([result.image.channel(c) for c in names], axis=-1).astype(np.float64)
        total = layers * n if total is None else total + layers * n
    assert total is not None
    return total / spp


def _spec_dict(spec: Any) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(spec).items()}


def _centre(a: FloatArray, frac: float = 0.5) -> FloatArray:
    h, w = a.shape[:2]
    iy, ix = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return a[iy : h - iy, ix : w - ix]


@dataclass(frozen=True)
class ShotResult:
    directory: Path
    print_png: Path
    comparator_png: Path | None
    metrics: Path
    viewer: Path | None
    checks: dict[str, bool]


_BG_CACHE: dict[str, NDArray[np.uint8]] = {}
_MASK_CACHE: dict[tuple[str, str], tuple[NDArray[np.bool_], dict[str, object]]] = {}


def _cached_bg(path: Path) -> NDArray[np.uint8]:
    """Decoded background, memoised per process by file SHA-256; callers get a copy."""
    key = sha256_file(path)
    if key not in _BG_CACHE:
        arr = read_png(path)
        arr.setflags(write=False)
        _BG_CACHE[key] = arr
    return _BG_CACHE[key].copy()


def _cached_mask(path: Path, coverage: str) -> tuple[NDArray[np.bool_], dict[str, object]]:
    """Decoded mask: a private copy of the array and a fresh provenance dict per call."""
    key = (sha256_file(path), coverage)
    if key not in _MASK_CACHE:
        arr, info = read_binary_mask(path, coverage=coverage)
        arr.setflags(write=False)
        _MASK_CACHE[key] = (arr, info)
    arr, info = _MASK_CACHE[key]
    return arr.copy(), dict(info)


def load_assets(loaded: LoadedShot) -> dict[str, Any]:
    """Read and validate every source image of the shot."""
    spec = loaded.spec
    bg_layer = spec.layers[0]
    assert bg_layer.kind == "background"
    bg_path = loaded.asset(bg_layer.image)
    background = _cached_bg(bg_path)
    if background.ndim != 3 or background.shape[2] not in (3, 4):
        raise ValueError(f"{bg_path}: the background must be an RGB(A) PNG")
    if background.shape[2] == 4 and np.any(background[..., 3] != 255):
        raise ValueError(f"{bg_path}: the background board is opaque; it has alpha < 255")
    from celcam.scene.cel_import import import_cel

    cels: dict[str, ImportedCel] = {}
    for layer in spec.layers[1:]:
        assert layer.kind == "cel"
        cels[layer.name] = import_cel(
            layer.name,
            loaded.asset(layer.ink),
            loaded.asset(layer.paint_id),
            {int(k): v for k, v in layer.palette.items()},
            coverage=layer.coverage,
            alpha=layer.alpha,
        )
    masks: dict[str, tuple[NDArray[np.bool_], dict[str, object]]] = {}
    for tp in spec.t_passes:
        masks[tp.name] = _cached_mask(loaded.asset(tp.mask), tp.coverage)
    shapes = {background.shape[:2]} | {c.shape for c in cels.values()}
    shapes |= {m[0].shape for m in masks.values()}
    if len(shapes) != 1:
        raise ValueError(f"all layers and masks must share one authoring grid, got {shapes}")
    return {"background": background, "cels": cels, "masks": masks}


def run_shot(
    loaded: LoadedShot,
    out_dir: Path,
    *,
    width: int,
    spp: int,
    variant: str,
    render_fn: RenderFn | None = None,
    seed: int | None = None,
    display_gamut: DisplayGamut = "clip",
    cache_dir: Path | None = None,
    plate_filters: PlateFilters | None = None,
    pass_spp: dict[str, int] | None = None,
    diagnostics: bool = True,
) -> ShotResult:
    """Render, develop and write one shot.

    ``diagnostics=False`` skips the diagnostics: the main-only development and its
    outputs, the digital comparator (and its blur fits), the checks and the compare
    viewer. The print PNG, the linear print EXR, the per-plate and sum exposure EXRs
    (refilm's inputs) and ``metrics.json`` are still written.
    """
    t_start = time.perf_counter()
    spec = loaded.spec
    do_render = render_fn  # None = scene built once per plate, GPU accumulation
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "work"
    timings = Timings({})
    base_seed = spec.seed if seed is None else seed

    fmt = film_format(spec.film.format)
    height = fmt.height_px(width)
    assets = load_assets(loaded)
    background: NDArray[np.uint8] = assets["background"]
    cels: dict[str, ImportedCel] = assets["cels"]
    masks: dict[str, tuple[NDArray[np.bool_], dict[str, object]]] = assets["masks"]
    art_h, art_w = background.shape[:2]
    oversample = require_authoring_oversample(art_w, width)
    expected_height = width * art_h / art_w
    framing_error_px = abs(height - expected_height)
    if framing_error_px > 0.5:
        raise ValueError(
            f"the artwork ({art_w}x{art_h}, aspect {art_w / art_h:.4f}) does not frame the "
            f"{fmt.name} gate (aspect {fmt.aspect:.4f}) at width {width}: "
            f"{framing_error_px:.2f} "
            "px of height; author for this format or declare a crop"
        )

    zs = stack_z(spec)
    z_focus = zs[spec.lens.focus_layer]
    geom: Geometry = solve_geometry(spec, fmt, width, height, z_focus)
    sheet_hw = (geom.field_w_m / 2.0, geom.field_w_m / 2.0 * art_h / art_w)

    stock = load_vision3_500t()
    bands = stock.bands()

    # --- paths of derived scene assets (dropped in work/, small) -----------------
    bg_png = loaded.asset(spec.layers[0].image)  # type: ignore[union-attr]

    # --- metering ---
    mh = fmt.height_px(METER_WIDTH)
    geom_m = solve_geometry(spec, fmt, METER_WIDTH, mh, z_focus)
    meter_spp = max(64, spp // 4)
    meter_raw = render_layers(
        meter_scene(spec, geom_m, bands, sheet_hw=sheet_hw, spp=meter_spp, seed=base_seed),
        meter_spp,
        base_seed + 900,
        do_render,
        timings,
        "meter",
    )
    measured = np.mean(_centre(meter_raw).reshape(-1, 3), axis=0)
    target_layers = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    shutter = float(
        np.exp(np.mean(np.log(target_layers) - np.log(np.maximum(measured, 1e-30))))
    )
    bias = 2.0**spec.stand.exposure_bias_stops
    ref_scalar = float(np.mean(target_layers)) * bias

    # --- main pass ---
    main_spec = main_scene(
        spec,
        geom,
        bands,
        background_png=bg_png,
        cels=cels,
        asset_dir=work,
        spp=spp,
        seed=base_seed,
        sheet_hw=sheet_hw,
    )

    cache_root = Path(cache_dir) if cache_dir is not None else work / "cache"
    cache_hits: dict[str, str] = {}

    def plate_key(scene: SceneSpec) -> str:
        return plate_cache_key(scene, work)

    def cached_layers(
        scene: SceneSpec, seed: int, key: str, n_spp: int | None = None
    ) -> FloatArray:
        """``render_layers`` with an on-disk cache of the raw plate in ``work/cache``.

        Keyed by scene hash, spp and seed, so a restart after an interrupted hours-long
        render reuses finished passes and cannot reuse a stale one. ``cache_dir`` (a run
        argument, not a shot declaration) points at another run's cache: a pass whose
        resolved scene is unchanged hits it, and new plates are written there too.
        """
        n_spp = spp if n_spp is None else n_spp
        path = cache_root / f"{key}_{plate_key(scene)}_{n_spp}_{seed}.npy"
        if not path.exists() and cache_dir is not None:
            # A run from before R7 keyed plates by the scene hash, which included its own
            # output directory: look for that name as if the scene had lived there.
            for legacy in legacy_plate_cache_keys(scene, work, cache_root.parent):
                old = cache_root / f"{key}_{legacy}_{n_spp}_{seed}.npy"
                if old.exists():
                    path = old
                    cache_hits[key] = f"legacy:{old.name}"
                    break
        if path.exists():
            cache_hits.setdefault(key, path.name)
            timings.add(key + "_cached", 0.0)
            return np.load(path)
        raw = render_layers(scene, n_spp, seed, do_render, timings, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, raw)
        return raw

    main_raw = cached_layers(main_spec, base_seed, "main")
    plates: dict[str, FloatArray] = {"main": main_raw * shutter * bias}

    # --- T-light passes ---
    pass_info: list[dict[str, Any]] = []
    for i, tp_declared in enumerate(spec.t_passes):
        # Frame-relative declarations become film-plane values here (see tframe).
        tp, resolved_record = resolve_tpass(tp_declared, geom)
        open_mask = masks[tp.name][0]
        opacity_png = write_opacity_png(open_mask, work / "assets" / f"{tp.name}_opacity.png")
        open_scene = t_scene(
            spec,
            geom_m,
            bands,
            tp,
            opacity_png=None,
            spp=meter_spp,
            seed=base_seed + 100 + i,
            sheet_hw=sheet_hw,
            name=f"t_open_{tp.name}",
            defocus=False,
            diffuse=False,
        )
        open_raw = render_layers(
            open_scene, meter_spp, base_seed + 700 + i, do_render, timings, f"t_open_{tp.name}"
        )
        open_level = float(np.mean(_centre(open_raw)))
        k = tp.exposure_ratio * ref_scalar / open_level
        scene_i = t_scene(
            spec,
            geom,
            bands,
            tp,
            opacity_png=opacity_png,
            spp=(pass_spp or {}).get(tp.name, spp),
            seed=base_seed + 1 + i,
            sheet_hw=sheet_hw,
            name=f"t_{tp.name}",
        )
        raw_i = cached_layers(
            scene_i, base_seed + 1 + i, f"t_{tp.name}", (pass_spp or {}).get(tp.name)
        )
        plates[tp.name] = raw_i * k
        pass_info.append(
            {
                "name": tp.name,
                "exposure_ratio": tp.exposure_ratio,
                "defocus_mm": tp.defocus_mm,
                **resolved_record,
                "diffusion": tp.diffusion.model_dump() if tp.diffusion else None,
                "gel": tp.gel.model_dump(),
                "k_scale": k,
                "open_level_raw": open_level,
                "scene_hash": scene_i.content_hash(),
                "plate_key": plate_key(scene_i),
                "mask_provenance": masks[tp.name][1],
                "mask_open_fraction": float(np.mean(open_mask)),
            }
        )

    # Linear film exposure, summed before development; lens-front filters (none yet) act
    # per plate. The stored plates stay unfiltered so a filter can be re-applied later.
    # ``plate_filters`` (a run argument) replaces the shot's declared front filters.
    filters_in_use: PlateFilters = (
        plate_filters if plate_filters is not None else build_plate_filters(spec, geom, stock)
    )
    total, used = combine_plates(
        plates, filters=filters_in_use, pitch_um=geom.pitch_um, geometry=geom
    )

    # --- develop, print, scan ---
    t0 = time.perf_counter()
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    pipeline = NegativePipeline(
        stock,
        fmt,
        halation=HalationSpec() if spec.film.halation else None,
        grain=GrainSpec(structure=spec.film.grain_structure) if spec.film.grain else None,
        seed=base_seed,
    )
    printer = PrintPipeline(print_stock, timing.light, print_mtf=spec.film.print_mtf)
    film_pitch_um = pipeline.pitch_um(total)

    def develop(exposure: FloatArray) -> FloatArray:
        neg = pipeline.process_exposure(exposure)
        printed = printer.process(neg, pitch_um=film_pitch_um)
        return scan_spectral_density(
            printed.spectral_density,
            printed.wavelengths_nm,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        ).linear_srgb

    final_linear = develop(total)
    main_only_linear = develop(used["main"]) if diagnostics else None
    timings.add("film_chain", time.perf_counter() - t0)

    # --- outputs ---
    print_png = write_png_rgba(srgb8(final_linear, display_gamut), out_dir / "print_k75p.png")
    main_only_png = (
        write_png_rgba(
            srgb8(main_only_linear, display_gamut), out_dir / "print_k75p_main_only.png"
        )
        if main_only_linear is not None
        else None
    )
    # Float prints (linear sRGB, pre-quantisation): the 8-bit PNG cannot resolve the
    # dark-wall noise the convergence probe has to measure.
    print_linear_exr = write_exr(
        SpectralImage(final_linear.astype(np.float32), ("R", "G", "B")),
        out_dir / "print_k75p_linear.exr",
    )
    main_only_linear_exr: Path | None = None
    comparator_png: Path | None = None
    plate_paths: dict[str, str] = {}
    plate_sha256: dict[str, str] = {}
    # The per-plate and sum exposure EXRs are the product (refilm re-develops from them),
    # so they are written whatever ``diagnostics`` says; their hashes go in metrics.json
    # so refilm can tell they belong to this run.
    for name, plate in {**plates, "sum": total}.items():
        exr = write_exr(
            SpectralImage(plate.astype(np.float32), ("R", "G", "B")),
            out_dir / f"negative_exposure_{name}.exr",
        )
        plate_paths[name] = str(exr)
        plate_sha256[name] = hashlib.sha256(exr.read_bytes()).hexdigest()
    if main_only_linear is not None:
        main_only_linear_exr = write_exr(
            SpectralImage(main_only_linear.astype(np.float32), ("R", "G", "B")),
            out_dir / "print_k75p_main_only_linear.exr",
        )

        glows = []
        for tp in spec.t_passes:
            sharp = area_resample(
                masks[tp.name][0].astype(np.float64), height=height, width=width
            )
            fitted = comparator.fit_blur_sigma_px(sharp, plates[tp.name][..., 1], 0.06 * width)
            for info in pass_info:
                if info["name"] == tp.name:
                    info["measured_blur_sigma_px"] = fitted
                    info["measured_blur_sigma_mm_field"] = fitted * geom.field_w_m * 1e3 / width
            glows.append(comparator.GlowPass(masks[tp.name][0], tp.gel, sigma_px=fitted))
        _, comp_srgb = comparator.flat_composite(
            background, list(cels.values()), glows, width=width, height=height
        )
        comparator_png = write_png_rgba(
            np.clip(np.rint(comp_srgb * 255.0), 0, 255).astype(np.uint8),
            out_dir / "DIGITAL_COMPARATOR_flat_composite.png",
        )

    # --- gates ---
    checks: dict[str, bool] = {}
    check_values: dict[str, object] = {}
    if main_only_linear is not None:
        checks, check_values = run_checks(
            final_linear=final_linear,
            main_only_linear=main_only_linear,
            exposures={**used, "sum": total},
            cels=cels,
            t_masks={tp.name: masks[tp.name][0] for tp in spec.t_passes},
            width=width,
            height=height,
        )
    gamut = gamut_report(final_linear, display_gamut)
    # Silent display clamping is a failure for ``celcam shot`` only while `clip` is declared.
    checks["display_gamut_low_clip_within_bound"] = bool(
        display_gamut != "clip" or gamut["low_clip_within_bound"]
    )
    if not checks["display_gamut_low_clip_within_bound"]:
        import warnings

        warnings.warn(
            "display_gamut='clip' silently clamps negative linear-sRGB channels: "
            f"{gamut['clipped_fraction_after_mapping']['low_below_0']}; "  # type: ignore[index]  # ty: ignore[not-subscriptable]
            "re-run with display_gamut='compress' or accept the clip",
            stacklevel=2,
        )

    viewer: Path | None = None
    if comparator_png is not None and main_only_png is not None:
        viewer = write_compare_viewer(
            out_dir / "compare.html",
            [
                ComparePanel(
                    "composite", "photographed (K75P print)", "1", print_png, "simulated"
                ),
                ComparePanel(
                    "composite",
                    "digital comparator",
                    "1",
                    comparator_png,
                    comparator.LABEL,
                ),
                ComparePanel(
                    "composite",
                    "photographed, T-light off",
                    "1",
                    main_only_png,
                    "main pass only",
                ),
            ],
            title=f"{spec.name} / {fmt.name}",
            notes=[spec.stock.label, comparator.LABEL],
            default_a=("composite", "photographed (K75P print)", "1"),
            default_b=("composite", "digital comparator", "1"),
        )

    total_seconds = time.perf_counter() - t_start
    sources = {
        spec.layers[0].name: sha256_file(bg_png),
        **{
            layer.name: {
                "ink": sha256_file(loaded.asset(layer.ink)),
                "paint_id": sha256_file(loaded.asset(layer.paint_id)),
            }
            for layer in spec.layers[1:]
            if layer.kind == "cel"
        },
        **{tp.name + "_mask": sha256_file(loaded.asset(tp.mask)) for tp in spec.t_passes},
    }
    payload = {
        "benchmark": "shot_v1",
        "shot": spec.name,
        "stock": spec.stock.label,
        "spec_hash": spec.content_hash(),
        "spec_file": loaded.spec_path,
        "spec_file_sha256": loaded.spec_file_sha256,
        "source_image_sha256": sources,
        "format": {
            "name": fmt.name,
            "gate_mm": [fmt.gate_width_mm, fmt.gate_height_mm],
            "provenance": fmt.provenance,
        },
        "render": {
            "width": width,
            "height": height,
            "spp": spp,
            "pass_spp": pass_spp or {},
            "seed": base_seed,
            "variant": variant,
            "film_pitch_um": geom.pitch_um,
            "authoring_shape_hw": [art_h, art_w],
            "authoring_oversample": oversample,
            "framing_error_px": framing_error_px,
        },
        "geometry": {
            "object_distance_m": geom.object_distance_m,
            "magnification": geom.magnification,
            "field_mm": [geom.field_w_m * 1e3, geom.field_h_m * 1e3],
            "f_number": spec.lens.f_number,
            "aperture_diameter_mm": geom.aperture_diameter_mm,
            "stack_z_mm": {k: v * 1e3 for k, v in zs.items()},
        },
        "film_chain": {
            "grain": spec.film.grain,
            "grain_noise": "crn: fixed normal field per (seed, layer, pixel position)",
            "grain_structure": spec.film.grain_structure,
            "grain_spec": None if pipeline.grain is None else _spec_dict(pipeline.grain),
            "halation": spec.film.halation,
            "print_mtf": spec.film.print_mtf,
            "print_path": printer.print_path,
            "print_pitch_um": film_pitch_um,
        },
        "exposure": {
            "shutter_scale": shutter,
            "exposure_bias_stops": spec.stand.exposure_bias_stops,
            "metered_card_layers": measured.tolist(),
            "target_layers": target_layers.tolist(),
            "reference_scalar": ref_scalar,
            "passes": pass_info,
            "front_filters": filter_reports(
                {k: v for k, v in filters_in_use.items() if v}, (height, width), geom.pitch_um
            ),
            "cache_dir": str(cache_root),
            "cache_hits": cache_hits,
            "mean_exposure_per_plate": {k: float(np.mean(v)) for k, v in plates.items()},
        },
        "cels": {name: cel.provenance() for name, cel in cels.items()},
        "scene_hashes": {"main": main_spec.content_hash()},
        "plate_keys": {"main": plate_key(main_spec)},
        "timings_s": {**timings.seconds, "total_wall": total_seconds},
        "outputs": {
            "print": str(print_png),
            "print_main_only": None if main_only_png is None else str(main_only_png),
            "print_linear_exr": str(print_linear_exr),
            "print_main_only_linear_exr": (
                None if main_only_linear_exr is None else str(main_only_linear_exr)
            ),
            "digital_comparator": None if comparator_png is None else str(comparator_png),
            "negative_exposure_plates": plate_paths,
            "negative_exposure_plate_sha256": plate_sha256,
            "viewer": None if viewer is None else str(viewer),
        },
        "diagnostics": diagnostics,
        "digital_comparator": {
            "label": comparator.LABEL,
            "glow_sigma_fraction_of_width": comparator.GLOW_SIGMA_FRACTION,
            "glow_gain": comparator.GLOW_GAIN,
            "downsample": "area average in linear light",
        },
        "display": gamut,
        "checks": checks,
        "check_values": check_values,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = out_dir / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return ShotResult(out_dir, print_png, comparator_png, metrics, viewer, checks)
