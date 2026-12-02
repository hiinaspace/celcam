"""Re-run only the film, print and display stages of a finished shot from its cached
linear-exposure EXRs (``negative_exposure_*.exr``): no scene is re-rendered.

Pass names come from the shot's metrics.json, each pass can carry a linear exposure scale
(``--pass-scale neon=0.5``), and ``--sweep neon=0.5,1,2`` writes one print per value.
Multiple exposure stays a sum of linear film exposure before development, so a scale of 2
on a pass is exactly its plate doubled.

This is how a film-model alternative (an emulsion ``scatter_profile``), a scaled
T-light pass, or a display-gamut choice is A/B'd on the *same* hero renders. The chain
is the one ``run_shot`` uses (same stock, declared format, seed, grain, print timing,
K75P scan endpoint), so ``scatter_profile="model_default"`` with ``windows_scale=1``
reproduces the shot's own print to float32 round-trip of the cached EXR.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from celcam.film import (
    GrainSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    halation_spec_for_scatter_profile,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.film.gamut import DisplayGamut, gamut_report, srgb8
from celcam.film.print import print_mtf_spec
from celcam.imageio import SpectralImage, read_exr_bytes, write_exr
from celcam.optics.film_format import film_format
from celcam.optics.front_filter import CrossScreenDecl, FogFilterDecl
from celcam.scene.cel_import import read_png, write_png_rgba
from celcam.shot import load_shot
from celcam.shot.front import build_plate_filters, declared_filters, filter_reports
from celcam.shot.pack import REGIONS, crop_box
from celcam.shot.plates import PlateFilters, combine_plates
from celcam.shot.scene import solve_geometry, stack_z


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pass_names(metrics: dict[str, Any]) -> list[str]:
    """``main`` plus the T-light pass names, in the order the shot's metrics.json lists them."""
    return ["main", *(p["name"] for p in metrics["exposure"]["passes"])]


def declared_ratios(metrics: dict[str, Any]) -> dict[str, float]:
    return {p["name"]: float(p["exposure_ratio"]) for p in metrics["exposure"]["passes"]}


def _plate(src: Path, name: str, expected_sha256: str | None) -> np.ndarray:
    """One exposure plate. The file is read once; those bytes are hashed against the
    run's recorded ``expected_sha256`` (``None`` = unverified, caller opted in) and decoded,
    so a replacement between hash and decode cannot slip through."""
    path = src / f"negative_exposure_{name}.exr"
    if not path.exists():
        raise FileNotFoundError(f"{path}: exposure plate missing (was this run interrupted?)")
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(
            f"{path}: does not match the plate hash recorded in {src}/metrics.json "
            "(stale or replaced plate); re-render the shot"
        )
    return read_exr_bytes(raw).data.astype(np.float64)


def _plates_of(
    src: Path, metrics: dict[str, Any], names: Sequence[str], *, allow_unverified: bool = False
) -> dict[str, np.ndarray]:
    hashes = metrics.get("outputs", {}).get("negative_exposure_plate_sha256") or {}
    missing = [n for n in names if not isinstance(hashes.get(n), str) or len(hashes[n]) != 64]
    if missing and not allow_unverified:
        raise ValueError(
            f"{src}/metrics.json records no sha256 for plate(s) {missing} (legacy run?); "
            "refilm cannot tell whether the EXRs belong to this run. Re-render the shot, "
            "or pass allow_unverified=True (--allow-unverified) to use them unchecked"
        )
    return {n: _plate(src, n, hashes.get(n)) for n in names}


def parse_scales(items: Sequence[str]) -> dict[str, float]:
    """``["neon=0.5", "headlight=2"]`` -> ``{"neon": 0.5, "headlight": 2.0}``."""
    out: dict[str, float] = {}
    for item in items:
        name, _, value = item.partition("=")
        if not name or not value:
            raise ValueError(f"expected NAME=VALUE, got {item!r}")
        out[name] = float(value)
    return out


def parse_sweep(item: str) -> tuple[str, list[float]]:
    """``"neon=0.5,1,2"`` -> ``("neon", [0.5, 1.0, 2.0])``."""
    name, _, values = item.partition("=")
    if not name or not values:
        raise ValueError(f"expected NAME=V1,V2,..., got {item!r}")
    return name, [float(v) for v in values.split(",")]


Decl = FogFilterDecl | CrossScreenDecl


def parse_cross(text: str) -> tuple[list[str] | None, CrossScreenDecl]:
    """``"4pt:pitch_mm=2,groove_um=50,passes=headlight+windows+neon"`` -> (passes, decl).

    Keys: ``pitch_mm`` (line pitch), ``groove_um``, ``distance_mm``, ``rotation_deg``,
    ``passes`` (``+``-separated plate names; absent = every exposure). ``4pt`` / ``6pt`` /
    ``8pt`` is the number of star points.
    """
    head, _, rest = text.partition(":")
    if not head.endswith("pt") or not head[:-2].isdigit() or int(head[:-2]) not in (4, 6, 8):
        raise ValueError(f"cross screen must start with 4pt, 6pt or 8pt: {text!r}")
    keys = {
        "pitch_mm": "line_pitch_mm",
        "groove_um": "groove_width_um",
        "distance_mm": "distance_mm",
        "rotation_deg": "rotation_deg",
    }
    kw: dict[str, Any] = {}
    passes: list[str] | None = None
    for item in filter(None, rest.split(",")):
        k, _, v = item.partition("=")
        if k == "passes":
            passes = v.split("+")
        elif k in keys:
            kw[keys[k]] = float(v)
        else:
            raise ValueError(f"unknown cross-screen key {k!r} in {text!r}")
    return passes, CrossScreenDecl.n_point(int(head[:-2]), **kw)


def front_filter_overrides(
    spec: Any,
    names: Sequence[str],
    *,
    fog: int | None = None,
    cross: Sequence[str] = (),
    drop_declared: bool = False,
) -> dict[str, list[Decl]] | None:
    """``{plate: filters}`` for a refilm override, or None when nothing is overridden.

    Lens-level additions (``fog``, a ``cross`` without ``passes``) go after the declared
    lens-level filters on every plate; a cross with ``passes`` is added to those plates
    after their declared pass-level filters. ``drop_declared`` discards the declared ones.
    """
    if fog is None and not cross and not drop_declared:
        return None
    declared = {} if drop_declared else declared_filters(spec)
    lens_level = [] if drop_declared else list(spec.lens.front_filters)
    extra_all: list[Decl] = []
    if fog is not None:
        extra_all.append(FogFilterDecl.from_strength(fog))
    per_pass: dict[str, list[Decl]] = {}
    for text in cross:
        passes, decl = parse_cross(text)
        if passes is None:
            extra_all.append(decl)
            continue
        unknown = set(passes) - set(names)
        if unknown:
            raise ValueError(f"unknown pass(es) {sorted(unknown)}; this shot has {list(names)}")
        for n in passes:
            per_pass.setdefault(n, []).append(decl)
    out: dict[str, list[Decl]] = {}
    for n in names:
        own = declared.get(n, [])[len(lens_level) :] if not drop_declared else []
        out[n] = [*lens_level, *extra_all, *own, *per_pass.get(n, [])]
    return out


def _tag(value: float) -> str:
    return f"x{value:g}"


def refilm(
    src: Path,
    outputs: dict[DisplayGamut, Path],
    *,
    scatter_profile: str = "model_default",
    pass_scales: Mapping[str, float] | None = None,
    windows_scale: float = 1.0,
    grain_structure: str | None = None,
    print_mtf: str | None = None,
    print_path: str = "contact_1to1",
    plate_filters: PlateFilters | None = None,
    front_filters: Mapping[str, Sequence[Decl]] | None = None,
    fog: int | None = None,
    cross: Sequence[str] = (),
    drop_front_filters: bool = False,
    write_linear_exr: bool = True,
    plates: Mapping[str, np.ndarray] | None = None,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """Film+print+scan from ``src`` and write ``print_k75p.png`` into each ``outputs`` dir.

    ``pass_scales`` maps a pass name (``main`` or a T-light pass of the shot's
    metrics.json) to a linear exposure scale applied to that plate before the plates are
    summed; ``windows_scale`` is kept as an alias for ``pass_scales["windows"]``.
    ``plates`` lets a sweep pass the already-loaded EXRs in. The total is recomputed from
    the per-pass plates (not the stored ``sum``), after the lens-front filters: the
    shot's declared ``front_filters`` unless ``front_filters`` (``{plate: [decl]}``,
    built by :func:`front_filter_overrides`) replaces them, or ``plate_filters`` (raw
    callables, see :mod:`celcam.shot.plates`) is given.
    """
    src = Path(src)
    metrics = json.loads((src / "metrics.json").read_text())
    loaded = load_shot(Path(metrics["spec_file"]), format_override=metrics["format"]["name"])
    spec = loaded.spec
    fmt = film_format(metrics["format"]["name"])
    seed = int(metrics["render"]["seed"])
    # None = the shot's own declaration ([film] grain_structure / print_mtf).
    grain_structure = spec.film.grain_structure if grain_structure is None else grain_structure
    print_mtf = spec.film.print_mtf if print_mtf is None else print_mtf

    names = pass_names(metrics)
    scales = {
        **({"windows": windows_scale} if windows_scale != 1.0 else {}),
        **(pass_scales or {}),
    }
    unknown = set(scales) - set(names)
    if unknown:
        raise ValueError(f"unknown pass(es) {sorted(unknown)}; this shot has {names}")
    sources = {n: src / f"negative_exposure_{n}.exr" for n in names}
    raw = (
        dict(plates)
        if plates is not None
        else _plates_of(src, metrics, names, allow_unverified=allow_unverified)
    )
    height, width = raw["main"].shape[:2]
    pitch_um = fmt.pitch_um(width, height)
    stock = load_vision3_500t()
    z = stack_z(spec)[spec.lens.focus_layer]
    geometry = solve_geometry(spec, fmt, width, height, z)
    if front_filters is None:
        front_filters = front_filter_overrides(
            spec, names, fog=fog, cross=cross, drop_declared=drop_front_filters
        )
    if plate_filters is None:
        plate_filters = build_plate_filters(spec, geometry, stock, filters=front_filters)
    total, used = combine_plates(
        raw, scales=scales, filters=plate_filters, pitch_um=pitch_um, geometry=geometry
    )

    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    halation = (
        halation_spec_for_scatter_profile(scatter_profile) if spec.film.halation else None
    )
    pipeline = NegativePipeline(
        stock,
        fmt,
        halation=halation,
        grain=GrainSpec(structure=grain_structure) if spec.film.grain else None,
        seed=seed,
    )
    neg = pipeline.process_exposure(total)
    printed = PrintPipeline(
        print_stock, timing.light, print_mtf=print_mtf, print_path=print_path
    ).process(neg, pitch_um=pipeline.pitch_um(total))
    linear = scan_spectral_density(
        printed.spectral_density,
        printed.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb

    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    ratios = declared_ratios(metrics)
    results: dict[str, Any] = {}
    for gamut, out in outputs.items():
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        png = write_png_rgba(srgb8(linear, gamut), out / "print_k75p.png")
        exr = (
            write_exr(
                SpectralImage(linear.astype(np.float32), ("R", "G", "B")),
                out / "print_k75p_linear.exr",
            )
            if write_linear_exr
            else None
        )
        payload = {
            "kind": "refilm: film+print+scan re-run from cached exposure EXRs, no render",
            "source_dir": str(src),
            "source_exr_sha256": {n: _sha(p) for n, p in sources.items()},
            "source_print_sha256": _sha(src / "print_k75p.png"),
            "pass_exposure_scale": {n: scales.get(n, 1.0) for n in names},
            "effective_exposure_ratio": {
                n: ratios[n] * scales.get(n, 1.0) for n in names if n in ratios
            },
            "plate_filters": {
                k: [type(f).__name__ for f in v] for k, v in (plate_filters or {}).items() if v
            },
            "front_filters": filter_reports(
                {k: v for k, v in (plate_filters or {}).items() if v}, (height, width), pitch_um
            ),
            "mean_exposure_per_plate": {n: float(np.mean(p)) for n, p in used.items()},
            "scatter_profile": scatter_profile,
            "halation_spec": None if halation is None else _spec_dict(halation),
            "windows_exposure_scale": scales.get("windows", 1.0),
            "grain": bool(spec.film.grain),
            "grain_noise": "crn: fixed normal field per (seed, layer, pixel position)",
            "grain_structure": grain_structure,
            "grain_spec": _spec_dict(pipeline.grain) if pipeline.grain is not None else None,
            "print_mtf": print_mtf,
            "print_path": print_path,
            "print_mtf_spec": None
            if print_mtf == "none"
            else _spec_dict(print_mtf_spec(print_mtf)),
            "print_pitch_um": pipeline.pitch_um(total),
            "seed": seed,
            "format": metrics["format"]["name"],
            "film_pitch_um": metrics["render"]["film_pitch_um"],
            "print_png_sha256": _sha(png),
            "print_linear_exr_sha256": None if exr is None else _sha(exr),
            "display": gamut_report(linear, gamut),
            "commit": git,
            "worktree_dirty": dirty,
        }
        (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
        results[str(out)] = payload
    results["_linear"] = linear  # type: ignore[assignment]
    return results


def sweep_refilm(
    src: Path,
    out_dir: Path,
    sweep: tuple[str, Sequence[float]],
    *,
    display_gamut: DisplayGamut = "compress",
    pass_scales: Mapping[str, float] | None = None,
    allow_unverified: bool = False,
    **kwargs: Any,
) -> dict[str, Path]:
    """One refilm per value of one pass's exposure scale; ``<out_dir>/<pass>_x<value>/``.

    Each subdirectory holds ``print_k75p.png`` and a small ``metrics.json`` whose
    ``effective_exposure_ratio`` is the declared ratio times that value. The EXR plates
    are read once.
    """
    name, values = sweep
    metrics = json.loads((Path(src) / "metrics.json").read_text())
    names = pass_names(metrics)
    if name not in names:
        raise ValueError(f"unknown pass {name!r}; this shot has {names}")
    plates = _plates_of(Path(src), metrics, names, allow_unverified=allow_unverified)
    written: dict[str, Path] = {}
    for value in values:
        out = Path(out_dir) / f"{name}_{_tag(value)}"
        refilm(
            src,
            {display_gamut: out},
            pass_scales={**(pass_scales or {}), name: value},
            plates=plates,
            **kwargs,
        ).pop("_linear")
        written[_tag(value)] = out
    return written


def _spec_dict(spec: Any) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(spec).items()}


def make_crops(print_png: Path, crops_dir: Path, name: str) -> None:
    """The four 384 px owner crops (same boxes as ``shot-pack``) of one print."""
    image = read_png(print_png)[..., :3]
    h, w = image.shape[:2]
    crops_dir.mkdir(parents=True, exist_ok=True)
    for region in REGIONS:
        x0, y0, x1, y1 = crop_box(w, h, region)
        write_png_rgba(
            np.ascontiguousarray(image[y0:y1, x0:x1]), crops_dir / f"{region}_{name}.png"
        )
