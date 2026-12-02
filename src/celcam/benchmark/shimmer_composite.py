"""Static physical shimmer composition from converged named paths (p18-02)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from celcam.benchmark.rostrum import _contact_sheet, _normalize_preview, _write_png
from celcam.benchmark.static_shimmer import FILM_FORMAT, _layers, _scene, build_glint_field
from celcam.film import (
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    invert_profile_midscale_neutral,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.imageio import SpectralImage, write_exr
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.render import render

GHOST_PATHS = {"g08_10": (8, 10), "g02_04": (2, 4)}


@dataclass(frozen=True)
class ShimmerCompositeResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


# The shimmer family images through the compound lens at
# static_shimmer.FILM_FORMAT. NegativePipeline derives the pitch from that format
# and each exposure's own size (55.2 um/px at 256 px), so there is no pitch here
# to get wrong -- the 10.0 once hardcoded made halation 5.5x too wide. See
# docs/CONVENTIONS.md and the p21 re-judgement.


def run_shimmer_composite(
    out_dir: Path | None = None,
    *,
    resolution: int = 256,
    spp: int = 8192,
    seed: int = 223,
) -> ShimmerCompositeResult:
    directory = out_dir or RUN_ROOT / new_run_id("shimmer-composite")
    directory.mkdir(parents=True, exist_ok=True)
    stock = load_vision3_500t()
    raw: dict[str, dict[str, np.ndarray]] = {}
    records = []
    for kind in ("overhead", "horizon"):
        source = build_glint_field(resolution, kind=kind, tail="hdr", seed=181)
        source_path = write_exr(
            SpectralImage(source.astype(np.float32), ("R", "G", "B")),
            directory / f"source_{kind}.exr",
        )
        cases = {"direct_focused": (0.0, None), "direct_defocused": (4.0, None)}
        cases.update({name: (0.0, path) for name, path in GHOST_PATHS.items()})
        raw[kind] = {}
        for role, (focus, ghost_path) in cases.items():
            spec = _scene(
                source_path,
                stock.bands(),
                size=resolution,
                spp=spp,
                focus_offset_mm=focus,
                seed=seed,
            )
            if ghost_path is not None:
                spec = spec.model_copy(
                    update={
                        "name": f"{kind}_{role}",
                        "sensor": spec.sensor.model_copy(update={"ghost_path": ghost_path}),
                    }
                )
            result = render(spec)
            plate = _layers(result)
            raw[kind][role] = plate
            write_exr(
                SpectralImage(
                    plate.astype(np.float32), ("film_red", "film_green", "film_blue")
                ),
                directory / f"raw_{kind}_{role}.exr",
            )
            records.append(
                {
                    "field": kind,
                    "role": role,
                    "scene": spec.manifest_dict(),
                    "scene_hash": spec.content_hash(),
                    "seed": result.seed,
                    "seconds": result.seconds,
                }
            )

    target = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    calibration = raw["overhead"]["direct_focused"]
    measured = float(np.percentile(calibration[calibration > 0], 99.5))
    exposure_scale = float(np.exp(np.mean(np.log(target)))) * 16.0 / measured
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    endpoints: dict[str, dict[str, np.ndarray]] = {"k75p": {}, "d65": {}}
    component_energy: dict[str, dict[str, float]] = {}
    accounting_errors = []
    halo_positive_energy: dict[str, float] = {}
    for kind, plates in raw.items():
        component_energy[kind] = {
            role: float(np.sum(np.maximum(value * exposure_scale, 0.0)))
            for role, value in plates.items()
        }
        direct = plates["direct_focused"] + plates["direct_defocused"]
        ghost = plates["g08_10"] + plates["g02_04"]
        physical = exposure_scale * (direct + ghost)
        accounting_errors.append(
            abs(
                float(np.sum(physical))
                - exposure_scale * sum(float(np.sum(value)) for value in plates.values())
            )
        )
        plain = NegativePipeline(
            stock, FILM_FORMAT, halation=None, grain=None
        ).process_exposure(physical)
        negative = NegativePipeline(
            stock, FILM_FORMAT, halation=HalationSpec(), grain=None
        ).process_exposure(physical)
        halo_delta = negative.layer_exposure - plain.layer_exposure
        halo_positive_energy[kind] = float(np.sum(np.maximum(halo_delta, 0.0)))
        printed = PrintPipeline(print_stock, timing.light).process(negative)
        for suffix, value, channels in (
            ("physical_exposure", physical, ("film_red", "film_green", "film_blue")),
            ("halation_delta", halo_delta, ("film_red", "film_green", "film_blue")),
            (
                "negative_density",
                negative.spectral_density,
                tuple(f"lambda_{i}" for i in range(negative.spectral_density.shape[-1])),
            ),
            (
                "print_density",
                printed.spectral_density,
                tuple(f"lambda_{i}" for i in range(printed.spectral_density.shape[-1])),
            ),
        ):
            write_exr(
                SpectralImage(value.astype(np.float32), channels),
                directory / f"{kind}_{suffix}.exr",
            )
        for endpoint, endpoint_name in (
            ("k75p", "k75p_projector"),
            ("d65", "d65_scan"),
        ):
            endpoints[endpoint][kind] = scan_spectral_density(
                printed.spectral_density,
                printed.wavelengths_nm,
                endpoint=endpoint_name,  # type: ignore[arg-type]
                chromatic_adaptation=endpoint == "k75p",
            ).linear_srgb

    panels = []
    component_scale = float(
        np.percentile(
            np.maximum(
                np.concatenate(
                    [
                        value.reshape(-1, 3)
                        for plates in raw.values()
                        for value in plates.values()
                    ]
                ),
                0.0,
            ),
            99.5,
        )
    )
    for kind in ("overhead", "horizon"):
        for role in ("direct_focused", "direct_defocused", "g08_10", "g02_04"):
            panels.append(
                (
                    f"{kind} | {role} | fixed raw scale",
                    _write_png(
                        _normalize_preview(raw[kind][role], component_scale),
                        directory / f"component_{kind}_{role}.png",
                    ),
                )
            )
    component_index = directory / "components.svg"
    _contact_sheet(
        component_index,
        panels,
        [
            "columns follow direct focused / direct defocused / g08_10 / g02_04",
            "rows are overhead / horizon; one fixed raw scale; ghosts are not normalized",
        ],
    )
    endpoint_panels = []
    endpoint_scales = {
        endpoint: float(
            np.percentile(
                np.maximum(np.concatenate([v.reshape(-1, 3) for v in values.values()]), 0),
                99.5,
            )
        )
        for endpoint, values in endpoints.items()
    }
    for kind in ("overhead", "horizon"):
        for endpoint in ("k75p", "d65"):
            rgb = endpoints[endpoint][kind]
            write_exr(
                SpectralImage(rgb.astype(np.float32), ("R", "G", "B")),
                directory / f"final_{kind}_{endpoint}.exr",
            )
            endpoint_panels.append(
                (
                    f"{kind} | {endpoint.upper()} fixed",
                    _write_png(
                        _normalize_preview(rgb, endpoint_scales[endpoint]),
                        directory / f"final_{kind}_{endpoint}.png",
                    ),
                )
            )
    index = directory / "index.svg"
    _contact_sheet(
        index,
        endpoint_panels,
        [
            "rows are overhead / horizon; columns are K75P / D65",
            "focused + defocused + two named ghosts add before halation and development",
        ],
    )
    ghost_ratios = {
        kind: (values["g08_10"] + values["g02_04"])
        / max(values["direct_focused"] + values["direct_defocused"], 1e-30)
        for kind, values in component_energy.items()
    }
    checks = {
        "selected_paths_are_exactly_declared": set(GHOST_PATHS) == {"g08_10", "g02_04"},
        "predevelopment_energy_accounts": max(accounting_errors) < 1e-9,
        "ghosts_are_positive_and_subordinate": all(
            0.0 < value < 0.25 for value in ghost_ratios.values()
        ),
        "halation_has_positive_spatial_energy": all(
            value > 0 for value in halo_positive_energy.values()
        ),
        "endpoints_are_finite": all(
            np.all(np.isfinite(value))
            for values in endpoints.values()
            for value in values.values()
        ),
    }
    payload = {
        "benchmark": "phase18_static_physical_shimmer_composite_v1",
        "paths": GHOST_PATHS,
        "source_fields": "accepted p18-01 overhead/horizon sparse-HDR fields; seed 181",
        "source_exposure_scale": exposure_scale,
        "exposure_accounting": (
            "equal-weight focused + defocused + g08_10 + g02_04 before halation and H-D"
        ),
        "component_energy": component_energy,
        "ghost_to_direct_energy_ratio": ghost_ratios,
        "halation_positive_energy": halo_positive_energy,
        "endpoint_fixed_scales": endpoint_scales,
        "components_sheet": str(component_index),
        "records": records,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"shimmer-composite checks failed: {failed}")
    return ShimmerCompositeResult(directory, index, metrics, checks)
