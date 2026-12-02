"""Style-neutral rostrum target and full photographic-chain report."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from celcam.film import (
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.film_format import LEGACY_10UM_PITCH
from celcam.render import RenderResult, render
from celcam.scene.artwork import artwork_plane_scene, srgb_encode, write_artwork_png
from celcam.scene.spec import SceneSpec

WIDTH = 128
HEIGHT = 96


@dataclass(frozen=True)
class RostrumResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def build_target(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Build a deterministic linear-sRGB chart with named functional regions."""
    if width < 64 or height < 48:
        raise ValueError("rostrum target must be at least 64x48")
    image = np.full((height, width, 3), 0.18, dtype=np.float64)

    # Six-step neutral scale and primaries/secondaries.
    patch_w = width // 12
    for index, value in enumerate(np.linspace(0.0, 1.0, 6)):
        image[4 : height // 4, 4 + index * patch_w : 4 + (index + 1) * patch_w] = value
    colors = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]],
        dtype=np.float64,
    )
    for index, color in enumerate(colors):
        image[
            4 : height // 4, width // 2 + index * patch_w : width // 2 + (index + 1) * patch_w
        ] = color

    # Fine-line frequency ladder.
    y0, y1 = height // 3, height // 2
    for x in range(4, width // 2 - 4):
        period = 2 if x < width // 6 else 4 if x < width // 3 else 8
        image[y0:y1, x] = 0.95 if (x // (period // 2)) % 2 else 0.02

    # Hard apertures and high-energy point-source proxies.
    image[y0:y1, width // 2 + 4 : width - 4] = 0.01
    for radius, cx in zip(
        (1, 2, 4), (width * 5 // 8, width * 3 // 4, width * 7 // 8), strict=True
    ):
        yy, xx = np.ogrid[:height, :width]
        image[(xx - cx) ** 2 + (yy - (y0 + y1) // 2) ** 2 <= radius**2] = 1.0

    # Overlap/depth cues: two translucent-looking bands and their intersection.
    oy0, oy1 = height * 3 // 5, height * 4 // 5
    image[oy0:oy1, 6 : width * 5 // 12] = [0.08, 0.28, 0.72]
    image[oy0 + 6 : height - 5, width // 4 : width * 7 // 12] = [0.72, 0.18, 0.08]
    image[oy0 + 6 : oy1, width // 4 : width * 5 // 12] = [0.12, 0.08, 0.18]

    # Effects-matte vocabulary: pinholes, diagonal slit, and cross-star.
    image[oy0 : height - 5, width * 5 // 8 : width - 5] = 0.0
    for row in range(oy0 + 3, height - 7, 6):
        for col in range(width * 5 // 8 + 4, width - 9, 8):
            image[row, col] = 1.0
    for offset in range(-12, 13):
        row = height * 7 // 8 + offset // 2
        col = width * 7 // 8 + offset
        if 0 <= row < height and 0 <= col < width:
            image[row, col] = 1.0
    cy, cx = height * 7 // 8, width * 3 // 4
    image[cy - 8 : cy + 9, cx] = 1.0
    image[cy, cx - 8 : cx + 9] = 1.0

    # Corner registration crosses.
    for cy, cx in ((2, 2), (2, width - 3), (height - 3, 2), (height - 3, width - 3)):
        image[max(0, cy - 2) : min(height, cy + 3), cx] = 1.0
        image[cy, max(0, cx - 2) : min(width, cx + 3)] = 1.0
    return image


def _write_png(linear_rgb: np.ndarray, path: Path) -> Path:
    import mitsuba as mi

    encoded = np.clip(np.round(srgb_encode(np.clip(linear_rgb, 0.0, 1.0)) * 255), 0, 255)
    bitmap = mi.Bitmap(
        np.ascontiguousarray(encoded.astype(np.uint8)), pixel_format=mi.Bitmap.PixelFormat.RGB
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    bitmap.write(str(path))
    return path


def _normalize_preview(rgb: np.ndarray, scale: float | None = None) -> np.ndarray:
    finite = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    if scale is None:
        scale = float(np.percentile(np.maximum(finite, 0.0), 99.5))
    return np.maximum(finite, 0.0) / max(scale, 1e-12)


def _contact_sheet(
    path: Path, panels: list[tuple[str, Path]], review: list[str], *, columns: int = 3
) -> None:
    """Lay panels out row-major at a fixed column count.

    ``columns`` exists so a sweep sheet can put one *case* per row and keep the
    same subject in the same column. At the default 3 a six-frame sweep is
    shredded across two rows per case, which makes the axis unreadable: the eye
    has to compare down a column that is not one variable.
    """
    cell_w, cell_h = 300, 255
    if columns < 1:
        raise ValueError("columns must be positive")
    rows = (len(panels) + columns - 1) // columns
    width, height = columns * cell_w, rows * cell_h + 120
    items: list[str] = []
    for index, (label, image_path) in enumerate(panels):
        x, y = (index % columns) * cell_w, (index // columns) * cell_h
        items.append(f'<text x="{x + 10}" y="{y + 22}" class="label">{escape(label)}</text>')
        items.append(
            f'<image href="{escape(image_path.name)}" x="{x + 10}" y="{y + 34}" '
            f'width="280" height="210" preserveAspectRatio="xMidYMid meet"/>'
        )
    review_text = " • ".join(review)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
 viewBox="0 0 {width} {height}">
<style>.label{{font:16px sans-serif;fill:#eee}}</style>
<rect width="100%" height="100%" fill="#222"/>{"".join(items)}
<text x="10" y="{rows * cell_h + 35}" class="label">
HUMAN REVIEW — diagnostic only, never a release gate</text>
<foreignObject x="10" y="{rows * cell_h + 48}" width="{width - 20}" height="65">
<div xmlns="http://www.w3.org/1999/xhtml" style="color:#ddd;font:14px sans-serif">
{escape(review_text)}</div></foreignObject>
</svg>'''
    path.write_text(svg + "\n", encoding="utf-8")


def run_rostrum(
    out_dir: Path | None = None,
    *,
    spp: int = 512,
    render_fn: Callable[[SceneSpec], RenderResult] | None = None,
) -> RostrumResult:
    """Render the chart and write stage panels, metrics, and review guidance."""
    directory = out_dir or RUN_ROOT / new_run_id("rostrum")
    directory.mkdir(parents=True, exist_ok=True)
    target = build_target()
    target_path = write_artwork_png(target, directory / "00_target.png")

    negative_stock = load_vision3_500t()
    spec = artwork_plane_scene(
        "rostrum_scene",
        target_path,
        negative_stock.bands(),
        width=WIDTH,
        height=HEIGHT,
        spp=spp,
    )
    do_render = render if render_fn is None else render_fn
    rendered = do_render(spec)
    raw = np.stack(
        [rendered.image.channel(f"film_{name}") for name in ("red", "green", "blue")],
        axis=-1,
    ).astype(np.float64)
    scene_path = _write_png(_normalize_preview(raw)[::-1], directory / "01_scene_exposure.png")

    no_halo = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(raw * 1e-3)
    with_halo = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
    ).process_exposure(raw * 1e-3)
    negative_rgb = scan_spectral_density(
        with_halo.spectral_density, with_halo.wavelengths_nm
    ).linear_srgb
    negative_path = _write_png(
        _normalize_preview(negative_rgb)[::-1], directory / "02_negative.png"
    )

    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    printer = PrintPipeline(print_stock, timing.light)
    normal_print = printer.process(with_halo)
    high_negative = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=HalationSpec(), grain=None
    ).process_exposure(raw * 4e-3)
    high_print = printer.process(high_negative)
    normal_rgb = scan_spectral_density(
        normal_print.spectral_density,
        normal_print.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb
    high_rgb = scan_spectral_density(
        high_print.spectral_density,
        high_print.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb
    print_scale = float(
        np.percentile(np.maximum(np.concatenate((normal_rgb, high_rgb), axis=0), 0.0), 99.5)
    )
    normal_path = _write_png(
        _normalize_preview(normal_rgb, print_scale)[::-1], directory / "03_print_normal.png"
    )
    high_path = _write_png(
        _normalize_preview(high_rgb, print_scale)[::-1],
        directory / "04_print_plus2stops.png",
    )

    halo_delta = with_halo.layer_exposure - no_halo.layer_exposure
    halo_path = _write_png(
        _normalize_preview(np.maximum(halo_delta, 0.0))[::-1],
        directory / "05_halation_delta.png",
    )

    patch_w = WIDTH // 12
    # The measured artwork convention preserves x but flips source-image y at
    # the sensor. Select the rendered coordinates of the top target strip.
    neutral_rows = slice(HEIGHT - HEIGHT // 4, HEIGHT - 4)
    neutral_means = [
        float(np.mean(raw[neutral_rows, 4 + i * patch_w : 4 + (i + 1) * patch_w]))
        for i in range(6)
    ]
    source_point_y = (HEIGHT // 3 + HEIGHT // 2) // 2
    point_y, point_x = HEIGHT - 1 - source_point_y, WIDTH * 5 // 8
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    annulus = ((xx - point_x) ** 2 + (yy - point_y) ** 2 >= 3**2) & (
        (xx - point_x) ** 2 + (yy - point_y) ** 2 <= 10**2
    )
    halo_tail = float(np.sum(np.maximum(halo_delta[annulus], 0.0)))
    checks = {
        "neutral_scale_monotonic": bool(np.all(np.diff(neutral_means) > 0)),
        "halation_reaches_outside_point_core": halo_tail > 0.0,
        "print_preserves_camera_exposure_order": bool(np.mean(high_rgb) > np.mean(normal_rgb)),
        "all_outputs_finite": bool(
            all(np.all(np.isfinite(item)) for item in (raw, negative_rgb, normal_rgb, high_rgb))
        ),
    }
    review = [
        "fine-line ladder remains distinguishable without false contours",
        "small point apertures have plausible, non-square halos",
        "bright and saturated patches avoid objectionable clipping or hue discontinuities",
        "overlap and effects-matte regions remain visually identifiable after print",
        "each stage change is easy to attribute when comparing panels",
    ]
    payload = {
        "benchmark": "phase7_rostrum_v1",
        "evidence_policy": {
            "release_gate": "analytic, structural, monotonic, or stage-ordering checks",
            "diagnostic": "recorded quantity without a sourced target value",
            "human_review": "fine visual judgment; never changes pass/fail",
        },
        "checks": checks,
        "diagnostics": {
            "neutral_patch_scene_means": neutral_means,
            "halation_positive_annulus_energy": halo_tail,
            "normal_print_mean_linear_rgb": float(np.mean(normal_rgb)),
            "plus2stops_print_mean_linear_rgb": float(np.mean(high_rgb)),
            "print_timing": {
                "name": timing.light.name,
                "exposure": timing.light.exposure,
                "cmy_cc": timing.light.cmy_cc,
                "view": "K75P adapted explicitly to D65",
            },
            "physical_companion_fixtures": {
                "layer_depth": "f33_cel_separation",
                "lens_ghosts": "f50_named_ghost_paths and f51_rendered_ghosts",
            },
        },
        "human_review": review,
        "render": {
            "scene": spec.manifest_dict(),
            "scene_hash": spec.content_hash(),
            "seed": rendered.seed,
            "seconds": rendered.seconds,
        },
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics_path = directory / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    index = directory / "index.svg"
    _contact_sheet(
        index,
        [
            ("Procedural target", target_path),
            ("Scene / film-layer exposure", scene_path),
            ("Developed negative viewed", negative_path),
            ("2383 print — normal", normal_path),
            ("2383 print — camera +2 stops", high_path),
            ("Positive pre-development halo delta", halo_path),
        ],
        review,
    )
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"rostrum release checks failed: {failed}")
    return RostrumResult(directory, index, metrics_path, checks)
