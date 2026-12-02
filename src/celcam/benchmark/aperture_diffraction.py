"""Isolated physically sampled aperture-diffraction report (p19-03)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from celcam.benchmark.rostrum import _write_png
from celcam.imageio import SpectralImage, write_exr
from celcam.manifest import RUN_ROOT, environment_provenance, git_provenance, new_run_id
from celcam.optics.diffraction import (
    bin_psf_to_pitch,
    focal_sample_pitch_um,
    fraunhofer_psf,
    regular_pupil,
    resample_psf,
)

PUPIL_SAMPLES = 257
PADDING = 7
WAVELENGTHS_NM = (650.0, 550.0, 460.0)
F_NUMBERS = (2.0, 4.0, 8.0)
BLADES = (0, 4, 6, 8)
FILM_PITCH_UM = 10.0
REVIEW_PITCH_UM = 20_000.0 / (256.0 * np.sqrt(2.0))
LOG_FLOOR = -8.0


@dataclass(frozen=True)
class ApertureDiffractionResult:
    directory: Path
    index: Path
    metrics: Path
    checks: dict[str, bool]


def _common_center_crop(channels: list[np.ndarray]) -> list[np.ndarray]:
    """Crop wavelength planes to one interior FOV without a zero-pad border."""
    size = min(min(channel.shape) for channel in channels)
    if size % 2 == 0:
        size -= 1
    output = []
    for channel in channels:
        y0 = (channel.shape[0] - size) // 2
        x0 = (channel.shape[1] - size) // 2
        output.append(channel[y0 : y0 + size, x0 : x0 + size])
    return output


def _log_rgb(channels: list[np.ndarray]) -> np.ndarray:
    values = []
    for channel in channels:
        relative = channel / max(float(np.max(channel)), 1e-300)
        values.append(
            np.clip(
                (np.log10(np.maximum(relative, 10.0**LOG_FLOOR)) - LOG_FLOOR) / -LOG_FLOOR,
                0.0,
                1.0,
            )
        )
    return np.stack(values, axis=-1)


def _sheet(
    path: Path, f_number: float, rows: list[tuple[str, Path, Path, Path, Path, str]]
) -> None:
    width, row_height = 1370, 285
    height = 60 + len(rows) * row_height + 45
    headings = (
        "Pupil amplitude",
        "0.25 µm diagnostic",
        "10 µm film pixels",
        f"{REVIEW_PITCH_UM:.2f} µm review pixels",
    )
    xs = (155, 455, 755, 1055)
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>.t{font:15px sans-serif;fill:#eee}"
        ".r{font:bold 15px sans-serif;fill:#ffd27f}"
        ".m{font:12px monospace;fill:#ccc}</style>",
        '<rect width="100%" height="100%" fill="#222"/>',
        f'<text x="8" y="24" class="r">Fraunhofer diffraction, f/{f_number:g}; '
        "all images fixed log10 I/Imax [-8,0]</text>",
    ]
    for x, heading in zip(xs, headings, strict=True):
        body.append(f'<text x="{x}" y="48" class="t">{heading}</text>')
    for row, (label, pupil, diagnostic, film, review, metric) in enumerate(rows):
        y = 60 + row * row_height
        body.append(f'<text x="8" y="{y + 18}" class="r">{label}</text>')
        for x, image in zip(xs, (pupil, diagnostic, film, review), strict=True):
            body.append(
                f'<image href="{image.name}" x="{x}" y="{y}" '
                'width="260" height="240" preserveAspectRatio="xMidYMid meet"/>'
            )
        body.append(f'<text x="155" y="{y + 267}" class="m">{metric}</text>')
    body.append("</svg>")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def run_aperture_diffraction(out_dir: Path | None = None) -> ApertureDiffractionResult:
    directory = out_dir or RUN_ROOT / new_run_id("aperture-diffraction")
    directory.mkdir(parents=True, exist_ok=True)
    psfs = {}
    pupils = {}
    for blades in BLADES:
        pupil = regular_pupil(PUPIL_SAMPLES, blades)
        psf = fraunhofer_psf(pupil, PADDING)
        pupils[blades], psfs[blades] = pupil, psf
        write_exr(
            SpectralImage(psf[..., None].astype(np.float32), ("intensity",)),
            directory / f"psf_{blades or 'circle'}_normalized.exr",
        )

    cases = {}
    indexes = {}
    captured_energies: list[float] = []
    for f_number in F_NUMBERS:
        rows = []
        for blades in BLADES:
            name = "circle" if blades == 0 else f"{blades}-blade"
            pupil_png = _write_png(
                np.repeat(pupils[blades][..., None], 3, axis=-1),
                directory / f"pupil_{name}.png",
            )
            diagnostic_channels = []
            film_channels = []
            review_channels = []
            wavelength_cases = {}
            for wavelength_nm in WAVELENGTHS_NM:
                fine_pitch = focal_sample_pitch_um(wavelength_nm, f_number, PADDING)
                diagnostic = resample_psf(psfs[blades], fine_pitch, 0.25, 257)
                diagnostic_channels.append(diagnostic)
                film, film_captured = bin_psf_to_pitch(psfs[blades], fine_pitch, FILM_PITCH_UM)
                review, review_captured = bin_psf_to_pitch(
                    psfs[blades], fine_pitch, REVIEW_PITCH_UM
                )
                captured_energies.append(review_captured)
                film_channels.append(film)
                review_channels.append(review)
                center_film = float(film[film.shape[0] // 2, film.shape[1] // 2])
                center_review = float(review[review.shape[0] // 2, review.shape[1] // 2])
                psf_center = psfs[blades].shape[0] // 2
                coordinate = (np.arange(psfs[blades].shape[0]) - psf_center) * fine_pitch
                yy, xx = np.meshgrid(coordinate, coordinate, indexing="ij")
                radius = np.hypot(xx, yy)
                lambda_n_um = wavelength_nm * 1e-3 * f_number
                diagnostic_peak = max(float(np.max(diagnostic)), 1e-300)
                diagnostic_center = diagnostic.shape[0] // 2
                wavelength_cases[str(int(wavelength_nm))] = {
                    "fine_pitch_um": fine_pitch,
                    "lambda_N_um": lambda_n_um,
                    "encircled_energy": {
                        "radius_lambda_N": float(np.sum(psfs[blades][radius <= lambda_n_um])),
                        "radius_10um": float(np.sum(psfs[blades][radius <= FILM_PITCH_UM])),
                        "radius_review_pitch": float(
                            np.sum(psfs[blades][radius <= REVIEW_PITCH_UM])
                        ),
                    },
                    "profile_offsets_um": (np.arange(129) * 0.25).tolist(),
                    "axis_profile_relative_peak": (
                        diagnostic[diagnostic_center, diagnostic_center:] / diagnostic_peak
                    ).tolist(),
                    "diagonal_profile_relative_peak": (
                        np.diag(diagnostic)[diagnostic_center:] / diagnostic_peak
                    ).tolist(),
                    "film_captured_energy": film_captured,
                    "film_energy_outside_center_pixel": film_captured - center_film,
                    "review_captured_energy": review_captured,
                    "review_energy_outside_center_pixel": review_captured - center_review,
                }
            diagnostic_png = _write_png(
                _log_rgb(diagnostic_channels),
                directory / f"f{f_number:g}_{name}_diagnostic.png",
            )
            film_png = _write_png(
                _log_rgb(_common_center_crop(film_channels)),
                directory / f"f{f_number:g}_{name}_film10um.png",
            )
            review_png = _write_png(
                _log_rgb(_common_center_crop(review_channels)),
                directory / f"f{f_number:g}_{name}_review55um.png",
            )
            cases[f"f{f_number:g}_{name}"] = wavelength_cases
            green = wavelength_cases["550"]
            metric = (
                f"550nm: outside center = {green['film_energy_outside_center_pixel']:.3e} "
                f"(10um), {green['review_energy_outside_center_pixel']:.3e} (review)"
            )
            rows.append((name, pupil_png, diagnostic_png, film_png, review_png, metric))
        index = directory / f"index_f{f_number:g}.svg"
        _sheet(index, f_number, rows)
        indexes[str(f_number)] = str(index)

    energy_errors = {str(blades): abs(float(np.sum(psf)) - 1.0) for blades, psf in psfs.items()}
    symmetry_errors = {
        str(blades): float(np.max(np.abs(psf - np.flip(psf, axis=(0, 1)))))
        for blades, psf in psfs.items()
    }
    wavelength_ratio_error = abs(
        focal_sample_pitch_um(650.0, 2.0, PADDING) / focal_sample_pitch_um(550.0, 2.0, PADDING)
        - 650.0 / 550.0
    )
    minimum_captured = min(captured_energies)
    checks = {
        "unit_energy": max(energy_errors.values()) < 5e-15,
        "centro_symmetric": max(symmetry_errors.values()) < 1e-12,
        "wavelength_scale_is_linear": wavelength_ratio_error < 1e-15,
        "physical_binning_captures_psf": minimum_captured > 0.98,
        "all_outputs_are_finite": all(np.all(np.isfinite(psf)) for psf in psfs.values()),
    }
    payload = {
        "benchmark": "phase19_isolated_aperture_diffraction_v1",
        "model": "scalar Fraunhofer FFT of real pupil amplitude; no aberration or star filter",
        "pupil_samples": PUPIL_SAMPLES,
        "padding": PADDING,
        "wavelengths_nm_rgb": WAVELENGTHS_NM,
        "f_numbers": F_NUMBERS,
        "film_pitch_um": FILM_PITCH_UM,
        "review_pitch_um": REVIEW_PITCH_UM,
        "log_display_range": [LOG_FLOOR, 0.0],
        "cases": cases,
        "energy_errors": energy_errors,
        "symmetry_errors": symmetry_errors,
        "wavelength_ratio_error": wavelength_ratio_error,
        "minimum_captured_energy": minimum_captured,
        "indexes": indexes,
        "checks": checks,
        "git": git_provenance(),
        "environment": environment_provenance(),
    }
    metrics = directory / "metrics.json"
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"aperture-diffraction checks failed: {failed}")
    return ApertureDiffractionResult(directory, Path(indexes["2.0"]), metrics, checks)
