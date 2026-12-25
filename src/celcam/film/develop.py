"""Exposure -> projected print, without ever holding a whole spectral frame.

The per-pixel spectral steps (dye density at 81 wavelengths, transmission, integration)
are the same functions the stage objects use, called a few rows at a time so that their
arrays stay in the CPU cache. Whole-frame arrays of that shape are about 500 MB each at
1024 px, and moving them was most of the development time. Steps that mix neighbouring
pixels (halation, grain, the print MTF) still see the whole frame.

The result is bit-identical to ``process_exposure`` -> ``PrintPipeline.process`` ->
``scan_spectral_density``; ``tests/test_film_develop.py`` pins that.
"""

from __future__ import annotations

import time

import numpy as np

from celcam.film.negative import (
    NegativeImage,
    NegativePipeline,
    develop_layers,
    reconstruct_spectral_density,
)
from celcam.film.print import PrintPipeline, apply_print_mtf
from celcam.film.scan import scan_spectral_density

#: Rows per block. 8 rows of 1024 px x 81 wavelengths is about 5 MB of float64.
BLOCK_PIXELS = 8192


def _row_blocks(height: int, width: int) -> list[slice]:
    rows = max(1, BLOCK_PIXELS // max(width, 1))
    return [slice(i, min(i + rows, height)) for i in range(0, height, rows)]


def develop_to_display(
    exposure: np.ndarray,
    negative: NegativePipeline,
    printer: PrintPipeline,
    *,
    timings: dict[str, float] | None = None,
) -> np.ndarray:
    """Develop, print and project one exposure; returns linear sRGB ``(h, w, 3)``.

    The viewing endpoint is the chromatically adapted K75P projector, as in every shot.
    ``timings`` gains ``negative_without_grain``, ``grain``, ``print`` and ``scan``.
    """
    spatial, density = negative.develop_density(exposure, timings=timings)
    pitch_um = negative.pitch_um(spatial)
    blocks = _row_blocks(*density.shape[:2])

    start = time.perf_counter()
    print_exposure = np.empty_like(density)
    for rows in blocks:
        print_exposure[rows] = printer.expose(
            NegativeImage(
                layer_exposure=spatial[rows],
                layer_density=density[rows],
                spectral_density=reconstruct_spectral_density(density[rows], negative.stock),
                wavelengths_nm=negative.stock.wavelengths_nm,
            )
        )
    if printer.print_mtf != "none":
        print_exposure = apply_print_mtf(print_exposure, pitch_um, printer.print_mtf)
    print_density = develop_layers(print_exposure, printer.stock)
    printed = time.perf_counter()

    linear = np.empty_like(density)
    for rows in blocks:
        linear[rows] = scan_spectral_density(
            reconstruct_spectral_density(print_density[rows], printer.stock),
            printer.stock.wavelengths_nm,
            endpoint="k75p_projector",
            chromatic_adaptation=True,
        ).linear_srgb
    if timings is not None:
        timings.update({"print": printed - start, "scan": time.perf_counter() - printed})
    return linear
