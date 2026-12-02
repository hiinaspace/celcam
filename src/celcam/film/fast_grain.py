"""AV1-inspired grain: fitted spectral noise tiles and piecewise-linear density scaling.

This is a statistical surrogate, not an AV1 bitstream implementation. Parameters are
measured from this stock's exact CRN grain at the requested physical pixel pitch.
Only the small fit is cached; no full-frame noise or spectral images are retained.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, pi, sqrt

import numpy as np

from celcam.film.negative import GrainSpec, apply_grain
from celcam.film.stock import FilmStock

TILE_SIZE = 256
_FITS: dict[tuple, FastGrainModel] = {}


def _clipped_normal(mean: float, std: float) -> tuple[float, float]:
    """Latent Gaussian location/scale matching nonnegative output mean and std.

    A raw Gaussian loses variance when clamped near D=0. Fit the moments *after*
    clipping, using the closed-form censored-normal moments and a scalar solve.
    """
    lo, hi = -6.0, max(10.0, 2 * mean / max(std, 1e-30))
    for _ in range(48):
        a = (lo + hi) / 2
        phi = exp(-a * a / 2) / sqrt(2 * pi)
        cdf = (1 + erf(a / sqrt(2))) / 2
        first = phi + a * cdf
        variance = max((a * a + 1) * cdf + a * phi - first * first, 1e-30)
        if first / sqrt(variance) < mean / max(std, 1e-30):
            lo = a
        else:
            hi = a
    scale = mean / max(first, 1e-30)
    return a * scale, scale


def radial_power(noise: np.ndarray, bins: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power, cycles/pixel (DC excluded, including corner bands)."""
    h, w = noise.shape
    radius = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    index = np.minimum((radius * bins / np.sqrt(0.5)).astype(int), bins - 1)
    power = abs(np.fft.fft2(noise - noise.mean())) ** 2 / noise.size
    valid = radius > 0
    counts = np.bincount(index[valid], minlength=bins)
    sums = np.bincount(index[valid], weights=power[valid], minlength=bins)
    frequencies = np.bincount(index[valid], weights=radius[valid], minlength=bins)
    return frequencies / np.maximum(counts, 1), sums / np.maximum(counts, 1)


@dataclass(frozen=True)
class FastGrainModel:
    density: np.ndarray  # (knots, 3), layer dye density rather than display intensity
    std: np.ndarray
    mean: np.ndarray
    frequencies: np.ndarray
    power: np.ndarray  # measured normalised spectrum, (bins, 3)


def fit_fast_grain(stock: FilmStock, pitch_um: float, spec: GrainSpec) -> FastGrainModel:
    """Fit 33 flat-field levels and four mid-density spectra; amortised per stock/pitch.

    Exact grain currently depends on the stock's density range, not its H-D shape.
    Key on the entire curves anyway so replacing a stock never reuses a stale fit.
    Calibration seeds are fixed and separate from the frame seed.
    """
    key = (stock.identifier, stock.density_curves.tobytes(), pitch_um, spec)
    if key in _FITS:
        return _FITS[key]
    maxima = np.ptp(stock.density_curves, axis=0)
    fractions = np.sin(np.linspace(0, np.pi / 2, 33)) ** 2
    levels = fractions[:, None] * maxima
    std, mean = np.empty_like(levels), np.empty_like(levels)
    for i, level in enumerate(levels):
        flat = np.broadcast_to(level, (96, 96, 3))
        residual = apply_grain(flat, stock, pitch_um, spec, seed=19001) - flat
        measured_std = residual.std(axis=(0, 1))
        measured_mean = residual.mean(axis=(0, 1))
        # Do not fit the calibration draw's random DC offset as a stock bias.
        measured_mean = np.where(
            (level < 4 * measured_std) & (abs(measured_mean) > 4 * measured_std / 96),
            measured_mean,
            0,
        )
        for c in range(3):
            location, scale = _clipped_normal(
                float(level[c] + measured_mean[c]), float(measured_std[c])
            )
            std[i, c] = scale
            mean[i, c] = location - level[c]
    spectra = []
    flat = np.broadcast_to(maxima / 2, (128, 128, 3))
    for seed in range(19002, 19006):
        residual = apply_grain(flat, stock, pitch_um, spec, seed=seed) - flat
        channels = []
        for c in range(3):
            freq, power = radial_power(residual[..., c])
            channels.append(power / residual[..., c].var())
        spectra.append(np.stack(channels, axis=-1))
    model = FastGrainModel(levels, std, mean, freq, np.mean(spectra, axis=0))
    for array in (model.density, model.std, model.mean, model.frequencies, model.power):
        array.setflags(write=False)
    if len(_FITS) >= 8:
        _FITS.pop(next(iter(_FITS)))
    _FITS[key] = model
    return model


def apply_fast_grain(
    density: np.ndarray, stock: FilmStock, pitch_um: float, spec: GrainSpec, *, seed: int
) -> np.ndarray:
    """Seeded independent per-layer tiles, scaled by fitted local density statistics.

    A 256-pixel periodic tile is the explicit speed/quality tradeoff. Random phase
    makes each frame deterministic but distinct. This preserves fitted second-order
    statistics, not the exact pattern or its small Cornish-Fisher skewness.
    """
    model = fit_fast_grain(stock, pitch_um, spec)
    rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
    rows, cols = density.shape[:2]
    n = TILE_SIZE
    radius = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :])
    out = np.empty_like(density, dtype=np.float64)
    for c in range(3):
        phase = np.fft.rfft2(rng.standard_normal((n, n)))
        phase /= np.maximum(abs(phase), 1e-30)
        power = np.interp(radius, model.frequencies, model.power[:, c])
        phase *= np.sqrt(np.maximum(power, 0))
        phase[0, 0] = 0
        tile = np.fft.irfft2(phase, s=(n, n))
        tile /= tile.std()
        field = np.tile(tile, ((rows + n - 1) // n, (cols + n - 1) // n))[:rows, :cols]
        local = density[..., c]
        scale = np.interp(local, model.density[:, c], model.std[:, c])
        bias = np.interp(local, model.density[:, c], model.mean[:, c])
        out[..., c] = np.maximum(local + field * scale + bias, 0)
    return out
