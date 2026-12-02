"""Scalar Fraunhofer pupil diffraction with explicit focal-plane sampling."""

from __future__ import annotations

import numpy as np


def regular_pupil(samples: int, blades: int = 0) -> np.ndarray:
    """Return a centered unit-diameter circular or regular-polygon pupil."""
    if samples < 33 or samples % 2 == 0:
        raise ValueError("samples must be an odd integer >=33")
    if 0 < blades < 3:
        raise ValueError("blades must be zero (circular) or at least three")
    coordinate = (np.arange(samples) - samples // 2) / (samples // 2)
    yy, xx = np.meshgrid(coordinate, coordinate, indexing="ij")
    if blades == 0:
        return (xx * xx + yy * yy <= 1.0).astype(np.float64)
    apothem = np.cos(np.pi / blades)
    inside = np.ones((samples, samples), dtype=bool)
    for edge in range(blades):
        angle = 2.0 * np.pi * (edge + 0.5) / blades
        inside &= xx * np.cos(angle) + yy * np.sin(angle) <= apothem
    # Resolve floating-point boundary ties symmetrically rather than admitting a
    # one-sample pupil asymmetry that would manufacture a PSF asymmetry.
    inside &= np.flip(inside, axis=(0, 1))
    return inside.astype(np.float64)


def fraunhofer_psf(pupil: np.ndarray, padding: int = 7) -> np.ndarray:
    """Return the unit-energy intensity PSF of a real pupil amplitude."""
    pupil = np.asarray(pupil, dtype=np.float64)
    if pupil.ndim != 2 or pupil.shape[0] != pupil.shape[1] or padding < 1:
        raise ValueError("pupil must be square and padding must be positive")
    size = pupil.shape[0] * padding
    field = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil), s=(size, size)))
    intensity = np.abs(field) ** 2
    return intensity / np.sum(intensity)


def focal_sample_pitch_um(wavelength_nm: float, f_number: float, padding: int) -> float:
    """Focal-plane pitch of the padded FFT grid: wavelength times N over padding."""
    if wavelength_nm <= 0 or f_number <= 0 or padding < 1:
        raise ValueError("wavelength, f-number, and padding must be positive")
    return wavelength_nm * 1e-3 * f_number / padding


def bin_psf_to_pitch(
    psf: np.ndarray,
    source_pitch_um: float,
    target_pitch_um: float,
) -> tuple[np.ndarray, float]:
    """Integrate fine PSF cells into approximately physical square detector pixels."""
    if source_pitch_um <= 0 or target_pitch_um < source_pitch_um:
        raise ValueError("target pitch must be at least the positive source pitch")
    block = max(1, round(target_pitch_um / source_pitch_um))
    center_y, center_x = (np.asarray(psf.shape) - 1) / 2.0
    half = min(psf.shape) // (2 * block)
    size = 2 * half + 1
    iy = np.floor((np.arange(psf.shape[0]) - center_y + block / 2.0) / block).astype(int)
    ix = np.floor((np.arange(psf.shape[1]) - center_x + block / 2.0) / block).astype(int)
    valid_y = np.abs(iy) <= half
    valid_x = np.abs(ix) <= half
    selected = psf[np.ix_(valid_y, valid_x)]
    flat_index = (iy[valid_y, None] + half) * size + ix[None, valid_x] + half
    binned = np.bincount(flat_index.ravel(), weights=selected.ravel(), minlength=size * size)
    return binned.reshape(size, size), float(np.sum(selected))


def resample_psf(
    psf: np.ndarray,
    source_pitch_um: float,
    target_pitch_um: float,
    size: int,
) -> np.ndarray:
    """Bilinearly resample a PSF for a magnified diagnostic view only."""
    if source_pitch_um <= 0 or target_pitch_um <= 0 or size < 3:
        raise ValueError("pitches must be positive and size must be at least three")
    center = (psf.shape[0] - 1) / 2.0
    coordinate = (np.arange(size) - (size - 1) / 2.0) * target_pitch_um
    source = coordinate / source_pitch_um + center
    lo = np.floor(source).astype(int)
    hi = lo + 1
    fraction = source - lo
    valid = (lo >= 0) & (hi < psf.shape[0])
    output = np.zeros((size, size), dtype=np.float64)
    indices = np.nonzero(valid)[0]
    for row in indices:
        y0, y1, fy = lo[row], hi[row], fraction[row]
        x0, x1 = lo[indices], hi[indices]
        fx = fraction[indices]
        output[row, indices] = (
            psf[y0, x0] * (1.0 - fy) * (1.0 - fx)
            + psf[y1, x0] * fy * (1.0 - fx)
            + psf[y0, x1] * (1.0 - fy) * fx
            + psf[y1, x1] * fy * fx
        )
    return output
