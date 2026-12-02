"""Measurements in physical film-plane units: pitch, MTF, granularity, halation.

Everything here takes pixels and a *declared* pitch and reports micrometres or
cycles/mm. The point is the cross-resolution oracle: a physical quantity
measured at two render resolutions of one format must agree. If the film chain
used a different pitch from the one the format declares (the p22 10 um bug),
its effects are a fixed number of *pixels* wide, so converting with the
declared pitch gives different micrometres at each resolution and the oracle
fails loudly.

Pure numpy; no rendering. ``celcam.benchmark.format_calibration`` drives these
on a calibration render, and ``tests/test_film_calibration.py`` drives the
film-stage ones on synthetic exposures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from celcam.film.negative import HalationSpec, apply_halation

# Kodak's diffuse RMS granularity convention: a 48 um circular scanning aperture
# at a net diffuse density of 1.0, reported as sigma_D x 1000.
KODAK_GRANULARITY_APERTURE_UM = 48.0
KODAK_GRANULARITY_DENSITY = 1.0


# --- ruler -------------------------------------------------------------------


def ruler_mark_centroids(profile: np.ndarray, threshold_fraction: float = 0.5) -> np.ndarray:
    """Sub-pixel centroids of bright marks in a 1-D profile (pixel-centre units).

    Pixel ``i`` covers ``[i, i+1)``, so its centre is ``i + 0.5``; the centroid
    is weighted by the signal above a threshold, which keeps the dark background
    from biasing it.
    """
    profile = np.asarray(profile, dtype=np.float64)
    level = threshold_fraction * float(np.max(profile))
    above = profile > level
    centroids: list[float] = []
    index = 0
    n = profile.size
    while index < n:
        if not above[index]:
            index += 1
            continue
        start = index
        while index < n and above[index]:
            index += 1
        lo, hi = max(0, start - 1), min(n, index + 1)
        weight = np.maximum(profile[lo:hi] - level * 0.5, 0.0)
        positions = np.arange(lo, hi, dtype=np.float64) + 0.5
        if weight.sum() > 0:
            centroids.append(float(np.sum(weight * positions) / weight.sum()))
    return np.asarray(centroids)


def ruler_spacing_px(centroids: np.ndarray) -> float:
    """Least-squares mark spacing: slope of centroid against mark index."""
    if centroids.size < 3:
        raise ValueError("need at least three ruler marks")
    index = np.arange(centroids.size, dtype=np.float64)
    slope, _ = np.polyfit(index, centroids, 1)
    return float(slope)


# --- slanted edge ------------------------------------------------------------


@dataclass(frozen=True)
class EdgeMTF:
    frequency_cyc_per_px: np.ndarray
    mtf: np.ndarray
    mtf_pixel_corrected: np.ndarray
    angle_deg: float
    mtf50_cyc_per_px: float
    mtf50_corrected_cyc_per_px: float

    def mtf50_cyc_per_mm(self, pitch_um: float, *, corrected: bool = True) -> float:
        value = self.mtf50_corrected_cyc_per_px if corrected else self.mtf50_cyc_per_px
        return value * 1000.0 / pitch_um


def _first_crossing(freq: np.ndarray, mtf: np.ndarray, level: float = 0.5) -> float:
    below = np.nonzero(mtf < level)[0]
    if below.size == 0 or below[0] == 0:
        return float("nan")
    i = int(below[0])
    f0, f1, m0, m1 = freq[i - 1], freq[i], mtf[i - 1], mtf[i]
    return float(f0 + (m0 - level) * (f1 - f0) / (m0 - m1))


def slanted_edge_mtf(roi: np.ndarray, oversample: int = 4) -> EdgeMTF:
    """ISO 12233-style slanted-edge MTF of a near-vertical edge in ``roi``.

    Per row, the edge location is the centroid of the row's derivative; a line
    fit through those gives the edge angle. Every pixel is then projected onto
    the edge normal and binned at ``1/oversample`` px to form the ESF, which is
    differentiated, Hann-windowed and Fourier transformed.

    ``mtf_pixel_corrected`` divides out the box pixel aperture, ``sinc(f)`` in
    cycles/px (the render uses a box reconstruction filter, ``FilmSpec`` default),
    and the ``1/oversample`` binning, ``sinc(f/oversample)``. That correction is
    what makes MTF50 a property of the optics rather than of the pixel grid; it
    is applied only where the divisor exceeds 0.2.
    """
    roi = np.asarray(roi, dtype=np.float64)
    rows, cols = roi.shape
    if rows < 8 or cols < 8:
        raise ValueError("edge ROI too small")
    # Edge location per row: the 50% crossing of a vertically smoothed row,
    # between robust dark/bright levels. A derivative centroid is the textbook
    # choice but Monte Carlo noise on the flat sides pulls it toward the ROI
    # centre and flattens the angle (measured: 5 deg read as 3.3 at 256 spp).
    kernel = np.ones(5) / 5.0
    smooth = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, roi)
    low, high = np.percentile(roi, 2.0), np.percentile(roi, 98.0)
    rising = roi[:, -cols // 4 :].mean() > roi[:, : cols // 4].mean()
    centres = np.full(rows, np.nan)
    for row in range(2, rows - 2):
        level = (smooth[row] - low) / max(high - low, 1e-30)
        if not rising:
            level = 1.0 - level
        above = np.nonzero(level >= 0.5)[0]
        if above.size == 0 or above[0] == 0:
            continue
        i = int(above[0])
        a, b = level[i - 1], level[i]
        centres[row] = (i - 1) + 0.5 + (0.5 - a) / max(b - a, 1e-30)
    y = np.arange(rows, dtype=np.float64) + 0.5
    ok = np.isfinite(centres)
    slope, intercept = np.polyfit(y[ok], centres[ok], 1)
    yy, xx = np.indices(roi.shape, dtype=np.float64)
    xx += 0.5
    yy += 0.5
    # Signed horizontal distance to the edge, scaled to the edge normal.
    distance = (xx - (slope * yy + intercept)) * math.cos(math.atan(slope))
    bins = np.floor(distance * oversample).astype(np.int64)
    bins -= bins.min()
    counts = np.bincount(bins.ravel())
    sums = np.bincount(bins.ravel(), weights=roi.ravel())
    valid = counts > 0
    esf = np.interp(np.arange(counts.size), np.nonzero(valid)[0], sums[valid] / counts[valid])
    # Trim the sparsely populated ends of the projection.
    trim = 2 * oversample
    esf = esf[trim:-trim]
    lsf = np.diff(esf)
    if abs(lsf.min()) > abs(lsf.max()):
        lsf = -lsf
    centre = int(np.argmax(lsf))
    half = min(centre, lsf.size - 1 - centre)
    lsf = lsf[centre - half : centre + half + 1]
    lsf = lsf * np.hanning(lsf.size)
    spectrum = np.abs(np.fft.rfft(lsf, n=max(1024, 1 << int(np.ceil(np.log2(lsf.size))))))
    mtf = spectrum / spectrum[0]
    freq = np.fft.rfftfreq(max(1024, 1 << int(np.ceil(np.log2(lsf.size)))), d=1.0 / oversample)
    divisor = np.sinc(freq) * np.sinc(freq / oversample)
    corrected = np.where(divisor > 0.2, mtf / np.maximum(divisor, 1e-12), np.nan)
    keep = freq <= 1.0
    return EdgeMTF(
        frequency_cyc_per_px=freq[keep],
        mtf=mtf[keep],
        mtf_pixel_corrected=corrected[keep],
        angle_deg=float(np.degrees(np.arctan(slope))),
        mtf50_cyc_per_px=_first_crossing(freq[keep], mtf[keep]),
        mtf50_corrected_cyc_per_px=_first_crossing(freq[keep], corrected[keep]),
    )


# --- granularity -------------------------------------------------------------


@dataclass(frozen=True)
class Granularity:
    """RMS density fluctuation of a flat patch, Kodak-style.

    ``selwyn_x1000`` scales the per-pixel sigma to the 48 um aperture by
    Selwyn's law, ``sigma_A = sigma_px * pitch / sqrt(A)``, which is exact for a
    grain field that is white at the pixel scale (the particle model draws
    every pixel independently; ``neighbour_correlation`` checks that).
    ``aperture_x1000`` instead averages through a discretised 48 um disk and is
    reported alongside; it is biased when the disk is only a few pixels wide.
    """

    mean_density: float
    sigma_pixel: float
    selwyn_x1000: float
    aperture_x1000: float
    aperture_px: float
    neighbour_correlation: float
    n_pixels: int
    #: Selwyn's law generalised to a correlated field: ``sigma_px`` times the square root
    #: of the summed autocorrelation (lags up to ``ACF_LAGS`` px), scaled to 48 um.
    #: Equals ``selwyn_x1000`` for white grain; stays the 48 um figure when the grain has
    #: dye-cloud structure, where ``selwyn_x1000`` (white-field law) under-reads.
    selwyn_acf_x1000: float = float("nan")


ACF_LAGS = 8


def autocorrelation_sum(fluctuation: np.ndarray, max_lag: int = ACF_LAGS) -> float:
    """Sum of the normalised 2-D autocorrelation over lags ``|dy|,|dx| <= max_lag``.

    ``1`` for white noise; the variance of a mean over an area much larger than the
    correlation length is ``sigma**2 * sum / N`` (the generalised Selwyn law).
    """
    f = np.asarray(fluctuation, dtype=np.float64)
    f = f - f.mean()
    rows, cols = f.shape
    shape = (2 * rows, 2 * cols)  # zero-padded: linear, not circular, correlation
    spectrum = np.fft.rfft2(f, shape)
    acf = np.fft.irfft2(np.abs(spectrum) ** 2, shape)
    total = 0.0
    for dy in range(-max_lag, max_lag + 1):
        for dx in range(-max_lag, max_lag + 1):
            overlap = (rows - abs(dy)) * (cols - abs(dx))
            total += acf[dy % shape[0], dx % shape[1]] / overlap
    return float(total / (acf[0, 0] / (rows * cols)))


def lag1_correlation(fluctuation: np.ndarray) -> float:
    """Mean of the horizontal and vertical lag-1 autocorrelation of a zero-mean field."""
    f = np.asarray(fluctuation, dtype=np.float64)
    f = f - f.mean()
    var = float(np.mean(f * f))
    horizontal = float(np.mean(f[:, :-1] * f[:, 1:]))
    vertical = float(np.mean(f[:-1, :] * f[1:, :]))
    return 0.5 * (horizontal + vertical) / var


def highpass(field: np.ndarray, sigma_px: float = 4.0) -> np.ndarray:
    """``field`` minus its Gaussian-blurred self (reflect-padded): the grain band."""
    from celcam.film.negative import _blur_channel

    field = np.asarray(field, dtype=np.float64)
    return field - _blur_channel(field, sigma_px)


def highpass_correlation(
    a: np.ndarray, b: np.ndarray, *, sigma_px: float = 4.0, margin: int = 16
) -> float:
    """Pearson correlation of the high-passed fields ``a`` and ``b`` (flat 2-D patches).

    The A/B-swap grain metric: 1 means swapping the two variants shows the same grain
    pattern. ``margin`` crops the border where the reflect-padded high-pass is biased.
    """
    ha, hb = highpass(a, sigma_px), highpass(b, sigma_px)
    sl = (slice(margin, -margin or None), slice(margin, -margin or None))
    return float(np.corrcoef(ha[sl].ravel(), hb[sl].ravel())[0, 1])


def _disk_kernel(radius_px: float, supersample: int = 16) -> np.ndarray:
    extent = int(np.ceil(radius_px))
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    size = 2 * extent + 1
    kernel = np.zeros((size, size))
    for j in range(size):
        for i in range(size):
            sx = (i - extent) + offsets[None, :]
            sy = (j - extent) + offsets[:, None]
            kernel[j, i] = np.mean((sx * sx + sy * sy) <= radius_px * radius_px)
    return kernel / kernel.sum()


def rms_granularity(
    density: np.ndarray,
    pitch_um: float,
    *,
    aperture_um: float = KODAK_GRANULARITY_APERTURE_UM,
    reference: np.ndarray | None = None,
) -> Granularity:
    """Granularity of a flat density patch at ``pitch_um``.

    ``reference`` is the same patch developed *without* grain. Subtracting it
    removes the patch's own structure (render noise, vignetting gradient), so
    only the grain is measured; on a synthetic flat patch it can be omitted.
    """
    density = np.asarray(density, dtype=np.float64)
    fluctuation = density - (density.mean() if reference is None else reference)
    fluctuation = fluctuation - fluctuation.mean()
    sigma = float(np.std(fluctuation))
    area_um2 = math.pi * (aperture_um / 2.0) ** 2
    selwyn = sigma * pitch_um / math.sqrt(area_um2)
    radius_px = aperture_um / 2.0 / pitch_um
    kernel = _disk_kernel(radius_px)
    k = kernel.shape[0]
    rows, cols = fluctuation.shape
    if rows > k and cols > k:
        windows = np.lib.stride_tricks.sliding_window_view(fluctuation, kernel.shape)
        averaged = np.einsum("ijkl,kl->ij", windows, kernel)
        aperture_sigma = float(np.std(averaged))
    else:
        aperture_sigma = float("nan")
    a = fluctuation[:, :-1].ravel()
    b = fluctuation[:, 1:].ravel()
    correlation = float(np.corrcoef(a, b)[0, 1])
    return Granularity(
        mean_density=float(density.mean()),
        sigma_pixel=sigma,
        selwyn_x1000=1000.0 * selwyn,
        aperture_x1000=1000.0 * aperture_sigma,
        aperture_px=2.0 * radius_px,
        neighbour_correlation=correlation,
        n_pixels=int(density.size),
        selwyn_acf_x1000=1000.0
        * selwyn
        * math.sqrt(max(autocorrelation_sum(fluctuation), 0.0)),
    )


# --- halation ----------------------------------------------------------------


@dataclass(frozen=True)
class HalationProfile:
    """Encircled energy of the halo around a point, in film micrometres.

    ``halo`` is the back-reflected component alone (the film's response with
    halation minus its response without, undoing the renormalisation), so its
    radii describe the halo rather than the point. ``outside_centre_pixel`` is
    the fraction of the *total* developed-side exposure that leaves the
    source's own pixel -- the number that decides whether halation is visible
    at this resolution at all.
    """

    r50_um: float
    r90_um: float
    outside_centre_pixel: float
    halo_outside_centre_pixel: float
    halo_fraction: float


def _encircled_radius(image: np.ndarray, cy: float, cx: float, fraction: float) -> float:
    """Radius (px) enclosing ``fraction`` of the energy, by sub-pixel sampling."""
    ss = 4
    rows, cols = image.shape
    offsets = (np.arange(ss) + 0.5) / ss
    yy = (np.arange(rows)[:, None] + offsets[None, :]).reshape(-1)
    xx = (np.arange(cols)[:, None] + offsets[None, :]).reshape(-1)
    dy = yy[:, None] - cy
    dx = xx[None, :] - cx
    radius = np.sqrt(dy * dy + dx * dx)
    energy = np.repeat(np.repeat(image, ss, axis=0), ss, axis=1) / (ss * ss)
    order = np.argsort(radius, axis=None)
    cumulative = np.cumsum(energy.ravel()[order])
    cumulative /= cumulative[-1]
    sorted_radius = radius.ravel()[order]
    return float(np.interp(fraction, cumulative, sorted_radius))


def halation_profile(
    exposure: np.ndarray,
    centre: tuple[int, int],
    pitch_um: float,
    spec: HalationSpec,
    *,
    channel: int = 0,
    pipeline_pitch_um: float | None = None,
) -> HalationProfile:
    """Halo radii (um) and leakage around a point source at ``centre`` (row, col).

    ``pitch_um`` is the *declared* pitch used to report micrometres.
    ``pipeline_pitch_um`` is what the film stage is actually run at; it defaults
    to the declared pitch and exists only so a test can inject the old bug.
    """
    run_pitch = pitch_um if pipeline_pitch_um is None else pipeline_pitch_um
    exposure = np.asarray(exposure, dtype=np.float64)
    strength = spec.halation_strength[channel]
    if strength <= 0:
        raise ValueError("channel has no halation")
    no_halo_spec = HalationSpec(
        scatter_amount=spec.scatter_amount,
        scatter_core_um=spec.scatter_core_um,
        scatter_tail_um=spec.scatter_tail_um,
        scatter_tail_weight=spec.scatter_tail_weight,
        halation_sigma_um=spec.halation_sigma_um,
        halation_strength=(0.0, 0.0, 0.0),
        halation_bounces=spec.halation_bounces,
        bounce_decay=spec.bounce_decay,
        renormalize_halation=spec.renormalize_halation,
    )
    with_halo = apply_halation(exposure, run_pitch, spec)[..., channel]
    without = apply_halation(exposure, run_pitch, no_halo_spec)[..., channel]
    scale = 1.0 + strength if spec.renormalize_halation else 1.0
    halo = with_halo * scale - without
    total = float(with_halo.sum())
    outside = 1.0 - float(with_halo[centre]) / total
    # Encircled energy only needs the halo's own support (the blur kernels are
    # truncated at 4 sigma), which keeps the sub-pixel sampling cheap.
    reach = 4.0 * max(spec.halation_sigma_um) * math.sqrt(spec.halation_bounces) / run_pitch
    r = math.ceil(reach) + 2
    y0, x0 = max(0, centre[0] - r), max(0, centre[1] - r)
    window = halo[y0 : centre[0] + r + 1, x0 : centre[1] + r + 1]
    cy, cx = centre[0] - y0 + 0.5, centre[1] - x0 + 0.5
    return HalationProfile(
        r50_um=_encircled_radius(window, cy, cx, 0.5) * pitch_um,
        r90_um=_encircled_radius(window, cy, cx, 0.9) * pitch_um,
        outside_centre_pixel=outside,
        halo_outside_centre_pixel=(float(halo.sum()) - float(halo[centre]))
        / float((with_halo * scale).sum()),
        halo_fraction=float(halo.sum()) / float((with_halo * scale).sum()),
    )


def point_impulse(height: int, width: int) -> tuple[np.ndarray, tuple[int, int]]:
    """A unit impulse in all three layers at the frame centre."""
    image = np.zeros((height, width, 3))
    centre = (height // 2, width // 2)
    image[centre] = 1.0
    return image, centre
