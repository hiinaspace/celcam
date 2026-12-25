"""A radiometric exposure-to-developed-negative pipeline.

Spatial effects act on linear layer exposure before the nonlinear H-D curves.
Grain acts on developed dye density and derives particle count from physical
pixel and particle areas. This ordering is the essential distinction from a
collection of image-space effects.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from celcam.film.stock import CHANNELS, FilmStock
from celcam.imageio import SpectralImage
from celcam.optics.film_format import CropPolicy, FilmFormat

_LN10 = float(np.log(10.0))

# Fresnel reflectance at normal incidence for a base/air interface, n = 1.5:
# ((n-1)/(n+1))**2. This is what bounds how much light can come back off the
# base before any antihalation layer absorbs any of it, and it is what the
# strengths in ANTIHALATION_STATES are read off -- not off a datasheet.
FRESNEL_NORMAL_INCIDENCE_RETURN = ((1.5 - 1.0) / (1.5 + 1.0)) ** 2


@dataclass(frozen=True)
class HalationSpec:
    """First-order VISION3 scatter/back-reflection parameters in micrometres.

    Defaults follow spektrafilm's generic emulsion-scatter values and its
    ``('cine', 'strong')`` antihalation preset. They are plausible priors, not
    measurements specific to the 5219 coating stack.
    """

    scatter_amount: float = 1.0
    scatter_core_um: tuple[float, float, float] = (2.2, 2.0, 1.6)
    scatter_tail_um: tuple[float, float, float] = (9.3, 9.7, 9.1)
    scatter_tail_weight: tuple[float, float, float] = (0.78, 0.65, 0.67)
    halation_sigma_um: tuple[float, float, float] = (50.0, 50.0, 50.0)
    halation_strength: tuple[float, float, float] = (0.015, 0.005, 0.0)
    halation_bounces: int = 3
    bounce_decay: float = 0.5
    renormalize_halation: bool = True


# Named antihalation backing states for the *same* Kodak VISION3 500T 5219 --
# same H-D curves, same spectral sensitivities, same dye densities, same
# emulsion scatter -- with only the remjet backing changed. This is a real
# thing people do to real film (peeling the remjet), and it is the only claim
# being made here.
#
# It is NOT a named non-remjet *stock*: no such profile is bundled or measured,
# and the strengths below are read off the Fresnel bound
# (FRESNEL_NORMAL_INCIDENCE_RETURN = 4.0%), not off a datasheet. Bundling a
# FilmStock for this would be fitting a stock to a demonstration.
#
# `HalationSpec.halation_strength` already defaults to the `remjet` row: both
# bundled profiles declare `"antihalation": "strong"`
# (src/celcam/data/profiles/kodak_vision3_500t.json), and film/stock.py never
# reads that flag, so the default was already the remjet-suppressed case
# before this table existed. Measured impulse-response consequences (energy
# beyond r=1/r=3 px, ring colour) are recorded in
# docs/tasks/p22-04-antihalation-and-gel-plumbing.md and pinned by
# tests/test_film.py.
ANTIHALATION_STATES: dict[str, tuple[float, float, float]] = {
    "remjet": (0.015, 0.005, 0.000),
    "half_suppressed": (0.025, 0.012, 0.004),
    "none": (0.040, 0.020, 0.008),
}


def halation_spec_for_antihalation(
    state: str, base: HalationSpec | None = None
) -> HalationSpec:
    """A ``HalationSpec`` with the named antihalation state's ``halation_strength``.

    Changes ``halation_strength`` and *only* ``halation_strength``: emulsion
    scatter (``scatter_amount``, ``scatter_core_um``, ``scatter_tail_um``,
    ``scatter_tail_weight``) is a different physical stage from base
    back-reflection, happening before the light ever reaches the base, and
    conflating the two is exactly why the existing uniform
    ``shimmer_mixtures._halation_spec(scale)`` knob cannot express this axis.

    ``base`` lets a caller start from a non-default spec (a different scatter
    profile, say) and swap only the antihalation state; it defaults to
    ``HalationSpec()``, which already *is* the ``"remjet"`` state.
    """
    if state not in ANTIHALATION_STATES:
        raise ValueError(
            f"unknown antihalation state {state!r}; expected one of "
            f"{sorted(ANTIHALATION_STATES)}"
        )
    nominal = HalationSpec() if base is None else base
    return replace(nominal, halation_strength=ANTIHALATION_STATES[state])


#: Emulsion-scatter profiles for :class:`HalationSpec`. ``model_default`` is the
#: spektrafilm generic prior the model has always used and stays the default.
#: ``kodak_5219_datasheet_fit`` is a declared alternative: the same three-parameter
#: Gaussian-core-plus-tail form, with each layer's parameters least-squares fitted in
#: log response to the 5219 datasheet MTF plot (``probes/fit_5219_scatter.py``,
#: ``data/kodak_5219_scatter_fit.json``). Halation (remjet back-reflection) is untouched.
SCATTER_PROFILES = ("model_default", "kodak_5219_datasheet_fit")


def halation_spec_for_scatter_profile(
    profile: str, base: HalationSpec | None = None
) -> HalationSpec:
    """A ``HalationSpec`` with the named emulsion-scatter profile.

    Changes ``scatter_amount``, ``scatter_core_um``, ``scatter_tail_um`` and
    ``scatter_tail_weight`` and nothing else, so ``halation_strength``,
    ``halation_sigma_um``, ``halation_bounces`` and ``bounce_decay`` stay whatever
    ``base`` (default ``HalationSpec()``) has. ``"model_default"`` returns ``base``
    unchanged (bit-for-bit the existing behaviour).
    """
    nominal = HalationSpec() if base is None else base
    if profile == "model_default":
        return nominal
    if profile != "kodak_5219_datasheet_fit":
        raise ValueError(
            f"unknown scatter profile {profile!r}; expected one of {SCATTER_PROFILES}"
        )
    from importlib.resources import files

    fit = json.loads(files("celcam").joinpath("data/kodak_5219_scatter_fit.json").read_text())
    layers = fit["fit"]
    return replace(
        nominal,
        scatter_amount=1.0,
        scatter_core_um=tuple(float(layers[c]["core_um"]) for c in "RGB"),  # type: ignore[arg-type]
        scatter_tail_um=tuple(float(layers[c]["tail_um"]) for c in "RGB"),  # type: ignore[arg-type]
        scatter_tail_weight=tuple(float(layers[c]["tail_weight"]) for c in "RGB"),  # type: ignore[arg-type]
    )


def film_stage_mtf(
    spec: HalationSpec,
    channel: int,
    freq_cyc_per_mm: np.ndarray | float,
    *,
    include_halation: bool = True,
) -> np.ndarray:
    """Analytic continuous-space MTF of :func:`apply_halation` for one layer.

    Gaussian PSF of sigma s (um) has MTF ``exp(-2 pi^2 s^2 f^2)`` (f in cycles/um). The
    scatter stage is ``(1-a) delta + a [(1-w) G(core) + w G(tail)]``; halation then adds
    ``strength * sum_b decay_b G(sigma_h sqrt(b))`` of the scattered image and divides
    by ``1 + strength`` when renormalised. The pixel-footprint integration of the
    discrete kernels adds roughly p^2/12 of variance and is not included.
    """
    f = np.asarray(freq_cyc_per_mm, dtype=np.float64) / 1000.0

    def gauss(sigma_um: float) -> np.ndarray:
        return np.exp(-2.0 * np.pi**2 * (sigma_um * f) ** 2)

    weight = spec.scatter_tail_weight[channel]
    amount = spec.scatter_amount
    scatter = (1.0 - amount) + amount * (
        (1.0 - weight) * gauss(spec.scatter_core_um[channel])
        + weight * gauss(spec.scatter_tail_um[channel])
    )
    strength = spec.halation_strength[channel]
    if not include_halation or strength <= 0 or spec.halation_bounces <= 0:
        return scatter
    decay = spec.bounce_decay ** np.arange(spec.halation_bounces, dtype=np.float64)
    decay /= decay.sum()
    halo = sum(
        w * gauss(spec.halation_sigma_um[channel] * math.sqrt(b))
        for b, w in enumerate(decay, start=1)
    )
    total = scatter * (1.0 + strength * halo)
    return total / (1.0 + strength) if spec.renormalize_halation else total


GRAIN_STRUCTURES = ("white", "dye_cloud")


class GrainMode(StrEnum):
    exact = "exact"
    fast = "fast"
    off = "off"


#: Declared dye-cloud size (FWHM of a Gaussian cloud kernel, micrometres) per layer,
#: red/green/blue. **A prior, not a measurement**: neither the repo nor the public
#: 5219 datasheet carries a dye-cloud figure. Typical colour-negative dye clouds are of
#: order 5-15 um for a fast stock; 8 um for the red and green layers and 11 um for the
#: blue layer (whose particle scale is 2x larger, ``GrainSpec.particle_scale``) sits in
#: the lower-middle of that range.
DYE_CLOUD_PRIOR_UM = (8.0, 8.0, 11.0)


@dataclass(frozen=True)
class GrainSpec:
    """Particle-count model parameters, in the same units as spektrafilm.

    ``structure`` declares the spatial structure of the grain field:

    * ``"white"`` (default, the historical behaviour): every pixel is an independent
      draw.
    * ``"dye_cloud"``: the underlying unit-variance Gaussian field is convolved with a
      Gaussian dye-cloud kernel of FWHM ``dye_cloud_um`` (per layer, micrometres, in film
      units so the correlation length in *pixels* follows the declared format pitch),
      with the tap weights summing to 1. The kernel therefore leaves the zero-frequency
      noise power, which is what Selwyn's law and Kodak's 48 um granularity scale with,
      exactly unchanged: the 48 um granularity is preserved by construction (measured by
      ``film_measure.Granularity.selwyn_acf_x1000``), while the per-pixel variance falls
      by ``(sum k**2)**2`` -- the grain gets coarser, not weaker. Only the
      common-random-number path (``apply_grain(..., seed=...)``) supports it.
    """

    particle_area_um2: float = 0.2
    particle_scale: tuple[float, float, float] = (1.6, 1.6, 3.2)
    uniformity: tuple[float, float, float] = (0.97, 0.99, 0.97)
    structure: str = "white"
    dye_cloud_um: tuple[float, float, float] = DYE_CLOUD_PRIOR_UM

    def __post_init__(self) -> None:
        if self.structure not in GRAIN_STRUCTURES:
            raise ValueError(
                f"unknown grain structure {self.structure!r}; "
                f"expected one of {GRAIN_STRUCTURES}"
            )
        if len(self.dye_cloud_um) != 3 or any(v < 0 for v in self.dye_cloud_um):
            raise ValueError("dye_cloud_um needs three nonnegative sizes")


@dataclass(frozen=True)
class NegativeImage:
    """Developed negative: layer density plus spectral optical density."""

    layer_exposure: np.ndarray
    layer_density: np.ndarray
    spectral_density: np.ndarray
    wavelengths_nm: np.ndarray

    @property
    def transmittance(self) -> np.ndarray:
        """Spectral transmittance, ready for the Phase 5 printer stage.

        ``exp(-D * ln 10)`` rather than ``10 ** -D``: numpy routes the power form
        through a general ``pow``, which is markedly slower than ``exp`` on an
        array this size and gives the same bits to rounding.
        """
        return np.exp(-self.spectral_density * _LN10)


def _gaussian_kernel(sigma_px: float) -> np.ndarray:
    """Gaussian integrated over each pixel footprint (erf differences).

    Point-sampling a Gaussian at pixel centres under-applies blur once sigma is
    comparable to a pixel, and the old sigma <= 0.05 px identity cut-off dropped it
    outright; both made the film-stage MTF depend on the render resolution. The
    weight of tap i is the integral of the continuous Gaussian over
    [i - 1/2, i + 1/2], so a sub-pixel sigma degrades smoothly to the identity.
    """
    if sigma_px <= 0.0:
        return np.ones(1, dtype=np.float64)
    radius = max(1, int(np.ceil(4.0 * sigma_px + 0.5)))
    edges = (np.arange(-radius, radius + 2, dtype=np.float64) - 0.5) / (sigma_px * np.sqrt(2.0))
    cdf = 0.5 * np.array([math.erf(value) for value in edges])
    kernel = np.diff(cdf)
    if kernel[radius] > 1.0 - 1e-12:
        return np.ones(1, dtype=np.float64)
    return kernel / kernel.sum()


def _blur_channel(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable Gaussian blur, reflect-padded, valid-mode.

    ``np.apply_along_axis`` looks like the slow spelling and is not, which was
    measured rather than assumed. It runs one interpreted call per line of the
    image, but each of those calls is an efficient C correlate, and for the kernels
    halation actually uses the C work dominates. At 384x512, against a
    ``sliding_window_view`` contraction and against an accumulate over shifted
    slices:

    ======  ===========  ==========  =========
    kernel  apply_along  windowed    shifted
    ======  ===========  ==========  =========
    K=3        1.9 ms      0.7 ms     0.7 ms
    K=9        2.1 ms      1.6 ms     1.2 ms
    K=41       4.1 ms     10.8 ms     5.7 ms
    K=71       4.9 ms     24.1 ms     9.5 ms
    ======  ===========  ==========  =========

    The windowed form loses badly at the sizes that matter because the strided
    view is not contiguous and the contraction runs at cache-miss speed. Halation
    blurs at K=41 to 71; only the scatter core reaches down to K=3, where the
    saving is about a millisecond. Replacing this cost 42 ms and bought nothing,
    so it stays as it is.
    """
    kernel = _gaussian_kernel(sigma_px)
    if kernel.size == 1:
        return image.copy()
    radius = kernel.size // 2
    padded_x = np.pad(image, ((0, 0), (radius, radius)), mode="reflect")
    horizontal = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"), 1, padded_x
    )
    padded_y = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, padded_y)


def apply_halation(
    exposure: np.ndarray, pixel_size_um: float, spec: HalationSpec
) -> np.ndarray:
    """Scatter and back-reflect linear exposure before development."""
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive")
    if exposure.ndim != 3 or exposure.shape[-1] != 3:
        raise ValueError("layer exposure must have shape (height, width, 3)")
    out = np.empty_like(exposure, dtype=np.float64)
    for channel in range(3):
        raw = exposure[..., channel]
        core = _blur_channel(raw, spec.scatter_core_um[channel] / pixel_size_um)
        tail = _blur_channel(raw, spec.scatter_tail_um[channel] / pixel_size_um)
        weight = spec.scatter_tail_weight[channel]
        scattered = (1.0 - weight) * core + weight * tail
        out[..., channel] = (1.0 - spec.scatter_amount) * raw + spec.scatter_amount * scattered

    decay = spec.bounce_decay ** np.arange(spec.halation_bounces, dtype=np.float64)
    if decay.size:
        decay /= decay.sum()
    before_halation = out.copy()
    for channel in range(3):
        strength = spec.halation_strength[channel]
        if strength <= 0:
            continue
        halo = np.zeros(exposure.shape[:2], dtype=np.float64)
        for bounce, weight in enumerate(decay, start=1):
            sigma = spec.halation_sigma_um[channel] * np.sqrt(bounce) / pixel_size_um
            halo += weight * _blur_channel(before_halation[..., channel], sigma)
        out[..., channel] += strength * halo
        if spec.renormalize_halation:
            out[..., channel] /= 1.0 + strength
    return out


def develop_layers(exposure: np.ndarray, stock: FilmStock) -> np.ndarray:
    """Apply the stock's tabulated H-D curves with endpoint clamping.

    Dye density is relative to each curve's minimum; measured base density is
    added separately during spectral reconstruction. This matches spektrafilm's
    production ``develop()`` path and avoids counting D-min twice.
    """
    if exposure.ndim != 3 or exposure.shape[-1] != 3:
        raise ValueError("layer exposure must have shape (height, width, 3)")
    log_exposure = np.log10(np.maximum(exposure, 0.0) + 1e-10)
    density = np.empty_like(log_exposure, dtype=np.float64)
    curves = stock.density_curves - np.min(stock.density_curves, axis=0)
    for channel in range(3):
        density[..., channel] = np.interp(
            log_exposure[..., channel], stock.log_exposure, curves[:, channel]
        )
    return density


_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: a bijective 64-bit avalanche hash (uint64 arrays wrap)."""
    x = x + _GOLDEN
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def position_normal_field(
    seed: int, layer: int, rows: int, cols: int, *, row0: int = 0, col0: int = 0
) -> np.ndarray:
    """Standard-normal field that is a pure function of (seed, layer, row, col).

    A counter-based hash (no stream state), so the value at an absolute pixel position
    does not depend on the image shape, the crop, the other layers or the call order:
    two refilms of one exposure that differ in any film parameter see the identical
    field (common random numbers). Box-Muller over two hashed uniforms.
    """
    # 1-element arrays, not numpy scalars: scalar uint64 overflow warns, array overflow wraps.
    key = _mix64(
        _mix64(np.array([seed & 0xFFFFFFFFFFFFFFFF], dtype=np.uint64))
        + np.array([layer + 1], dtype=np.uint64)
    )[0]
    yy = (np.arange(row0, row0 + rows, dtype=np.int64)).astype(np.uint64)
    xx = (np.arange(col0, col0 + cols, dtype=np.int64)).astype(np.uint64)
    h = _mix64(_mix64(key + yy)[:, None] + xx[None, :])
    h2 = _mix64(h)
    scale = 1.0 / 9007199254740992.0  # 2**-53
    u1 = ((h >> np.uint64(11)).astype(np.float64) + 0.5) * scale
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) * scale
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def dye_cloud_kernel_1d(cloud_um: float, pixel_size_um: float) -> np.ndarray:
    """Separable 1-D dye-cloud tap weights (sum 1): a pixel-footprint-integrated Gaussian."""
    return _gaussian_kernel(cloud_um * _FWHM_TO_SIGMA / pixel_size_um)


def _grain_field(
    seed: int, layer: int, rows: int, cols: int, spec: GrainSpec, pixel_size_um: float
) -> tuple[np.ndarray, float]:
    """The layer's unit-aperture grain field ``z`` and its per-pixel variance ``v``."""
    cloud = spec.dye_cloud_um[layer] if spec.structure == "dye_cloud" else 0.0
    kernel = dye_cloud_kernel_1d(cloud, pixel_size_um) if cloud > 0 else np.ones(1)
    if kernel.size == 1:
        return position_normal_field(seed, layer, rows, cols), 1.0
    r = kernel.size // 2
    white = position_normal_field(seed, layer, rows + 2 * r, cols + 2 * r, row0=-r, col0=-r)
    # Separable valid-mode convolution over the *extended* field: the border pixels see
    # the true neighbouring field values rather than a reflected or truncated edge.
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, "valid"), 1, white)
    field = np.apply_along_axis(lambda col: np.convolve(col, kernel, "valid"), 0, horizontal)
    return field, float(np.sum(kernel**2) ** 2)


def apply_grain(
    density: np.ndarray,
    stock: FilmStock,
    pixel_size_um: float,
    spec: GrainSpec,
    rng: np.random.Generator | None = None,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Sample developed particles; expected density equals the H-D result.

    This is the simple three-layer spektrafilm particle model. Particle count grows
    with pixel area, so downsampling a fixed physical negative reduces grain
    statistically instead of merely resizing an overlay texture.

    **Two random-number paths.** With ``rng`` (legacy; every caller before p23-R6) each
    pixel draws a Poisson seed count and a binomial thinning. With ``seed`` the draw is a
    *common-random-number* realisation: a fixed standard-normal field per (seed, layer,
    absolute pixel position), :func:`position_normal_field`, mapped through the local
    distribution. Swapping a film parameter that changes the density a little then changes
    the grain only through its local mean and variance, not by redrawing it.

    **The approximation (``seed`` path).** Binomial thinning of a Poisson count is
    exactly Poisson, so the developed-particle count is ``N ~ Poisson(lam)`` with
    ``lam = n p / s`` (``n`` particles per pixel, ``p`` developed fraction, ``s`` the
    saturation factor). A discrete count cannot be inverted continuously with a fixed
    uniform, so ``N`` is replaced by its second-order Cornish-Fisher expansion in the
    fixed normal ``z``: ``lam + sqrt(lam) z + (z**2 - v)/6``, floored at 0
    (``v`` is the field variance; 1 for white).
    The mean is ``lam`` and the variance ``lam + O(1/18)``, so the mean density is the
    H-D result and the Selwyn granularity matches the Poisson model (tests pin the
    D = 1 values to the legacy path within 2 %). The expansion is accurate for ``lam``
    above a few particles (n is 78-358 per pixel here); in the deep toe (``p`` ~ 1e-6)
    it is worse than Poisson but there both are a negligible density.
    """
    if pixel_size_um <= 0 or spec.particle_area_um2 <= 0:
        raise ValueError("pixel and particle sizes must be positive")
    if (rng is None) == (seed is None):
        raise ValueError("apply_grain needs exactly one of rng (legacy) or seed (CRN)")
    if rng is not None and spec.structure != "white":
        raise ValueError("grain structure other than 'white' needs the seed (CRN) path")
    maxima = np.max(stock.density_curves, axis=0) - np.min(stock.density_curves, axis=0)
    result = np.empty_like(density, dtype=np.float64)
    rows, cols = density.shape[:2]
    for channel in range(3):
        n_particles = pixel_size_um**2 / (spec.particle_area_um2 * spec.particle_scale[channel])
        probability = np.clip(density[..., channel] / maxima[channel], 1e-6, 1.0 - 1e-6)
        saturation = 1.0 - probability * spec.uniformity[channel] * (1.0 - 1e-6)
        if rng is not None:
            seeds = rng.poisson(n_particles / saturation)
            developed = rng.binomial(seeds, probability)
        else:
            assert seed is not None
            z, variance = _grain_field(seed, channel, rows, cols, spec, pixel_size_um)
            lam = n_particles * probability / saturation
            developed = np.maximum(lam + np.sqrt(lam) * z + (z * z - variance) / 6.0, 0.0)
        result[..., channel] = developed * (maxima[channel] / n_particles) * saturation
    return result


def reconstruct_spectral_density(density: np.ndarray, stock: FilmStock) -> np.ndarray:
    """Combine CMY layer density, dye spectra, and measured film-base density."""
    return np.einsum("...c,wc->...w", density, stock.channel_density) + stock.base_density


@dataclass(frozen=True)
class NegativePipeline:
    """Exposure -> developed negative, for one declared film format.

    There is no pitch argument and no default format. The pitch is derived per
    exposure from ``film_format`` and the exposure's own pixel size, so the same
    pipeline resamples one physical negative at any render resolution instead of
    shrinking the film as the render gets smaller (the p22 10 um bug).
    """

    stock: FilmStock
    film_format: FilmFormat
    halation: HalationSpec | None = HalationSpec()
    grain: GrainSpec | None = GrainSpec()
    seed: int = 0
    crop: CropPolicy = "exact"
    grain_mode: GrainMode = GrainMode.exact

    def __post_init__(self) -> None:
        GrainMode(self.grain_mode)
        if not isinstance(self.film_format, FilmFormat):
            raise TypeError(
                "NegativePipeline needs a declared FilmFormat "
                f"(celcam.optics.film_format), got {type(self.film_format).__name__}"
            )

    def pitch_um(self, exposure: np.ndarray) -> float:
        """Film micrometres per pixel of ``exposure`` under this format."""
        height, width = exposure.shape[:2]
        return self.film_format.pitch_um(width, height, self.crop)

    def develop_density(
        self, exposure: np.ndarray, *, timings: dict[str, float] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Halation, H-D curves and grain: ``(layer exposure, layer density)``."""
        exposure = np.asarray(exposure, dtype=np.float64)
        pixel_size_um = self.pitch_um(exposure)
        start = time.perf_counter()
        spatial = (
            apply_halation(exposure, pixel_size_um, self.halation)
            if self.halation is not None
            else exposure.copy()
        )
        density = develop_layers(spatial, self.stock)
        developed = time.perf_counter()
        if self.grain is not None and self.grain_mode != GrainMode.off:
            if self.grain_mode == GrainMode.fast:
                from celcam.film.fast_grain import apply_fast_grain

                density = apply_fast_grain(
                    density, self.stock, pixel_size_um, self.grain, seed=self.seed
                )
            else:
                density = apply_grain(
                    density, self.stock, pixel_size_um, self.grain, seed=self.seed
                )
        grained = time.perf_counter()
        if timings is not None:
            timings.update(negative_without_grain=developed - start, grain=grained - developed)
        return spatial, density

    def process_exposure(
        self, exposure: np.ndarray, *, timings: dict[str, float] | None = None
    ) -> NegativeImage:
        """Develop three linear layer exposures into a spectral negative."""
        spatial, density = self.develop_density(exposure, timings=timings)
        start = time.perf_counter()
        spectral = reconstruct_spectral_density(density, self.stock)
        if timings is not None:
            timings["negative_without_grain"] += time.perf_counter() - start
        return NegativeImage(
            layer_exposure=spatial,
            layer_density=density,
            spectral_density=spectral,
            wavelengths_nm=self.stock.wavelengths_nm,
        )

    def process_render(self, image: SpectralImage) -> NegativeImage:
        """Consume a render made with :meth:`FilmStock.bands`."""
        expected = tuple(f"film_{channel}" for channel in CHANNELS)
        if set(image.channels) != set(expected):
            raise ValueError(f"expected film channels {expected}, got {image.channels}")
        exposure = np.stack([image.channel(name) for name in expected], axis=-1)
        return self.process_exposure(exposure)
