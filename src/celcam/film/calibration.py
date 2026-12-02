"""Laboratory-aim timing for the pinned VISION3 500T to 2383 chain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from celcam.film.negative import NegativeImage, reconstruct_spectral_density
from celcam.film.print import PrinterLight, PrintPipeline
from celcam.film.scan import scan_spectral_density
from celcam.film.stock import FilmStock

LAD_VISUAL_DENSITY = 1.0
THORLABS_500T_2383_CMY_CC_REGRESSION = (0.0, 44.613539160437185, 56.764119641390934)


@dataclass(frozen=True)
class K75PNeutralProxyTiming:
    """Internal K75P-neutral proxy timing, not Status-A/APD conformance."""

    light: PrinterLight
    target_xyz: np.ndarray
    achieved_xyz: np.ndarray
    log_xyz_residual: np.ndarray
    iterations: int


@dataclass(frozen=True)
class ScalarVisualDensityTiming:
    """Scalar TH-KG3 timing to visual density, before any CMY correction."""

    light: PrinterLight
    target_visual_density: float
    achieved_visual_density: float
    achieved_xyz: np.ndarray
    clear_xyz: np.ndarray
    achieved_xy: np.ndarray
    clear_white_xy: np.ndarray
    chromaticity_residual_xy: np.ndarray
    iterations: int


@dataclass(frozen=True)
class ProfileNeutralInversion:
    """Profile coordinates which reconstruct its stored neutral negative patch."""

    layer_density: np.ndarray
    layer_log_exposure: np.ndarray
    reconstructed_spectral_density: np.ndarray
    finite_wavelength_count: int
    spectral_rms_density: float
    spectral_max_abs_density: float
    layer_log_exposure_spread: float
    spectral_fit_convention: str


def invert_profile_midscale_neutral(stock: FilmStock) -> ProfileNeutralInversion:
    """Invert a stock's stored midscale patch through its own dye and H-D data.

    The dye fit is an unweighted discrete least-squares problem over finite
    profile samples. It is deliberately not a wavelength integral: every row
    of the profile's sampled spectral-density datum contributes one residual.
    """
    finite = (
        np.isfinite(stock.midscale_neutral_density)
        & np.isfinite(stock.base_density)
        & np.all(np.isfinite(stock.channel_density), axis=1)
    )
    if int(np.count_nonzero(finite)) < 3:
        raise ValueError("neutral inversion needs at least three finite spectral samples")
    target = stock.midscale_neutral_density[finite] - stock.base_density[finite]
    layer_density = np.linalg.lstsq(stock.channel_density[finite], target, rcond=None)[0]

    curves = stock.density_curves - np.min(stock.density_curves, axis=0)
    layer_log_exposure = np.empty(3, dtype=np.float64)
    for channel in range(3):
        # The pinned curves contain negligible endpoint wiggles. Sorting the
        # density coordinate makes their inverse deterministic without changing
        # the production forward interpolation convention.
        order = np.argsort(curves[:, channel], kind="stable")
        density_axis = curves[order, channel]
        exposure_axis = stock.log_exposure[order]
        unique_density, unique_indices = np.unique(density_axis, return_index=True)
        if not (unique_density[0] <= layer_density[channel] <= unique_density[-1]):
            raise ValueError(f"neutral layer density {channel} lies outside its H-D curve")
        layer_log_exposure[channel] = np.interp(
            layer_density[channel], unique_density, exposure_axis[unique_indices]
        )

    reconstructed = reconstruct_spectral_density(layer_density[None, None, :], stock)[0, 0]
    residual = reconstructed[finite] - stock.midscale_neutral_density[finite]
    return ProfileNeutralInversion(
        layer_density=layer_density,
        layer_log_exposure=layer_log_exposure,
        reconstructed_spectral_density=reconstructed,
        finite_wavelength_count=int(np.count_nonzero(finite)),
        spectral_rms_density=float(np.sqrt(np.mean(residual**2))),
        spectral_max_abs_density=float(np.max(np.abs(residual))),
        layer_log_exposure_spread=float(np.ptp(layer_log_exposure)),
        spectral_fit_convention=(
            "unweighted discrete least squares over finite profile wavelength samples"
        ),
    )


def midscale_negative(stock: FilmStock) -> NegativeImage:
    """The profile's measured/fitted midscale-neutral spectral negative patch."""
    density = stock.midscale_neutral_density[None, None, :]
    return NegativeImage(
        layer_exposure=np.zeros((1, 1, 3)),
        layer_density=np.zeros((1, 1, 3)),
        spectral_density=density,
        wavelengths_nm=stock.wavelengths_nm,
    )


def fit_k75p_neutral_proxy_500t_2383(
    negative_stock: FilmStock,
    print_stock: FilmStock,
    *,
    tolerance: float = 1e-9,
    max_iterations: int = 12,
) -> K75PNeutralProxyTiming:
    """Fit exposure plus M/Y filtration to an internal K75P-neutral proxy.

    The target is one tenth of clear-film K75P XYZ: visual density 1.0 with the
    projector white chromaticity. Cyan is fixed to zero to remove the neutral-
    density degeneracy between three filters and scalar exposure. This is an
    auditable lab setup calculation, not automatic shot grading, Status-A/APD
    densitometry, or full Kodak LAD conformance.
    """
    if negative_stock.identifier != "kodak_vision3_500t":
        raise ValueError("K75P proxy is currently defined only for Kodak VISION3 500T")
    if print_stock.identifier != "kodak_2383":
        raise ValueError("K75P proxy is currently defined only for Kodak 2383")
    if tolerance <= 0.0 or max_iterations < 1:
        raise ValueError("K75P proxy fit needs positive tolerance and at least one iteration")

    negative = midscale_negative(negative_stock)
    wavelengths = print_stock.wavelengths_nm
    clear_xyz = scan_spectral_density(
        np.zeros((1, 1, wavelengths.size)), wavelengths, endpoint="k75p_projector"
    ).xyz[0, 0]
    target = clear_xyz * 10.0 ** (-LAD_VISUAL_DENSITY)
    # The committed celcam/Thorlabs regression is a deterministic seed.
    variables = np.array(
        [
            np.log(0.1),
            THORLABS_500T_2383_CMY_CC_REGRESSION[1],
            THORLABS_500T_2383_CMY_CC_REGRESSION[2],
        ]
    )

    def evaluate(value: np.ndarray) -> tuple[np.ndarray, np.ndarray, PrinterLight]:
        light = PrinterLight.th_kg3(
            wavelengths,
            float(np.exp(value[0])),
            cmy_cc=(0.0, float(value[1]), float(value[2])),
        )
        printed = PrintPipeline(print_stock, light).process(negative)
        xyz = scan_spectral_density(
            printed.spectral_density, wavelengths, endpoint="k75p_projector"
        ).xyz[0, 0]
        return np.log(xyz / target), xyz, light

    residual, achieved, light = evaluate(variables)
    for iteration in range(1, max_iterations + 1):
        if float(np.max(np.abs(residual))) <= tolerance:
            return K75PNeutralProxyTiming(light, target, achieved, residual, iteration - 1)
        jacobian = np.empty((3, 3))
        for column, step in enumerate((1e-4, 1e-3, 1e-3)):
            perturbed = variables.copy()
            perturbed[column] += step
            jacobian[:, column] = (evaluate(perturbed)[0] - residual) / step
        variables -= np.linalg.solve(jacobian, residual)
        if variables[1] < 0.0 or variables[2] < 0.0:
            raise RuntimeError("K75P proxy fit left the nonnegative printer-filter domain")
        residual, achieved, light = evaluate(variables)
    raise RuntimeError(
        f"K75P proxy fit did not converge in {max_iterations} iterations; "
        f"max log-XYZ residual={np.max(np.abs(residual)):.3g}"
    )


def fit_scalar_visual_density_500t_2383(
    negative_stock: FilmStock,
    print_stock: FilmStock,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 64,
) -> ScalarVisualDensityTiming:
    """Time unfiltered TH-KG3 to K75P Y density 1.0 using only a scalar.

    The stored profile-midscale spectral negative is fixed before this solve.
    Consequently camera exposure is not a fit variable and cannot compensate
    for printer timing. The returned xy residual exposes the color error that
    exists before the separate internal CMY/K75P-neutral proxy fit.
    """
    if negative_stock.identifier != "kodak_vision3_500t":
        raise ValueError("visual-density baseline needs Kodak VISION3 500T")
    if print_stock.identifier != "kodak_2383":
        raise ValueError("visual-density baseline needs Kodak 2383")
    if tolerance <= 0.0 or max_iterations < 1:
        raise ValueError("visual-density fit needs positive tolerance and iterations")

    negative = midscale_negative(negative_stock)
    wavelengths = print_stock.wavelengths_nm
    clear_xyz = scan_spectral_density(
        np.zeros((1, 1, wavelengths.size)), wavelengths, endpoint="k75p_projector"
    ).xyz[0, 0]
    target_y = clear_xyz[1] * 10.0 ** (-LAD_VISUAL_DENSITY)
    low, high = -12.0, 12.0
    achieved = clear_xyz.copy()
    light = PrinterLight.th_kg3(wavelengths, 1.0)
    for _iteration in range(1, max_iterations + 1):
        midpoint = (low + high) / 2.0
        light = PrinterLight.th_kg3(wavelengths, float(np.exp(midpoint)))
        printed = PrintPipeline(print_stock, light).process(negative)
        achieved = scan_spectral_density(
            printed.spectral_density, wavelengths, endpoint="k75p_projector"
        ).xyz[0, 0]
        log_y_residual = float(np.log(achieved[1] / target_y))
        if abs(log_y_residual) <= tolerance:
            break
        # More print exposure makes a denser positive and lowers projected Y.
        if log_y_residual > 0.0:
            low = midpoint
        else:
            high = midpoint
    else:
        raise RuntimeError("scalar visual-density fit did not converge")

    def xy(xyz: np.ndarray) -> np.ndarray:
        return xyz[:2] / np.sum(xyz)

    achieved_xy = xy(achieved)
    clear_xy = xy(clear_xyz)
    return ScalarVisualDensityTiming(
        light=light,
        target_visual_density=LAD_VISUAL_DENSITY,
        achieved_visual_density=float(-np.log10(achieved[1] / clear_xyz[1])),
        achieved_xyz=achieved,
        clear_xyz=clear_xyz,
        achieved_xy=achieved_xy,
        clear_white_xy=clear_xy,
        chromaticity_residual_xy=achieved_xy - clear_xy,
        iterations=_iteration,
    )
