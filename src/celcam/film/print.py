"""Optical printing from a developed negative onto print stock."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from math import erf

import numpy as np

from celcam.film.illuminants import (
    KG3_TRANSMITTANCE,
    THORLABS_CMY_TRANSMITTANCE,
    sampled,
)
from celcam.film.negative import (
    HalationSpec,
    NegativeImage,
    apply_halation,
    develop_layers,
    film_stage_mtf,
    reconstruct_spectral_density,
)
from celcam.film.stock import FilmStock
from celcam.spectral.illuminants import planck_radiance
from celcam.spectral.quadrature import integrate_against

#: Print-stock MTF options. ``none`` (default) applies nothing, bit-for-bit the old print
#: stage. ``kodak_2383_datasheet`` applies the per-layer kernel fitted
#: (``probes/fit_2383_mtf.py``) to the digitised page-5 MTF plot of the Kodak 2383
#: datasheet (``data/kodak_2383_mtf_digitized.json``) to the print exposure before print
#: development.
PRINT_MTF_OPTIONS = ("none", "kodak_2383_datasheet")

#: The geometry between negative and print. ``contact_1to1``: the print is exposed in
#: contact with the negative at unit magnification, so the print's film-plane pitch equals
#: the negative's (``NegativePipeline.pitch_um``). An optical (projection) printer would
#: add its own lens MTF and a magnification; neither is modelled. Declared, not derived.
PRINT_PATHS = ("contact_1to1",)


def print_mtf_spec(option: str) -> HalationSpec | None:
    """The print-stage kernel as a halation-free ``HalationSpec`` (None for ``none``).

    Reuses the emulsion-scatter machinery (``scatter_amount`` 1, narrow ``core`` plus wide
    ``tail`` Gaussian) with ``halation_strength`` zero: 2383 is a print stock whose MTF
    page records no back-reflection term.
    """
    if option == "none":
        return None
    if option != "kodak_2383_datasheet":
        raise ValueError(f"unknown print_mtf {option!r}; expected one of {PRINT_MTF_OPTIONS}")
    fit = json.loads(files("celcam").joinpath("data/kodak_2383_mtf_fit.json").read_text())
    layers = fit["fit"]

    def triple(key: str) -> tuple[float, float, float]:
        r, g, b = (float(layers[c][key]) for c in "RGB")
        return (r, g, b)

    return HalationSpec(
        scatter_amount=1.0,
        scatter_core_um=triple("core_um"),
        scatter_tail_um=triple("tail_um"),
        scatter_tail_weight=triple("tail_weight"),
        halation_strength=(0.0, 0.0, 0.0),
    )


def print_stage_mtf(
    option: str, channel: int, freq_cyc_per_mm: np.ndarray | float
) -> np.ndarray:
    """Analytic continuous-space MTF of the print stage for one layer (1 for ``none``)."""
    spec = print_mtf_spec(option)
    if spec is None:
        return np.ones_like(np.asarray(freq_cyc_per_mm, dtype=np.float64))
    return film_stage_mtf(spec, channel, freq_cyc_per_mm, include_halation=False)


def apply_print_mtf(exposure: np.ndarray, pitch_um: float, option: str) -> np.ndarray:
    """Blur linear print-layer exposure by the print stock's MTF kernel (before development)."""
    spec = print_mtf_spec(option)
    if spec is None:
        return exposure
    return apply_halation(exposure, pitch_um, spec)


@dataclass(frozen=True)
class PrinterLight:
    """A sampled printer SPD and its explicit exposure multiplier.

    ``relative_spd`` carries spectral shape. ``exposure`` carries the combined
    lamp intensity, printer geometry, and printing time. Keeping them separate
    makes an exposure change auditable while allowing measured SPDs later.
    """

    wavelengths_nm: np.ndarray
    relative_spd: np.ndarray
    exposure: float
    name: str = "custom"
    cmy_cc: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if (
            self.wavelengths_nm.ndim != 1
            or self.relative_spd.shape != self.wavelengths_nm.shape
        ):
            raise ValueError("printer wavelength and SPD arrays must be matching vectors")
        if np.any(np.diff(self.wavelengths_nm) <= 0):
            raise ValueError("printer wavelengths must be strictly increasing")
        if np.any(self.relative_spd < 0) or not np.all(np.isfinite(self.relative_spd)):
            raise ValueError("printer SPD must be finite and nonnegative")
        if not np.isfinite(self.exposure) or self.exposure <= 0:
            raise ValueError("printer exposure must be finite and positive")
        if len(self.cmy_cc) != 3 or any(
            not np.isfinite(value) or value < 0.0 for value in self.cmy_cc
        ):
            raise ValueError(
                "printer CMY filtration must contain three finite nonnegative CC values"
            )

    @classmethod
    def tungsten(
        cls, wavelengths_nm: np.ndarray, exposure: float, temperature_k: float = 3400.0
    ) -> PrinterLight:
        """A normalized tungsten shape; exposure retains the otherwise lost scale."""
        wavelengths_nm = np.asarray(wavelengths_nm, dtype=np.float64)
        spd = np.asarray(planck_radiance(wavelengths_nm, temperature_k), dtype=np.float64)
        spd /= np.trapezoid(spd, wavelengths_nm) / np.ptp(wavelengths_nm)
        return cls(wavelengths_nm, spd, exposure, f"BB{temperature_k:g}")

    @classmethod
    def th_kg3(
        cls,
        wavelengths_nm: np.ndarray,
        exposure: float,
        *,
        cmy_cc: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> PrinterLight:
        """TH-KG3 printer spectrum plus sampled Thorlabs CMY filters.

        CC values follow the Kodak density convention: 100 CC selects 0.1
        transmittance at the blocking plateau of that filter. The three filters
        are applied spectrally before print-film exposure, never in output RGB.
        """
        wavelengths_nm = np.asarray(wavelengths_nm, dtype=np.float64)
        spd = np.asarray(planck_radiance(wavelengths_nm, 3400.0), dtype=np.float64)
        spd *= sampled(KG3_TRANSMITTANCE, wavelengths_nm)
        pure = np.stack(
            [
                sampled(THORLABS_CMY_TRANSMITTANCE[:, index], wavelengths_nm)
                for index in range(3)
            ],
            axis=-1,
        )
        selected = 10.0 ** (-np.asarray(cmy_cc, dtype=np.float64) / 100.0)
        spd *= np.prod(1.0 - (1.0 - pure) * (1.0 - selected), axis=-1)
        spd /= np.trapezoid(spd, wavelengths_nm) / np.ptp(wavelengths_nm)
        return cls(wavelengths_nm, spd, exposure, "TH-KG3", cmy_cc)

    @classmethod
    def spektrafilm_default_custom(
        cls,
        wavelengths_nm: np.ndarray,
        exposure: float,
        *,
        cmy_cc: tuple[float, float, float] = (0.0, 65.0, 55.0),
    ) -> PrinterLight:
        """Pinned spektrafilm's default analytic custom-dichroic model.

        This reproduces the filter *basis* and default CC settings in pinned
        spektrafilm ``color_filters.py``. It is a diagnostic model comparison,
        not full upstream pipeline parity: celcam retains its own wavelength
        quadrature and printer-exposure conventions.
        """
        wavelengths_nm = np.asarray(wavelengths_nm, dtype=np.float64)
        edges = (516.0, 500.0, 610.0, 607.0)
        transitions = (12.0, 8.0, 8.0, 8.0)
        pure = np.zeros((wavelengths_nm.size, 3), dtype=np.float64)
        pure[:, 2] = np.asarray(
            [erf((wavelength - edges[0]) / transitions[0]) for wavelength in wavelengths_nm]
        )
        below = wavelengths_nm <= 550.0
        pure[below, 1] = -np.asarray(
            [
                erf((wavelength - edges[1]) / transitions[1])
                for wavelength in wavelengths_nm[below]
            ]
        )
        pure[~below, 1] = np.asarray(
            [
                erf((wavelength - edges[2]) / transitions[2])
                for wavelength in wavelengths_nm[~below]
            ]
        )
        pure[:, 0] = -np.asarray(
            [erf((wavelength - edges[3]) / transitions[3]) for wavelength in wavelengths_nm]
        )
        pure = pure / 2.0 + 0.5

        spd = np.asarray(planck_radiance(wavelengths_nm, 3400.0), dtype=np.float64)
        spd *= sampled(KG3_TRANSMITTANCE, wavelengths_nm)
        selected = 10.0 ** (-np.asarray(cmy_cc, dtype=np.float64) / 100.0)
        spd *= np.prod(1.0 - (1.0 - pure) * (1.0 - selected), axis=-1)
        spd /= np.trapezoid(spd, wavelengths_nm) / np.ptp(wavelengths_nm)
        return cls(wavelengths_nm, spd, exposure, "TH-KG3-spektrafilm-custom", cmy_cc)

    def sampled_at(self, wavelengths_nm: np.ndarray) -> np.ndarray:
        return self.exposure * np.interp(
            wavelengths_nm,
            self.wavelengths_nm,
            self.relative_spd,
            left=0.0,
            right=0.0,
        )


@dataclass(frozen=True)
class PrintImage:
    layer_exposure: np.ndarray
    layer_density: np.ndarray
    spectral_density: np.ndarray
    wavelengths_nm: np.ndarray

    @property
    def transmittance(self) -> np.ndarray:
        return 10.0 ** (-self.spectral_density)


@dataclass(frozen=True)
class PrintPipeline:
    stock: FilmStock
    light: PrinterLight
    print_mtf: str = "none"
    print_path: str = "contact_1to1"

    def __post_init__(self) -> None:
        if self.stock.stage != "printing":
            raise ValueError(f"print pipeline needs printing stock, got {self.stock.stage!r}")
        if self.print_mtf not in PRINT_MTF_OPTIONS:
            raise ValueError(
                f"unknown print_mtf {self.print_mtf!r}; expected one of {PRINT_MTF_OPTIONS}"
            )
        if self.print_path not in PRINT_PATHS:
            raise ValueError(
                f"unknown print_path {self.print_path!r}; expected one of {PRINT_PATHS}"
            )

    def expose(self, negative: NegativeImage) -> np.ndarray:
        """Integrate printer light transmitted by the negative into print layers."""
        wavelengths = self.stock.wavelengths_nm
        negative_t = negative.transmittance
        if np.array_equal(negative.wavelengths_nm, wavelengths):
            # Both bundled stocks use the same 81-sample grid. This is the hot
            # production path and stays fully vectorized at image resolution.
            leading_axes = tuple(range(negative_t.ndim - 1))
            valid = np.all(np.isfinite(negative_t), axis=leading_axes)
            # Fancy indexing always copies, another 127 MiB at production size.
            # Both bundled stocks are finite across the whole grid, so the common
            # case is a copy of everything in order to select everything.
            all_valid = bool(np.all(valid))
            transmission = negative_t if all_valid else negative_t[..., valid]
            integration_wavelengths = wavelengths if all_valid else wavelengths[valid]
        else:
            # Profile conversion is an authoring-time boundary, not the normal
            # per-frame path. Interpolate arbitrary future stock grids while
            # retaining only the wavelength interval actually measured by both.
            source_valid = np.all(
                np.isfinite(negative_t), axis=tuple(range(negative_t.ndim - 1))
            )
            if np.count_nonzero(source_valid) < 2:
                raise ValueError("negative needs at least two jointly valid spectral samples")
            integration_valid = (wavelengths >= negative.wavelengths_nm[source_valid][0]) & (
                wavelengths <= negative.wavelengths_nm[source_valid][-1]
            )
            integration_wavelengths = wavelengths[integration_valid]
            if integration_wavelengths.size < 2:
                raise ValueError("negative and print stock wavelength ranges do not overlap")
            flat = negative_t[..., source_valid].reshape(-1, np.count_nonzero(source_valid))
            transmission = np.stack(
                [
                    np.interp(
                        integration_wavelengths,
                        negative.wavelengths_nm[source_valid],
                        spectrum,
                    )
                    for spectrum in flat
                ]
            ).reshape(*negative_t.shape[:-1], integration_wavelengths.size)
        if integration_wavelengths.size < 2:
            raise ValueError("negative needs at least two jointly valid spectral samples")
        # The printer SPD folds into the sensitivity kernel rather than scaling the
        # transmittance field: the field is (..., N) and costs a 127 MiB temporary
        # at 512x384x81, the kernel is 81x3.
        return integrate_against(
            transmission,
            self.stock.exposure_kernel(
                integration_wavelengths, self.light.sampled_at(integration_wavelengths)
            ),
        )

    def process(self, negative: NegativeImage, pitch_um: float | None = None) -> PrintImage:
        """Expose, apply the declared print MTF, develop.

        ``pitch_um`` is the *negative's* film-plane pitch; under ``contact_1to1`` it is the
        print's too. It is required (and only used) when ``print_mtf`` is not ``none``.
        """
        exposure = self.expose(negative)
        if self.print_mtf != "none":
            if pitch_um is None:
                raise ValueError("print_mtf needs the film-plane pitch_um of the print")
            exposure = apply_print_mtf(exposure, pitch_um, self.print_mtf)
        density = develop_layers(exposure, self.stock)
        return PrintImage(
            layer_exposure=exposure,
            layer_density=density,
            spectral_density=reconstruct_spectral_density(density, self.stock),
            wavelengths_nm=self.stock.wavelengths_nm,
        )
