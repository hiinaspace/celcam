from __future__ import annotations

import numpy as np

from celcam.determinism import configure
from celcam.film import (
    THORLABS_500T_2383_CMY_CC_REGRESSION,
    NegativeImage,
    NegativePipeline,
    PrinterLight,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    fit_scalar_visual_density_500t_2383,
    load_kodak_2383,
    load_vision3_500t,
    midscale_negative,
    scan_spectral_density,
)
from celcam.film.illuminants import K75P_SPD, KG3_TRANSMITTANCE
from celcam.film.negative import develop_layers
from celcam.optics.film_format import LEGACY_10UM_PITCH


def _clear_negative(shape: tuple[int, int], wavelengths: np.ndarray) -> NegativeImage:
    density = np.zeros((*shape, wavelengths.size))
    return NegativeImage(
        layer_exposure=np.zeros((*shape, 3)),
        layer_density=np.zeros((*shape, 3)),
        spectral_density=density,
        wavelengths_nm=wavelengths,
    )


def test_kodak_2383_profile_is_complete_and_separately_identified() -> None:
    stock = load_kodak_2383()
    assert stock.identifier == "kodak_2383"
    assert stock.stage == "printing"
    assert stock.reference_illuminant == "TH-KG3"
    assert stock.viewing_illuminant == "K75P"
    assert stock.profile_version == "0.3.2"


def test_print_hd_curve_matches_spektrafilm_reference_points() -> None:
    stock = load_kodak_2383()
    density = develop_layers(np.array([[[0.01, 0.1, 10.0]]]), stock)
    # Pinned spektrafilm 0.3.2 production curves, with D-min removed as in
    # develop(). The 1e-10 log floor accounts for the final sub-nanodensity bit.
    expected = np.array([[[0.00084884, 0.00124152, 2.87883724]]])
    np.testing.assert_allclose(density, expected, rtol=0, atol=5e-9)


def test_printer_exposure_is_linear_before_print_development() -> None:
    stock = load_kodak_2383()
    negative = _clear_negative((2, 2), stock.wavelengths_nm)
    low = PrintPipeline(stock, PrinterLight.tungsten(stock.wavelengths_nm, 0.02))
    high = PrintPipeline(stock, PrinterLight.tungsten(stock.wavelengths_nm, 0.04))
    np.testing.assert_allclose(high.expose(negative), 2.0 * low.expose(negative), rtol=2e-15)


def test_th_kg3_is_filtered_and_cmy_controls_target_print_layers() -> None:
    stock = load_kodak_2383()
    wavelengths = stock.wavelengths_nm
    assert np.ptp(KG3_TRANSMITTANCE) > 0.5
    unfiltered = PrinterLight.tungsten(wavelengths, 1.0)
    filtered = PrinterLight.th_kg3(wavelengths, 1.0)
    assert np.max(np.abs(filtered.relative_spd - unfiltered.relative_spd)) > 0.1

    negative = _clear_negative((1, 1), wavelengths)
    base = PrintPipeline(stock, filtered).expose(negative)[0, 0]
    ratios = []
    for channel in range(3):
        values = [0.0, 0.0, 0.0]
        values[channel] = 50.0
        exposure = PrintPipeline(
            stock,
            PrinterLight.th_kg3(wavelengths, 1.0, cmy_cc=(values[0], values[1], values[2])),
        ).expose(negative)[0, 0]
        ratios.append(exposure / base)
    # C, M and Y respectively target the red-, green- and blue-sensitive layers.
    assert all(np.argmin(ratio) == channel for channel, ratio in enumerate(ratios))


def test_negative_density_spectrally_filters_print_exposure() -> None:
    stock = load_kodak_2383()
    clear = _clear_negative((1, 1), stock.wavelengths_nm)
    dense = NegativeImage(
        clear.layer_exposure,
        clear.layer_density,
        np.full_like(clear.spectral_density, 1.0),
        clear.wavelengths_nm,
    )
    pipeline = PrintPipeline(stock, PrinterLight.tungsten(stock.wavelengths_nm, 0.1))
    np.testing.assert_allclose(pipeline.expose(dense), 0.1 * pipeline.expose(clear), rtol=2e-15)


def test_printer_resamples_a_future_negative_grid_without_changing_clear_filter() -> None:
    stock = load_kodak_2383()
    wavelengths = np.arange(400.0, 761.0, 10.0)
    negative = _clear_negative((1, 1), wavelengths)
    pipeline = PrintPipeline(stock, PrinterLight.tungsten(stock.wavelengths_nm, 0.1))
    measured = pipeline.expose(negative)
    target = stock.wavelengths_nm[(stock.wavelengths_nm >= 400) & (stock.wavelengths_nm <= 760)]
    spd = pipeline.light.sampled_at(target)
    expected = stock.expose_spectrum(target, spd[None, None, :])
    np.testing.assert_allclose(measured, expected, rtol=2e-15)


def test_d65_scan_endpoint_maps_clear_film_to_linear_white() -> None:
    configure()
    wavelengths = load_kodak_2383().wavelengths_nm
    display = scan_spectral_density(np.zeros((1, 1, wavelengths.size)), wavelengths)
    np.testing.assert_allclose(display.linear_srgb, 1.0, atol=4e-4)
    np.testing.assert_allclose(display.srgb, 1.0, atol=2e-4)


def test_k75p_projection_is_named_and_adaptation_is_explicit() -> None:
    configure()
    wavelengths = load_kodak_2383().wavelengths_nm
    density = np.zeros((1, 1, wavelengths.size))
    raw = scan_spectral_density(density, wavelengths, endpoint="k75p_projector")
    adapted = scan_spectral_density(
        density,
        wavelengths,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    )
    assert raw.endpoint == adapted.endpoint == "k75p_projector"
    assert not raw.chromatically_adapted
    assert adapted.chromatically_adapted
    assert np.ptp(K75P_SPD) > 0.001
    assert np.max(np.abs(raw.linear_srgb - 1.0)) > 0.02
    np.testing.assert_allclose(adapted.linear_srgb, 1.0, atol=4e-4)


def test_k75p_proxy_fit_and_thorlabs_regression_are_separately_named() -> None:
    configure()
    negative_stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    assert timing.iterations <= 6
    np.testing.assert_allclose(timing.achieved_xyz, timing.target_xyz, rtol=1e-9)
    assert timing.light.cmy_cc[0] == 0.0
    assert all(value >= 0.0 for value in timing.light.cmy_cc)

    parity_light = PrinterLight.th_kg3(
        print_stock.wavelengths_nm,
        0.1,
        cmy_cc=THORLABS_500T_2383_CMY_CC_REGRESSION,
    )
    parity = PrintPipeline(print_stock, parity_light).process(midscale_negative(negative_stock))
    np.testing.assert_allclose(
        parity.layer_exposure[0, 0],
        [0.652752145478343, 0.686908985555671, 0.620327958952348],
        rtol=2e-8,
    )


def test_scalar_visual_density_fit_reports_pre_cmy_chromaticity() -> None:
    configure()
    negative_stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    timing = fit_scalar_visual_density_500t_2383(negative_stock, print_stock)
    assert timing.light.cmy_cc == (0.0, 0.0, 0.0)
    np.testing.assert_allclose(timing.achieved_visual_density, 1.0, atol=1e-10)
    assert np.linalg.norm(timing.chromaticity_residual_xy) > 1e-3


def test_spektrafilm_default_custom_filter_is_distinct_from_thorlabs() -> None:
    stock = load_kodak_2383()
    wavelengths = stock.wavelengths_nm
    settings = (0.0, 65.0, 55.0)
    custom = PrinterLight.spektrafilm_default_custom(wavelengths, 0.1, cmy_cc=settings)
    thorlabs = PrinterLight.th_kg3(wavelengths, 0.1, cmy_cc=settings)
    assert custom.name == "TH-KG3-spektrafilm-custom"
    assert custom.cmy_cc == settings
    assert np.max(np.abs(custom.relative_spd - thorlabs.relative_spd)) > 0.01


def test_negative_to_print_reverses_negative_scan_tone_order() -> None:
    configure()
    negative_stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    exposure = np.array([[[0.1, 0.1, 0.1], [10.0, 10.0, 10.0]]])
    negative = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(exposure)
    print_image = PrintPipeline(
        print_stock, PrinterLight.tungsten(print_stock.wavelengths_nm, exposure=0.1)
    ).process(negative)
    negative_rgb = scan_spectral_density(
        negative.spectral_density, negative.wavelengths_nm
    ).linear_srgb
    print_rgb = scan_spectral_density(
        print_image.spectral_density, print_image.wavelengths_nm
    ).linear_srgb
    assert np.mean(negative_rgb[0, 0]) > np.mean(negative_rgb[0, 1])
    assert np.mean(print_rgb[0, 0]) < np.mean(print_rgb[0, 1])
    assert not np.allclose(negative_rgb, print_rgb)
