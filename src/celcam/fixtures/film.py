"""Phase 4 negative-stock integration fixtures."""

from __future__ import annotations

import numpy as np

from celcam.film import (
    THORLABS_500T_2383_CMY_CC_REGRESSION,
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
from celcam.film.illuminants import KG3_TRANSMITTANCE
from celcam.fixtures import FixtureContext, fixture
from celcam.optics.film_format import LEGACY_10UM_PITCH
from celcam.scene.spec import FilmSpec, IntegratorSpec, SamplerSpec, SceneSpec, SensorSpec


@fixture(
    name="f60_film_layer_exposure",
    description="Measured VISION3 sensitivities carry renderer energy into H-D development",
    slow=True,
)
def film_layer_exposure(ctx: FixtureContext) -> None:
    """A unit spectrum must render each layer's unnormalised response integral."""
    stock = load_vision3_500t()
    spec = SceneSpec(
        name="vision3_unit_spectrum",
        description="unit spectral environment through measured 5219 layer responses",
        film=FilmSpec(width=4, height=4, bands=stock.bands()),
        sensor=SensorSpec(fov=45.0, origin=[0.0, 0.0, 5.0]),
        sampler=SamplerSpec(sample_count=16384),
        integrator=IntegratorSpec(max_depth=2),
        objects={"env": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}}},
    )
    image = ctx.render(spec).image
    expected = np.trapezoid(stock.sensitivity, stock.wavelengths_nm, axis=0)
    for channel, target in zip(("red", "green", "blue"), expected, strict=True):
        measured = float(image.channel(f"film_{channel}")[2, 2])
        # Set by hero-wavelength Monte Carlo convergence at 16k spp. These broad,
        # overlapping sensitivities converge much faster than f21's narrow probe.
        ctx.log.check(
            f"{channel}_response_integral",
            measured,
            float(target),
            tol=1e-2,
            note="unit radiance times unnormalised measured sensitivity integral",
        )

    pipeline = NegativePipeline(stock, LEGACY_10UM_PITCH, halation=None, grain=None)
    negative = pipeline.process_render(image)
    brighter = pipeline.process_exposure(2.0 * negative.layer_exposure)
    for channel in range(3):
        ctx.log.check_absolute(
            f"channel_{channel}_density_rises_with_one_stop",
            float(
                brighter.layer_density[2, 2, channel] > negative.layer_density[2, 2, channel]
            ),
            1.0,
            tol=0.0,
            note="one-stop exposure change is coupled through the measured H-D curve",
        )


@fixture(
    name="f61_negative_print_chain",
    description="One spectral render remains radiometric through negative, 2383, and display",
    slow=True,
)
def negative_print_chain(ctx: FixtureContext) -> None:
    """Exposure reverses through the print while printer controls stay upstream."""
    negative_stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    spec = SceneSpec(
        name="negative_print_unit_scene",
        description="one fixed unit-spectrum scene feeding two camera exposures",
        film=FilmSpec(width=4, height=4, bands=negative_stock.bands()),
        sensor=SensorSpec(fov=45.0, origin=[0.0, 0.0, 5.0]),
        sampler=SamplerSpec(sample_count=4096),
        integrator=IntegratorSpec(max_depth=2),
        objects={"env": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}}},
    )
    rendered = ctx.render(spec).image
    raw = np.stack(
        [rendered.channel(f"film_{name}") for name in ("red", "green", "blue")], axis=-1
    )
    negative_pipeline = NegativePipeline(
        negative_stock, LEGACY_10UM_PITCH, halation=None, grain=None
    )
    low_negative = negative_pipeline.process_exposure(raw * 1e-3)
    high_negative = negative_pipeline.process_exposure(raw * 1e-2)
    printer = PrintPipeline(
        print_stock, PrinterLight.tungsten(print_stock.wavelengths_nm, exposure=0.1)
    )
    low_print = printer.process(low_negative)
    high_print = printer.process(high_negative)
    low_negative_rgb = scan_spectral_density(
        low_negative.spectral_density, low_negative.wavelengths_nm
    ).linear_srgb
    high_negative_rgb = scan_spectral_density(
        high_negative.spectral_density, high_negative.wavelengths_nm
    ).linear_srgb
    low_print_rgb = scan_spectral_density(
        low_print.spectral_density, low_print.wavelengths_nm
    ).linear_srgb
    high_print_rgb = scan_spectral_density(
        high_print.spectral_density, high_print.wavelengths_nm
    ).linear_srgb
    ctx.log.check_absolute(
        "negative_scan_gets_darker_with_camera_exposure",
        float(np.mean(high_negative_rgb) < np.mean(low_negative_rgb)),
        1.0,
        tol=0.0,
        note="more camera exposure makes the negative denser",
    )
    ctx.log.check_absolute(
        "print_restores_positive_tone_order",
        float(np.mean(high_print_rgb) > np.mean(low_print_rgb)),
        1.0,
        tol=0.0,
        note="denser negative gives less print exposure and therefore a brighter positive",
    )
    double_printer = PrintPipeline(
        print_stock, PrinterLight.tungsten(print_stock.wavelengths_nm, exposure=0.2)
    ).process(low_negative)
    ctx.log.check_absolute(
        "printer_exposure_changes_print_density",
        float(np.mean(double_printer.layer_density) > np.mean(low_print.layer_density)),
        1.0,
        tol=0.0,
        note="printer exposure acts before the 2383 characteristic curve",
    )
    cool_exposure = PrintPipeline(
        print_stock,
        PrinterLight.tungsten(print_stock.wavelengths_nm, exposure=0.1, temperature_k=5000),
    ).expose(low_negative)
    warm_ratio = low_print.layer_exposure[2, 2] / low_print.layer_exposure[2, 2, 1]
    cool_ratio = cool_exposure[2, 2] / cool_exposure[2, 2, 1]
    ctx.log.check_absolute(
        "printer_spd_changes_layer_balance",
        float(np.max(np.abs(warm_ratio - cool_ratio)) > 0.01),
        1.0,
        tol=0.0,
        note="printer color is spectral exposure, not a post-development RGB grade",
    )


@fixture(
    name="f62_print_timing_decomposition",
    description="500T to 2383 printer timing is decomposed from its internal K75P proxy",
)
def printer_timing_decomposition(ctx: FixtureContext) -> None:
    negative_stock = load_vision3_500t()
    print_stock = load_kodak_2383()
    wavelengths = print_stock.wavelengths_nm
    timing = fit_k75p_neutral_proxy_500t_2383(negative_stock, print_stock)
    scalar_timing = fit_scalar_visual_density_500t_2383(negative_stock, print_stock)
    max_residual = float(np.max(np.abs(timing.log_xyz_residual)))
    ctx.log.check_absolute(
        "internal_k75p_neutral_proxy_xyz",
        max_residual,
        0.0,
        tol=1e-9,
        note="internal proxy targets K75P clear-white XYZ; this is not Status-A/APD",
    )
    visual_density = -np.log10(timing.achieved_xyz[1] / (10.0 * timing.target_xyz[1]))
    ctx.log.check_absolute(
        "internal_k75p_proxy_visual_density",
        float(visual_density),
        1.0,
        tol=1e-10,
        note="K75P Y-density aim is scalar; full XYZ neutrality is an internal proxy",
    )
    ctx.log.check_absolute(
        "scalar_only_visual_density_before_cmy",
        scalar_timing.achieved_visual_density,
        1.0,
        tol=1e-10,
        note="only printer exposure is varied; CMY is fixed at zero",
    )
    scalar_xy_residual = float(np.linalg.norm(scalar_timing.chromaticity_residual_xy))
    ctx.log.check_absolute(
        "scalar_only_chromaticity_residual_is_reported",
        float(scalar_xy_residual > 1e-3),
        1.0,
        tol=0.0,
        note="nonzero K75P xy residual is observed before any CMY correction",
    )
    ctx.log.check_absolute(
        "th_kg3_is_not_unfiltered_tungsten",
        float(np.ptp(KG3_TRANSMITTANCE) > 0.5),
        1.0,
        tol=0.0,
        note="committed Schott KG3 spectrum attenuates long wavelengths",
    )

    density = np.zeros((1, 1, wavelengths.size))
    raw_k75p = scan_spectral_density(density, wavelengths, endpoint="k75p_projector")
    adapted_k75p = scan_spectral_density(
        density, wavelengths, endpoint="k75p_projector", chromatic_adaptation=True
    )
    d65 = scan_spectral_density(density, wavelengths, endpoint="d65_scan")
    ctx.log.check_absolute(
        "named_endpoints_are_distinct_before_adaptation",
        float(np.max(np.abs(raw_k75p.linear_srgb - d65.linear_srgb)) > 0.02),
        1.0,
        tol=0.0,
        note="K75P projector tint is not silently adapted into the D65 scan endpoint",
    )
    ctx.log.check_absolute(
        "explicit_bradford_adaptation_maps_clear_k75p_to_d65",
        float(np.max(np.abs(adapted_k75p.linear_srgb - 1.0))),
        0.0,
        tol=4e-4,
        note="residual is CIE table quadrature/float precision, matching clear D65",
    )

    regression_light = PrinterLight.th_kg3(
        wavelengths, 0.1, cmy_cc=THORLABS_500T_2383_CMY_CC_REGRESSION
    )
    regression = PrintPipeline(print_stock, regression_light).process(
        midscale_negative(negative_stock)
    )
    expected = np.array([0.652752145478343, 0.686908985555671, 0.620327958952348])
    regression_error = float(np.max(np.abs(regression.layer_exposure[0, 0] / expected - 1.0)))
    ctx.log.check_absolute(
        "thorlabs_filter_regression",
        regression_error,
        0.0,
        tol=2e-8,
        note="celcam regression for sampled Thorlabs filters; not upstream parity",
    )
    upstream_default_cc = (0.0, 65.0, 55.0)
    custom_light = PrinterLight.spektrafilm_default_custom(
        wavelengths, 0.1, cmy_cc=upstream_default_cc
    )
    custom = PrintPipeline(print_stock, custom_light).process(midscale_negative(negative_stock))
    thorlabs_same_settings = PrintPipeline(
        print_stock, PrinterLight.th_kg3(wavelengths, 0.1, cmy_cc=upstream_default_cc)
    ).process(midscale_negative(negative_stock))
    basis_difference = float(
        np.max(
            np.abs(
                custom.layer_exposure[0, 0] / thorlabs_same_settings.layer_exposure[0, 0] - 1.0
            )
        )
    )
    ctx.log.check_absolute(
        "spektrafilm_default_custom_basis_is_distinct",
        float(basis_difference > 0.01),
        1.0,
        tol=0.0,
        note="analytic upstream-default basis compared at identical CC and scalar settings",
    )
    ctx.log.check_absolute(
        "camera_exposure_is_not_a_printer_fit_variable",
        float(midscale_negative(negative_stock).layer_exposure[0, 0].sum()),
        0.0,
        tol=0.0,
        note="both timing solves consume the fixed stored spectral-negative patch",
    )
    ctx.metrics.update(
        {
            "internal_k75p_proxy_printer_exposure": timing.light.exposure,
            "internal_k75p_proxy_printer_cmy_cc": timing.light.cmy_cc,
            "internal_k75p_proxy_target_xyz": timing.target_xyz.tolist(),
            "internal_k75p_proxy_achieved_xyz": timing.achieved_xyz.tolist(),
            "internal_k75p_proxy_max_log_xyz_residual": max_residual,
            "internal_k75p_proxy_fit_iterations": timing.iterations,
            "scalar_visual_density_printer_exposure": scalar_timing.light.exposure,
            "scalar_visual_density_achieved": scalar_timing.achieved_visual_density,
            "scalar_visual_density_achieved_xy": scalar_timing.achieved_xy.tolist(),
            "scalar_visual_density_clear_white_xy": scalar_timing.clear_white_xy.tolist(),
            "scalar_visual_density_chromaticity_residual_xy": (
                scalar_timing.chromaticity_residual_xy.tolist()
            ),
            "kodak_2383_profile_densitometer_metadata": print_stock.densitometer,
            "kodak_2383_profile_density_over_min_metadata": (
                print_stock.log_sensitivity_density_over_min
            ),
            "status_a_apd_responsivity_tables_available": False,
            "status_a_apd_density_residuals_computed": False,
            "kodak_status_a_published_aim_not_measured_here": [1.09, 1.06, 1.03],
            "thorlabs_regression_layer_exposure": regression.layer_exposure[0, 0].tolist(),
            "spektrafilm_default_custom_filter_cc": upstream_default_cc,
            "spektrafilm_default_custom_layer_exposure_celcam_conventions": (
                custom.layer_exposure[0, 0].tolist()
            ),
            "thorlabs_same_settings_layer_exposure": (
                thorlabs_same_settings.layer_exposure[0, 0].tolist()
            ),
            "custom_vs_thorlabs_max_relative_layer_exposure_difference": basis_difference,
            "printer_fit_negative_input": "fixed profile midscale spectral density",
            "camera_exposure_fit_variable": False,
        }
    )
