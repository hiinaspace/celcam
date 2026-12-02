from __future__ import annotations

import numpy as np
import pytest

from celcam.film import (
    EXPOSURE_QUADRATURE,
    GrainSpec,
    HalationSpec,
    NegativePipeline,
    invert_profile_midscale_neutral,
    load_vision3_500t,
)
from celcam.film.negative import (
    ANTIHALATION_STATES,
    FRESNEL_NORMAL_INCIDENCE_RETURN,
    apply_grain,
    apply_halation,
    develop_layers,
    halation_spec_for_antihalation,
    reconstruct_spectral_density,
)
from celcam.imageio import SpectralImage
from celcam.optics.film_format import LEGACY_10UM_PITCH


def test_vision3_profile_is_complete_and_renderer_ready() -> None:
    stock = load_vision3_500t()
    assert stock.identifier == "kodak_vision3_500t"
    assert stock.profile_version == "0.3.2"
    assert stock.wavelengths_nm[[0, -1]].tolist() == [380.0, 780.0]
    assert [band.name for band in stock.bands()] == [
        "film_red",
        "film_green",
        "film_blue",
    ]
    assert all(band.area > 0 for band in stock.bands())
    assert stock.densitometer == "status_M"
    assert stock.log_sensitivity_density_over_min == 0.2


def test_profile_midscale_neutral_inversion_is_certified() -> None:
    stock = load_vision3_500t()
    result = invert_profile_midscale_neutral(stock)
    np.testing.assert_allclose(
        result.layer_log_exposure,
        [-0.26223646, -0.25655717, -0.24271281],
        rtol=0.0,
        atol=5e-8,
    )
    assert result.finite_wavelength_count == 76
    assert result.spectral_rms_density < 0.02
    assert result.spectral_max_abs_density < 0.03
    assert result.layer_log_exposure_spread < 0.03
    assert result.spectral_fit_convention.startswith("unweighted discrete least squares")


def test_phase13_equal_layer_target_does_not_reconstruct_profile_midscale() -> None:
    stock = load_vision3_500t()
    target = stock.midscale_neutral_density
    phase13 = NegativePipeline(
        stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(np.full((1, 1, 3), 10.0**0.5))
    finite = np.isfinite(target) & np.isfinite(phase13.spectral_density[0, 0])
    residual = phase13.spectral_density[0, 0, finite] - target[finite]
    assert float(np.sqrt(np.mean(residual**2))) > 0.3


def test_spectral_exposure_integral_has_no_hidden_normalization() -> None:
    stock = load_vision3_500t()
    assert EXPOSURE_QUADRATURE == "trapezoid_over_wavelength_nm"
    spectrum = np.ones((2, stock.wavelengths_nm.size))
    measured = stock.expose_spectrum(stock.wavelengths_nm, spectrum)
    expected = np.trapezoid(stock.sensitivity, stock.wavelengths_nm, axis=0)
    np.testing.assert_allclose(measured, np.broadcast_to(expected, (2, 3)), rtol=2e-15)
    np.testing.assert_allclose(
        stock.expose_spectrum(stock.wavelengths_nm, 2.0 * spectrum), 2.0 * measured
    )
    upstream_sample_sum = np.sum(stock.sensitivity, axis=0)
    # On the uniform 5 nm profile grid, celcam's wavelength integral and
    # spektrafilm's unweighted sample sum differ by the declared quadrature
    # convention (apart from half-weighted endpoints).
    expected_from_sum = 5.0 * (
        upstream_sample_sum - 0.5 * (stock.sensitivity[0] + stock.sensitivity[-1])
    )
    np.testing.assert_allclose(measured[0], expected_from_sum, rtol=2e-15)


def test_hd_curve_matches_spektrafilm_reference_points() -> None:
    stock = load_vision3_500t()
    exposure = np.array([[[0.01, 0.1, 10.0]]])
    density = develop_layers(exposure, stock)
    # Independent golden values generated with upstream spektrafilm 0.3.2 at
    # commit 3bb2c2d, using interpolate_exposure_to_density / fast_interp.
    expected = np.array([[[0.02678385139588535, 0.280114699604635, 1.3242061613385988]]])
    # The pipeline adds the same 1e-10 floor as upstream before log10; at these
    # exposures it changes the last 9 decimal places from the tabulated points.
    np.testing.assert_allclose(density, expected, rtol=0, atol=5e-10)


def test_spectral_density_is_dye_mixture_plus_base() -> None:
    stock = load_vision3_500t()
    density = np.array([[[0.2, 0.4, 0.6]]])
    result = reconstruct_spectral_density(density, stock)[0, 0]
    expected = stock.base_density + stock.channel_density @ density[0, 0]
    np.testing.assert_allclose(result, expected, equal_nan=True)


def test_pipeline_accepts_named_renderer_channels_in_any_order() -> None:
    stock = load_vision3_500t()
    data = np.full((3, 4, 3), [1.0, 2.0, 3.0], dtype=np.float32)
    image = SpectralImage(data, ("film_blue", "film_red", "film_green"))
    negative = NegativePipeline(
        stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_render(image)
    np.testing.assert_array_equal(negative.layer_exposure[0, 0], [2.0, 3.0, 1.0])


def test_grain_is_seeded_and_scales_with_physical_pixel_area() -> None:
    stock = load_vision3_500t()
    density = np.full((256, 256, 3), 0.8)
    spec = GrainSpec()
    fine_a = apply_grain(density, stock, 5.0, spec, np.random.default_rng(7))
    fine_b = apply_grain(density, stock, 5.0, spec, np.random.default_rng(7))
    coarse = apply_grain(density, stock, 20.0, spec, np.random.default_rng(8))
    np.testing.assert_array_equal(fine_a, fine_b)
    # Particle-count variance scales approximately as inverse pixel area, so a
    # 4x wider physical pixel should have about 1/4 the standard deviation.
    ratio = np.std(fine_a[..., 0]) / np.std(coarse[..., 0])
    assert 3.7 < ratio < 4.3
    assert abs(np.mean(fine_a[..., 0]) - 0.8) < 0.005


def test_halation_is_channel_dependent_and_precedes_hd_curve() -> None:
    stock = load_vision3_500t()
    exposure = np.full((65, 65, 3), 1e-3)
    exposure[32, 32, :] = 100.0
    plain = NegativePipeline(
        stock, LEGACY_10UM_PITCH, halation=None, grain=None
    ).process_exposure(exposure)
    halo = NegativePipeline(stock, LEGACY_10UM_PITCH, grain=None).process_exposure(exposure)
    # Five pixels (50 um) from the source, the strong-antihalation preset has a
    # red back-reflection term, a weaker green term, and no blue term.
    delta = halo.layer_density[32, 37] - plain.layer_density[32, 37]
    assert delta[0] > delta[1] > delta[2]
    assert delta[0] > 0.01


class TestAntihalationStates:
    """The named antihalation states: same 5219, remjet backing peeled off and
    nothing else changed. Strengths are read off the Fresnel bound, not a
    datasheet -- see docs/tasks/p22-04-antihalation-and-gel-plumbing.md."""

    ORDER = ("remjet", "half_suppressed", "none")

    def test_states_are_strictly_monotone_per_channel_and_fresnel_bounded(self) -> None:
        strengths = [ANTIHALATION_STATES[state] for state in self.ORDER]
        for channel in range(3):
            values = [s[channel] for s in strengths]
            assert values == sorted(values)
            assert values[0] < values[1] < values[2]
            assert all(v <= FRESNEL_NORMAL_INCIDENCE_RETURN for v in values)

    def test_fresnel_bound_is_the_measured_4_percent(self) -> None:
        # ((n-1)/(n+1))**2 at n=1.5: the Fresnel return off a base/air
        # interface at normal incidence.
        assert pytest.approx(0.04) == FRESNEL_NORMAL_INCIDENCE_RETURN

    def test_every_state_is_red_dominant(self) -> None:
        for state, (r, g, b) in ANTIHALATION_STATES.items():
            assert r > g >= b, state

    def test_default_halation_spec_is_already_the_remjet_state(self) -> None:
        assert HalationSpec().halation_strength == ANTIHALATION_STATES["remjet"]

    def test_changes_only_halation_strength(self) -> None:
        default = HalationSpec()
        other_fields = (
            "scatter_amount",
            "scatter_core_um",
            "scatter_tail_um",
            "scatter_tail_weight",
            "halation_sigma_um",
            "halation_bounces",
            "bounce_decay",
            "renormalize_halation",
        )
        for state in ANTIHALATION_STATES:
            spec = halation_spec_for_antihalation(state)
            assert spec.halation_strength == ANTIHALATION_STATES[state]
            for field in other_fields:
                assert getattr(spec, field) == getattr(default, field), (state, field)

    def test_a_custom_base_keeps_its_other_fields(self) -> None:
        base = HalationSpec(scatter_amount=0.5, halation_bounces=1)
        spec = halation_spec_for_antihalation("none", base=base)
        assert spec.scatter_amount == 0.5
        assert spec.halation_bounces == 1
        assert spec.halation_strength == ANTIHALATION_STATES["none"]

    def test_an_unknown_state_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="unknown antihalation state"):
            halation_spec_for_antihalation("bleach-bypass")

    def test_impulse_response_energy_beyond_r3px_matches_the_measured_table(self) -> None:
        """31.25 um/px (the p22 20 mm-diagonal, 512x384 pitch). A centred delta
        through ``apply_halation``, energy beyond radius 3 px as a percentage of
        total red-channel energy (red carries the largest back-reflection term
        in every state). Measured 0.452161 / 0.746249 / 1.176778 % with
        pixel-integrated (erf) kernels
        (0.431909 / 0.712825 / 1.124071 with the old point-sampled kernels; the +5%
        is the integrated kernel's extra 1/12 px^2 of variance, not a model change), confirmed
        stable (unchanged to 6 decimals) from a 129x129 to a 301x301 image, so
        this is converged and not a boundary-reflection artefact.
        """
        pixel_size_um = 31.25
        size = 129
        exposure = np.zeros((size, size, 3))
        exposure[size // 2, size // 2] = 1.0
        yy, xx = np.indices((size, size))
        radius = np.hypot(xx - size // 2, yy - size // 2)
        beyond = []
        for state in self.ORDER:
            red = apply_halation(
                exposure, pixel_size_um, halation_spec_for_antihalation(state)
            )[..., 0]
            beyond.append(float(red[radius > 3].sum() / red.sum() * 100.0))
        np.testing.assert_allclose(beyond, [0.452161, 0.746249, 1.176778], rtol=0.0, atol=5e-6)
        assert beyond[0] < beyond[1] < beyond[2]
