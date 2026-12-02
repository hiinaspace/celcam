"""Operational EI photometry and exposure-coordinate convention gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from celcam.calibration import (
    K_CD_LM_PER_W,
    effective_t_stop,
    kodak_ei500_f2_reference,
    trapezoid_to_uniform_sample_sum,
)
from celcam.film import load_vision3_500t
from celcam.fixtures import FixtureContext, fixture
from celcam.scene.spec import BandSpec, FilmSpec, SamplerSpec, SceneSpec, SensorSpec
from celcam.spectral.cie import cie_observer_and_illuminant
from celcam.spectral.illuminants import planck_radiance

IDEAL_STOP = Path(__file__).resolve().parents[3] / "data" / "lenses" / "ideal-stop.dat"
DGAUSS = Path(__file__).resolve().parents[3] / "data" / "lenses" / "dgauss.50mm.dat"


def _photometric_scene(*, lens_file: Path, spp: int, seed_name: str) -> SceneSpec:
    """A spatially uniform 18% flat reflector under normalized 3200 K light."""
    reference = kodak_ei500_f2_reference()
    wavelengths = np.arange(360.0, 831.0, 5.0)
    _, ybar, _, _ = cie_observer_and_illuminant(wavelengths)
    illuminant = np.asarray(planck_radiance(wavelengths, 3200.0), dtype=np.float64)
    illuminant *= reference.scene_illuminance_lux / float(
        np.trapezoid(K_CD_LM_PER_W * illuminant * ybar, wavelengths)
    )
    card_radiance = reference.card_reflectance * illuminant / np.pi
    photopic_response = K_CD_LM_PER_W * ybar
    spectrum = {
        "type": "irregular",
        "wavelengths": ", ".join(f"{x:g}" for x in wavelengths),
        "values": ", ".join(f"{x:.12g}" for x in card_radiance),
    }
    return SceneSpec(
        name=f"operational_ei_{seed_name}",
        description="flat 18% spectral card under 10 fc normalized 3200 K illumination",
        film=FilmSpec(
            width=1,
            height=1,
            bands=[
                BandSpec(
                    name="photopic_lux_s",
                    wavelengths=wavelengths.tolist(),
                    values=photopic_response.tolist(),
                )
            ],
        ),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 1.0],
            lens_file=str(lens_file),
            film_diagonal_mm=0.001,
            # The synthetic 2 mm stop at 4 mm distance has the exact f/2
            # pupil solid angle.  The D-Gauss uses its paraxial BFD default.
            film_distance_mm=4.0 if lens_file == IDEAL_STOP else None,
            aperture_diameter_mm=2.0 if lens_file == IDEAL_STOP else None,
            exposure_time=reference.shutter_time_s,
        ),
        sampler=SamplerSpec(sample_count=spp),
        objects={"environment": {"type": "constant", "radiance": spectrum}},
    )


@fixture(
    name="f76_operational_ei_photometry",
    description="Kodak EI-500 operating row, ideal card photometry, T-stop, and quadrature",
    slow=True,
)
def operational_ei_photometry(ctx: FixtureContext) -> None:
    reference = kodak_ei500_f2_reference()
    # A 2 mm pupil 4 mm from the film represents the f/2 paraxial solid angle.
    ideal = _photometric_scene(lens_file=IDEAL_STOP, spp=65536, seed_name="ideal")
    measured = float(ctx.render(ideal, seed=11).image.channel("photopic_lux_s")[0, 0])
    # The sensor samples a finite pupil and retains cos(theta)^4.  Integrating
    # that exact weight over a disk gives pi*R^2/(d^2+R^2), rather than the
    # paraxial pi*R^2/d^2.  At f/2 this is the explicit 16/17 convention below.
    finite_pupil_correction = 16.0 / 17.0
    sensor_expected = reference.ideal_film_exposure_lux_s * finite_pupil_correction
    ctx.log.check_absolute(
        "lossless_f2_lambertian_card_lux_seconds",
        measured,
        sensor_expected,
        tol=2.5e-5,
        note=(
            "exact disk integral includes the sensor's finite-pupil cos^4 weight; "
            "eight 65536-spp seeds measured max 1.801e-5 lux*s error; "
            "2.5e-5 retains 39% headroom"
        ),
    )

    # This is a direct center-field throughput measurement of the current
    # monochromatic-index prescription.  It does not assert an historical lens
    # T-stop, and it is not fed into the film-profile inversion.
    dgauss = _photometric_scene(lens_file=DGAUSS, spp=65536, seed_name="dgauss")
    real = float(ctx.render(dgauss, seed=11).image.channel("photopic_lux_s")[0, 0])
    ratio = real / reference.ideal_film_exposure_lux_s
    t_stop = effective_t_stop(reference.nominal_f_number, ratio)
    ctx.log.check_absolute(
        "modeled_dgauss_passive_throughput",
        float(0.0 < ratio <= 1.0),
        1.0,
        tol=0.0,
        note="center-field rendered exposure is bounded by the lossless f/2 reference",
    )

    stock = load_vision3_500t()
    trapezoid, sample_sum = trapezoid_to_uniform_sample_sum(stock.sensitivity, 5.0)
    direct = np.trapezoid(stock.sensitivity, stock.wavelengths_nm, axis=0)
    ctx.log.check_absolute(
        "trapezoid_identity",
        float(np.max(np.abs(trapezoid - direct))),
        0.0,
        tol=5e-14,
        note="explicit uniform-grid endpoint weights match numpy trapezoid",
    )
    ratios = trapezoid / sample_sum
    ctx.log.check_absolute(
        "five_nm_sum_is_not_trapezoid",
        float(np.all(np.abs(ratios - 1.0) > 1.0)),
        1.0,
        tol=0.0,
        note="a copied upstream coordinate without conversion is detectably wrong",
    )
    ctx.metrics.update(
        operational_reference=reference.as_dict(),
        renderer_finite_pupil_correction=finite_pupil_correction,
        renderer_analytic_film_exposure_lux_s=sensor_expected,
        rendered_ideal_film_exposure_lux_s=measured,
        modeled_dgauss_film_exposure_lux_s=real,
        modeled_dgauss_throughput_ratio_to_ideal_f2=ratio,
        modeled_dgauss_effective_t_stop=t_stop,
        quadrature_trapezoid_to_sample_sum_ratio=ratios.tolist(),
        profile_inversion_used=False,
        printer_timing_changed=False,
        uncertainties={
            "kodak_table_rounding_footcandles": "not published",
            "gray_card_spectral_reflectance": "isolated fixture assumes exactly flat 0.18",
            "lens_scope": "modeled center field only; prescription label supplies nominal f/2",
            "real_lens_t_stop": "not measured; fixture result applies only to current model",
        },
    )
