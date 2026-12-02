"""Independent operational exposure calculations.

These functions connect a lighting-table condition to photometric exposure at
the film plane.  They do not use the bundled film profile and therefore cannot
silently turn the Kodak operating recommendation into a fit of that profile's
relative log-exposure axis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# Exact conventional conversion used by NIST: 1 footcandle = 1 lumen/ft^2.
# https://www.nist.gov/pml/owm/si-units-illuminance-lux
LUX_PER_FOOTCANDLE = 10.763910416709722

# Maximum photopic luminous efficacy at 540 THz.  The SI definition fixes K_cd
# to 683 lm/W; the tabulated CIE V(lambda) used by the renderer approximates the
# corresponding spectral weighting on its 360--830 nm grid.
# https://www.bipm.org/en/publications/si-brochure
K_CD_LM_PER_W = 683.0


@dataclass(frozen=True)
class OperationalExposure:
    """Ideal Lambertian-card result for a cinematography lighting-table row."""

    scene_illuminance_fc: float
    scene_illuminance_lux: float
    shutter_time_s: float
    scene_illumination_time_lux_s: float
    card_reflectance: float
    card_luminance_cd_m2: float
    nominal_f_number: float
    ideal_film_illuminance_lux: float
    ideal_film_exposure_lux_s: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def kodak_ei500_f2_reference(card_reflectance: float = 0.18) -> OperationalExposure:
    """Evaluate Kodak's 10 fc, 24 fps, 180-degree, f/2 operating row.

    The film-plane result is the centered, infinity-conjugate, lossless-lens
    equation ``E_image = pi L / (4 N^2)``.  It is an upper-bound idealization,
    not an assertion that the modeled lens has T/2 transmission.
    """
    if not 0.0 <= card_reflectance <= 1.0:
        raise ValueError("card_reflectance must be in [0, 1]")
    illuminance_fc = 10.0
    illuminance_lux = illuminance_fc * LUX_PER_FOOTCANDLE
    shutter_s = 1.0 / 48.0
    f_number = 2.0
    luminance = card_reflectance * illuminance_lux / np.pi
    film_illuminance = np.pi * luminance / (4.0 * f_number**2)
    return OperationalExposure(
        scene_illuminance_fc=illuminance_fc,
        scene_illuminance_lux=illuminance_lux,
        shutter_time_s=shutter_s,
        scene_illumination_time_lux_s=illuminance_lux * shutter_s,
        card_reflectance=card_reflectance,
        card_luminance_cd_m2=float(luminance),
        nominal_f_number=f_number,
        ideal_film_illuminance_lux=float(film_illuminance),
        ideal_film_exposure_lux_s=float(film_illuminance * shutter_s),
    )


def effective_t_stop(nominal_f_number: float, throughput_ratio_to_ideal: float) -> float:
    """Equivalent center-field T-stop from a measured ideal/real exposure ratio."""
    if nominal_f_number <= 0.0 or not 0.0 < throughput_ratio_to_ideal <= 1.0:
        raise ValueError("need N > 0 and a passive throughput ratio in (0, 1]")
    return nominal_f_number / np.sqrt(throughput_ratio_to_ideal)


def trapezoid_to_uniform_sample_sum(
    samples: np.ndarray, spacing_nm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return celcam trapezoid and pinned-upstream bare-sum coordinates.

    This helper is deliberately explicit about the endpoint half-weights.  A
    broad flat response differs by slightly less than ``spacing_nm``; claiming
    an exact factor of five would conceal that endpoint convention.
    """
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim < 1 or values.shape[0] < 2 or spacing_nm <= 0.0:
        raise ValueError("samples need at least two rows and positive spacing_nm")
    trapezoid = spacing_nm * (np.sum(values, axis=0) - 0.5 * (values[0] + values[-1]))
    return trapezoid, np.sum(values, axis=0)
