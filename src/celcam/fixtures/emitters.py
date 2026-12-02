"""p1-05 blackbody emitters and a physically transmitted backlight fixture.

``f34_spectral_emitters`` keeps the source prediction independent: the expected
values come from :mod:`celcam.spectral.illuminants`, not from evaluating a
Mitsuba spectrum.  The direct-view scene is an area rectangle filling an
orthographic sensor, so its centre pixel sees the emitter radiance itself and
there is no fitted geometry or exposure scale.  The backlight check compares a
second render through the already-authored p1-02 Beer--Lambert slab against an
unobstructed render of the same source.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.scene.lighting import blackbody_backlight
from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)
from celcam.spectral.illuminants import (
    integrate_planck_band,
    wien_peak_nm,
)
from celcam.spectral.transmission import CARRIER_SIGMA_A, beer_lambert_transmittance
from celcam.units import LAMBDA_MAX_NM, LAMBDA_MIN_NM

_TEMPERATURES_K = (2856.0, 3200.0, 5000.0)
_VISIBLE_BANDS = (
    BandSpec.flat("blue", 400.0, 500.0),
    BandSpec.flat("green", 500.0, 600.0),
    BandSpec.flat("red", 600.0, 700.0),
)
_DIRECT_SPP = 65536


def _emitter_scene(
    name: str,
    temperature_k: float,
    bands: list[BandSpec],
    *,
    emitter_position_z: float = 0.0,
    wavelength_min_nm: float = LAMBDA_MIN_NM,
    wavelength_max_nm: float = LAMBDA_MAX_NM,
    slab_thickness_m: float | None = None,
    slab_sigma_a_per_m: float | None = None,
    spp: int = _DIRECT_SPP,
) -> SceneSpec:
    """Build a direct blackbody view, optionally with a null-BSDF slab."""
    import mitsuba as mi

    if (slab_thickness_m is None) != (slab_sigma_a_per_m is None):
        raise ValueError("slab thickness and sigma_a must be supplied together")

    objects: dict[str, Any] = {
        "backlight": blackbody_backlight(
            temperature_k,
            position_m=(0.0, 0.0, emitter_position_z),
            width_m=4.0,
            height_m=4.0,
            wavelength_min_nm=wavelength_min_nm,
            wavelength_max_nm=wavelength_max_nm,
        )
    }
    integrator_type = "path"
    if slab_thickness_m is not None and slab_sigma_a_per_m is not None:
        integrator_type = "volpath"
        objects["slab"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().scale([3.0, 3.0, slab_thickness_m / 2.0]),
            "bsdf": {"type": "null"},
            "interior": {
                "type": "homogeneous",
                # Keep this render spectrally flat, as f31 does: the independent
                # p1-02 prediction is then exactly the scalar Beer-Lambert law.
                "sigma_t": float(slab_sigma_a_per_m),
                "albedo": 0.0,
            },
        }
    return SceneSpec(
        name=name,
        description="direct blackbody area emitter, optionally viewed through p1-02 slab",
        film=FilmSpec(width=16, height=16, bands=bands),
        sensor=SensorSpec(type="orthographic", origin=[0.0, 0.0, 3.0], target=[0.0, 0.0, 0.0]),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type=integrator_type, max_depth=16),
        objects=objects,
    )


def _centre_values(ctx: FixtureContext, spec: SceneSpec) -> dict[str, float]:
    result = ctx.render(spec)
    ctx.save(result.image, spec.name)
    return {band: float(result.image.channel(band)[8, 8]) for band in spec.film.channel_names}


@fixture(
    name="f34_spectral_emitters",
    description="absolute Planck-law area emitters and a Beer-Lambert backlight",
    slow=True,
)
def spectral_emitters(ctx: FixtureContext) -> None:
    """Grade p1-05 without fitting a source or geometry multiplier."""
    # Direct area-emitter values: a centre ray sees the source radiance.  The
    # tolerance is set from a 65536-spp convergence run (the three 100nm bands
    # share a spectral sampler): observed worst relative noise was 2.7e-3;
    # 1e-2 leaves roughly 3x headroom and is still far below a scale error.
    # Reproduce the convergence measurement with
    # ``uv run python probes/spectral_emitters_convergence.py``: at 65536 spp,
    # four seeds gave a worst relative residual of 2.5724e-3.
    measured: dict[float, dict[str, float]] = {}
    for temperature_k in _TEMPERATURES_K:
        spec = _emitter_scene(
            f"f34_direct_{temperature_k:g}", temperature_k, list(_VISIBLE_BANDS)
        )
        values = _centre_values(ctx, spec)
        measured[temperature_k] = values
        for band in _VISIBLE_BANDS:
            expected = integrate_planck_band(
                temperature_k, band.wavelengths[0], band.wavelengths[-1]
            )
            ctx.log.check(
                f"planck_{temperature_k:g}K_{band.name}",
                values[band.name],
                expected,
                tol=1e-2,
                note=(
                    "direct area-emitter centre pixel; absolute Planck integral "
                    "in W m^-2 sr^-1 nm^-1, no fitted scale"
                ),
            )
            ctx.metrics[f"planck_{temperature_k:g}K_{band.name}"] = values[band.name]

    # Raising colour temperature must increase the blue/red ratio. This is an
    # ordering claim independent of absolute area or exposure calibration.
    ratios = {
        temperature_k: measured[temperature_k]["blue"] / measured[temperature_k]["red"]
        for temperature_k in _TEMPERATURES_K
    }
    ctx.log.check_absolute(
        "colour_temperature_blue_red_ratio_increases",
        float(not (ratios[2856.0] < ratios[3200.0] < ratios[5000.0])),
        0.0,
        tol=0.0,
        note=f"measured blue/red ratios={ratios}",
    )
    for temperature_k, ratio in ratios.items():
        ctx.metrics[f"blue_red_ratio_{temperature_k:g}K"] = ratio

    # A 500-700nm blackbody clamp, measured with a legal in-range 450-750nm
    # film band, proves truncation without constructing the invalid out-of-range
    # BandSpec example rejected by scene.spec.BandSpec.
    clamp_band = BandSpec.flat("clamped", 450.0, 750.0)
    clamp_min, clamp_max = 500.0, 700.0
    clamp_spec = _emitter_scene(
        "f34_blackbody_clamp",
        3200.0,
        [clamp_band],
        wavelength_min_nm=clamp_min,
        wavelength_max_nm=clamp_max,
    )
    clamp_value = _centre_values(ctx, clamp_spec)["clamped"]
    clamp_expected = integrate_planck_band(
        3200.0,
        clamp_band.wavelengths[0],
        clamp_band.wavelengths[-1],
        wavelength_min_nm=clamp_min,
        wavelength_max_nm=clamp_max,
    )
    ctx.log.check(
        "blackbody_configured_range_clamps_legal_film_band",
        clamp_value,
        clamp_expected,
        tol=1e-2,
        note="450-750nm BandSpec is legal; blackbody is explicitly clamped to 500-700nm",
    )
    ctx.metrics["clamp_450_750_render"] = clamp_value
    ctx.metrics["clamp_450_750_expected"] = clamp_expected

    # Wien is only observable when the peak lies inside the renderer's 360-830nm
    # range.  5000K gives a 579.6nm peak, while the two tungsten references have
    # peaks beyond the visible renderer range; record those as explicit context.
    peak_temperature = 5000.0
    band_centres = (
        np.array([band.wavelengths[0] + band.wavelengths[-1] for band in _VISIBLE_BANDS]) / 2.0
    )
    peak_band = float(
        band_centres[np.argmax([measured[peak_temperature][b.name] for b in _VISIBLE_BANDS])]
    )
    ctx.log.check_absolute(
        "wien_peak_5000K_band_resolution",
        abs(peak_band - wien_peak_nm(peak_temperature)),
        0.0,
        tol=50.0,
        note=f"peak band centre={peak_band:g}nm, Wien={wien_peak_nm(peak_temperature):g}nm",
    )
    ctx.metrics["wien_peak_5000K_nm"] = wien_peak_nm(peak_temperature)
    ctx.metrics["wien_peak_2856K_nm_outside_renderer"] = wien_peak_nm(2856.0)
    ctx.metrics["wien_peak_3200K_nm_outside_renderer"] = wien_peak_nm(3200.0)

    # Backlight ratio: same blackbody source and film band, once unobstructed and
    # once through the p1-02 carrier model.  sigma is evaluated at the band's
    # centre and held scalar in the scene, matching f31's volpath construction.
    backlight_band = BandSpec.flat("backlight", 500.0, 600.0)
    sigma = float(CARRIER_SIGMA_A(550.0))
    thickness = 0.3
    direct = _centre_values(
        ctx,
        _emitter_scene(
            "f34_backlight_direct", 3200.0, [backlight_band], emitter_position_z=-1.0
        ),
    )["backlight"]
    through = _centre_values(
        ctx,
        _emitter_scene(
            "f34_backlight_through_slab",
            3200.0,
            [backlight_band],
            emitter_position_z=-1.0,
            slab_thickness_m=thickness,
            slab_sigma_a_per_m=sigma,
        ),
    )["backlight"]
    ratio = through / direct
    predicted_ratio = float(beer_lambert_transmittance(sigma, thickness))
    ctx.log.check(
        "backlight_ratio_matches_p1_02_beer_lambert",
        ratio,
        predicted_ratio,
        tol=1e-2,
        note=f"through/direct={ratio:g}; T=exp(-{sigma:g}*{thickness:g}) from p1-02",
    )
    ctx.metrics.update(
        {
            "backlight_direct": direct,
            "backlight_through_slab": through,
            "backlight_ratio": ratio,
            "backlight_predicted_ratio": predicted_ratio,
        }
    )
