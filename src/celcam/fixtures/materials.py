"""Phase 6 cel-carrier material calibration fixtures."""

from __future__ import annotations

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.materials import SpectralPaint, late_cel_era_carrier_prior
from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)


@fixture(
    name="f36_thin_cel_carrier",
    description="A 125 um CTA proxy avoids ray epsilon and matches analytic sheet transport",
    slow=True,
)
def thin_cel_carrier(ctx: FixtureContext) -> None:
    """Render a real-gauge carrier without volumetric path-length bias."""
    import mitsuba as mi

    carrier = late_cel_era_carrier_prior()
    bands = [
        BandSpec.flat("blue", 440.0, 460.0),
        BandSpec.flat("green", 540.0, 560.0),
        BandSpec.flat("red", 640.0, 660.0),
    ]
    spec = SceneSpec(
        name="late_cel_era_carrier",
        description="analytic thin CTA proxy under a unit spectral environment",
        film=FilmSpec(width=8, height=8, bands=bands),
        sensor=SensorSpec(type="orthographic", origin=[0.0, 0.0, 3.0]),
        sampler=SamplerSpec(sample_count=32768),
        integrator=IntegratorSpec(type="path", max_depth=8),
        objects={
            "carrier": {
                "type": "rectangle",
                "bsdf": carrier.bsdf_dict(),
            },
            "source": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f().translate([0.0, 0.0, -1.0]).scale(2.0),
                "emitter": {"type": "area", "radiance": {"type": "uniform", "value": 1.0}},
            },
        },
    )
    image = ctx.render(spec).image
    for band in bands:
        wavelengths = np.linspace(band.wavelengths[0], band.wavelengths[-1], 1001)
        _, transmission = carrier.normal_response(wavelengths)
        expected = float(np.trapezoid(transmission, wavelengths))
        measured = float(image.channel(band.name)[4, 4])
        ctx.log.check(
            f"{band.name}_analytic_sheet_transmission",
            measured,
            expected,
            tol=8e-3,
            note=(
                "32k-spp wavelength sampling; analytic thin sheet has no geometric "
                "path for RayEpsilon to shorten"
            ),
        )
    ctx.log.check_absolute(
        "real_gauge_is_preserved",
        carrier.thickness_m,
        125e-6,
        tol=0.0,
        note="physical thickness stays in metres even though it is not rendered as a volume",
    )


@fixture(
    name="f37_spectral_paint_override",
    description="Measured paint spectra bypass the provisional D65 RGB metamer",
    slow=True,
)
def spectral_paint_override(ctx: FixtureContext) -> None:
    """A synthetic measurement checks the override path, not a claimed palette."""
    paint = SpectralPaint(
        name="synthetic_measurement",
        wavelengths_nm=np.array([400.0, 500.0, 600.0, 700.0]),
        reflectance=np.array([0.05, 0.12, 0.45, 0.62]),
        transmittance=np.array([0.01, 0.01, 0.005, 0.0]),
        provenance="synthetic fixture with independently integrated values",
        uncertainty="exact fixture inputs; not a historical paint sample",
    )
    bands = [
        BandSpec.flat("blue", 440.0, 460.0),
        BandSpec.flat("green", 540.0, 560.0),
        BandSpec.flat("red", 640.0, 660.0),
    ]
    spec = SceneSpec(
        name="spectral_paint_override",
        description="measured spectral diffuse paint in a unit furnace",
        film=FilmSpec(width=8, height=8, bands=bands),
        sensor=SensorSpec(type="orthographic", origin=[0.0, 0.0, 3.0]),
        sampler=SamplerSpec(sample_count=32768),
        integrator=IntegratorSpec(type="path", max_depth=2),
        objects={
            "paint": {"type": "rectangle", "bsdf": paint.opaque_bsdf_dict()},
            "env": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}},
        },
    )
    image = ctx.render(spec).image
    for band in bands:
        wavelengths = np.linspace(band.wavelengths[0], band.wavelengths[-1], 1001)
        reflectance = np.interp(wavelengths, paint.wavelengths_nm, paint.reflectance)
        expected = float(np.trapezoid(reflectance, wavelengths))
        ctx.log.check(
            f"{band.name}_measured_reflectance",
            float(image.channel(band.name)[4, 4]),
            expected,
            tol=1e-2,
            note="32k-spp furnace render versus independent quadrature of supplied spectrum",
        )
