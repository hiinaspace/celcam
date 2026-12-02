"""Physical diffusion-sheet fixture (p1-06).

This fixture intentionally grades limits and directions rather than a golden
image.  The closed-form anchors are Fresnel at the smooth limit and
Beer--Lambert when scattering is disabled.  Roughness/transport spread is
reported as a weighted image second moment; it is a directional physical check,
not a claim that a rough slab has a simple analytic profile.
"""

from __future__ import annotations

import itertools
from typing import Literal, cast

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.optics.fresnel import normal_incidence_reflectance
from celcam.scene.diffusion import diffusion_sheet_scene
from celcam.scene.spec import BandSpec

_BAND = BandSpec.flat("flat", 400.0, 700.0)
_BAND_AREA = _BAND.area
_ETA = 1.5


def _profile_spread(image: np.ndarray) -> tuple[float, float]:
    """Return (total, radial second moment) in pixel coordinates."""
    data = np.asarray(image, dtype=np.float64)
    if data.ndim == 3:
        data = data.mean(axis=2)
    weights = np.maximum(data, 0.0)
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        raise AssertionError("diffusion profile has no finite positive energy")
    yy, xx = np.indices(weights.shape, dtype=np.float64)
    cx = float((weights * xx).sum() / total)
    cy = float((weights * yy).sum() / total)
    variance = float((weights * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / total)
    return total, variance


def _render_profile(
    ctx: FixtureContext,
    name: str,
    *,
    alpha: float = 0.3,
    thickness_m: float = 0.02,
    sigma_a_per_m: float = 0.0,
    sigma_s_per_m: float = 0.0,
    sheet_z: float = 0.0,
    source_z: float = -1.0,
    source_half_size: float = 0.05,
    source_radiance: float = 1.0,
    environment_radiance: float = 0.0,
    interface: str = "roughdielectric",
    sensor_origin: list[float] | None = None,
    fov: float = 20.0,
    spp: int = 512,
    width: int = 48,
):
    spec = diffusion_sheet_scene(
        name,
        [_BAND],
        width=width,
        height=width,
        interface=cast(Literal["roughdielectric", "null"], interface),
        alpha=alpha,
        thickness_m=thickness_m,
        sigma_a_per_m=sigma_a_per_m,
        sigma_s_per_m=sigma_s_per_m,
        sheet_z=sheet_z,
        source_z=source_z,
        source_half_size=source_half_size,
        source_radiance=source_radiance,
        environment_radiance=environment_radiance,
        sensor_origin=sensor_origin,
        fov=fov,
        spp=spp,
    )
    result = ctx.render(spec)
    return result, _profile_spread(result.image.data)


@fixture(
    name="f35_diffusion",
    description="rough interface and isotropic slab limits, energy, and physical spread",
    slow=True,
)
def diffusion(ctx: FixtureContext) -> None:
    """Grade the physical diffusion mechanism without a post-process golden."""
    import mitsuba as mi

    # --- Smooth-interface anchor -----------------------------------------
    # alpha=1e-3 is the smallest non-zero Beckmann slope used in the render
    # sweep.  Render the actual roughdielectric sheet at near-normal incidence,
    # and divide by an otherwise identical null-interface render.  The ratio
    # removes the area-source geometry and tests the two-interface slab
    # transmission against the exact incoherent Fresnel prediction.
    smooth_alpha = 1e-3
    ours = normal_incidence_reflectance(_ETA)
    theirs = float(
        np.asarray(
            mi.fresnel(mi.Float(np.array([1.0])), _ETA)[0],  # ty: ignore[invalid-argument-type]
            dtype=np.float64,
        )[0]
    )
    _, smooth_base = _render_profile(
        ctx,
        "f35_smooth_base",
        interface="null",
        alpha=0.0,
        source_half_size=0.2,
        fov=2.0,
        spp=4096,
        width=32,
    )
    _, smooth_rough = _render_profile(
        ctx,
        "f35_smooth_roughdielectric",
        interface="roughdielectric",
        alpha=smooth_alpha,
        source_half_size=0.2,
        fov=2.0,
        spp=4096,
        width=32,
    )
    smooth_transmission = smooth_rough[0] / smooth_base[0]
    predicted_slab_transmission = (1.0 - ours) / (1.0 + ours)
    ctx.log.check(
        "smooth_limit_rendered_two_interface_transmission",
        smooth_transmission,
        predicted_slab_transmission,
        tol=5e-4,
        note=(
            f"rendered roughdielectric alpha={smooth_alpha:g} / null-interface "
            "baseline at 2° FOV; predicted lossless slab T=(1-R)/(1+R); "
            "alpha/spp convergence is recorded by probes/diffusion_convergence.py"
        ),
    )
    ctx.log.check_absolute(
        "smooth_limit_fresnel_reference",
        abs(ours - theirs),
        0.0,
        tol=1e-6,
        note="f10 analytic Fresnel and Mitsuba reference agree independently",
    )
    ctx.metrics["smooth_alpha"] = smooth_alpha
    ctx.metrics["smooth_fresnel_reflectance"] = ours
    ctx.metrics["smooth_rendered_transmission"] = smooth_transmission
    ctx.metrics["smooth_predicted_slab_transmission"] = predicted_slab_transmission

    # A uniform furnace gives a direct whole-frame energy check.  It does not
    # assume a particular rough-slab angular profile: R + T = 1 is the claim.
    for alpha in (0.01, 0.05, 0.15):
        for degrees in (0.0, 30.0):
            theta = np.radians(degrees)
            origin = [float(4.0 * np.sin(theta)), 0.0, float(4.0 * np.cos(theta))]
            spec_result, _ = _render_profile(
                ctx,
                f"f35_energy_a{alpha:g}_{degrees:g}",
                alpha=alpha,
                source_radiance=0.0,
                environment_radiance=1.0,
                sensor_origin=origin,
                spp=2048,
                width=16,
            )
            value = float(spec_result.image.data.mean() / _BAND_AREA)
            ctx.log.check(
                f"energy_fraction_a{alpha:g}_{degrees:g}deg",
                value,
                1.0,
                tol=3e-2,
                note=(
                    "uniform furnace: reflected + transmitted radiance must conserve "
                    "energy at three Beckmann slopes and two incidence angles; "
                    "the 3e-2 bound is >5x the measured 5.7e-3 512-4096-spp "
                    "residual in probes/diffusion_convergence.py"
                ),
            )
            ctx.metrics[f"energy_fraction_a{alpha:g}_{degrees:g}"] = value

    # --- Beer--Lambert absorption-only limit -----------------------------
    # The same source and null interface are rendered with and without a
    # homogeneous medium.  Their ratio removes source geometry and leaves the
    # exact normal path transmittance exp(-sigma_a*d).
    _, base = _render_profile(
        ctx,
        "f35_absorption_base",
        interface="null",
        thickness_m=0.2,
        sigma_a_per_m=0.0,
        source_half_size=0.1,
        spp=2048,
        width=32,
    )
    _, absorbed = _render_profile(
        ctx,
        "f35_absorption_only",
        interface="null",
        thickness_m=0.2,
        sigma_a_per_m=1.0,
        source_half_size=0.1,
        spp=4096,
        width=32,
    )
    measured_transmittance = absorbed[0] / base[0]
    predicted_transmittance = float(np.exp(-1.0 * 0.2))
    ctx.log.check(
        "absorption_only_beer_lambert",
        measured_transmittance,
        predicted_transmittance,
        tol=1e-2,
        note=(
            "sigma_s=0 reduces the homogeneous slab to T=exp(-sigma_a*d); "
            "the 1e-2 bound covers the 3.2e-3 worst measured convergence residual "
            "and the known thin-slab epsilon (see probes/diffusion_convergence.py)"
        ),
    )
    ctx.metrics["absorption_only_measured"] = measured_transmittance
    ctx.metrics["absorption_only_predicted"] = predicted_transmittance

    # --- Directional spread checks ---------------------------------------
    roughnesses = (0.03, 0.1, 0.2, 0.3)
    rough_spreads: list[float] = []
    for alpha in roughnesses:
        result, (_, spread) = _render_profile(
            ctx,
            f"f35_roughness_{alpha:g}",
            alpha=alpha,
            source_half_size=0.05,
            spp=512,
            width=48,
        )
        rough_spreads.append(spread)
        if alpha in (roughnesses[0], roughnesses[-1]):
            ctx.save(result.image, f"f35_roughness_{alpha:g}")
    rough_violations = sum(
        later <= earlier for earlier, later in itertools.pairwise(rough_spreads)
    )
    ctx.log.check_absolute(
        "spread_monotone_with_roughness",
        float(rough_violations),
        0.0,
        tol=0.0,
        note=(
            f"radial image second moment in pixel^2 must increase with Beckmann alpha; "
            f"values={rough_spreads}"
        ),
    )
    ctx.metrics["roughness_spread_pixel2"] = dict(zip(roughnesses, rough_spreads, strict=True))

    optical_thicknesses = (0.2, 0.4, 0.8)
    thickness_spreads: list[float] = []
    for thickness in optical_thicknesses:
        _, (_, spread) = _render_profile(
            ctx,
            f"f35_scattering_thickness_{thickness:g}",
            interface="null",
            thickness_m=thickness,
            sigma_a_per_m=1.0,
            sigma_s_per_m=1.0,
            source_half_size=0.1,
            spp=512,
            width=48,
        )
        thickness_spreads.append(spread)
    thickness_violations = sum(
        later <= earlier for earlier, later in itertools.pairwise(thickness_spreads)
    )
    ctx.log.check_absolute(
        "spread_monotone_with_scattering_optical_thickness",
        float(thickness_violations),
        0.0,
        tol=0.0,
        note=(
            "radial image second moment must increase with isotropic-scattering "
            f"optical thickness; values={thickness_spreads}"
        ),
    )
    ctx.metrics["scattering_thickness_spread_pixel2"] = dict(
        zip(optical_thicknesses, thickness_spreads, strict=True)
    )

    # Keep emitter and sensor fixed and move only the physical sheet.  Both the
    # source-to-sheet and sheet-to-camera distances then change, so transport
    # predicts position dependence but does not provide a universal sign for
    # the profile variance; assert a reproducible non-zero change only.
    positions = (0.0, 0.5, 1.0)
    position_spreads: list[float] = []
    for position in positions:
        _, (_, spread) = _render_profile(
            ctx,
            f"f35_position_{position:g}",
            alpha=0.3,
            sheet_z=position,
            source_z=-1.0,
            source_half_size=0.05,
            spp=512,
            width=48,
        )
        position_spreads.append(spread)
    position_difference = max(position_spreads) - min(position_spreads)
    ctx.log.check_absolute(
        "spread_changes_with_physical_sheet_position",
        float(position_difference <= 1.0),
        0.0,
        tol=0.0,
        note=(
            "emitter and sensor stay fixed while only the sheet moves; a >1 px² "
            f"change is required by transport, values={position_spreads}"
        ),
    )
    ctx.metrics["position_spread_difference_pixel2"] = position_difference
    ctx.metrics["position_spread_pixel2"] = dict(zip(positions, position_spreads, strict=True))
