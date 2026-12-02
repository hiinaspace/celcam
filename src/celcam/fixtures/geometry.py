"""Geometric fixtures — projection, before any lens exists.

Phase 2 replaces the pinhole sensor with a traced compound lens, and the first
question asked of that lens will be "does it put things where a pinhole would,
to first order". That comparison is worthless unless the pinhole baseline is
itself pinned to closed form. This is that baseline.
"""

from __future__ import annotations

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.fixtures.radiometry import BAND_AREA, REFERENCE_BAND
from celcam.scene.spec import (
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)

# Image-space handedness of Mitsuba's look_at, measured in Phase 0 rather than
# assumed: with up=+y and the camera on +z looking toward the origin, world +x
# maps to *increasing* image column. Asserted below so that a renderer upgrade
# which flips it fails loudly instead of silently mirroring every fixture.
# See docs/CONVENTIONS.md.
IMAGE_X_SIGN = 1.0


def _coverage_profile(row: np.ndarray, lit_value: float) -> np.ndarray:
    """Per-pixel coverage fraction of a uniformly lit region.

    With a **box** reconstruction filter a pixel's value is the unweighted mean
    of its samples, so a pixel straddling the emitter's edge holds exactly the
    fraction of its area that is covered. Dividing by the interior value turns
    the row into a coverage profile.
    """
    return np.clip(row.astype(np.float64) / lit_value, 0.0, 1.0)


def _lit_width_px(row: np.ndarray, lit_value: float) -> float:
    """Width of the lit region in pixels — the sum of coverage.

    Summing coverage is *exact*, where interpolating to find the 50% crossing is
    not: interpolation between a fully dark pixel and a partially covered one
    assumes a linear ramp that a box filter does not produce, which biased the
    first version of this fixture by ~2%. Summation makes no such assumption.
    """
    return float(_coverage_profile(row, lit_value).sum())


def _lit_centroid_px(row: np.ndarray, lit_value: float) -> float:
    """Coverage-weighted centroid of the lit region, in pixel coordinates."""
    coverage = _coverage_profile(row, lit_value)
    total = coverage.sum()
    if total <= 0:
        raise AssertionError("emitter is not visible; nothing to take a centroid of")
    # +0.5 puts the answer on pixel *centres*, matching the projection formula.
    return float((coverage * (np.arange(len(coverage)) + 0.5)).sum() / total)


@fixture(
    name="f00_pinhole_projection",
    description="Pinhole image geometry matches the analytic perspective projection",
)
def pinhole_projection(ctx: FixtureContext) -> None:
    """A known emissive rectangle must land at the analytically predicted pixels.

    For a pinhole at distance ``d`` from a plane at ``z=0`` with half-angle
    ``fov/2``, a world point at lateral offset ``x`` projects to normalised
    device coordinate ``(x/d) / tan(fov/2)``, i.e. image column
    ``(1 + ndc) / 2 · width``.

    Two independent claims are checked: the *width* of the lit region (which is
    handedness-free and tests the focal-length/fov relationship), and the
    *centroid* of an off-axis emitter (which tests sign and offset).
    """
    width = 128
    distance, fov_deg = 4.0, 45.0
    half_extent = 1.0  # Mitsuba's `rectangle` spans [-1, 1] before transform
    tan_half_fov = float(np.tan(np.radians(fov_deg) / 2.0))

    def scene(x_offset: float, name: str) -> SceneSpec:
        import mitsuba as mi

        transform = mi.ScalarTransform4f().translate([x_offset, 0.0, 0.0])
        return SceneSpec(
            name=name,
            description="emissive rectangle against a black background",
            film=FilmSpec(width=width, height=width, bands=[REFERENCE_BAND]),
            sensor=SensorSpec(fov=fov_deg, origin=[0.0, 0.0, distance]),
            sampler=SamplerSpec(sample_count=64),
            integrator=IntegratorSpec(max_depth=2),
            objects={
                "panel": {
                    "type": "rectangle",
                    "to_world": transform,
                    "emitter": {
                        "type": "area",
                        "radiance": {"type": "uniform", "value": 1.0},
                    },
                }
            },
        )

    # --- centred: check the projected width ---
    result = ctx.render(scene(0.0, "projection_centred"))
    row = result.image.channel("flat")[width // 2, :]
    ctx.save(result.image, "projection_centred")

    measured_width = _lit_width_px(row, BAND_AREA)
    # NDC half-extent of the emitter's edge, then its width in pixels.
    ndc = half_extent / distance / tan_half_fov
    predicted_width = ndc * width

    # Tolerance source: stochastic edge sampling at 64 spp. The coverage-sum
    # estimator is unbiased, so the residual is pure Monte Carlo noise on the two
    # straddling pixels — measured well under a tenth of a pixel on a 128 px image.
    ctx.log.check(
        "projected_width_px",
        measured_width,
        predicted_width,
        tol=2e-3,
        note="lit width = 2 * (half_extent/d) / tan(fov/2), in NDC then pixels",
    )
    ctx.metrics["projected_width_px"] = measured_width
    ctx.metrics["projected_width_predicted_px"] = predicted_width

    # --- offset: check sign and position ---
    offset = 0.5
    result = ctx.render(scene(offset, "projection_offset"))
    row = result.image.channel("flat")[width // 2, :]
    centroid = _lit_centroid_px(row, BAND_AREA)

    predicted_ndc = IMAGE_X_SIGN * offset / distance / tan_half_fov
    predicted_centroid = (1.0 + predicted_ndc) / 2.0 * width

    ctx.log.check(
        "offset_centroid_px",
        centroid,
        predicted_centroid,
        tol=2e-3,
        note=(
            "off-axis emitter centroid; also asserts the measured image-space "
            f"handedness (IMAGE_X_SIGN={IMAGE_X_SIGN:g})"
        ),
    )
    ctx.metrics["offset_centroid_px"] = centroid
    ctx.metrics["offset_centroid_predicted_px"] = predicted_centroid
