"""RGB -> spectral reflectance lift, and Beer-Lambert transmission, fixtures.

``f30_rgb_spectral_lift`` grades ``docs/tasks/p1-01-rgb-to-spectral-lift.md``:
the Jakob & Hanika lift in ``celcam.spectral.lift``, round-tripped through the
independent CIE integral in ``celcam.spectral.cie`` rather than through any
Mitsuba conversion routine (see that module's docstring for why the
distinction matters). No render involved — this is pure numpy plus cheap,
per-colour Mitsuba table lookups.

``f31_transmission`` grades ``docs/tasks/p1-02-transmission-representation.md``:
the Beer-Lambert absorption model in ``celcam.spectral.transmission``, checked
against actual Mitsuba volumetric renders (unlike f30, this one does render).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from celcam.fixtures import FixtureContext, fixture
from celcam.fixtures.optics import ETA_GLASS
from celcam.metrics import rel_error
from celcam.optics.fresnel import normal_incidence_reflectance
from celcam.scene.artwork import artwork_plane_scene, write_artwork_png
from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)
from celcam.spectral.cie import reflectance_to_linear_srgb, wavelength_grid
from celcam.spectral.lift import SpectralReflectance, lift_srgb_reflectance
from celcam.spectral.transmission import (
    CARRIER_SIGMA_A,
    PAINT_SIGMA_A,
    beer_lambert_transmittance,
    slab_round_trip_response,
)

# Named swatches from the card: neutral grey, black, near-black, white, the
# saturated primaries and secondaries. All sit on an axis or a primary/
# secondary corner of the RGB cube, which is why their round-trip error is
# roughly 100x smaller than the boundary-walk worst case below -- see
# SWATCH_TOL vs BOUNDARY_TOL.
NAMED_SWATCHES: dict[str, tuple[float, float, float]] = {
    "grey": (0.5, 0.5, 0.5),
    "black": (0.0, 0.0, 0.0),
    "near_black": (0.01, 0.01, 0.01),
    "white": (1.0, 1.0, 1.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "magenta": (1.0, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0),
}

# Measured (see docs/tasks/p1-01, commit message): max abs linear-RGB component
# error over these ten swatches is 1.74e-4 (white); every other swatch is
# <=8.1e-5. Grid-density convergence (471 to 15041 wavelength samples, flat
# throughout) rules out quadrature as the source, leaving float32 precision in
# the coefficient table and in Mitsuba's CIE table lookups -- not a
# reconstruction loss: J&H is near-exact for a colour that lands on a LUT axis.
# 5e-4 is ~3x the measured worst swatch.
SWATCH_TOL = 5e-4

# Deliberately finer than the coefficient table's own grid (64 samples/axis,
# `data/srgb.coeff` -- see docs/tasks/p1-01), so the walk samples inside every
# LUT cell along each edge rather than landing only on its vertices.
BOUNDARY_WALK_SAMPLES_PER_EDGE = 129

# Measured (see docs/tasks/p1-01, commit message): at this density the worst
# abs component error is 7.2e-3, near (1, 0.992, 1) -- adjacent to white on the
# white-yellow edge. A denser offline scan (801 pts/edge) found the true peak
# in that neighbourhood is 1.07e-2 near (1, 1, 0.987), about 1.3% of an edge
# away from the white corner -- i.e. inside a single cell of the coefficient
# table's 64-resolution grid. Grid-density convergence (471 to 15041 wavelength
# samples, flat at that point) again rules out quadrature: this is
# LUT-interpolation error, and it is a *known* limitation of the plain lookup
# Mitsuba uses -- `rgb2spec.h` documents a separate `rgb2spec_fetch_opt()` that
# performs "one Levenberg-Marquardt step to refine the solution and mitigate
# interpolation error", which `srgb_model_fetch` does not call. 1.5e-2 leaves
# ~40% headroom over the confirmed peak, not just over what this walk's fixed
# sample grid happens to land on.
#
# Reproduce rather than trust: `uv run python probes/lift_boundary_error.py`
# sweeps density 129->1601 pts/edge and shows the peak converging to 1.074e-2.
# It also shows all three edges approaching white peaking at 1.05-1.07e-2 at the
# same fractional distance from the corner, which is what within-cell LUT
# interpolation error looks like and is stronger evidence than one worst point.
BOUNDARY_TOL = 1.5e-2

# Out-of-range component values to probe the throw policy with: too high, too
# low, and barely over the top of the range.
OUT_OF_RANGE_RGB: list[tuple[float, float, float]] = [
    (1.5, 0.0, 0.0),
    (-0.1, 0.5, 0.5),
    (0.5, 0.5, 1.0001),
]


def _cube_edge_walk(n_per_edge: int) -> list[tuple[float, float, float]]:
    """A dense walk of the RGB unit cube's 12 edges -- the gamut boundary."""
    corners = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
    edges = [
        (a, b)
        for i, a in enumerate(corners)
        for b in corners[i + 1 :]
        if sum(1 for k in range(3) if a[k] != b[k]) == 1
    ]
    points: list[tuple[float, float, float]] = []
    for a, b in edges:
        for t in np.linspace(0.0, 1.0, n_per_edge):
            points.append(
                (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
            )
    return points


def _round_trip(
    rgb: tuple[float, float, float], wl: np.ndarray
) -> tuple[float, bool, np.ndarray]:
    """Lift, evaluate, and integrate back to linear sRGB.

    Returns the worst-component abs error against the input, whether the
    reflectance stayed within [0, 1] and finite over ``wl``, and the
    reflectance curve itself (reused by the repeated-product check).
    """
    reflectance = lift_srgb_reflectance(rgb)
    r = reflectance(wl)
    bounded = bool(np.all(np.isfinite(r)) and np.all(r >= 0.0) and np.all(r <= 1.0))
    rgb_out = reflectance_to_linear_srgb(r, wl)
    err = float(np.max(np.abs(rgb_out - np.array(rgb))))
    return err, bounded, r


@fixture(
    name="f30_rgb_spectral_lift",
    description="J&H RGB->spectral reflectance round-trips through an independent CIE integral",
)
def rgb_spectral_lift(ctx: FixtureContext) -> None:
    """Round-trip docs/tasks/p1-01-rgb-to-spectral-lift.md's lift.

    Every colour below is **linear** sRGB in [0, 1] -- see
    ``celcam.spectral.lift``'s module docstring for why that is the right
    convention for this stage -- and every round-trip is graded against
    ``celcam.spectral.cie``, which does not share a code path with the
    coefficient table it is checking.
    """
    wl = wavelength_grid()

    # --- Named swatches: tight tolerance, individually reported. ---
    swatch_reflectance: dict[str, np.ndarray] = {}
    for name, rgb in NAMED_SWATCHES.items():
        err, bounded, r = _round_trip(rgb, wl)
        swatch_reflectance[name] = r
        ctx.log.check_absolute(
            f"roundtrip_{name}",
            err,
            0.0,
            tol=SWATCH_TOL,
            note="max abs linear-RGB component error vs the independent CIE integral",
        )
        # Structural guard (see card): not a discovery test -- the sigmoid in
        # SpectralReflectance.__call__ cannot leave [0, 1], so this fixture is
        # really checking that we are on that code path at all.
        ctx.log.check_absolute(
            f"reflectance_bounded_{name}",
            float(bounded),
            1.0,
            tol=0.0,
            note="reflectance must stay within [0, 1] and finite across 360-830nm",
        )
        ctx.metrics[f"roundtrip_{name}"] = err

    # --- Dense walk of the RGB-cube boundary. ---
    boundary_points = _cube_edge_walk(BOUNDARY_WALK_SAMPLES_PER_EDGE)
    worst_err, worst_point = 0.0, boundary_points[0]
    all_bounded = True
    for rgb in boundary_points:
        err, bounded, _ = _round_trip(rgb, wl)
        all_bounded = all_bounded and bounded
        if err > worst_err:
            worst_err, worst_point = err, rgb
    ctx.log.check_absolute(
        "roundtrip_cube_edge_walk_worst",
        worst_err,
        0.0,
        tol=BOUNDARY_TOL,
        note=(
            f"worst of {len(boundary_points)} points on the 12 cube edges "
            f"({BOUNDARY_WALK_SAMPLES_PER_EDGE}/edge); worst at {worst_point}"
        ),
    )
    ctx.log.check_absolute(
        "reflectance_bounded_cube_edge_walk",
        float(all_bounded),
        1.0,
        tol=0.0,
        note="reflectance must stay within [0, 1] and finite for every walked colour",
    )
    ctx.metrics["roundtrip_cube_edge_walk_worst"] = worst_err
    ctx.metrics["roundtrip_cube_edge_walk_worst_point"] = list(worst_point)
    ctx.metrics["roundtrip_cube_edge_walk_n_points"] = len(boundary_points)

    # --- Out-of-range input: explicit, tested policy. ---
    # Mitsuba's own srgb plugin throws for any component outside [0, 1] unless
    # unbounded=True (never passed -- see lift_srgb_reflectance). Relying on
    # that throw *is* the policy; this asserts it actually fires, which is also
    # the only test that this code never sets unbounded=True, since doing so
    # would silence it.
    for i, bad_rgb in enumerate(OUT_OF_RANGE_RGB):
        raised = False
        try:
            lift_srgb_reflectance(bad_rgb)
        except RuntimeError:
            raised = True
        ctx.log.check_absolute(
            f"out_of_range_raises_{i}",
            float(raised),
            1.0,
            tol=0.0,
            note=f"{bad_rgb} must raise -- Mitsuba's own [0,1] bound, no silent clamp",
        )

    # --- Repeated products stay bounded and monotone non-increasing. ---
    # Multiple cel reflections multiply reflectances (Phase 1 stacks cels by
    # design); if a reflectance were ever slightly >1 at some wavelength -- a
    # bug this catches, since [0,1] is otherwise structural -- repeated
    # products would grow rather than decay, inventing energy.
    for name, r in swatch_reflectance.items():
        power = np.ones_like(r)
        for n in range(1, 5):
            prev = power
            power = power * r
            ctx.log.check_absolute(
                f"power_{n}_bounded_{name}",
                float(np.any((power < 0.0) | (power > 1.0 + 1e-9))),
                0.0,
                tol=0.0,
                note=f"R^{n} must stay within [0, 1]",
            )
            ctx.log.check_absolute(
                f"power_{n}_monotone_{name}",
                float(np.any(power > prev + 1e-9)),
                0.0,
                tol=0.0,
                note=f"R^{n} must be <= R^{n - 1} at every wavelength",
            )


# --- f31_transmission -----------------------------------------------------
#
# Scene design, and why: a slab (Mitsuba ``cube``, [-1,1]^3 before to_world) with
# a homogeneous, pure-absorption interior medium, viewed through an
# *orthographic* sensor along the slab's normal. Orthographic rather than
# perspective (unlike f01-f03's narrow-fov approximation) makes every ray
# parallel to the slab's normal *exactly*, so the geometric path length through
# the medium is exactly the slab thickness with no pixel-footprint averaging
# error at all -- the comparison against exp(-sigma_a d) is then limited only by
# Monte Carlo noise (and the small renderer artifact discussed below), not by
# geometry.
#
# A uniform ``constant`` environment on both sides turns this into a furnace
# test in the spirit of f01_white_furnace: the frame-averaged band value equals
# the environment radiance times whatever fraction of it survives to reach the
# camera, so a single render's whole-frame mean is a direct, low-noise estimate
# of a well-defined radiometric quantity (see the per-check derivations below).
#
# Two BSDFs are used, deliberately keeping the Fresnel interface and the medium
# separate (per the task card):
#
# * ``null`` -- no Fresnel at all, index-matched. Isolates the medium's pure
#   Beer-Lambert behaviour, which is the "simple thin-medium model" the charter
#   asks for backlit paint (paint has no refractive boundary of its own; it
#   sits on/in the carrier). Checks A1 and A2 use this.
# * ``dielectric`` (``int_ior=ETA_GLASS``, matching ``f10_fresnel_dielectric``)
#   -- a real air/acetate interface, for the *carrier*, which the charter
#   separately calls out as needing Fresnel reflection/transmission. Check C
#   uses this, composing the already-validated ``fresnel.normal_incidence_reflectance``
#   (f10) with this card's Beer-Lambert transmittance via
#   ``slab_round_trip_response`` -- so a change to the Fresnel implementation is
#   felt in exactly one place, and f10 never has to know this card exists.
#
# Measured renderer characteristic (see ``celcam.spectral.transmission``'s
# module docstring and ``probes/transmission_thin_slab_bias.py`` for the full
# investigation): a *thin* absorbing slab renders measurably brighter than
# exp(-sigma_a d) predicts, growing sharply as thickness shrinks at fixed
# optical depth (a ray self-intersection epsilon eating a larger fraction of a
# thinner medium's path is the best-supported explanation, though the exact
# code path was not pinned down). The sweep thicknesses and sigma_a magnitudes
# below are chosen large enough (tens of cm for the carrier, 10 cm for the
# thinner "paint" case) that this stays far below the tolerances set from
# Monte Carlo noise; the probe script is what to re-run if a future change to
# these numbers, or to production-scale (sub-mm) thicknesses, needs to check
# that headroom still holds.

_T_BAND = BandSpec.flat("flat", 400.0, 700.0)
_T_L0 = 1.0
# Lateral (x/y) half-extent of the slab, metres: comfortably covers the
# orthographic sensor's fixed +/-1 footprint (parallel rays, so this footprint
# does not grow with distance) with a large margin against edge effects.
_T_XY_HALF = 6.0
# Image side in pixels. Averaging the whole frame under a uniform field is a
# free variance reduction: the ``independent`` sampler seeds per pixel
# (docs/CONVENTIONS.md), so a 16x16 frame gives 256 near-independent draws at
# the same total ray-cast cost as 256x the samples on a single pixel.
_T_WH = 16
_T_SPP = 16384


def _transmission_scene(
    name: str, bsdf: dict[str, Any], band: BandSpec, sigma_a_per_m: float, thickness_m: float
) -> SceneSpec:
    import mitsuba as mi

    half_d = thickness_m / 2.0
    return SceneSpec(
        name=name,
        description="absorbing slab in a uniform env, normal incidence, orthographic view",
        film=FilmSpec(width=_T_WH, height=_T_WH, bands=[band]),
        sensor=SensorSpec(type="orthographic", origin=[0.0, 0.0, 3.0], target=[0.0, 0.0, 0.0]),
        sampler=SamplerSpec(sample_count=_T_SPP),
        # volpath, not path: this scene has a participating medium, which plain
        # ``path`` does not model at all. sigma_t is a bare scalar in every
        # render below (spectrally flat within that render), so volpath's own
        # documented caveat -- weak sampling for a *spectrally varying*
        # extinction coefficient -- does not apply; volpathmis is not needed.
        integrator=IntegratorSpec(type="volpath", max_depth=16),
        objects={
            "slab": {
                "type": "cube",
                "to_world": mi.ScalarTransform4f().scale([_T_XY_HALF, _T_XY_HALF, half_d]),
                "bsdf": bsdf,
                "interior": {
                    "type": "homogeneous",
                    "sigma_t": float(sigma_a_per_m),
                    # Pure absorption: albedo 0 means sigma_s = 0. Multiple
                    # scattering is an explicit non-goal of this card.
                    "albedo": 0.0,
                },
            },
            "env": {"type": "constant", "radiance": {"type": "uniform", "value": _T_L0}},
        },
    )


def _render_mean(ctx: FixtureContext, spec: SceneSpec) -> float:
    result = ctx.render(spec)
    ctx.save(result.image, spec.name)
    return float(result.image.data.mean())


@fixture(
    name="f31_transmission",
    description="Beer-Lambert spectral transmission for the cel carrier and paint",
    slow=True,
)
def transmission(ctx: FixtureContext) -> None:
    """Grades docs/tasks/p1-02-transmission-representation.md.

    Three checks, each isolating a different acceptance-list claim:

    * **A1** -- thickness sweep with a flat (wavelength-independent) sigma_a:
      thickness monotonicity and the doubling identity T(2d) = T(d)^2, both
      against Mitsuba's own volumetric transport, using a ``null``-BSDF slab
      (no Fresnel) so this checks the medium alone.
    * **A2** -- "backlit paint": a colour-varying sigma_a(lambda) (three bands),
      same null-BSDF/no-Fresnel medium, checking that band exposures move in
      the *correct direction and magnitude* as the charter's "simple
      thin-medium model" for paint.
    * **C** -- the *carrier*: a ``dielectric`` slab (real Fresnel, matching
      f10's ETA_GLASS) around the same kind of medium, checked against the
      composed closed form in ``slab_round_trip_response`` (Fresnel from f10 +
      Beer-Lambert from A1/A2), including the hard "did not gain energy" gate.
    """
    sigma_a0 = float(CARRIER_SIGMA_A(550.0))  # flat curve: any wavelength gives the same value

    # === A1: thickness sweep, monotonicity, doubling (null BSDF: no Fresnel) ===
    thicknesses = [0.3, 0.6, 0.9, 1.2]
    a1_measured: dict[float, float] = {}
    for d in thicknesses:
        spec = _transmission_scene(
            f"f31_a1_thickness_{d:g}", {"type": "null"}, _T_BAND, sigma_a0, d
        )
        measured = _render_mean(ctx, spec)
        a1_measured[d] = measured
        predicted = _T_L0 * _T_BAND.area * float(beer_lambert_transmittance(sigma_a0, d))
        # Tolerance source: Monte Carlo noise on the frame-averaged (256 px)
        # band value. Measured (uv run python probes/transmission_thin_slab_bias.py
        # -style repeats at this spp/frame size): relative std ~1.4e-4 to 5.3e-4
        # across this thickness range (worse at larger d, where fewer photons
        # survive), plus a renderer bias confirmed <2e-4 at these thicknesses
        # (see the module-level comment above). 5e-3 is >=9x the worst observed
        # single-render noise, well clear of both sources.
        ctx.log.check(
            f"a1_thickness_{d:g}_matches_beer_lambert",
            measured,
            predicted,
            tol=5e-3,
            note=f"T(d={d}) = exp(-{sigma_a0:g}*{d:g}), null BSDF (no Fresnel), vs volpath",
        )
        ctx.metrics[f"a1_thickness_{d:g}"] = measured

    # Strict monotonicity: each thicker slab must transmit less. Margin is the
    # same noise floor as above, not a bare ">" (which would be flaky at the
    # 1e-4 noise level between two renders with genuinely close predictions --
    # not the case here, since the sweep steps are large, but the margin keeps
    # the check meaningful rather than accidentally-always-true).
    noise_margin = 5e-3
    violations = 0
    for earlier, later in itertools.pairwise(thicknesses):
        if a1_measured[later] >= a1_measured[earlier] * (1.0 - noise_margin):
            violations += 1
    ctx.log.check_absolute(
        "a1_thickness_monotone_decreasing",
        float(violations),
        0.0,
        tol=0.0,
        note=f"transmitted radiance must strictly decrease with thickness; sweep={thicknesses}",
    )

    # T(2d) = T(d)^2: the property an RGB-derived (thickness-free) transmission
    # representation cannot have, and the core reason this card exists as
    # separate work from p1-01. V(d) = L0*area*T(d), so V(2d) = V(d)^2/(L0*area).
    d0, d0x2 = thicknesses[0], thicknesses[1]
    doubled_predicted_from_measured = a1_measured[d0] ** 2 / (_T_L0 * _T_BAND.area)
    ctx.log.check(
        "a1_doubling_identity_T_2d_equals_T_d_squared",
        a1_measured[d0x2],
        doubled_predicted_from_measured,
        tol=5e-3,
        note=f"V({d0x2:g}) measured vs V({d0:g})^2/(L0*area), both from rendered values",
    )

    # === A2: "backlit paint" -- colour-varying sigma_a(lambda) ===
    # Three disjoint 100nm measurement bands, each its own single-band render
    # so the medium's sigma_t (a bare scalar per render, evaluated from
    # PAINT_SIGMA_A at that band's centre) stays spectrally flat within every
    # individual render -- see the module comment on why that keeps this a
    # clean volpath check without needing volpathmis.
    paint_thickness = 0.1
    paint_bands = [
        ("blue", BandSpec.flat("blue", 400.0, 500.0), 450.0),
        ("green", BandSpec.flat("green", 500.0, 600.0), 550.0),
        ("red", BandSpec.flat("red", 600.0, 700.0), 650.0),
    ]
    a2_measured: dict[str, float] = {}
    a2_predicted: dict[str, float] = {}
    for label, band, center_nm in paint_bands:
        sigma_a_i = float(PAINT_SIGMA_A(center_nm))
        spec = _transmission_scene(
            f"f31_a2_paint_{label}", {"type": "null"}, band, sigma_a_i, paint_thickness
        )
        measured = _render_mean(ctx, spec)
        predicted = (
            _T_L0 * band.area * float(beer_lambert_transmittance(sigma_a_i, paint_thickness))
        )
        a2_measured[label] = measured
        a2_predicted[label] = predicted
        # Tolerance source: as A1, but at a thinner slab (0.1m) and higher
        # sigma_a, where the renderer characteristic documented above is
        # measurably larger. Measured worst case at these exact parameters
        # (sigma_a=16, d=0.1): rel_bias ~2.2e-3. 1e-2 leaves >4x headroom over
        # that plus noise.
        ctx.log.check(
            f"a2_paint_{label}_matches_beer_lambert",
            measured,
            predicted,
            tol=1e-2,
            note=(
                f"backlit paint band '{label}' (centre {center_nm:g}nm): "
                f"sigma_a={sigma_a_i:.3g}/m, d={paint_thickness}m, null BSDF vs Mitsuba volpath"
            ),
        )
        ctx.metrics[f"a2_paint_{label}"] = measured

    # Direction and magnitude: PAINT_SIGMA_A is authored warm (absorbs blue
    # most, red least -- see celcam.spectral.transmission), so transmitted
    # exposure must increase blue -> green -> red, both in the closed form and
    # in what actually rendered.
    ctx.log.check_absolute(
        "a2_paint_direction_predicted",
        float(not (a2_predicted["blue"] < a2_predicted["green"] < a2_predicted["red"])),
        0.0,
        tol=0.0,
        note="closed-form sanity: warm paint must transmit more red than green than blue",
    )
    ctx.log.check_absolute(
        "a2_paint_direction_measured",
        float(not (a2_measured["blue"] < a2_measured["green"] < a2_measured["red"])),
        0.0,
        tol=0.0,
        note="the rendered slab must show the same direction, not just the closed form",
    )

    # === C: carrier -- real Fresnel interface + medium, energy conservation ===
    # Same furnace technique, uniform env on both sides of a *dielectric* slab:
    # the front-exitant band value equals L0*area*(R_total + T_total), where
    # R_total/T_total are the incoherent multi-bounce reflectance/transmittance
    # from slab_round_trip_response (Fresnel from f10's own eta + this card's
    # Beer-Lambert). See that function's docstring for the derivation and its
    # lossless-limit sanity check (tests/test_transmission.py).
    rho = normal_incidence_reflectance(ETA_GLASS)
    for d in (0.3, 0.6):
        r_total_arr, t_total_arr = slab_round_trip_response(ETA_GLASS, sigma_a0, d)
        r_total, t_total = float(r_total_arr), float(t_total_arr)
        predicted = _T_L0 * _T_BAND.area * (r_total + t_total)
        bsdf: dict[str, Any] = {"type": "dielectric", "int_ior": ETA_GLASS, "ext_ior": 1.0}
        spec = _transmission_scene(f"f31_c_carrier_{d:g}", bsdf, _T_BAND, sigma_a0, d)
        measured = _render_mean(ctx, spec)

        # The hard gate the card calls out explicitly: a uniform field cannot
        # come back brighter than it went in. Absorption (A = 1 - R_total -
        # T_total >= 0 by construction of the formula) makes this strictly <
        # L0*area in the prediction; this checks the *render*, independent of
        # whether the composed formula itself is trusted.
        energy_fraction = measured / (_T_L0 * _T_BAND.area)
        ctx.log.check_absolute(
            f"c_carrier_{d:g}_energy_not_exceeded",
            max(0.0, energy_fraction - 1.0),
            0.0,
            tol=5e-3,
            note=(
                f"rendered radiance must not exceed the incident field "
                f"(energy_fraction={energy_fraction:.4f}); a leak here means the "
                "transport is wrong and every later exposure inherits it"
            ),
        )
        # Tolerance source: as A1/A2 -- MC noise plus the thin-slab renderer
        # characteristic, both smaller here than in A2 (d=0.3/0.6m, sigma_a=2).
        ctx.log.check(
            f"c_carrier_{d:g}_matches_composed_fresnel_plus_beer_lambert",
            measured,
            predicted,
            tol=5e-3,
            note=(
                f"R_total={r_total:.4f} T_total={t_total:.4f} (rho={rho:.4f} at "
                f"ETA_GLASS={ETA_GLASS}, matching f10) vs rendered dielectric+medium slab"
            ),
        )
        ctx.metrics[f"c_carrier_{d:g}"] = {
            "measured": measured,
            "predicted": predicted,
            "R_total": r_total,
            "T_total": t_total,
            # Accounted algebraically, not independently rendered: A is not its
            # own render because R (f10) and T (A1, above) are each already
            # validated against Mitsuba separately, and the composed R_total +
            # T_total prediction is itself checked against this render above --
            # so A = 1 - R_total - T_total follows from two already-checked
            # numbers rather than needing a third measurement.
            "A_absorbed": 1.0 - r_total - t_total,
        }


# --- f32_artwork_plane ------------------------------------------------------
#
# Grades docs/tasks/p1-03-artwork-on-a-plane.md: an actual image file, loaded
# through Mitsuba's real ``bitmap`` texture path (8-bit PNG -> sRGB decode ->
# spectral upsample -> [bi]linear filtering), on an opaque diffuse plane.
#
# Scene design, and why: the same orthographic-sensor-plus-furnace-environment
# technique as f31_transmission, applied to a diffuse reflectance instead of a
# medium. `celcam.scene.artwork.artwork_plane_scene` spells out the geometry
# (rectangle's default [-1,1]^2 extent matches the orthographic sensor's fixed
# footprint exactly) and the UV convention (u increases with image column,
# checked in source and then confirmed with an actual render -- see that
# module's docstring); this fixture owns the specific pixel/texel numbers and
# the closed-form predictions, reusing celcam.spectral.lift (p1-01) rather
# than re-deriving spectral upsampling.
#
# Texels: pure red (1,0,0) and pure green (0,1,0), linear sRGB. Deliberately
# axis colours -- both components are exactly 0.0 or 1.0 -- so the 8-bit
# sRGB encode (celcam.scene.artwork.srgb_encode) / Mitsuba's own decode
# round-trips exactly regardless of quantisation or the precise gamma curve
# (see that function's docstring): every check below is limited by Monte
# Carlo noise alone, not by an encoding artefact of this fixture's own making.
#
# Measurements below (max/mean over N re-seeded renders, each averaging many
# near-independent pixels of an identical underlying value -- the
# `independent` sampler seeds per pixel, docs/CONVENTIONS.md) are reproduced
# by `uv run python probes/artwork_plane_noise.py`.

_ARTWORK_BANDS = [
    BandSpec.flat("blue", 400.0, 500.0),
    BandSpec.flat("green", 500.0, 600.0),
    BandSpec.flat("red", 600.0, 700.0),
]
_ARTWORK_RED = (1.0, 0.0, 0.0)
_ARTWORK_GREEN = (0.0, 1.0, 0.0)
_ARTWORK_SPP = 4096

# 2 texels wide, 1 tall: texel 0 (u in [0, 0.5)) = red, texel 1 (u in [0.5, 1))
# = green.
_ARTWORK_TEXELS = np.zeros((1, 2, 3), dtype=np.float64)
_ARTWORK_TEXELS[0, 0] = _ARTWORK_RED
_ARTWORK_TEXELS[0, 1] = _ARTWORK_GREEN

# Nearest-filter render: even width, a multiple of the texture's 2 texels, so
# a pixel *edge* -- not a pixel centre -- sits exactly on the u=0.5 texel
# boundary. No pixel's footprint straddles it, so nearest-neighbour addressing
# (texel index = floor(u * 2), src/textures/bitmap.cpp via
# drjit/texture_impl.h's tex_eval: no half-texel shift for FilterMode::Nearest)
# picks the same texel for every sample in every pixel of a half -- the
# "exact" claim the card asks for, not just "close".
_NEAREST_SIZE = 16

# Bilinear-filter render: odd width, so pixel index (width-1)/2 has UV centre
# exactly (i + 0.5)/width = 0.5 -- the midpoint of the linear ramp between the
# two texel centres (0.25 and 0.75 for a 2-texel-wide texture, from
# BilinearWeights::bilinear_weights' half-texel shift, bitmap.cpp:770-774).
# That pixel's whole footprint (width 1/33 in u) sits strictly inside the
# ramp [0.25, 0.75], so -- since the interpolation weight is affine in u
# throughout a single texel interval -- the footprint-average equals the
# value *at* u=0.5 exactly: an even 50/50 blend of the two texels' spectra,
# with no footprint-averaging bias, only Monte Carlo noise.
_EDGE_SIZE = 33

# Tolerance sources, all from probes/artwork_plane_noise.py:
#
# Flat-patch match (both nearest-filter checks below): 20 seeds x 3 bands x 2
# colours = 120 samples, max rel err 5.11e-3, mean 1.30e-3, std 1.12e-3.
# 1.5e-2 is ~3x the measured worst.
_FLAT_PATCH_TOL = 1.5e-2

# Nearest per-column spatial uniformity: same renders, worst per-column
# deviation from its region's own mean, max 2.33e-2, mean 7.91e-3 over the
# same 120 samples -- noisier than the region average above because each
# column only averages the frame's rows (16), not the whole region (256
# pixels). 7e-2 is ~3x the measured worst.
_NEAREST_UNIFORMITY_TOL = 7e-2

# Hard-edge match to the *correct* (spectra-blend) prediction: 10 seeds x 3
# bands = 30 samples, max rel err 5.14e-3, mean 1.20e-3 -- same order as the
# flat-patch noise above, as expected (same spp, same furnace technique).
# 1.5e-2 is ~3x the measured worst.
_EDGE_MATCH_TOL = 1.5e-2


def _artwork_band_value(
    reflectance: SpectralReflectance, band: BandSpec, radiance: float = 1.0, n: int = 4000
) -> float:
    """L0 * integral(R(lambda) * S(lambda) dlambda) over the band's declared range.

    Generic over the band's own response curve (interpolated from its control
    points) rather than assuming a flat band, even though every band this
    fixture uses is flat -- so this function does not silently depend on that.
    """
    wl = np.linspace(band.wavelengths[0], band.wavelengths[-1], n)
    response = np.interp(wl, band.wavelengths, band.values)
    return radiance * float(np.trapezoid(reflectance(wl) * response, wl))


@fixture(
    name="f32_artwork_plane",
    description="sRGB artwork on an opaque plane, through Mitsuba's real bitmap texture path",
)
def artwork_plane(ctx: FixtureContext) -> None:
    """Grades docs/tasks/p1-03-artwork-on-a-plane.md.

    Three checks, each isolating a different claim from the card:

    * **Flat patch matches the p1-01 lift.** A nearest-filtered patch of known
      linear sRGB renders to the same band values ``celcam.spectral.lift``
      predicts for that colour -- ties the texture path to the
      already-validated lift, so a failure localises to the texture path.
    * **Nearest filtering is exact.** Every column inside a texel's u-range
      gives the same answer as the region average, to within Monte Carlo
      noise -- not just the average, which alone would not rule out a
      systematic partial-blend leak somewhere in the interior.
    * **A hard edge blends as a coverage-weighted mixture of reflectance
      spectra, not of the mixed RGB.** At the exact bilinear ramp midpoint,
      the render matches "blend the two spectra" and is asserted to *reject*
      "blend the RGB, then lift" -- with the gap between those two
      predictions computed explicitly and shown to be far larger than the
      match tolerance, so this check would fail under the wrong
      implementation rather than passing under both.
    """
    png_path = write_artwork_png(_ARTWORK_TEXELS, ctx.out_dir / "f32_two_tone.png")

    reflectance_red = lift_srgb_reflectance(_ARTWORK_RED)
    reflectance_green = lift_srgb_reflectance(_ARTWORK_GREEN)
    predicted_red = {b.name: _artwork_band_value(reflectance_red, b) for b in _ARTWORK_BANDS}
    predicted_green = {
        b.name: _artwork_band_value(reflectance_green, b) for b in _ARTWORK_BANDS
    }

    # === Flat patch + nearest exactness (nearest filter) ===
    nearest_spec = artwork_plane_scene(
        "f32_nearest",
        png_path,
        _ARTWORK_BANDS,
        filter_type="nearest",
        width=_NEAREST_SIZE,
        height=_NEAREST_SIZE,
        spp=_ARTWORK_SPP,
    )
    nearest_result = ctx.render(nearest_spec)
    ctx.save(nearest_result.image, "f32_nearest")

    half = _NEAREST_SIZE // 2
    for band in _ARTWORK_BANDS:
        channel = nearest_result.image.channel(band.name)
        for colour_name, region, predicted in (
            ("red", channel[:, :half], predicted_red[band.name]),
            ("green", channel[:, half:], predicted_green[band.name]),
        ):
            region_mean = float(region.mean())
            ctx.log.check(
                f"flat_patch_{colour_name}_{band.name}",
                region_mean,
                predicted,
                tol=_FLAT_PATCH_TOL,
                note=(
                    f"nearest-filtered {colour_name} patch, band {band.name}: region-averaged "
                    "render vs p1-01 lift prediction"
                ),
            )
            ctx.metrics[f"flat_patch_{colour_name}_{band.name}"] = region_mean

            column_means = region.mean(axis=0)
            worst_column_dev = float(np.max(np.abs(column_means - region_mean))) / max(
                abs(region_mean), 1e-9
            )
            ctx.log.check_absolute(
                f"nearest_exact_{colour_name}_{band.name}",
                worst_column_dev,
                0.0,
                tol=_NEAREST_UNIFORMITY_TOL,
                note=(
                    "worst per-column deviation from the region's own mean -- "
                    "every column inside this texel's u-range must agree, not just the average"
                ),
            )

    # === Hard two-colour edge (bilinear filter) ===
    edge_spec = artwork_plane_scene(
        "f32_edge",
        png_path,
        _ARTWORK_BANDS,
        filter_type="bilinear",
        width=_EDGE_SIZE,
        height=_EDGE_SIZE,
        spp=_ARTWORK_SPP,
    )
    edge_result = ctx.render(edge_spec)
    ctx.save(edge_result.image, "f32_edge")

    # The two candidate predictions at the ramp midpoint: blending the two
    # *spectra* 50/50 (correct, what bitmap.cpp actually does -- see the
    # module docstring's citation) vs blending the RGB 50/50 first and lifting
    # the result (incorrect -- the trap the card exists to catch).
    mix_rgb_then_lift = (
        0.5 * (_ARTWORK_RED[0] + _ARTWORK_GREEN[0]),
        0.5 * (_ARTWORK_RED[1] + _ARTWORK_GREEN[1]),
        0.5 * (_ARTWORK_RED[2] + _ARTWORK_GREEN[2]),
    )
    reflectance_wrong = lift_srgb_reflectance(mix_rgb_then_lift)

    edge_col = (_EDGE_SIZE - 1) // 2  # UV centre exactly 0.5, see _EDGE_SIZE's comment
    for band in _ARTWORK_BANDS:
        predicted_correct = 0.5 * predicted_red[band.name] + 0.5 * predicted_green[band.name]
        predicted_wrong = _artwork_band_value(reflectance_wrong, band)

        # The check with teeth: the two predictions must differ by more than
        # the tolerance the render is about to be checked against, or a test
        # that "matches predicted_correct within tol" would prove nothing --
        # it would also match under the wrong implementation. Measured (see
        # probes/artwork_plane_noise.py): rel_gap is 32.9% (blue), 2.6%
        # (green), 54.1% (red), all comfortably above _EDGE_MATCH_TOL=1.5e-2.
        gap_rel_err = rel_error(predicted_wrong, predicted_correct)
        ctx.log.check_absolute(
            f"edge_predictions_diverge_{band.name}",
            float(gap_rel_err > _EDGE_MATCH_TOL),
            1.0,
            tol=0.0,
            note=(
                f"spectra-blend={predicted_correct:.4f} vs rgb-blend-then-lift="
                f"{predicted_wrong:.4f} (rel_gap={gap_rel_err:.3f}) must exceed the match "
                "tolerance, or this check would pass under the wrong implementation too"
            ),
        )

        measured = float(edge_result.image.channel(band.name)[:, edge_col].mean())
        ctx.log.check(
            f"edge_matches_spectra_blend_{band.name}",
            measured,
            predicted_correct,
            tol=_EDGE_MATCH_TOL,
            note=f"pixel centred at the ramp midpoint (u=0.5), band {band.name}",
        )
        ctx.metrics[f"edge_{band.name}"] = {
            "measured": measured,
            "predicted_spectra_blend": predicted_correct,
            "predicted_rgb_blend_wrong": predicted_wrong,
        }

        # And the render must actually *reject* the wrong prediction, not just
        # happen to be closer to the right one -- checked at the same
        # tolerance the match check above uses.
        wrong_err = rel_error(measured, predicted_wrong)
        ctx.log.check_absolute(
            f"edge_rejects_rgb_blend_{band.name}",
            float(wrong_err > _EDGE_MATCH_TOL),
            1.0,
            tol=0.0,
            note=(
                f"measured must NOT match the rgb-blend-then-lift prediction "
                f"(rel_err={wrong_err:.3f})"
            ),
        )
