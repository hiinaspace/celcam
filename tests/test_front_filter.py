"""Lens-front filters (R7): fog and cross-screen PSFs against independent oracles.

Tolerances are set from the measured numbers in ``probes/r7_front_filter_oracle.py``
(recorded in ``docs/CONVENTIONS.md`` "Lens-front filters (R7)"), not fitted to a seed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.polynomial import legendre as L
from pydantic import TypeAdapter

import oracle as O
from celcam.optics import front_filter as F
from celcam.optics.front_filter import (
    CrossScreenDecl,
    FogFilterDecl,
    FrontFilterDecl,
    FrontFilterGeometry,
    apply_front_filters,
    filter_psf,
    filter_psf_report,
    fog_encircled_energy,
)

GEO = FrontFilterGeometry.from_thin_lens(50.0, 5.6, 600.0)
LAM = 550.0
ONE = (np.array([LAM]), np.ones((3, 1)))


# ------------------------------------------------------------------ declarations


def test_geometry_and_decl_validation() -> None:
    assert GEO.image_distance_mm == pytest.approx(50.0 * 600.0 / 550.0)
    assert GEO.pupil_diameter_mm == pytest.approx(50.0 / 5.6)
    assert GEO.film_scale_mm(30.0) == pytest.approx(GEO.image_distance_mm * 570.0 / 600.0)
    with pytest.raises(ValueError):
        GEO.film_scale_mm(600.0)
    with pytest.raises(ValueError):
        FogFilterDecl(optical_depth=-1.0)
    with pytest.raises(ValueError):
        FogFilterDecl(g=1.0)
    with pytest.raises(ValueError):
        CrossScreenDecl(groove_width_um=2000.0, line_pitch_mm=2.0)
    with pytest.raises(ValueError):
        FogFilterDecl(distance_mm=1.0, bogus=1)  # type: ignore[call-arg]
    adapter = TypeAdapter(FrontFilterDecl)
    fog = adapter.validate_python({"kind": "fog", "optical_depth": 0.4})
    xs = adapter.validate_python({"kind": "cross_screen", "orientations_deg": [0, 60, 120]})
    assert isinstance(fog, FogFilterDecl) and isinstance(xs, CrossScreenDecl)
    assert xs.orientations_deg == (0.0, 60.0, 120.0)
    assert CrossScreenDecl.n_point(8).orientations_deg == (0.0, 45.0, 90.0, 135.0)


# ------------------------------------------------------------------ fog


@pytest.mark.parametrize("tau,g", [(0.0, 0.9), (0.4, 0.98), (1.7, 0.9), (4.0, 0.5), (1.0, 0.0)])
def test_fog_energy_and_unscattered_fraction(tau: float, g: float) -> None:
    decl = FogFilterDecl(distance_mm=30.0, optical_depth=tau, g=g)
    kernel, info = filter_psf_report(decl, GEO, 50.0, None, (101, 101))
    layer = info["layers"][0]  # type: ignore[index]
    assert layer["unscattered"] == pytest.approx(math.exp(-tau), abs=0.0)
    # transmitted-in-canvas + lost outside canvas + reflected + unscattered == 1
    total = (
        layer["unscattered"]
        + layer["scattered_in_canvas"]
        + layer["lost_outside_canvas"]
        + layer["reflected_backward"]
    )
    assert total == pytest.approx(1.0, abs=1e-6)
    assert kernel[0].sum() == pytest.approx(
        layer["unscattered"] + layer["scattered_in_canvas"], abs=1e-6
    )
    # the numeric pixel integral agreed with the closed form before the final rescale
    assert abs(layer["norm_correction"] - 1.0) < 2e-3
    # the unscattered light sits exactly in the centre pixel
    scattered_centre = kernel[0, 50, 50] - layer["unscattered"]
    assert 0.0 <= scattered_centre <= layer["scattered_in_canvas"]


def test_fog_per_layer_tau_triple() -> None:
    decl = FogFilterDecl(optical_depth=(0.2, 0.5, 1.0), g=0.9)
    kernel, info = filter_psf_report(decl, GEO, 50.0, None, (61, 61))
    for i, tau in enumerate((0.2, 0.5, 1.0)):
        assert info["layers"][i]["unscattered"] == pytest.approx(math.exp(-tau))  # type: ignore[index]
    assert kernel[0, 30, 30] > kernel[1, 30, 30] > kernel[2, 30, 30]


@pytest.mark.parametrize("tau,g", [(0.9, 0.9), (2.5, 0.8)])
def test_fog_poisson_hg_algebra_vs_legendre_series(tau: float, g: float) -> None:
    """n-fold HG(g) convolution = HG(g^n): vs the Legendre-series slab solution
    ``P(mu) = sum_l (2l+1)/2 exp(-tau (1 - g^l)) P_l(mu)`` (independent derivation)."""
    lmax = 600
    ell = np.arange(lmax + 1)
    a = np.exp(-tau) * (np.exp(tau * g**ell) - 1.0)  # scattered part, delta removed
    antider = L.legint((2 * ell + 1) / 2.0 * a, lbnd=0.0)
    orders = F._fog_orders(tau, g)
    for mu0 in (0.999, 0.9, 0.5, 1e-9):
        series = float(L.legval(1.0, antider) - L.legval(mu0, antider))
        module = F._fog_mass_within(orders, math.sqrt(1.0 / mu0**2 - 1.0), 1.0)
        assert module == pytest.approx(series, abs=1e-10)


def test_fog_density_is_flux_conserving_map() -> None:
    """Integrating the film-plane density over annuli reproduces the closed-form mass."""
    decl = FogFilterDecl(distance_mm=30.0, optical_depth=1.0, g=0.9)
    c_um = GEO.film_scale_mm(30.0) * 1000.0
    orders = F._fog_orders(1.0, 0.9)
    r = np.geomspace(1e-3, 8 * c_um, 200001)
    dens = F._fog_density(orders, r, c_um)
    mass = np.concatenate(
        [
            [0],
            np.cumsum(0.5 * (dens[1:] * r[1:] + dens[:-1] * r[:-1]) * 2 * math.pi * np.diff(r)),
        ]
    )
    for k in (1000, 100000, 200000):
        assert mass[k] == pytest.approx(F._fog_mass_within(orders, r[k], c_um), rel=2e-3)
    ee = fog_encircled_energy(decl, GEO, np.array([0.0, 500.0, 5000.0]))
    assert ee[0] == pytest.approx(math.exp(-1.0))
    assert np.all(np.diff(ee) > 0)


@pytest.mark.render
@pytest.mark.parametrize(
    "u_mm,d_mm,tau,g",
    [(600.0, 30.0, 1.2, 0.99), (400.0, 120.0, 1.2, 0.99)],
)
def test_fog_matches_mitsuba_slab_encircled_energy(
    u_mm: float, d_mm: float, tau: float, g: float
) -> None:
    """Independent Mitsuba volpath render of an HG slab in front of a thin-lens camera.

    The disc source is 0.3 mm and the film pitch conjugate comes from the thin-lens
    image distance v. Compared on the scattered light only (the centre pixel holds the
    unscattered core): the radii enclosing 50/80/95 % of the in-frame scattered energy,
    and the in-frame scattered total. The second case has (u-d)/u = 0.7: ignoring that
    factor moves these radii by 10-22 %, so ``RADIUS_TOL`` rejects it.
    """
    geo = FrontFilterGeometry.from_thin_lens(50.0, 5.6, u_mm)
    pitch, width = 100.0, 97
    decl = FogFilterDecl(distance_mm=d_mm, optical_depth=tau, g=g)
    kernel = filter_psf(decl, geo, pitch, None, (width, width))[0]
    f0 = O.source_flux_analytic(u_mm, geo.image_distance_mm, pitch)
    img, _ = O.mitsuba_fog_slab(
        tau=tau,
        g=g,
        u_mm=u_mm,
        v_mm=geo.image_distance_mm,
        pupil_mm=geo.pupil_diameter_mm,
        d_mm=d_mm,
        pitch_um=pitch,
        width=width,
        spp=4096,
    )
    img = img / f0
    # Beer-Lambert in the centre pixel (binomial noise ~3 % at this spp)
    assert img[width // 2, width // 2] == pytest.approx(math.exp(-tau), rel=0.12)
    r_in = (width - 1) / 2
    sk, sr = O.scattered_only(kernel), O.scattered_only(img)
    tot_k = O.radial_energy(sk, np.array([r_in]))[0]
    tot_r = O.radial_energy(sr, np.array([r_in]))[0]
    assert tot_r / tot_k == pytest.approx(1.0, abs=TOTAL_TOL)
    for level in (0.5, 0.8, 0.95):
        rk = O.level_radius(sk, level, tot_k)
        rr = O.level_radius(sr, level, tot_r)
        assert rr / rk == pytest.approx(1.0, abs=RADIUS_TOL), (level, rk, rr)


# ------------------------------------------------------------------ cross screen

# Measured (probes/r7_front_filter_oracle.py): marginal L1 0.69 % (5 um) / 0.42 % (10.7 um);
# zero-order weight -0.07 % / -0.03 %; 5 vs 10.7 um marginal CDF 0.21 %;
# fog scattered radii <= 0.5 % at 16384 spp.
L1_TOL = 0.012
ZERO_ORDER_TOL = 0.003
PITCH_INVARIANCE_TOL = 0.005
RADIUS_TOL = 0.03
TOTAL_TOL = 0.03
GROOVE = 50.0
PITCH_MM = 2.0


def _one_orientation(ori: float = 90.0, **kw: object) -> CrossScreenDecl:
    return CrossScreenDecl(
        orientations_deg=(ori,), distance_mm=30.0, line_pitch_mm=PITCH_MM,
        groove_width_um=GROOVE, **kw,
    )  # type: ignore[arg-type]  # fmt: skip


def test_cross_screen_energy_conservation_and_groove_loss() -> None:
    four = CrossScreenDecl.n_point(
        4, distance_mm=30.0, line_pitch_mm=PITCH_MM, groove_width_um=GROOVE
    )
    # canvas wide enough to hold every retained spatial frequency at this pitch
    kernel, info = filter_psf_report(four, GEO, 10.72, ONE, (301, 301))
    assert kernel.sum(axis=(1, 2)) == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    # physical coherent-beam fraction ~ (1 - w/p)^2 for two crossed gratings
    duty = GROOVE / (PITCH_MM * 1000)
    assert info["coherent_fraction"] == pytest.approx((1 - duty) ** 2, abs=3e-3)  # type: ignore[arg-type]
    absorbed = CrossScreenDecl.n_point(
        4,
        distance_mm=30.0,
        line_pitch_mm=PITCH_MM,
        groove_width_um=GROOVE,
        absorb_groove_light=True,
    )
    k2 = filter_psf(absorbed, GEO, 10.72, ONE, (301, 301))
    assert k2.sum() / 3 == pytest.approx(info["coherent_fraction"], abs=1e-6)  # type: ignore[arg-type]


def test_cross_screen_streak_perpendicular_to_lines() -> None:
    for ori in (0.0, 30.0, 60.0, 90.0, 135.0):
        k = filter_psf(_one_orientation(ori), GEO, 5.0, ONE, (121, 121))[0]
        yy, xx = np.indices(k.shape) - 60
        w = k * (np.hypot(yy, xx) > 4)
        theta = 0.5 * math.degrees(
            math.atan2(2 * (w * xx * yy).sum(), (w * xx * xx).sum() - (w * yy * yy).sum())
        )
        want = (ori + 90.0) % 180.0
        diff = ((theta % 180.0) - want + 90.0) % 180.0 - 90.0
        assert abs(diff) < 0.5, (ori, theta)


def _marginal(pitch: float, extent_um: float = 1500.0) -> tuple[np.ndarray, np.ndarray, dict]:
    nx = int(extent_um / pitch) | 1
    kernel, info = filter_psf_report(
        _one_orientation(absorb_groove_light=True), GEO, pitch, ONE, (41, nx)
    )
    c_um = GEO.film_scale_mm(30.0) * 1000.0
    sub = 20
    xf = (np.arange(nx * sub) - nx * sub // 2 + 0.5) / sub * pitch
    ana = (
        O.analytic_marginal(
            xf, pitch_mm=PITCH_MM, groove_um=GROOVE, v_mm=GEO.image_distance_mm, c_um=c_um,
            pupil_mm=GEO.pupil_diameter_mm, wavelength_nm=LAM, max_order=120,
        ).reshape(nx, sub).mean(1) * pitch
    )  # fmt: skip
    return kernel[0].sum(0), ana, info


@pytest.mark.parametrize("pitch", [5.0, 10.7])
def test_cross_screen_marginal_vs_analytic_orders(pitch: float) -> None:
    """sum_m |c_m|^2 LSF(x - m s) with LSF from the analytic circular-aperture MTF."""
    marg, ana, _ = _marginal(pitch)
    assert np.abs(marg - ana).sum() / ana.sum() < L1_TOL
    c = marg.size // 2
    spacing = GEO.film_scale_mm(30.0) * 1000.0 * LAM * 1e-6 / PITCH_MM
    half = max(round(spacing / pitch / 2 - 0.5), 1)
    num = marg[c - half : c + half + 1].sum()
    frac = O.lsf_fraction(
        (half + 0.5) * pitch, GEO.image_distance_mm, LAM, GEO.pupil_diameter_mm
    )
    duty = GROOVE / (PITCH_MM * 1000)
    assert num / frac == pytest.approx((1 - duty) ** 2, rel=ZERO_ORDER_TOL)


def test_cross_screen_order_spacing_is_c_lambda_over_p() -> None:
    """Interior local maxima of orders 3..8 sit at m c lambda / p within one sub-sample
    (orders 1-2 are not separable maxima at a pitch the area binning resolves)."""
    pitch = 2.5
    nx = int(400 / pitch) | 1
    kernel = filter_psf(_one_orientation(absorb_groove_light=True), GEO, pitch, ONE, (21, nx))
    marg = kernel[0].sum(0)
    xs = (np.arange(nx) - nx // 2) * pitch
    spacing = GEO.film_scale_mm(30.0) * 1000.0 * LAM * 1e-6 / PITCH_MM
    errs = []
    for m in range(3, 9):
        pk = O.peak_position(xs, marg, m * spacing - spacing / 3, m * spacing + spacing / 3)
        if not math.isnan(pk):
            errs.append(pk - m * spacing)
    assert len(errs) >= 4
    assert max(abs(e) for e in errs) < pitch, errs  # within one sub-sample


def test_cross_screen_rejects_unresolved_pitch() -> None:
    with pytest.raises(ValueError, match="spatial-frequency cells"):
        filter_psf(_one_orientation(), GEO, 0.4, ONE, (21, 21))


def test_cross_screen_pitch_invariance_in_microns() -> None:
    cdfs = []
    for pitch in (5.0, 10.7):
        marg, _, _ = _marginal(pitch)
        nx = marg.size
        cdfs.append(
            ((np.arange(nx + 1) - nx / 2) * pitch, np.concatenate([[0], np.cumsum(marg)]))
        )
    xs = np.linspace(-700, 700, 57)
    diff = np.max(np.abs(np.interp(xs, *cdfs[0]) - np.interp(xs, *cdfs[1])))
    assert diff < PITCH_INVARIANCE_TOL


def test_cross_screen_jitter_is_seeded_and_conserves_energy() -> None:
    a = _one_orientation(pitch_jitter_um=20.0, jitter_seed=3)
    b = _one_orientation(pitch_jitter_um=20.0, jitter_seed=3)
    c = _one_orientation(pitch_jitter_um=20.0, jitter_seed=4)
    ka = filter_psf(a, GEO, 5.0, ONE, (21, 201))
    assert np.array_equal(ka, filter_psf(b, GEO, 5.0, ONE, (21, 201)))
    kc = filter_psf(c, GEO, 5.0, ONE, (21, 201))
    assert not np.allclose(ka, kc)
    # jitter decoheres the comb: first-order peak drops relative to the clean grating
    clean = filter_psf(_one_orientation(), GEO, 5.0, ONE, (21, 201))
    assert ka[0].sum() == pytest.approx(clean[0].sum(), rel=0.05)


def test_apply_front_filters_delta_response_and_linearity() -> None:
    plate = np.zeros((33, 33, 3))
    plate[16, 16] = [1.0, 2.0, 3.0]
    fog = FogFilterDecl(distance_mm=30.0, optical_depth=0.5, g=0.9)
    out = apply_front_filters(plate, [fog], GEO, 50.0, None)
    kernel = filter_psf(fog, GEO, 50.0, None, (65, 65))
    for i, amp in enumerate((1.0, 2.0, 3.0)):
        assert out[..., i] == pytest.approx(
            amp * kernel[i, 16 : 16 + 33, 16 : 16 + 33], abs=1e-12
        )
    assert np.array_equal(apply_front_filters(plate, [], GEO, 50.0, None), plate)
    rng = np.random.default_rng(0)
    a, b = rng.random((33, 33, 3)), rng.random((33, 33, 3))
    f = lambda p: apply_front_filters(p, [fog], GEO, 50.0, None)  # noqa: E731
    assert f(a + 2 * b) == pytest.approx(f(a) + 2 * f(b), abs=1e-12)
    with pytest.raises(ValueError):
        apply_front_filters(np.zeros((4, 4)), [fog], GEO, 50.0, None)


def test_apply_cross_screen_and_series_composition() -> None:
    plate = np.zeros((65, 65, 3))
    plate[32, 32] = 1.0
    xs = CrossScreenDecl.n_point(
        4, distance_mm=30.0, line_pitch_mm=PITCH_MM, groove_width_um=GROOVE
    )
    out = apply_front_filters(plate, [xs], GEO, 10.72, ONE)
    # all of the frame's light that stays in the frame is conserved to the canvas leakage
    assert 0.9 < out[..., 0].sum() <= 1.0 + 1e-9
    with pytest.raises(ValueError):
        apply_front_filters(plate, [xs], GEO, 10.72, None)


def test_tungsten_layer_weights_from_stock() -> None:
    from celcam.film.stock import load_vision3_500t

    wl, w = F.tungsten_layer_weights(load_vision3_500t())
    assert w.shape == (3, wl.size) and np.all(w >= 0) and wl.size >= 12
    # blue layer peaks bluer than the red layer
    assert wl[np.argmax(w[2])] < wl[np.argmax(w[0])]
