"""R7-B oracle probe: lens-front filters (fog / cross screen) against independent checks.

Run (CPU, ~3 min)::

    uv run python probes/r7_front_filter_oracle.py [--out runs/sprint/r7/front_filter]

Writes ``r7_front_filter_oracle.json`` (the numbers quoted in CONVENTIONS "Lens-front
filters (R7)") and ``psf_contact_sheet.png`` (log-scale per-layer PSFs) under ``--out``.

Checks, all against something that is not the module's own FFT/closed form:

* fog: the PSF's encircled-energy curve vs a Mitsuba ``volpath`` render of a
  homogeneous HG slab at distance d in front of a ``thinlens`` camera imaging a small
  disc (tests the angle -> film mapping ``r = v tan(theta) (u-d)/u``); plus the
  Legendre-series transport solution for the Poisson / HG(g^n) algebra;
* cross screen: order spacing ``c lambda / p``, zero-order weight ``(1-w/p)^2``, the
  streak marginal vs ``sum_m |c_m|^2 LSF(x - m s)`` with the LSF from the analytic
  circular-aperture MTF, streak direction, invariance across film pitch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import oracle as O
from celcam.film.stock import load_vision3_500t
from celcam.optics.front_filter import (
    CrossScreenDecl,
    FogFilterDecl,
    FrontFilterGeometry,
    filter_psf,
    filter_psf_report,
    tungsten_layer_weights,
)

FOG_CONFIGS = {
    # name: geometry, d, tau, g, pitch, width, spp
    "A_f50_u600_d30": dict(efl=50.0, n=5.6, u=600.0, d=30.0, tau=1.2, g=0.99),
    "B_f50_u1200_d60": dict(efl=50.0, n=5.6, u=1200.0, d=60.0, tau=1.5, g=0.97),
    # (u-d)/u = 0.7: the case that would expose a missing (u-d)/u factor
    "C_f50_u400_d120": dict(efl=50.0, n=5.6, u=400.0, d=120.0, tau=1.2, g=0.99),
}
FOG_PITCH_UM = 100.0  # coarse on purpose: the glow must fit the frame (see CONVENTIONS)
FOG_WIDTH = 129
FOG_SPP = 16384
LEVELS = (0.5, 0.8, 0.95)


def fog_vs_mitsuba(cfg: dict, seeds: tuple[int, ...] = (0, 1)) -> dict:
    geo = FrontFilterGeometry.from_thin_lens(cfg["efl"], cfg["n"], cfg["u"])
    decl = FogFilterDecl(distance_mm=cfg["d"], optical_depth=cfg["tau"], g=cfg["g"])
    w = FOG_WIDTH
    kernel = filter_psf(decl, geo, FOG_PITCH_UM, None, (w, w))[0]
    f0_analytic = O.source_flux_analytic(
        geo.object_distance_mm, geo.image_distance_mm, FOG_PITCH_UM
    )
    renders = []
    for seed in seeds:
        img, secs = O.mitsuba_fog_slab(
            tau=cfg["tau"], g=cfg["g"], u_mm=cfg["u"], v_mm=geo.image_distance_mm,
            pupil_mm=geo.pupil_diameter_mm, d_mm=cfg["d"], pitch_um=FOG_PITCH_UM,
            width=w, spp=FOG_SPP, seed=seed,
        )  # fmt: skip
        renders.append(img / f0_analytic)
    ref, _ = O.mitsuba_fog_slab(
        tau=0.0, g=0.0, u_mm=cfg["u"], v_mm=geo.image_distance_mm,
        pupil_mm=geo.pupil_diameter_mm, d_mm=cfg["d"], pitch_um=FOG_PITCH_UM,
        width=w, spp=FOG_SPP, slab=False,
    )  # fmt: skip
    f0_render = float(ref.sum())
    out: dict = {
        "config": cfg,
        "pitch_um": FOG_PITCH_UM,
        "width_px": w,
        "spp": FOG_SPP,
        "F0_analytic": f0_analytic,
        "F0_render_noslab": f0_render,
        "render_seconds_last": secs,
    }
    r_probe = np.array([0, 2, 4, 8, 16, 32, 48, 64], dtype=float)
    ee_k = O.radial_energy(kernel, r_probe)
    per_seed = []
    for img in renders:
        ee_r = O.radial_energy(img, r_probe)
        per_seed.append(ee_r)
    ee_r = np.mean(per_seed, axis=0)
    out["radii_px"] = r_probe.tolist()
    out["EE_kernel"] = ee_k.tolist()
    out["EE_render"] = ee_r.tolist()
    out["EE_ratio_render_over_kernel"] = (ee_r / ee_k).tolist()
    out["EE_ratio_seed_spread"] = float(np.ptp([p[-1] for p in per_seed]) / ee_r[-1])
    # Radii enclosing 50/80/95 % of the in-frame *scattered* energy (centre pixel, the
    # noisy unscattered core, excluded from both).
    mean_img = np.mean(renders, axis=0)
    r_in = (w - 1) / 2.0
    sk, sr = O.scattered_only(kernel), O.scattered_only(mean_img)
    tot_k = float(O.radial_energy(sk, np.array([r_in]))[0])
    tot_r = float(O.radial_energy(sr, np.array([r_in]))[0])
    out["inscribed_scattered_total"] = {
        "kernel": tot_k,
        "render": tot_r,
        "ratio": tot_r / tot_k,
    }
    out["centre_pixel"] = {
        "kernel": float(kernel[w // 2, w // 2]),
        "render": float(mean_img[w // 2, w // 2]),
        "exp_minus_tau": math.exp(-cfg["tau"]),
    }
    radii = {}
    for lv in LEVELS:
        rk = O.level_radius(sk, lv, tot_k)
        rr = O.level_radius(sr, lv, tot_r)
        radii[f"{lv:g}"] = {"kernel_px": rk, "render_px": rr, "ratio": rr / rk}
    out["scattered_level_radii"] = radii
    # What a missing (u-d)/u factor would have predicted, for scale:
    bad_geo = FrontFilterGeometry(
        geo.image_distance_mm * cfg["u"] / (cfg["u"] - cfg["d"]),
        cfg["u"],
        geo.pupil_diameter_mm,
    )
    bk = O.scattered_only(filter_psf(decl, bad_geo, FOG_PITCH_UM, None, (w, w))[0])
    tot_b = float(O.radial_energy(bk, np.array([r_in]))[0])
    out["if_factor_ignored_radius_ratio"] = {
        f"{lv:g}": O.level_radius(sr, lv, tot_r) / O.level_radius(bk, lv, tot_b)
        for lv in LEVELS
    }
    return out


def legendre_check(tau: float, g: float, lmax: int = 400) -> dict:
    """Poisson/HG(g^n) algebra vs the Legendre-series solution of thin-slab transport.

    Exact transmitted+scattered angular distribution of a non-absorbing slab with
    isotropic-in-azimuth scattering: coefficient of P_l is ``exp(-tau (1 - g^l))``.
    """
    from numpy.polynomial import legendre as L

    from celcam.optics import front_filter as F

    ell = np.arange(lmax + 1)
    a = np.exp(-tau) * (np.exp(tau * g**ell) - 1.0)  # scattered part: delta removed
    coef = (2 * ell + 1) / 2.0 * a
    antider = L.legint(coef, lbnd=0.0)  # integral from mu=0
    fwd_series = float(L.legval(1.0, antider))  # ∫_0^1
    orders = F._fog_orders(tau, g)
    fwd_module = F._fog_mass_within(orders, 1e30, 1.0)
    out = {
        "tau": tau,
        "g": g,
        "fwd_scattered_legendre": fwd_series,
        "fwd_scattered_module": fwd_module,
    }
    for mu0 in (0.99, 0.9, 0.5):
        series = float(L.legval(1.0, antider) - L.legval(mu0, antider)) + 0.0
        # ∫_{mu0}^1 = F(1) - F(mu0) with F the antiderivative from 0
        r_um = 1.0 * math.sqrt(1.0 / mu0**2 - 1.0)  # c = 1 um
        out[f"mass_mu_gt_{mu0}"] = {
            "legendre": series,
            "module": F._fog_mass_within(orders, r_um, 1.0),
        }
    return out


def cross_screen_checks() -> dict:
    geo = FrontFilterGeometry.from_thin_lens(50.0, 5.6, 744.5)
    lam = 550.0
    one = (np.array([lam]), np.ones((3, 1)))
    pitch_mm, groove_um, d_mm = 2.0, 50.0, 30.0
    res: dict = {"geometry": geo.__dict__, "wavelength_nm": lam, "line_pitch_mm": pitch_mm,
                 "groove_um": groove_um, "filter_distance_mm": d_mm}  # fmt: skip
    base = CrossScreenDecl(
        orientations_deg=(90.0,), distance_mm=d_mm, line_pitch_mm=pitch_mm,
        groove_width_um=groove_um, absorb_groove_light=True,
    )  # fmt: skip
    c_um = geo.film_scale_mm(d_mm) * 1000.0
    spacing_um = c_um * lam * 1e-6 / pitch_mm
    res["order_spacing_um_predicted"] = spacing_um
    duty = groove_um / (pitch_mm * 1000)

    # --- marginals at two pitches
    cdfs = {}
    for pitch in (5.0, 10.7):
        nx = int(1500 / pitch) | 1
        kernel, info = filter_psf_report(base, geo, pitch, one, (41, nx))
        marg = kernel[0].sum(0)
        sub = 40
        xf = (np.arange(nx * sub) - nx * sub // 2 + 0.5) / sub * pitch
        ana = O.analytic_marginal(
            xf, pitch_mm=pitch_mm, groove_um=groove_um, v_mm=geo.image_distance_mm,
            c_um=c_um, pupil_mm=geo.pupil_diameter_mm, wavelength_nm=lam, max_order=120,
        ).reshape(nx, sub).mean(1) * pitch  # fmt: skip
        c = nx // 2
        zero_w = max(round(spacing_um / pitch / 2 - 0.5), 1)
        entry = {
            "sum_numeric": float(marg.sum()),
            "sum_analytic": float(ana.sum()),
            "L1_relative": float(np.abs(marg - ana).sum() / ana.sum()),
            "zero_order_window_px": zero_w,
            "zero_order_numeric": float(marg[c - zero_w : c + zero_w + 1].sum()),
            "zero_order_analytic": float(ana[c - zero_w : c + zero_w + 1].sum()),
            "coherent_fraction": info["coherent_fraction"],
            "coherent_fraction_analytic_1_minus_w_over_p": 1.0 - duty,
            "zero_order_weight_analytic_(1-w/p)^2": (1.0 - duty) ** 2,
        }
        frac = O.lsf_fraction(
            (zero_w + 0.5) * pitch, geo.image_distance_mm, lam, geo.pupil_diameter_mm
        )
        entry["zero_order_weight_estimate"] = entry["zero_order_numeric"] / frac
        entry["zero_order_weight_estimate_rel_err"] = (
            entry["zero_order_weight_estimate"] / (1.0 - duty) ** 2 - 1.0
        )
        entry["zero_order_rel_err"] = (
            entry["zero_order_numeric"] / entry["zero_order_analytic"] - 1
        )
        cdfs[pitch] = (
            (np.arange(nx + 1) - nx / 2) * pitch,
            np.concatenate([[0], np.cumsum(marg)]),
        )
        res[f"marginal_pitch_{pitch:g}"] = entry
    # --- pitch invariance: marginal CDF at common positions (um)
    xs = np.linspace(-700, 700, 57)
    cd = [np.interp(xs, *cdfs[p]) for p in (5.0, 10.7)]
    res["pitch_invariance_max_cdf_diff_5_vs_10.7"] = float(np.max(np.abs(cd[0] - cd[1])))

    # --- order spacing: peak positions at a fine pitch vs nominal m c lambda / p and vs
    #     the analytic marginal's own peaks (neighbour tails shift true peaks slightly)
    pitch = 2.5
    nx = int(400 / pitch) | 1
    kernel = filter_psf(base, geo, pitch, one, (21, nx))
    marg = kernel[0].sum(0)
    xs_ = (np.arange(nx) - nx // 2) * pitch
    sub = 20
    xf = (np.arange(nx * sub) - nx * sub // 2 + 0.5) / sub * pitch
    ana = O.analytic_marginal(
        xf, pitch_mm=pitch_mm, groove_um=groove_um, v_mm=geo.image_distance_mm,
        c_um=c_um, pupil_mm=geo.pupil_diameter_mm, wavelength_nm=lam, max_order=120,
    ).reshape(nx, sub).mean(1)  # fmt: skip
    nominal, vs_ana = [], []
    for m in range(3, 9):
        lo, hi = m * spacing_um - spacing_um / 3, m * spacing_um + spacing_um / 3
        pk = O.peak_position(xs_, marg, lo, hi)
        pk_a = O.peak_position(xs_, ana, lo, hi)
        nominal.append(pk - m * spacing_um)
        vs_ana.append(pk - pk_a)
    res["order_peak_minus_nominal_um_m3_to_m8"] = nominal
    res["order_peak_minus_analytic_peak_um_m3_to_m8"] = vs_ana
    res["order_peak_err_max_um"] = float(np.max(np.abs(nominal)))
    res["order_peak_vs_analytic_max_um"] = float(np.max(np.abs(vs_ana)))
    res["subsample_pitch_um"] = pitch

    # --- streak direction
    ang = {}
    for ori in (0.0, 30.0, 60.0, 90.0, 135.0):
        d1 = CrossScreenDecl(orientations_deg=(ori,), distance_mm=d_mm, line_pitch_mm=pitch_mm,
                             groove_width_um=groove_um)  # fmt: skip
        k = filter_psf(d1, geo, 5.0, one, (151, 151))[0]
        yy, xx = np.indices(k.shape) - 75
        m = np.hypot(yy, xx) > 4
        wgt = k * m
        cxx = (wgt * xx * xx).sum()
        cyy = (wgt * yy * yy).sum()
        cxy = (wgt * xx * yy).sum()
        theta = 0.5 * math.degrees(math.atan2(2 * cxy, cxx - cyy))  # principal axis from +x
        want = (ori + 90.0) % 180.0
        diff = ((theta % 180.0) - want + 90.0) % 180.0 - 90.0
        ang[f"{ori:g}"] = {
            "streak_axis_deg": theta % 180.0,
            "expected_deg": want,
            "err_deg": diff,
        }
    res["streak_direction"] = ang

    # --- 4-point, polychromatic, full-extent energy
    stock = load_vision3_500t()
    sw = tungsten_layer_weights(stock)
    four = CrossScreenDecl.n_point(4, distance_mm=d_mm, line_pitch_mm=pitch_mm,
                                   groove_width_um=groove_um)  # fmt: skip
    shape = (801, 801)
    k, info = filter_psf_report(four, geo, 10.72, sw, shape)
    extra = {kk: vv for kk, vv in info.items() if kk != "kernel_sum"}
    res["four_point_10.72um"] = {"kernel_sum": [float(k[i].sum()) for i in range(3)], **extra}
    res["tungsten_weights_nm"] = sw[0].tolist()
    return res


def write_sheet(path: Path) -> None:
    import mitsuba as mi

    stock = load_vision3_500t()
    sw = tungsten_layer_weights(stock)
    f, field_mm, gate_mm = 50.0, 304.8, 21.95
    u = f * (1 + field_mm / gate_mm)
    v = f * (1 + gate_mm / field_mm)
    geo = FrontFilterGeometry(v, u, f / 5.6)
    n = 385
    rows = []
    cases = [
        ("cross4_2mm_academy_10.72um", CrossScreenDecl.n_point(4, line_pitch_mm=2.0), 10.72),
        ("cross4_2mm_16mm_5.0um", CrossScreenDecl.n_point(4, line_pitch_mm=2.0), 5.0),
        ("fog1", FogFilterDecl.from_strength(1), 10.72),
        ("fog2", FogFilterDecl.from_strength(2), 10.72),
        ("fog3", FogFilterDecl.from_strength(3), 10.72),
    ]
    for _name, filt, pitch in cases:
        k = filter_psf(filt, geo, pitch, sw, (n, n))
        lg = np.clip((np.log10(np.maximum(k, 1e-12)) + 9.0) / 9.0, 0.0, 1.0)  # 1e-9 .. 1
        panels = [np.repeat(lg[i][..., None], 3, axis=2) for i in range(3)]
        rgb = np.stack([lg[0], lg[1], lg[2]], axis=-1)
        rows.append(np.concatenate([*panels, rgb], axis=1))
    sheet = (np.concatenate(rows, axis=0) * 255.0 + 0.5).astype(np.uint8)
    mi.Bitmap(sheet).write(str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/sprint/r7/front_filter")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    legendre = [legendre_check(0.9, 0.9), legendre_check(2.5, 0.8)]
    result: dict = {"cross_screen": cross_screen_checks(), "fog_legendre": legendre}
    if not args.skip_render:
        result["fog_vs_mitsuba"] = {
            name: fog_vs_mitsuba(cfg) for name, cfg in FOG_CONFIGS.items()
        }
    (out / "r7_front_filter_oracle.json").write_text(json.dumps(result, indent=1))
    write_sheet(out / "psf_contact_sheet.png")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
