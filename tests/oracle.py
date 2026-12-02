"""Independent oracles for the lens-front filters (shared by tests and the R7 probe)."""

from __future__ import annotations

import math
import time

import numpy as np

# ---------------------------------------------------------------- Mitsuba fog slab


def mitsuba_fog_slab(
    *,
    tau: float,
    g: float,
    u_mm: float,
    v_mm: float,
    pupil_mm: float,
    d_mm: float,
    pitch_um: float,
    width: int,
    spp: int,
    slab: bool = True,
    thickness_mm: float = 2.0,
    source_radius_mm: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Render a small disc source through a homogeneous HG slab with a thin-lens camera.

    Scene units are millimetres (the sheet is sub-millimetre-critical; see CONVENTIONS).
    The Mitsuba ``thinlens`` sensor images the focal plane (z = u) with pixel size
    ``u * pitch / v``, which makes one pixel the object-side conjugate of one film pixel
    at pitch ``pitch_um`` and image distance ``v``. The source is a *disk* emitter: a
    sphere area emitter's NEE from inside a medium measured up to +40 % biased at this
    scale (d-dependent, erratic), a disk agrees with the closed-form single-scatter
    radiance to 0.1-0.6 %. Returns ``(image[h, w] of the flat band, seconds)``.
    """
    import drjit as dr
    import mitsuba as mi

    from celcam.determinism import configure

    configure("llvm_ad_spectral")
    pitch_mm = pitch_um * 1e-3
    fov = 2.0 * math.degrees(math.atan(width * pitch_mm / (2.0 * v_mm)))
    scene: dict = {
        "type": "scene",
        "integrator": {"type": "volpath", "max_depth": 96, "rr_depth": 60},
        "sensor": {
            "type": "thinlens",
            "to_world": mi.ScalarTransform4f().look_at(
                origin=[0, 0, 0], target=[0, 0, 1], up=[0, 1, 0]
            ),
            "fov": fov,
            "fov_axis": "x",
            "aperture_radius": pupil_mm / 2.0,
            "focus_distance": u_mm,
            "near_clip": 1e-3,
            "far_clip": 1e5,
            "film": {
                "type": "specfilm",
                "width": width,
                "height": width,
                "rfilter": {"type": "box"},
                "band": {"type": "irregular", "wavelengths": "400,700", "values": "1,1"},
            },
            "sampler": {"type": "independent", "sample_count": spp},
        },
        "src": {
            "type": "disk",
            "to_world": mi.ScalarTransform4f()
            .translate([0, 0, u_mm])
            .rotate([1, 0, 0], 180)
            .scale([source_radius_mm, source_radius_mm, 1]),
            "bsdf": {"type": "null"},
            "emitter": {"type": "area", "radiance": {"type": "uniform", "value": 1.0}},
        },
    }
    if slab:
        scene["slab"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f()
            .translate([0, 0, d_mm])
            .scale([400, 400, thickness_mm / 2.0]),
            "bsdf": {"type": "null"},
            "interior": {
                "type": "homogeneous",
                "sigma_t": tau / thickness_mm,
                "albedo": 0.999999,
                "phase": {"type": "hg", "g": g},
            },
        }
    start = time.perf_counter()
    img = mi.render(mi.load_dict(scene), spp=spp, seed=seed)  # ty: ignore[invalid-argument-type]
    dr.eval(img)
    dr.sync_thread()
    return np.array(img)[..., 0].astype(np.float64), time.perf_counter() - start


def source_flux_analytic(
    u_mm: float, v_mm: float, pitch_um: float, source_radius_mm: float = 0.3
) -> float:
    """Sum of the no-filter image (flat 400-700 nm band = 300 nm wide, L = 1)."""
    pixel_mm = pitch_um * 1e-3 * u_mm / v_mm
    return 300.0 * math.pi * source_radius_mm**2 / pixel_mm**2


def radial_energy(image: np.ndarray, radii_px: np.ndarray) -> np.ndarray:
    """Cumulative sum of ``image`` over pixels whose centre lies within each radius."""
    h, w = image.shape
    r = np.hypot(*(np.indices((h, w)) - np.array([h // 2, w // 2])[:, None, None]))
    return np.array([image[r <= x].sum() for x in radii_px])


def scattered_only(image: np.ndarray) -> np.ndarray:
    """Copy with the centre pixel zeroed: it holds the unscattered (delta) core, whose
    delta-tracking estimate is binomially noisy (about 3 % at 4096 spp); Beer-Lambert is
    checked on its own."""
    out = image.copy()
    out[image.shape[0] // 2, image.shape[1] // 2] = 0.0
    return out


def level_radius(image: np.ndarray, level: float, total: float) -> float:
    """Radius (px) at which the encircled energy reaches ``level * total``.

    The cumulative energy is tabulated at integer radii (pixel centres within R) and
    interpolated linearly, which removes the pixel-centre quantisation of single rings.
    """
    h, w = image.shape
    r = np.hypot(*(np.indices((h, w)) - np.array([h // 2, w // 2])[:, None, None]))
    edges = np.arange(0.0, r.max() + 1.0)
    cum = np.array([image[r <= e].sum() for e in edges])
    target = level * total
    k = int(np.searchsorted(cum, target))
    if k == 0:
        return 0.0
    k = min(k, edges.size - 1)
    f = (target - cum[k - 1]) / (cum[k] - cum[k - 1]) if cum[k] > cum[k - 1] else 0.0
    return float(edges[k - 1] + f)


# ---------------------------------------------------------------- cross screen


def circular_lsf(
    x_um: np.ndarray, v_mm: float, wavelength_nm: float, pupil_mm: float
) -> np.ndarray:
    """Line-spread function (per um, unit area) of a diffraction-limited circular aperture.

    Inverse Fourier transform of the analytic MTF
    ``(2/pi)(acos(f) - f sqrt(1-f^2))``, cutoff ``f_c = D / (lambda v)``. Independent of
    the module's FFT of the pupil.
    """
    fc_per_um = pupil_mm / (wavelength_nm * 1e-6 * v_mm) * 1e-3  # cycles / um
    f = np.linspace(0.0, 1.0, 2001)
    mtf = (2.0 / math.pi) * (np.arccos(f) - f * np.sqrt(1.0 - f * f))
    df = f[1] - f[0]
    # lsf(x) = 2 * fc * integral_0^1 mtf(f) cos(2 pi f fc x) df
    arg = 2.0 * math.pi * fc_per_um * np.outer(np.abs(x_um), f)
    w = np.full(f.size, df)
    w[0] = w[-1] = df / 2
    return 2.0 * fc_per_um * (np.cos(arg) * (mtf * w)).sum(axis=1)


def grating_order_coeffs(duty: float, orders: np.ndarray, groove_t: float = 0.0) -> np.ndarray:
    """|c_m|^2 of an amplitude grating with groove fraction ``duty`` (amplitude t_g)."""
    m = np.asarray(orders, dtype=np.float64)
    a = 1.0 - groove_t
    c = np.where(m == 0, 1.0 - a * duty, -a * duty * np.sinc(m * duty))
    return c**2


def analytic_marginal(
    x_um: np.ndarray,
    *,
    pitch_mm: float,
    groove_um: float,
    v_mm: float,
    c_um: float,
    pupil_mm: float,
    wavelength_nm: float,
    max_order: int = 400,
    groove_t: float = 0.0,
) -> np.ndarray:
    """Marginal (summed over the cross-streak axis) PSF of a one-orientation grating, per um.

    ``sum_m |c_m|^2 LSF(x - m * c * lambda / p)``; sums to ``1 - w/p`` (amplitude
    grating, groove transmission 0) when integrated over all x.
    """
    duty = groove_um / (pitch_mm * 1e3)
    orders = np.arange(-max_order, max_order + 1)
    weights = grating_order_coeffs(duty, orders, groove_t)
    spacing_um = c_um * wavelength_nm * 1e-6 / pitch_mm  # c[um] * lambda[mm] / p[mm]
    reach = float(np.max(np.abs(x_um))) + max_order * spacing_um + 5.0
    table_x = np.arange(0.0, reach, 0.25)
    table = circular_lsf(table_x, v_mm, wavelength_nm, pupil_mm)
    out = np.zeros_like(x_um)
    for m, wm in zip(orders, weights, strict=True):
        out += wm * np.interp(np.abs(x_um - m * spacing_um), table_x, table)
    return out


def lsf_fraction(
    half_width_um: float, v_mm: float, wavelength_nm: float, pupil_mm: float
) -> float:
    """Fraction of a diffraction-limited circular-aperture line spread within +-half_width."""
    x = np.linspace(0.0, half_width_um, 4001)
    lsf = circular_lsf(x, v_mm, wavelength_nm, pupil_mm)
    return float(2.0 * np.trapezoid(lsf, x))


def peak_position(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float:
    """Sub-sample position of the tallest *local* maximum of y(x) in [lo, hi].

    Interior local maxima only (a monotone tail running into the window edge is not a
    peak); 3-point parabola refinement. Returns NaN if the window holds no maximum.
    """
    idx = np.where((x >= lo) & (x <= hi))[0]
    idx = idx[(idx > 0) & (idx < len(y) - 1)]
    idx = idx[(y[idx] > y[idx - 1]) & (y[idx] >= y[idx + 1])]
    if idx.size == 0:
        return float("nan")
    k = idx[np.argmax(y[idx])]
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    denom = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    return float(x[k] + off * (x[1] - x[0]))
