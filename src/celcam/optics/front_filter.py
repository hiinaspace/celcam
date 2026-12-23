"""Lens-front filters (R7): a fog/diffusion filter and a cross-screen (star) filter.

Both are *physical elements* declared by their construction -- a scattering
optical depth and an angular phase function, or an engraved line pitch, groove
width and orientations. Their point spread on the film plane is derived from
those parameters by forward optics (see ``docs/CONVENTIONS.md`` section
"Lens-front filters (R7)"); there is no image-space sprite and no look slider.

Model. A filter is a thin element at distance ``d`` in front of the lens, near the
entrance pupil, so its effect is a shift-invariant (isoplanatic) convolution of the
linear film-layer exposure with a per-layer PSF on the film plane. A ray deviated by
angle ``theta`` at the filter lands at film displacement

    r = v * tan(theta) * (u - d) / u            (v image, u object distance)

which is derived (not assumed) in CONVENTIONS and verified against an independent
Mitsuba render in ``probes/r7_front_filter_oracle.py``.

Public API::

    FrontFilterGeometry(image_distance_mm, object_distance_mm, pupil_diameter_mm)
    FogFilterDecl, CrossScreenDecl           pydantic declarations (kind discriminator)
    filter_psf(filt, geometry, pitch_um, spectral_weights, shape) -> (3, kh, kw)
    apply_front_filters(plate, filters, geometry, pitch_um, spectral_weights) -> plate
    tungsten_layer_weights(stock, temperature_k, step_nm) -> (wavelengths_nm, weights[3, n])

Everything is float64 numpy (scipy is not a project dependency).
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

if TYPE_CHECKING:
    from celcam.film.stock import FilmStock

FloatArray = NDArray[np.float64]
SpectralWeights = tuple[FloatArray, FloatArray]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class FrontFilterGeometry:
    """Imaging geometry shared by every lens-front filter on one exposure.

    ``pupil_diameter_mm`` is the entrance-pupil diameter D (EFL / N paraxially).
    """

    image_distance_mm: float
    object_distance_mm: float
    pupil_diameter_mm: float

    def __post_init__(self) -> None:
        for name in ("image_distance_mm", "object_distance_mm", "pupil_diameter_mm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")

    @classmethod
    def from_thin_lens(
        cls, efl_mm: float, f_number: float, object_distance_mm: float
    ) -> FrontFilterGeometry:
        """Paraxial geometry: 1/v = 1/f - 1/u and D = f / N."""
        if object_distance_mm <= efl_mm:
            raise ValueError("object distance must exceed the focal length")
        v = 1.0 / (1.0 / efl_mm - 1.0 / object_distance_mm)
        return cls(v, object_distance_mm, efl_mm / f_number)

    def film_scale_mm(self, filter_distance_mm: float) -> float:
        """``c = v (u - d) / u``: film displacement per unit tan(theta), in mm."""
        if filter_distance_mm < 0.0 or filter_distance_mm >= self.object_distance_mm:
            raise ValueError(
                f"filter distance {filter_distance_mm} mm must be in "
                f"[0, u={self.object_distance_mm})"
            )
        u = self.object_distance_mm
        return self.image_distance_mm * (u - filter_distance_mm) / u

    def footprint_mm(self, filter_distance_mm: float) -> float:
        """Diameter of the point-source beam where it crosses the filter plane."""
        u = self.object_distance_mm
        return self.pupil_diameter_mm * (u - filter_distance_mm) / u


# --------------------------------------------------------------------------- declarations

# UNSOURCED PRIORS -- every number below is a declared guess, not a measurement.
# Strength labels ("Fog 1/2/3") are a vocabulary only; Tiffen/Harrison do not publish
# an optical depth or a phase function for them.
FOG_TAU_PRIOR: dict[int, float] = {1: 0.15, 2: 0.4, 3: 0.9}
FOG_G_PRIOR = 0.98
FILTER_DISTANCE_PRIOR_MM = 30.0
GROOVE_WIDTH_PRIOR_UM = 50.0
CROSS_SCREEN_PITCHES_MM = (1.0, 2.0, 3.0, 4.0)


class FogFilterDecl(_Base):
    """A clear sheet with suspended scatterers (fog / diffusion filter).

    ``optical_depth`` is the scattering optical depth tau (one number, or one per film
    layer R,G,B for a later spectral filter). The unscattered fraction is exp(-tau).
    ``g`` is the Henyey-Greenstein asymmetry of one scattering event. No absorption:
    the filter is energy conserving apart from light scattered backwards or out of
    the frame, which the PSF reports separately. All defaults are unsourced priors.
    """

    kind: Literal["fog"] = "fog"
    distance_mm: float = FILTER_DISTANCE_PRIOR_MM
    optical_depth: float | tuple[float, float, float] = FOG_TAU_PRIOR[2]
    g: float = FOG_G_PRIOR

    @field_validator("distance_mm")
    @classmethod
    def _d(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("distance_mm must be finite and >= 0")
        return v

    @field_validator("optical_depth")
    @classmethod
    def _tau(cls, v: float | tuple[float, float, float]) -> float | tuple[float, float, float]:
        for t in (v,) if isinstance(v, float | int) else v:
            if not math.isfinite(t) or t < 0.0 or t > 60.0:
                raise ValueError("optical_depth must be in [0, 60]")
        return v

    @field_validator("g")
    @classmethod
    def _g(cls, v: float) -> float:
        if not (-0.999 <= v <= 0.9999):
            raise ValueError("g must be in [-0.999, 0.9999]")
        return v

    @classmethod
    def from_strength(cls, strength: int, **kw: Any) -> FogFilterDecl:
        """Fog 1/2/3 with the *prior* optical depths in :data:`FOG_TAU_PRIOR`."""
        return cls(optical_depth=FOG_TAU_PRIOR[strength], **kw)

    def taus(self) -> tuple[float, float, float]:
        t = self.optical_depth
        if isinstance(t, tuple):
            return (float(t[0]), float(t[1]), float(t[2]))
        return (float(t),) * 3  # ty: ignore[invalid-return-type]


class CrossScreenDecl(_Base):
    """Optical glass engraved with parallel lines in N orientations (star filter).

    ``line_pitch_mm``: spacing of engraved lines (Tiffen-style grids come in 1, 2, 3
    and 4 mm; the *line spacing* reading of those names is recalled, not verified --
    see CONVENTIONS). ``groove_width_um`` is a PRIOR. ``groove_transmission`` is the
    amplitude transmission of a groove (default 0: groove light leaves the coherent
    beam). ``orientations_deg`` are line directions measured from the film x axis
    (columns) toward +y (rows, downward); a streak runs perpendicular to its lines.
    ``rotation_deg`` rotates the whole set. ``pitch_jitter_um`` is the RMS position
    error of each line (seeded). By default groove-hit light is renormalised back into
    the PSF (the PSF sums to 1 apart from the finite canvas); set
    ``absorb_groove_light`` to keep the physical coherent-beam fraction instead.
    """

    kind: Literal["cross_screen"] = "cross_screen"
    distance_mm: float = FILTER_DISTANCE_PRIOR_MM
    line_pitch_mm: float = 2.0
    groove_width_um: float = GROOVE_WIDTH_PRIOR_UM
    groove_transmission: float = 0.0
    orientations_deg: tuple[float, ...] = (0.0, 90.0)
    rotation_deg: float = 0.0
    pitch_jitter_um: float = 0.0
    jitter_seed: int = 0
    absorb_groove_light: bool = False

    @model_validator(mode="after")
    def _check(self) -> CrossScreenDecl:
        if not (self.distance_mm >= 0.0 and math.isfinite(self.distance_mm)):
            raise ValueError("distance_mm must be finite and >= 0")
        if not (self.line_pitch_mm > 0.0 and math.isfinite(self.line_pitch_mm)):
            raise ValueError("line_pitch_mm must be > 0")
        if not (0.0 < self.groove_width_um < self.line_pitch_mm * 1000.0 * 0.5):
            raise ValueError("groove_width_um must be in (0, pitch/2)")
        if not (0.0 <= self.groove_transmission <= 1.0):
            raise ValueError("groove_transmission must be in [0, 1]")
        if not self.orientations_deg:
            raise ValueError("at least one orientation is required")
        if self.pitch_jitter_um < 0.0:
            raise ValueError("pitch_jitter_um must be >= 0")
        return self

    @classmethod
    def n_point(cls, points: int, **kw: Any) -> CrossScreenDecl:
        """4-point = 2 orientations 90 deg apart; 6 -> 3; 8 -> 4."""
        if points not in (4, 6, 8):
            raise ValueError("points must be 4, 6 or 8")
        n = points // 2
        return cls(orientations_deg=tuple(180.0 * i / n for i in range(n)), **kw)


FrontFilterDecl = Annotated[FogFilterDecl | CrossScreenDecl, Field(discriminator="kind")]


# --------------------------------------------------------------------------- caching

_MEM_CACHE: OrderedDict[str, object] = OrderedDict()
_MEM_CACHE_MAX = 16
# Spatial-frequency grids are ~100 MB each: keep only the last two.
_NU_CACHE: OrderedDict[str, object] = OrderedDict()
_NU_CACHE_MAX = 2


@lru_cache(maxsize=1)
def _source_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]


def _disk_path(key: str) -> Path | None:
    """Where a PSF lives on disk; ``CELCAM_FILTER_CACHE`` moves it, or turns it off if empty.

    A cross-screen PSF takes 8 to 20 s to build and depends only on the filter, geometry and
    pitch. The name carries this file's own digest, so editing the optics never serves a PSF
    built by the old code.
    """
    root = os.environ.get("CELCAM_FILTER_CACHE")
    if root is None:
        root = str(Path.home() / ".cache" / "celcam" / "filter_psf")
    return Path(root) / f"{key}-{_source_digest()}.npz" if root else None


def _cache_get(key: str) -> Any:
    if key in _MEM_CACHE:
        _MEM_CACHE.move_to_end(key)
        return _MEM_CACHE[key]
    path = _disk_path(key)
    if path is not None and path.exists():
        with np.load(path, allow_pickle=True) as z:  # our own cache files (info is a dict)
            value = (z["kernel"], dict(z["info"].item()))
        _cache_put(key, value, write_disk=False)
        return value
    return None


def _cache_put(key: str, value: object, write_disk: bool = True) -> None:
    _MEM_CACHE[key] = value
    while len(_MEM_CACHE) > _MEM_CACHE_MAX:
        _MEM_CACHE.popitem(last=False)
    path = _disk_path(key) if write_disk else None
    if path is not None and isinstance(value, tuple) and len(value) == 2:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename: several processes may want the same PSF at once.
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as fh:
            np.savez(fh, kernel=value[0], info=np.array(value[1], dtype=object))
        tmp.replace(path)


def _key(*parts: object) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(np.ascontiguousarray(p, dtype=np.float64).tobytes())
        else:
            h.update(repr(p).encode())
        h.update(b"|")
    return h.hexdigest()[:32]


def clear_filter_cache() -> None:
    _MEM_CACHE.clear()
    _NU_CACHE.clear()


# --------------------------------------------------------------------------- fog: HG

_TAIL = 1e-12


def _hg_pdf(g: float, mu: FloatArray) -> FloatArray:
    """Henyey-Greenstein density per steradian."""
    return (1.0 - g * g) / (4.0 * math.pi) * (1.0 + g * g - 2.0 * g * mu) ** -1.5


def _poisson_orders(tau: float) -> tuple[FloatArray, int]:
    """Weights ``w_n = e^-tau tau^n / n!`` for n = 0..N with remainder < 1e-12."""
    w = [math.exp(-tau)]
    total = w[0]
    n = 0
    while 1.0 - total > _TAIL and n < 600:
        n += 1
        w.append(w[-1] * tau / n)
        total += w[-1]
    return np.asarray(w), n


def _fog_orders(tau: float, g: float) -> list[tuple[float, float]]:
    """``(weight, g_n)`` for n >= 1: the n-fold spherical convolution of HG(g) is HG(g^n)."""
    w, n_max = _poisson_orders(tau)
    return [(float(w[n]), g**n) for n in range(1, n_max + 1)]


def _forward_mass(g_n: float, mu0: float) -> float:
    """Mass of HG(g_n) with cos(theta) > mu0, mu0 in [0, 1]. Evaluated from the cap integral."""
    if abs(g_n) < 1e-9:
        return (1.0 - mu0) / 2.0
    # ∫_{mu0}^{1} p(mu) dmu with p normalised to ∫_{-1}^{1} p = 1
    a1 = 1.0 / abs(1.0 - g_n)
    a0 = (1.0 + g_n * g_n - 2.0 * g_n * mu0) ** -0.5
    return float((1.0 - g_n * g_n) / (2.0 * g_n) * (a0 - a1) * -1.0)


def _fog_density(
    orders: list[tuple[float, float]], r_um: FloatArray, c_um: float
) -> FloatArray:
    """Scattered density per um^2 on the film plane at radius r (sum over orders)."""
    s2 = (r_um / c_um) ** 2
    mu = (1.0 + s2) ** -0.5
    total = np.zeros_like(r_um)
    for w, gn in orders:
        total += w * _hg_pdf(gn, mu)
    return total * mu**3 / (c_um * c_um)


def _fog_mass_within(orders: list[tuple[float, float]], r_um: float, c_um: float) -> float:
    """Scattered mass within film radius r (exact, closed form per order)."""
    mu0 = 1.0 / math.sqrt(1.0 + (r_um / c_um) ** 2)
    return float(sum(w * _forward_mass(gn, mu0) for w, gn in orders))


def _fog_mass_in_rect(
    orders: list[tuple[float, float]], half_x_um: float, half_y_um: float, c_um: float
) -> float:
    """Scattered mass inside the rectangle |x|<=a, |y|<=b."""
    a, b = max(half_x_um, half_y_um), min(half_x_um, half_y_um)
    mass = _fog_mass_within(orders, b, c_um)
    r_hi = math.hypot(a, b)
    r = np.geomspace(b, r_hi, 4001)
    ang = np.where(
        r <= a,
        4.0 * np.arcsin(np.clip(b / r, 0, 1)),
        4.0 * (np.arcsin(np.clip(b / r, 0, 1)) - np.arccos(np.clip(a / r, 0, 1))),
    )
    f = _fog_density(orders, r, c_um) * r * ang
    mass += float(np.trapezoid(f, r))
    return mass


def _fog_layer_kernel(
    tau: float, g: float, c_um: float, pitch_um: float, shape: tuple[int, int]
) -> tuple[FloatArray, dict[str, float]]:
    kh, kw = shape
    cy, cx = kh // 2, kw // 2
    orders = _fog_orders(tau, g)
    unscattered = math.exp(-tau)
    fwd_total = _fog_mass_within(orders, 1e30, c_um)
    scat_total = sum(w for w, _ in orders)
    in_canvas = _fog_mass_in_rect(orders, (kw / 2.0) * pitch_um, (kh / 2.0) * pitch_um, c_um)

    kernel = np.zeros((kh, kw))
    if orders:
        rmax = math.hypot(kh, kw) * pitch_um
        rg = np.arange(0.0, rmax + 2 * pitch_um, 0.5 * pitch_um)
        table = _fog_density(orders, rg, c_um)
        yy = (np.arange(kh) - cy)[:, None] * pitch_um
        xx = (np.arange(kw) - cx)[None, :] * pitch_um
        kernel = np.interp(np.hypot(xx, yy), rg, table) * pitch_um**2
        # Resolve the core by sub-sampling (midpoint rule) where the density can bend
        # within a pixel.
        half = 4
        sub = 16
        ys = (
            np.arange(-half, half + 1)[:, None, None, None]
            + (np.arange(sub)[None, None, :, None] + 0.5) / sub
            - 0.5
        )
        xs = (
            np.arange(-half, half + 1)[None, :, None, None]
            + (np.arange(sub)[None, None, None, :] + 0.5) / sub
            - 0.5
        )
        r = np.hypot(ys, xs) * pitch_um
        dens = _fog_density(orders, r.reshape(-1), c_um).reshape(r.shape).mean(axis=(2, 3))
        y0, y1 = max(cy - half, 0), min(cy + half + 1, kh)
        x0, x1 = max(cx - half, 0), min(cx + half + 1, kw)
        kernel[y0:y1, x0:x1] = (
            dens[y0 - (cy - half) : y1 - (cy - half), x0 - (cx - half) : x1 - (cx - half)]
            * pitch_um**2
        )
        numeric = float(kernel.sum())
        correction = in_canvas / numeric if numeric > 0 else 1.0
        kernel *= correction
    else:
        correction = 1.0
    kernel[cy, cx] += unscattered
    info = {
        "tau": tau,
        "g": g,
        "unscattered": unscattered,
        "scattered_forward": fwd_total,
        "reflected_backward": scat_total - fwd_total,
        "scattered_in_canvas": in_canvas,
        "lost_outside_canvas": fwd_total - in_canvas,
        "norm_correction": correction,
        "kernel_sum": float(kernel.sum()),
        "orders": float(len(orders)),
    }
    return kernel, info


def fog_psf(
    filt: FogFilterDecl,
    geometry: FrontFilterGeometry,
    pitch_um: float,
    shape: tuple[int, int],
) -> tuple[FloatArray, dict[str, object]]:
    """Per-layer fog PSF ``(3, kh, kw)`` plus accounting. ``shape`` must be odd x odd."""
    _check_shape(shape)
    c_um = geometry.film_scale_mm(filt.distance_mm) * 1000.0
    key = _key("fog", filt.model_dump_json(), geometry, pitch_um, shape)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    layers, infos = [], []
    seen: dict[float, tuple[FloatArray, dict[str, float]]] = {}
    for tau in filt.taus():
        if tau not in seen:
            seen[tau] = _fog_layer_kernel(tau, filt.g, c_um, pitch_um, shape)
        layers.append(seen[tau][0])
        infos.append(seen[tau][1])
    out = (np.stack(layers), {"layers": infos, "film_scale_um": c_um})
    _cache_put(key, out)
    return out  # ty: ignore[invalid-return-type]


def fog_encircled_energy(
    filt: FogFilterDecl, geometry: FrontFilterGeometry, r_um: FloatArray, layer: int = 1
) -> FloatArray:
    """Analytic encircled energy of the infinite-plane PSF (unscattered + scattered)."""
    tau = filt.taus()[layer]
    c_um = geometry.film_scale_mm(filt.distance_mm) * 1000.0
    orders = _fog_orders(tau, filt.g)
    return np.array([math.exp(-tau) + _fog_mass_within(orders, float(r), c_um) for r in r_um])


# --------------------------------------------------------------------------- cross screen


def _check_shape(shape: tuple[int, int]) -> None:
    if shape[0] % 2 != 1 or shape[1] % 2 != 1 or min(shape) < 1:
        raise ValueError(f"kernel shape must be odd x odd, got {shape}")


def _h2(s: FloatArray, lo: float, hi: float) -> FloatArray:
    """Second antiderivative of the indicator of [lo, hi]."""
    return 0.5 * np.maximum(s - lo, 0.0) ** 2 - 0.5 * np.maximum(s - hi, 0.0) ** 2


def _g1(s: FloatArray, lo: float, hi: float) -> FloatArray:
    """First antiderivative of the indicator of [lo, hi]."""
    return np.clip(s - lo, 0.0, hi - lo)


def _groove_coverage(
    s: FloatArray, centers: FloatArray, width: float, a: float, b: float
) -> FloatArray:
    """Area fraction of a (a x b)-projected pixel footprint covered by grooves at ``s``.

    A square pixel of side dx seen along a line normal at angle phi projects to a
    trapezoid = box(dx|cos|) * box(dx|sin|); the coverage is exact via the second
    antiderivative of each groove indicator.
    """
    cov = np.zeros_like(s)
    small, large = (a, b) if a < b else (b, a)
    for c in centers:
        lo, hi = c - width / 2.0, c + width / 2.0
        if small < 1e-9 * max(large, 1e-30):
            cov += (_g1(s + large / 2, lo, hi) - _g1(s - large / 2, lo, hi)) / large
        else:
            cov += (
                _h2(s + (a + b) / 2, lo, hi)
                - _h2(s + (a - b) / 2, lo, hi)
                - _h2(s - (a - b) / 2, lo, hi)
                + _h2(s - (a + b) / 2, lo, hi)
            ) / (a * b)
    return np.clip(cov, 0.0, 1.0)


MAX_GRID = 8192  # R7: 4096 could not hold a 15 um groove at the hero footprint (8.6 mm)
SPAN_TARGET_MM = 48.0
NYQUIST_USE = 0.45
MIN_PIXEL_CELLS = 2.0


def _grating_field(
    decl: CrossScreenDecl, footprint_mm: float
) -> tuple[FloatArray, float, int, float]:
    """Pupil-plane field ``P * t`` on an N x N grid. Returns (field, dx_mm, N, sum P^2)."""
    w_mm = decl.groove_width_um * 1e-3
    dx = w_mm / 5.0
    n = 1 << math.ceil(math.log2(SPAN_TARGET_MM / dx))
    n = min(n, MAX_GRID)
    if n * dx < 2.5 * footprint_mm:
        raise ValueError(
            f"groove {decl.groove_width_um} um too narrow for the {MAX_GRID}-point pupil grid "
            f"at footprint {footprint_mm:.2f} mm"
        )
    ax = (np.arange(n) - n // 2) * dx
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    radius = footprint_mm / 2.0
    pupil = np.clip((radius - np.hypot(xx, yy)) / dx + 0.5, 0.0, 1.0)
    field = pupil.copy()
    p_mm = decl.line_pitch_mm
    reach = radius + 2 * dx
    nj = math.ceil(reach / p_mm) + 2
    rng = np.random.default_rng(decl.jitter_seed)
    for ori in decl.orientations_deg:
        phi = math.radians(ori + decl.rotation_deg + 90.0)  # normal to the lines
        nx, ny = math.cos(phi), math.sin(phi)
        j = np.arange(-nj, nj + 1)
        centers = (j + 0.5) * p_mm
        if decl.pitch_jitter_um > 0:
            centers = centers + rng.normal(0.0, decl.pitch_jitter_um * 1e-3, centers.shape)
        s_grid = np.arange(-reach - 2 * dx, reach + 2 * dx, dx / 8.0)
        cov1d = _groove_coverage(s_grid, centers, w_mm, dx * abs(nx), dx * abs(ny))  # ty: ignore[invalid-argument-type]
        s = xx * nx + yy * ny
        cov = np.interp(s, s_grid, cov1d)
        field *= 1.0 - (1.0 - decl.groove_transmission) * cov
    return field, dx, n, float((pupil**2).sum())


def _cross_screen_nu(
    decl: CrossScreenDecl, footprint_mm: float
) -> tuple[FloatArray, float, float, float]:
    """Cell mass of the Fraunhofer pattern on the spatial-frequency grid.

    Returns ``(mass[N, N], dnu_per_mm, t_coh, closure)`` with ``mass`` fft-shifted
    (zero frequency at index N//2), already de-windowed for the pixel-box average of
    the pupil raster and cropped to |nu| <= 0.45/dx. ``t_coh = sum(|P t|^2) / sum(P^2)``
    is the coherent-beam fraction; ``mass`` is rescaled to sum to exactly ``t_coh``
    (``closure`` is the sub-percent residual that rescale absorbed; a clear pupil gives 1).
    """
    key = _key("nu", decl.model_dump_json(), round(footprint_mm, 9))
    if key in _NU_CACHE:
        _NU_CACHE.move_to_end(key)
        return _NU_CACHE[key]  # ty: ignore[invalid-return-type]
    field, dx, n, p2 = _grating_field(decl, footprint_mm)
    t_coh = float((field**2).sum() / p2)
    amp = np.fft.fft2(field)
    del field
    mass = (amp.real**2 + amp.imag**2) / (n * n) / p2  # sums to t_coh over all cells
    del amp
    mass = np.fft.fftshift(mass)
    nu = (np.arange(n) - n // 2) / (n * dx)
    sinc = np.sinc(nu * dx)
    window = sinc[:, None] ** 2 * sinc[None, :] ** 2
    half = int(NYQUIST_USE * n)  # |nu| dx <= 0.45
    sl = slice(n // 2 - half, n // 2 + half + 1)
    mass = mass[sl, sl] / window[sl, sl]
    del window
    closure = float(mass.sum() / t_coh)
    mass = mass / closure  # the cropped/de-windowed grid carries exactly t_coh
    out = (mass, 1.0 / (n * dx), t_coh, closure)
    _NU_CACHE[key] = out
    while len(_NU_CACHE) > _NU_CACHE_MAX:
        _NU_CACHE.popitem(last=False)
    return out


def _bin_to_film(
    mass: FloatArray,
    dnu: float,
    scale_um_per_nu: float,
    pitch_um: float,
    shape: tuple[int, int],
) -> FloatArray:
    """Area-bin a spatial-frequency mass map to film pixels (film = scale * nu)."""
    kh, kw = shape
    n = mass.shape[0]
    half_pix = np.array([(kh // 2 + 0.5), (kw // 2 + 0.5)]) * pitch_um
    # Crop the nu window the canvas can see.
    need = np.ceil(half_pix / scale_um_per_nu / dnu).astype(int) + 2
    c = n // 2
    wy, wx = min(need[0], c), min(need[1], c)
    sub = mass[c - wy : c + wy + 1, c - wx : c + wx + 1]
    sat = np.zeros((sub.shape[0] + 1, sub.shape[1] + 1))
    sat[1:, 1:] = sub.cumsum(0).cumsum(1)

    def edges(count: int, win: int) -> FloatArray:
        film = (np.arange(count + 1) - count / 2.0) * pitch_um
        e = film / scale_um_per_nu / dnu + win + 0.5  # edge coordinate in cell units
        return np.asarray(np.clip(e, 0.0, 2.0 * win + 1.0), dtype=np.float64)

    def interp_axis(arr: FloatArray, e: FloatArray, axis: int) -> FloatArray:
        i0 = np.minimum(np.floor(e).astype(int), arr.shape[axis] - 2)
        frac = e - i0
        a0 = np.take(arr, i0, axis=axis)
        a1 = np.take(arr, i0 + 1, axis=axis)
        shp = [1, 1]
        shp[axis] = -1
        return a0 + (a1 - a0) * frac.reshape(shp)

    ey, ex = edges(kh, wy), edges(kw, wx)
    sat = interp_axis(interp_axis(sat, ey, 0), ex, 1)
    return sat[1:, 1:] - sat[:-1, 1:] - sat[1:, :-1] + sat[:-1, :-1]


def _check_weights(spectral_weights: SpectralWeights | None) -> SpectralWeights:
    if spectral_weights is None:
        raise ValueError("cross screens need spectral_weights=(wavelengths_nm, weights[3, n])")
    wl = np.asarray(spectral_weights[0], dtype=np.float64)
    w = np.asarray(spectral_weights[1], dtype=np.float64)
    if wl.ndim != 1 or w.shape != (3, wl.size) or np.any(w < 0) or not np.all(w.sum(1) > 0):
        raise ValueError("spectral_weights must be (wavelengths_nm[n], weights[3, n] >= 0)")
    return wl, w


def cross_screen_psf(
    decl: CrossScreenDecl,
    geometry: FrontFilterGeometry,
    pitch_um: float,
    spectral_weights: SpectralWeights,
    shape: tuple[int, int],
) -> tuple[FloatArray, dict[str, object]]:
    """Per-layer cross-screen PSF ``(3, kh, kw)`` plus accounting."""
    _check_shape(shape)
    wl, w = _check_weights(spectral_weights)
    key = _key("xs", decl.model_dump_json(), geometry, pitch_um, shape, wl, w)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    footprint = geometry.footprint_mm(decl.distance_mm)
    c_um = geometry.film_scale_mm(decl.distance_mm) * 1000.0
    mass, dnu, t_coh, closure = _cross_screen_nu(decl, footprint)
    cells = pitch_um / (c_um * float(np.max(wl)) * 1e-6 * dnu)
    if cells < MIN_PIXEL_CELLS:
        raise ValueError(
            f"film pitch {pitch_um} um spans only {cells:.2f} spatial-frequency cells at "
            f"{float(np.max(wl)):.0f} nm (need >= {MIN_PIXEL_CELLS}); the area-binned "
            f"cross-screen PSF is not resolved below ~2.3 um at the hero geometry"
        )
    wn = w / w.sum(axis=1, keepdims=True)
    kernel = np.zeros((3, *shape))
    for k, lam in enumerate(wl):
        if not np.any(wn[:, k] > 0):
            continue
        scale = c_um * lam * 1e-6  # um of film per (cycle/mm): c [um] * lambda [mm]
        binned = _bin_to_film(mass, dnu, scale, pitch_um, shape)
        kernel += wn[:, k, None, None] * binned
    norm = 1.0 if decl.absorb_groove_light else 1.0 / t_coh
    kernel *= norm
    info: dict[str, object] = {
        "coherent_fraction": t_coh,
        "groove_loss_fraction": 1.0 - t_coh,
        "spectrum_closure": closure,
        "kernel_sum": [float(kernel[i].sum()) for i in range(3)],
        "film_scale_um": c_um,
        "footprint_mm": footprint,
    }
    out = (kernel, info)
    _cache_put(key, out)
    return out


# --------------------------------------------------------------------------- public API


def filter_psf(
    filt: FogFilterDecl | CrossScreenDecl,
    geometry: FrontFilterGeometry,
    pitch_um: float,
    spectral_weights: SpectralWeights | None,
    shape: tuple[int, int],
) -> FloatArray:
    """Per-film-layer PSF ``(3, kh, kw)`` (kh, kw odd; centre pixel at ``kh//2, kw//2``).

    Sums to 1 minus light scattered outside the canvas (and backwards, for fog).
    ``spectral_weights`` is only used by cross screens.
    """
    return filter_psf_report(filt, geometry, pitch_um, spectral_weights, shape)[0]


def filter_psf_report(
    filt: FogFilterDecl | CrossScreenDecl,
    geometry: FrontFilterGeometry,
    pitch_um: float,
    spectral_weights: SpectralWeights | None,
    shape: tuple[int, int],
) -> tuple[FloatArray, dict[str, object]]:
    """:func:`filter_psf` plus the energy accounting dict."""
    if not (pitch_um > 0.0 and math.isfinite(pitch_um)):
        raise ValueError("pitch_um must be > 0")
    if isinstance(filt, FogFilterDecl):
        return fog_psf(filt, geometry, pitch_um, shape)
    return cross_screen_psf(filt, geometry, pitch_um, _check_weights(spectral_weights), shape)


def _kernel_shape(
    filt: FogFilterDecl | CrossScreenDecl,
    frame: tuple[int, int],
    geometry: FrontFilterGeometry,
    pitch_um: float,
    wavelengths_nm: FloatArray | None,
) -> tuple[int, int]:
    """Full-frame support (any source pixel reaches any pixel), clipped for streaks."""
    kh, kw = 2 * frame[0] - 1, 2 * frame[1] - 1
    if isinstance(filt, CrossScreenDecl) and wavelengths_nm is not None:
        dx_mm = filt.groove_width_um * 1e-3 / 5.0
        nu_max = NYQUIST_USE / dx_mm
        c_um = geometry.film_scale_mm(filt.distance_mm) * 1000.0
        reach = math.ceil(c_um * float(np.max(wavelengths_nm)) * 1e-6 * nu_max / pitch_um) + 1
        kh, kw = min(kh, 2 * reach + 1), min(kw, 2 * reach + 1)
    return kh, kw


def _fast_len(n: int) -> int:
    """Smallest even 5-smooth integer >= n (cheap pocketfft sizes)."""
    m = n + (n & 1)
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 2


def _fft_convolve_same(image: FloatArray, kernel: FloatArray) -> FloatArray:
    """'same' convolution (kernel centred at ``(kh//2, kw//2)``) via a padded FFT."""
    h, w = image.shape
    kh, kw = kernel.shape
    fh, fw = h + kh - 1, w + kw - 1
    sh = (_fast_len(fh), _fast_len(fw))
    full = np.fft.irfft2(np.fft.rfft2(image, sh) * np.fft.rfft2(kernel, sh), sh)
    y0, x0 = kh // 2, kw // 2
    return full[y0 : y0 + h, x0 : x0 + w]


def apply_front_filters(
    plate: FloatArray,
    filters: list[FogFilterDecl | CrossScreenDecl]
    | tuple[FogFilterDecl | CrossScreenDecl, ...],
    geometry: FrontFilterGeometry,
    pitch_um: float,
    spectral_weights: SpectralWeights | None,
) -> FloatArray:
    """Convolve a linear ``(h, w, 3)`` film-layer exposure plate with each filter's PSF.

    Filters apply in list order (scene side first); thin elements in series compose by
    convolution. Light that scatters outside the frame is dropped and light that would
    scatter into the frame from outside it is not rendered (the frame's own light only).
    Returns a new float64 array; an empty filter list returns the plate unchanged.
    """
    plate = np.asarray(plate, dtype=np.float64)
    if plate.ndim != 3 or plate.shape[2] != 3:
        raise ValueError(f"plate must be (h, w, 3), got {plate.shape}")
    out = plate
    wl = None if spectral_weights is None else np.asarray(spectral_weights[0], dtype=np.float64)
    for filt in filters:
        shape = _kernel_shape(filt, (plate.shape[0], plate.shape[1]), geometry, pitch_um, wl)
        kernel = filter_psf(filt, geometry, pitch_um, spectral_weights, shape)
        out = np.stack([_fft_convolve_same(out[..., i], kernel[i]) for i in range(3)], axis=-1)
    return out


def tungsten_layer_weights(
    stock: FilmStock,
    temperature_k: float = 3200.0,
    step_nm: float = 20.0,
    lo_nm: float = 380.0,
    hi_nm: float = 720.0,
    floor: float = 1e-3,
) -> SpectralWeights:
    """Layer sensitivity x blackbody source weights ``(wavelengths_nm, weights[3, n])``.

    ``weights[i, k]`` is the trapezoid-weighted ``S_i(lambda_k) B(lambda_k, T)``; samples
    whose weight is below ``floor`` of the peak in every layer are dropped.
    """
    from celcam.spectral.illuminants import planck_radiance

    wl = np.arange(lo_nm, hi_nm + 0.5 * step_nm, step_nm)
    weights = stock.exposure_kernel(wl, scale=planck_radiance(wl, temperature_k)).T
    keep = weights.max(axis=0) >= floor * weights.max()
    return wl[keep], weights[:, keep]
