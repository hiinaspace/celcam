"""Quick-preview renderer: the shot's exposure plates built in 2D, then the real film chain.

``celcam preview`` produces the same kind of output as ``celcam shot`` (a K75P print,
per-pass exposure EXRs) without tracing a ray. The Mitsuba stand tracer is replaced by
closed forms fitted to it; everything after the exposure plates (lens-front filters,
halation, H-D development, grain, the 2383 print with its MTF, the K75P scan) is the
**same code** ``run_shot`` calls, so exposure, colour response, grain and the print look
are inherited rather than approximated.

Exposure bookkeeping mirrors :mod:`celcam.shot.run`:

* ``main``  ``bias * card_l * shade(x) * E_l(rgb(x)) / E_l(18% grey)``. ``rgb(x)`` is the
            flat composite of background and cels (alpha over, antialiased by area
            averaging), ``E_l`` the spectral reflectance-to-layer-exposure map under the
            stand lamps (a LUT over the Jakob-Hanika lift that Mitsuba's bitmap uses),
            ``shade`` the two-lamp irradiance times the lens cos^4 falloff normalised to
            the centre-half mean (the metering crop), and ``card_l`` the metered card
            exposure the shutter scale ``s`` produces (``run_shot``'s log-least-squares
            solve gives ``mean(log card) = mean(log target)``).
* ``T_i``   ``ratio * ref * (G_l / mean G) * (vig(x) / vig_c) * (mask (*) defocus disc
            (*) sheet Gaussian)(x)``, which is what ``run_shot``'s ``k_i * render`` reduces
            to: ``G_l`` is the gel x lamp x layer sensitivity, the blurred mask is
            unit-flux, ``ref = mean(target) * 2**bias``.
* Plates go through :func:`celcam.shot.plates.combine_plates` with the shot's declared
  front filters, then ``NegativePipeline`` -> ``PrintPipeline`` -> K75P scan.

Approximated, and why it is flagged in ``metrics.json``: no inter-reflection between
sheets (clear acetate is a fixed round-trip transmission), the cel's own transmission
and the platen reflection are folded into the metering, defocus is an ideal disc and the
diffusion sheet an ideal Gaussian (lens aberration blur is ignored), lens vignetting is
paraxial cos^4 about the exit pupil, and the lamps are treated as Lambertian rectangles
on the focus plane. :class:`PreviewCalibration` holds the few scalars to fit against a
traced run (``celcam preview --compare``).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.film import (
    GrainSpec,
    HalationSpec,
    NegativePipeline,
    PrintPipeline,
    fit_k75p_neutral_proxy_500t_2383,
    invert_profile_midscale_neutral,
    load_kodak_2383,
    load_vision3_500t,
    scan_spectral_density,
)
from celcam.film.gamut import DisplayGamut, gamut_report, srgb8
from celcam.film.negative import GrainMode
from celcam.imageio import SpectralImage, write_exr
from celcam.optics.film_format import film_format
from celcam.scene.cel_import import (
    ImportedCel,
    require_authoring_oversample,
    sha256_file,
    srgb_decode,
    write_png_rgba,
)
from celcam.shot.front import build_plate_filters, layer_weights
from celcam.shot.plates import combine_plates
from celcam.shot.run import load_assets
from celcam.shot.scene import METER_ALBEDO, Geometry, elevation_scale, solve_geometry, stack_z
from celcam.shot.spec import LoadedShot, ShotSpec, TPass
from celcam.shot.tframe import (
    blur_diameter_um,
    defocus_magnification,
    exit_pupil,
    resolve_tpass,
    sheet_sigma_um,
)

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]

KERNEL_NM = np.arange(380.0, 720.0 + 1e-9, 10.0)  # spectral quadrature of the layer map
SHADING_GRID_W = 40  # coarse lamp-irradiance grid, bilinearly upsampled
LAMP_SAMPLES = (10, 7)


@dataclass(frozen=True)
class PreviewCalibration:
    """Scalars that stand in for what the tracer resolves; all default to physical values.

    ``acetate_roundtrip``  transmission of the down-and-back path through one clear cel
        (0.75: analytic 0.885 each way is 0.78; fitted down on four shots).
    ``sheet_transmission``  flux kept by the diffusion sheet (two rough faces, ~8 % lost).
    ``main_gain``  multiplies the whole main plate (stray light, inter-reflection).
    ``t_gain``  multiplies every T plate (acetate-free path, so ideally 1).
    ``vignette``  strength of the cos^4 falloff (1 = paraxial exit-pupil law, 0 = flat).
    ``lens_sigma_um``  Gaussian sigma of the lens's own point spread on the film (aberration
        and diffraction, ~0.6 px at academy), applied to the main plate and added in
        quadrature to every T pass's sheet sigma. Fitted to the tracer's glint softness.
    ``blur_scale``  multiplies the defocus disc diameter and the sheet sigma (the tracer's
        measured softness is already in tframe; this only absorbs residual lens blur).
    """

    acetate_roundtrip: float = 0.75
    main_gain: float = 1.0
    t_gain: float = 1.0
    vignette: float = 1.0
    blur_scale: float = 1.0
    lens_sigma_um: float = 12.0
    sheet_transmission: float = 0.92


# ----------------------------------------------------------------------- resampling


def box_downsample(a: NDArray[Any], height: int, width: int) -> Float32Array:
    """Area-average ``(H, W[, C])`` onto ``(height, width)`` (exact for integer factors).

    Conserves the mean, so coverage and flux are preserved; this is the pixel integration
    the tracer's film does over the authoring grid. Float32 throughout for speed.
    """
    arr = np.asarray(a)
    big_h, big_w = arr.shape[:2]
    extra = arr.shape[2:]
    if (big_h, big_w) == (height, width):
        return arr.astype(np.float32)
    if big_h % height == 0 and big_w % width == 0:
        fy, fx = big_h // height, big_w // width
        out = arr.reshape(height, fy, width, fx, *extra).mean(axis=(1, 3), dtype=np.float32)
        return np.asarray(out, dtype=np.float32)
    if extra:
        return _area_resample_channels(arr, height, width)
    return (
        _area_weights(big_h, height)
        @ np.asarray(arr, np.float32)
        @ _area_weights(big_w, width).T
    )


def _area_weights(n_in: int, n_out: int) -> Float32Array:
    """``(n_out, n_in)`` area-overlap weights (rows sum to 1)."""
    edges = np.arange(n_out + 1, dtype=np.float64) * (n_in / n_out)
    lo = np.arange(n_in, dtype=np.float64)
    overlap = np.clip(
        np.minimum(edges[1:, None], lo[None, :] + 1.0)
        - np.maximum(edges[:-1, None], lo[None, :]),
        0.0,
        1.0,
    )
    overlap /= overlap.sum(axis=1, keepdims=True)
    return overlap.astype(np.float32)


def _area_resample_channels(arr: NDArray[Any], height: int, width: int) -> Float32Array:
    rows = _area_weights(arr.shape[0], height)
    cols = _area_weights(arr.shape[1], width)
    out = np.empty((height, width, arr.shape[2]), dtype=np.float32)
    for c in range(arr.shape[2]):
        out[..., c] = rows @ np.asarray(arr[..., c], dtype=np.float32) @ cols.T
    return out


def resize_bilinear(a: FloatArray, height: int, width: int) -> FloatArray:
    """Bilinear (pixel-centre) resize of a smooth 2-D field; used for coarse shading grids."""
    h0, w0 = a.shape
    ys = np.clip((np.arange(height) + 0.5) * h0 / height - 0.5, 0, h0 - 1)
    xs = np.clip((np.arange(width) + 0.5) * w0 / width - 0.5, 0, w0 - 1)
    y0 = np.minimum(ys.astype(int), max(h0 - 2, 0))
    x0 = np.minimum(xs.astype(int), max(w0 - 2, 0))
    y1 = np.minimum(y0 + 1, h0 - 1)
    x1 = np.minimum(x0 + 1, w0 - 1)
    ty = (ys - y0)[:, None]
    tx = (xs - x0)[None, :]
    top = a[np.ix_(y0, x0)] * (1 - tx) + a[np.ix_(y0, x1)] * tx
    bottom = a[np.ix_(y1, x0)] * (1 - tx) + a[np.ix_(y1, x1)] * tx
    return top * (1 - ty) + bottom * ty


def scale_about_centre(a: FloatArray, scale: float) -> FloatArray:
    """``a`` enlarged by ``scale`` about the frame centre; zero beyond its edges (bilinear)."""
    padded = np.pad(a, 1)

    def axis(n: int) -> tuple[NDArray[np.intp], FloatArray]:
        pos = np.clip((np.arange(n) - (n - 1) / 2) / scale + (n - 1) / 2 + 1, 0, n + 1)
        lo = np.minimum(pos.astype(np.intp), n)
        return lo, pos - lo

    (y, fy), (x, fx) = axis(a.shape[0]), axis(a.shape[1])
    rows = padded[y] * (1 - fy)[:, None] + padded[y + 1] * fy[:, None]
    return rows[:, x] * (1 - fx) + rows[:, x + 1] * fx


def _fast_len(n: int) -> int:
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def fft_convolve_same(image: FloatArray, kernel: FloatArray) -> FloatArray:
    """Zero-padded 'same' 2-D convolution of ``image`` with an odd-sized ``kernel``."""
    ih, iw = image.shape
    kh, kw = kernel.shape
    sh, sw = _fast_len(ih + kh - 1), _fast_len(iw + kw - 1)
    spectrum = np.fft.rfft2(image, (sh, sw)) * np.fft.rfft2(kernel, (sh, sw))
    full = np.fft.irfft2(spectrum, (sh, sw))
    y0, x0 = (kh - 1) // 2, (kw - 1) // 2
    return full[y0 : y0 + ih, x0 : x0 + iw]


def gaussian_blur(a: NDArray[Any], sigma_px: float) -> NDArray[Any]:
    """Separable Gaussian blur of ``(h, w[, c])`` with edge replication (sigma >= 0.05 px)."""
    if sigma_px < 0.05:
        return a
    half = max(math.ceil(3.0 * sigma_px), 1)
    taps = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_px) ** 2)
    taps /= taps.sum()
    out = np.asarray(a, dtype=np.float64)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (half, half)
        padded = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for k, t in enumerate(taps):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(k, k + n)
            acc += t * padded[tuple(sl)]
        out = acc
    return out


def blur_kernel(disc_diameter_px: float, gauss_sigma_px: float) -> FloatArray:
    """Unit-sum kernel: an antialiased uniform disc convolved with a Gaussian.

    Odd-sized, centred. A disc narrower than half a pixel and a sigma under 0.05 px are
    dropped (the pixel footprint already integrates them).
    """
    radius_disc = disc_diameter_px / 2.0
    sigma = gauss_sigma_px
    reach = (radius_disc if radius_disc >= 0.25 else 0.0) + (
        4.0 * sigma if sigma >= 0.05 else 0.0
    )
    half = max(math.ceil(reach) + 1, 1)
    n = 2 * half + 1
    if radius_disc >= 0.25:
        ss = 5
        coords = (np.arange(n * ss) + 0.5) / ss - n / 2.0
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        inside = (xx * xx + yy * yy <= radius_disc**2).astype(np.float64)
        disc = inside.reshape(n, ss, n, ss).mean(axis=(1, 3))
    else:
        disc = np.zeros((n, n))
        disc[half, half] = 1.0
    if sigma >= 0.05:
        taps = np.arange(-half, half + 1, dtype=np.float64)
        g = np.exp(-0.5 * (taps / sigma) ** 2)
        g /= g.sum()
        disc = fft_convolve_same(fft_convolve_same(disc, g[None, :]), g[:, None])
    return disc / disc.sum()


# ------------------------------------------------------------- spectral colour map

_COEFF_TABLE: tuple[Float32Array, Float32Array] | None = None


def _jh_table() -> tuple[Float32Array, Float32Array]:
    """Mitsuba's Jakob-Hanika sRGB table: ``(scale[res], data[3, res, res, res, 3])``.

    ``srgb.coeff`` is ``'SPEC'``, ``uint32 res``, ``float scale[res]``, then the coefficient
    cubes (in nm units, one per largest-component axis), then unrelated trailing data.
    """
    global _COEFF_TABLE
    if _COEFF_TABLE is None:
        import mitsuba as mi

        raw = (Path(mi.__file__).parent / "data" / "srgb.coeff").read_bytes()
        res = int(np.frombuffer(raw[4:8], np.uint32)[0])
        scale = np.frombuffer(raw[8 : 8 + 4 * res], np.float32)
        count = 3 * res**3 * 3
        data = np.frombuffer(raw[8 + 4 * res : 8 + 4 * res + 4 * count], np.float32)
        _COEFF_TABLE = (scale, data.reshape(3, res, res, res, 3))
    return _COEFF_TABLE


def jh_coefficients(rgb: Float32Array) -> Float32Array:
    """Vectorised ``mi.srgb_model_fetch``: quadratic-sigmoid coefficients of linear sRGB.

    A numpy transcription of the reference trilinear lookup (rgb2spec); matches the
    scalar Mitsuba call to ~1e-6 relative (``tests/test_preview.py`` pins it).
    """
    scale, data = _jh_table()
    res = scale.size
    rgb = np.asarray(rgb, dtype=np.float32)
    z = rgb.max(axis=-1)
    axis = np.where(rgb[..., 2] >= z, 2, np.where(rgb[..., 1] >= z, 1, 0))
    sc = (res - 1) / np.maximum(z, np.float32(1e-30))
    x = np.take_along_axis(rgb, ((axis + 1) % 3)[..., None], -1)[..., 0] * sc
    y = np.take_along_axis(rgb, ((axis + 2) % 3)[..., None], -1)[..., 0] * sc
    xi = np.minimum(x.astype(np.int64), res - 2)
    yi = np.minimum(y.astype(np.int64), res - 2)
    zi = np.clip(np.searchsorted(scale, z, side="right") - 1, 0, res - 2)
    x1, y1 = (x - xi)[..., None], (y - yi)[..., None]
    z1 = ((z - scale[zi]) / (scale[zi + 1] - scale[zi]))[..., None]

    def corner(dx: int, dy: int, dz: int) -> Float32Array:
        return data[axis, zi + dz, yi + dy, xi + dx]

    def plane(dz: int) -> Float32Array:
        return (corner(0, 0, dz) * (1 - x1) + corner(1, 0, dz) * x1) * (1 - y1) + (
            corner(0, 1, dz) * (1 - x1) + corner(1, 1, dz) * x1
        ) * y1

    return np.asarray(plane(0) * (1 - z1) + plane(1) * z1, dtype=np.float32)


def layer_kernel(stock: Any, temperature_k: float) -> tuple[FloatArray, FloatArray]:
    """``(wavelengths_nm, w[n, 3])``: layer sensitivity x blackbody lamp, trapezoid weights."""
    from celcam.spectral.illuminants import planck_radiance

    return KERNEL_NM, stock.exposure_kernel(
        KERNEL_NM, scale=planck_radiance(KERNEL_NM, temperature_k)
    )


def rgb_to_layer_exposure(
    rgb: Float32Array, stock: Any, temperature_k: float, chunk: int = 1 << 16
) -> Float32Array:
    """Layer exposure of linear-sRGB reflectance ``rgb`` (``(h, w, 3)``) under the lamps,
    relative to an 18 % neutral card (which maps to 1 in every layer).

    ``sum_lambda s_rgb(lambda) w_l(lambda) / (0.18 sum_lambda w_l)``, with ``s_rgb`` the
    Jakob-Hanika spectrum Mitsuba's bitmap upsampling gives that colour.
    """
    wl, w = layer_kernel(stock, temperature_k)
    norm = (METER_ALBEDO * w.sum(axis=0)).astype(np.float32)
    wl32, w32 = wl.astype(np.float32), w.astype(np.float32)
    flat = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    out = np.empty_like(flat)
    for i in range(0, flat.shape[0], chunk):
        px = flat[i : i + chunk]
        a, b, c = jh_coefficients(px).T
        v = (a[:, None] * wl32 + b[:, None]) * wl32 + c[:, None]
        spectrum = np.maximum(0.5 * v / np.sqrt(v * v + 1.0) + 0.5, 0.0)
        spectrum[px.max(axis=-1) <= 0.0] = 0.0
        out[i : i + chunk] = (spectrum @ w32) / norm
    return out.reshape(rgb.shape)


def metered_card_exposure(stock: Any, temperature_k: float, bias_stops: float) -> FloatArray:
    """The 18 % card's per-layer exposure after ``run_shot``'s shutter solve and bias.

    The shutter scale solves ``mean(log(s * measured)) = mean(log target)``, so the card
    keeps the lamp's colour (``measured_l`` proportional to ``sum w_l``) and lands on the
    profile-neutral target in the geometric mean.
    """
    _, w = layer_kernel(stock, temperature_k)
    shape = w.sum(axis=0)
    target = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    scale = np.exp(np.mean(np.log(target)) - np.mean(np.log(shape)))
    return shape * scale * 2.0**bias_stops


# ------------------------------------------------------------------ light and lens


def _centre_slice(h: int, w: int, frac: float = 0.5) -> tuple[slice, slice]:
    iy, ix = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return slice(iy, h - iy), slice(ix, w - ix)


def lamp_irradiance(spec: ShotSpec, geom: Geometry, height: int, width: int) -> FloatArray:
    """Irradiance of the focus plane from the two Lambertian lamp rectangles, ``(h, w)``.

    Midpoint quadrature of ``cos_lamp cos_plane / r^2`` over each rectangle (the stand
    tracer's ``rectangle`` emitters, 0.6 x 0.4 m by default) on a coarse grid, bilinearly
    upsampled. Unnormalised: callers divide by the centre-half mean.
    """
    lamps = spec.stand.lamps
    gw = SHADING_GRID_W
    gh = max(round(gw * height / width), 2)
    xs = (np.arange(gw) + 0.5) / gw - 0.5
    ys = (np.arange(gh) + 0.5) / gh - 0.5
    px = xs[None, :] * geom.field_w_m * np.ones((gh, 1))
    py = ys[:, None] * geom.field_h_m * np.ones((1, gw))
    na, nb = LAMP_SAMPLES
    sa = (np.arange(na) + 0.5) / na * 2 - 1
    sb = (np.arange(nb) + 0.5) / nb * 2 - 1
    area = (2 * lamps.half_extent_m[0] / na) * (2 * lamps.half_extent_m[1] / nb)
    up = np.array([0.0, 1.0, 0.0])
    total = np.zeros((gh, gw))
    lx = lamps.height_m * math.tan(math.radians(lamps.angle_deg))
    for sign in (-1.0, 1.0):
        origin = np.array([sign * lx, 0.0, -lamps.height_m])
        n = -origin / np.linalg.norm(origin)
        t1 = np.cross(up, n)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        for a in sa:
            for b in sb:
                s = origin + a * lamps.half_extent_m[0] * t1 + b * lamps.half_extent_m[1] * t2
                dx, dy, dz = px - s[0], py - s[1], -s[2] * np.ones_like(px)
                r2 = dx * dx + dy * dy + dz * dz
                r = np.sqrt(r2)
                cos_l = np.maximum((n[0] * dx + n[1] * dy + n[2] * dz) / r, 0.0)
                cos_p = dz / r
                total += cos_l * cos_p / r2 * area
    return resize_bilinear(total, height, width)


def vignette(geom: Geometry, height: int, width: int, strength: float = 1.0) -> FloatArray:
    """cos^4 of the image-side field angle about the paraxial exit pupil, ``(h, w)``."""
    pitch_mm = geom.pitch_um * 1e-3
    x = (np.arange(width) + 0.5 - width / 2.0) * pitch_mm
    y = (np.arange(height) + 0.5 - height / 2.0) * pitch_mm
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    cos2 = 1.0 / (1.0 + r2 / exit_pupil(geom).to_film_mm ** 2)
    return cos2 ** (2.0 * strength)


# ---------------------------------------------------------------------- main plate

_SRGB_DECODE = np.asarray(srgb_decode(np.arange(256) / 255.0), dtype=np.float32)


def raised_disc_px(scale: float, geom: Geometry) -> float:
    """Blur-circle diameter (film px) of a sheet off the focus plane.

    ``scale`` is the sheet's :func:`~celcam.shot.scene.elevation_scale`, ``(D - h) / D``.
    The sheet is cut down by that factor and perspective enlarges it by the same factor, so
    a raised level frames the field exactly and the only thing left to model is its blur.
    """
    disc_mm = geom.aperture_diameter_mm * geom.magnification * abs(1.0 - scale) / scale
    return disc_mm * 1e3 / geom.pitch_um


def defocus_sheet(plate: NDArray[Any], disc_px: float) -> NDArray[Any]:
    """``(h, w, c)`` through a disc. Zero padded: a sheet ends at the edge of the frame."""
    if disc_px < 0.5:
        return plate
    kernel = blur_kernel(disc_px, 0.0)
    out = np.stack(
        [fft_convolve_same(plate[..., c], kernel) for c in range(plate.shape[-1])], axis=-1
    )
    return np.maximum(out, 0.0).astype(plate.dtype)


def composite_reflectance(
    spec: ShotSpec,
    background: NDArray[np.uint8],
    cels: dict[str, ImportedCel],
    discs_px: dict[str, float],
    height: int,
    width: int,
    acetate_roundtrip: float,
) -> Float32Array:
    """Flat reflectance composite ``(h, w, 3)`` (linear sRGB) at film resolution.

    Back to front, alpha-over with the cel's area coverage, so antialiasing is the area
    mean of the authoring grid. Light that reaches a lower layer through a clear cel pays
    ``acetate_roundtrip`` per cel; a painted pixel sees no acetate above itself (the tracer
    puts paint and carrier on one sheet). ``discs_px`` is each layer's blur circle; shadows a
    raised sheet casts on the levels below are not modelled.
    """
    bg = _SRGB_DECODE[background[..., :3]]
    out = defocus_sheet(box_downsample(bg, height, width), discs_px[spec.layers[0].name])
    for layer in spec.layers[1:]:
        cel = cels[layer.name]
        premult = _SRGB_DECODE[cel.surface_srgb()] * cel.coverage[..., None]
        sheet = np.dstack(
            [
                box_downsample(premult, height, width),
                box_downsample(cel.coverage, height, width),
            ]
        )
        sheet = defocus_sheet(sheet, discs_px[layer.name])
        out = sheet[..., :3] + (1.0 - sheet[..., 3:]) * (acetate_roundtrip * out)
    return out


# ------------------------------------------------------------------------ T plates


def t_plate_shape(
    mask: NDArray[Any],
    tp: TPass,
    geom: Geometry,
    height: int,
    width: int,
    blur_scale: float = 1.0,
    lens_sigma_um: float = 0.0,
) -> tuple[FloatArray, dict[str, float]]:
    """Unit-peak-flux image of the open mask through defocus and the diffusion sheet.

    ``tp`` must be resolved (:func:`celcam.shot.tframe.resolve_tpass`). The mask is area
    resampled to film resolution, then convolved (zero padded: the lightbox ends at the
    gate) with the geometric blur circle and the sheet's Gaussian.
    """
    shape = box_downsample(mask.astype(np.float32), height, width).astype(np.float64)
    scale = defocus_magnification(tp.defocus_mm, geom)
    if abs(scale - 1.0) * width / 2 > 0.05:  # px at the frame edge
        shape = scale_about_centre(shape, scale) / scale**2
    disc_um = blur_diameter_um(tp.defocus_mm, geom) * blur_scale
    sheet_um = (
        sheet_sigma_um(tp.diffusion, tp.diffusion.alpha, geom) * blur_scale
        if tp.diffusion is not None
        else 0.0
    )
    sigma_um = math.hypot(sheet_um, lens_sigma_um)
    pitch = geom.pitch_um
    kernel = blur_kernel(disc_um / pitch, sigma_um / pitch)
    if kernel.shape != (3, 3) or kernel[1, 1] != 1.0:
        shape = fft_convolve_same(shape, kernel)
    return np.maximum(shape, 0.0), {
        "disc_diameter_px": disc_um / pitch,
        "sheet_sigma_px": sigma_um / pitch,
        "kernel_px": float(kernel.shape[0]),
        "kernel_sum": float(kernel.sum()),
    }


# ------------------------------------------------------------------------- driver


@dataclass
class PreviewPlates:
    plates: dict[str, FloatArray]
    geometry: Geometry
    info: dict[str, Any] = field(default_factory=dict)


def build_plates(
    loaded: LoadedShot,
    width: int,
    calibration: PreviewCalibration | None = None,
    stock: Any = None,
) -> PreviewPlates:
    """Per-pass linear layer-exposure plates ``{name: (h, w, 3)}`` at ``width``."""
    cal = calibration or PreviewCalibration()
    spec = loaded.spec
    stock = stock or load_vision3_500t()
    fmt = film_format(spec.film.format)
    height = fmt.height_px(width)
    assets = load_assets(loaded)
    background = assets["background"]
    cels: dict[str, ImportedCel] = assets["cels"]
    masks = assets["masks"]
    art_h, art_w = background.shape[:2]
    require_authoring_oversample(art_w, width)
    zs = stack_z(spec)
    geom = solve_geometry(spec, fmt, width, height, zs[spec.lens.focus_layer])
    info: dict[str, Any] = {}

    # main
    temp = spec.stand.lamps.temperature_k
    scales = elevation_scale(spec, geom.object_distance_m)
    discs = {name: raised_disc_px(k, geom) for name, k in scales.items()}
    rgb = composite_reflectance(
        spec, background, cels, discs, height, width, cal.acetate_roundtrip
    )
    rel = rgb_to_layer_exposure(rgb, stock, temp).astype(np.float64)
    vig = vignette(geom, height, width, cal.vignette)
    shade = lamp_irradiance(spec, geom, height, width) * vig
    cy, cx = _centre_slice(height, width)
    shade /= shade[cy, cx].mean()
    card = metered_card_exposure(stock, temp, spec.stand.exposure_bias_stops)
    rel = gaussian_blur(rel, cal.lens_sigma_um / geom.pitch_um)
    plates = {"main": cal.main_gain * rel * shade[..., None] * card}
    info["card_layers"] = card.tolist()
    info["shade_corner_over_centre"] = float(shade[0, 0])

    # T passes
    target = 10.0 ** invert_profile_midscale_neutral(stock).layer_log_exposure
    ref = float(np.mean(target)) * 2.0**spec.stand.exposure_bias_stops
    vig_c = float(vig[cy, cx].mean())
    pass_info = []
    for tp_declared in spec.t_passes:
        tp, _ = resolve_tpass(tp_declared, geom)
        shape, blur = t_plate_shape(
            masks[tp.name][0], tp, geom, height, width, cal.blur_scale, cal.lens_sigma_um
        )
        _, weights = layer_weights(stock, tp.lamp_temperature_k, tp.gel)
        g = weights.sum(axis=1)
        g = g / g.mean()
        sheet = cal.sheet_transmission if tp.diffusion is not None else 1.0
        plate = (
            sheet
            * cal.t_gain
            * tp.exposure_ratio
            * ref
            * (shape * vig / vig_c)[..., None]
            * g[None, None]
        )
        plates[tp.name] = plate
        pass_info.append(
            {
                "name": tp.name,
                "exposure_ratio": tp.exposure_ratio,
                "gel_layer_balance": g.tolist(),
                "mask_open_fraction": float(np.mean(masks[tp.name][0])),
                **blur,
            }
        )
    info["passes"] = pass_info
    info["authoring_shape_hw"] = [art_h, art_w]
    return PreviewPlates(plates, geom, info)


def film_chain(
    plates: dict[str, FloatArray],
    spec: ShotSpec,
    geom: Geometry,
    seed: int,
    stock: Any = None,
    display_gamut: DisplayGamut = "clip",
    *,
    grain_mode: GrainMode = GrainMode.exact,
) -> tuple[FloatArray, FloatArray, dict[str, FloatArray], dict[str, Any]]:
    """Plates -> (linear display print, total exposure, used plates, chain provenance).

    Exact mode follows ``run_shot`` after the plates exist. Fast mode substitutes
    fitted grain tiles; off suppresses grain. Neither enables a grain-disabled shot.
    """
    stock = stock or load_vision3_500t()
    fmt = film_format(spec.film.format)
    timings: dict[str, float] = {}
    start = time.perf_counter()
    filters = build_plate_filters(spec, geom, stock)
    total, used = combine_plates(plates, filters=filters, pitch_um=geom.pitch_um, geometry=geom)
    timings["combine"] = time.perf_counter() - start
    print_stock = load_kodak_2383()
    timing = fit_k75p_neutral_proxy_500t_2383(stock, print_stock)
    pipeline = NegativePipeline(
        stock,
        fmt,
        halation=HalationSpec() if spec.film.halation else None,
        grain=GrainSpec(structure=spec.film.grain_structure) if spec.film.grain else None,
        seed=seed,
        grain_mode=grain_mode,
    )
    printer = PrintPipeline(print_stock, timing.light, print_mtf=spec.film.print_mtf)
    pitch = pipeline.pitch_um(total)
    neg = pipeline.process_exposure(total, timings=timings)
    start = time.perf_counter()
    printed = printer.process(neg, pitch_um=pitch)
    timings["print"] = time.perf_counter() - start
    start = time.perf_counter()
    linear = scan_spectral_density(
        printed.spectral_density,
        printed.wavelengths_nm,
        endpoint="k75p_projector",
        chromatic_adaptation=True,
    ).linear_srgb
    timings["scan"] = time.perf_counter() - start
    return (
        linear,
        total,
        used,
        {
            "print_pitch_um": pitch,
            "print_path": printer.print_path,
            "timings_s": timings,
            "grain_seed": seed,
            "grain_mode": str(grain_mode),
            "grain_enabled": spec.film.grain and grain_mode != GrainMode.off,
            "grain_noise": (
                "fitted spectrum: seeded periodic 256 px tiles + density scaling"
                if grain_mode == GrainMode.fast
                else "crn: fixed normal field per (seed, layer, pixel position)"
            )
            if spec.film.grain and grain_mode != GrainMode.off
            else "off",
        },
    )


@dataclass(frozen=True)
class PreviewResult:
    directory: Path
    print_png: Path
    metrics: Path
    seconds: dict[str, float]
    plates: dict[str, FloatArray]
    linear: FloatArray


def run_preview(
    loaded: LoadedShot,
    out_dir: Path,
    *,
    width: int = 1024,
    seed: int | None = None,
    display_gamut: DisplayGamut = "clip",
    calibration: PreviewCalibration | None = None,
    write_plates: bool = True,
    grain_mode: GrainMode = GrainMode.exact,
) -> PreviewResult:
    """Build plates in 2D, run the film chain, write the print and refilm-style plates."""
    t_start = time.perf_counter()
    spec = loaded.spec
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_seed = spec.seed if seed is None else seed
    cal = calibration or PreviewCalibration()
    seconds: dict[str, float] = {}

    t0 = time.perf_counter()
    stock = load_vision3_500t()
    built = build_plates(loaded, width, cal, stock)
    seconds["plates"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    linear, total, used, chain = film_chain(
        built.plates,
        spec,
        built.geometry,
        base_seed,
        stock,
        display_gamut,
        grain_mode=grain_mode,
    )
    seconds["film_chain"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    print_png = write_png_rgba(srgb8(linear, display_gamut), out / "print_k75p.png")
    plate_sha: dict[str, str] = {}
    if write_plates:
        for name, plate in {**built.plates, "sum": total}.items():
            exr = write_exr(
                SpectralImage(plate.astype(np.float32), ("R", "G", "B")),
                out / f"negative_exposure_{name}.exr",
            )
            plate_sha[name] = hashlib.sha256(exr.read_bytes()).hexdigest()
    seconds["write"] = time.perf_counter() - t0
    seconds["total_wall"] = time.perf_counter() - t_start

    fmt = film_format(spec.film.format)
    height = built.geometry.height
    metrics = out / "metrics.json"
    payload = {
        "kind": "preview: 2D exposure plates + the shot's film chain; no ray tracing",
        "shot": spec.name,
        "spec_hash": spec.content_hash(),
        "spec_file": loaded.spec_path,
        "spec_file_sha256": loaded.spec_file_sha256,
        "format": {"name": fmt.name},
        "render": {
            "width": width,
            "height": height,
            "seed": base_seed,
            "film_pitch_um": built.geometry.pitch_um,
        },
        "calibration": asdict(cal),
        "exposure": {
            "passes": [
                {"name": p["name"], "exposure_ratio": p["exposure_ratio"]}
                for p in built.info["passes"]
            ],
            "mean_exposure_per_plate": {k: float(np.mean(v)) for k, v in used.items()},
            "detail": built.info,
        },
        "film_chain": {
            "grain": spec.film.grain,
            "halation": spec.film.halation,
            "grain_structure": spec.film.grain_structure,
            "print_mtf": spec.film.print_mtf,
            **chain,
        },
        "outputs": {
            "print": str(print_png),
            "negative_exposure_plate_sha256": plate_sha,
        },
        "display": gamut_report(linear, display_gamut),
        "timings_s": seconds,
        "source_image_sha256": {
            spec.layers[0].name: sha256_file(loaded.asset(spec.layers[0].image))  # type: ignore[union-attr]
        },
    }
    metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return PreviewResult(out, print_png, metrics, seconds, built.plates, linear)
