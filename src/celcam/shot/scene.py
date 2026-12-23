"""Resolve a :class:`~celcam.shot.spec.ShotSpec` into Mitsuba scenes.

Coordinates. World +z points from the camera into the scene, +y is up in the
image, and the object plane of the focus layer sits at ``z = 0`` so that the
stack lives near the origin: Mitsuba offsets spawned rays by a float32 epsilon
proportional to ``|p|``, and cels are 0.15 mm apart. The camera (film plane) is
at negative z. Layer order along the optical axis, farthest to nearest::

    table (felt, 0.5 mm behind) | background (z = 0) | cel 1 | cel 2 | ... | platen

Every sheet is a Mitsuba ``rectangle`` rotated 180 degrees about x, the same
placement :mod:`celcam.benchmark.ordinary_rostrum` and
:mod:`celcam.benchmark.backlit_matte_sweep` use, which makes image row/column of
the artwork equal film row/column (no flip); ``tests/test_shot.py`` pins this
with an asymmetric registration marker.
"""

from __future__ import annotations

import atexit
import hashlib
import math
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from celcam.benchmark.ordinary_rostrum import build_synthetic_cel
from celcam.fixtures.lens import DATA as LENS_DATA
from celcam.materials import PaintSurfaceProxy, late_cel_era_carrier_prior
from celcam.optics.film_format import FilmFormat
from celcam.optics.paraxial import cardinal_results, finite_conjugate
from celcam.optics.prescription import parse_pbrt_lens
from celcam.scene.artwork import write_artwork_u8
from celcam.scene.cel_import import ImportedCel, srgb_decode
from celcam.scene.lighting import blackbody_area_light
from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)
from celcam.shot.spec import GelDecl, ShotSpec, TPass

LIGHTBOX_OFFSET_M = 0.005
TABLE_OFFSET_M = 0.0005
METER_ALBEDO = 0.18


@dataclass(frozen=True)
class Geometry:
    """Camera, field and stack geometry for one render width."""

    fmt: FilmFormat
    width: int
    height: int
    field_w_m: float
    field_h_m: float
    object_distance_m: float
    image_distance_m: float
    lens_length_m: float
    magnification: float
    aperture_diameter_mm: float
    pitch_um: float
    z_focus: float

    def shift(self, focus_offset_mm: float = 0.0) -> float:
        """World z of the stack's z=0 plane: always 0. The *camera* moves instead.

        The stack lives at the origin on purpose. Mitsuba offsets spawned rays by a
        float32 epsilon proportional to |p|; with the stack at the object distance
        (1.5 m) that offset exceeds the 0.155 mm cel pitch and rays skip layers
        (measured in R2: the background and the second cel vanish, they reappear
        at 3 mm pitch). The compound-lens sensor honours the camera translation.
        """
        return 0.0

    def sensor(self, focus_offset_mm: float = 0.0) -> SensorSpec:
        """Compound-lens sensor translated to z_cam, film plane at z_cam.

        The lens stays fixed relative to the stack when the film is racked: the
        film plane moves by the offset, the front vertex stays at z_focus - D.
        """
        z_cam = (
            self.z_focus
            - self.object_distance_m
            - self.lens_length_m
            - self.image_distance_m
            - focus_offset_mm * 1e-3
        )
        return SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, z_cam],
            target=[0.0, 0.0, z_cam + 1.0],
            lens_file=str(LENS_DATA),
            film_diagonal_mm=self.fmt.sensor_diagonal_mm(self.width, self.height),
            film_distance_mm=self.image_distance_m * 1000.0 + focus_offset_mm,
            aperture_diameter_mm=self.aperture_diameter_mm,
        )

    def lens_front_z(self, focus_offset_mm: float = 0.0) -> float:
        return self.z_focus - self.object_distance_m


def solve_geometry(
    spec: ShotSpec, fmt: FilmFormat, width: int, height: int, z_focus: float
) -> Geometry:
    """Pick the object distance whose paraxial magnification frames the declared field."""
    lens = parse_pbrt_lens(LENS_DATA)
    film_w_mm, film_h_mm = fmt.extents_mm(width, height)
    field_w_m = spec.stand.field_width_mm * 1e-3
    target_mag = film_w_mm / spec.stand.field_width_mm
    lo, hi = 0.15, 60.0
    for _ in range(80):  # |m| decreases monotonically with object distance
        mid = 0.5 * (lo + hi)
        if abs(finite_conjugate(lens, mid).transverse_magnification) > target_mag:
            lo = mid
        else:
            hi = mid
    distance = 0.5 * (lo + hi)
    conj = finite_conjugate(lens, distance)
    efl_mm = cardinal_results(lens).effective_focal_length_m * 1e3
    aperture = efl_mm / spec.lens.f_number
    stop = lens.stop
    if stop is None or aperture > stop.aperture_diameter_mm:
        limit = efl_mm / stop.aperture_diameter_mm if stop else float("nan")
        raise ValueError(
            f"f/{spec.lens.f_number:g} needs a {aperture:.2f} mm stop but this lens opens "
            f"to {stop.aperture_diameter_mm if stop else 0:.2f} mm (about f/{limit:.2f})"
        )
    return Geometry(
        fmt=fmt,
        width=width,
        height=height,
        field_w_m=field_w_m,
        field_h_m=field_w_m * film_h_mm / film_w_mm,
        object_distance_m=distance,
        image_distance_m=conj.image_distance_m,
        lens_length_m=sum(s.spacing_m for s in lens.surfaces[:-1]),
        magnification=abs(conj.transverse_magnification),
        aperture_diameter_mm=aperture,
        pitch_um=fmt.pitch_um(width, height),
        z_focus=z_focus,
    )


def stack_max_depth(spec: ShotSpec) -> int:
    """Path depth that reaches the background through every cel and the platen and back out.

    Lamp light reflected by the background crosses each acetate sheet (thin dielectric) and
    the platen twice; NEE shadow rays cannot pass dielectrics, so those bounces count. The
    old fixed 8 covers two cel levels; each extra level needs 2 more, else the background
    renders black (found 2026-11-06 with a 3-level car shot). Unchanged (8) for <= 2 levels.
    """
    n_cels = sum(1 for layer in spec.layers if layer.kind == "cel")
    return 8 + 2 * max(0, n_cels - 2)


def stack_z(spec: ShotSpec) -> dict[str, float]:
    """World z of each layer (and ``"platen"``): background at 0, cels toward the camera.

    A cel level adds its acetate gauge plus ``stand.paint_mm`` of paint/contact.
    """
    z = {spec.layers[0].name: 0.0}
    cursor = 0.0
    for layer in spec.layers[1:]:
        assert layer.kind == "cel"
        cursor -= (layer.elevation_mm + layer.gauge_mm + spec.stand.paint_mm) * 1e-3
        z[layer.name] = cursor
    if spec.stand.platen is not None:
        z["platen"] = cursor - spec.stand.platen.gap_mm * 1e-3
    return z


def elevation_scale(spec: ShotSpec, object_distance_m: float) -> dict[str, float]:
    """Sheet scale per layer so a multiplane level, painted to frame at its own height,
    still frames the field: (D - h) / D, with h its multiplane height (sum of
    ``elevation_mm`` only) above the focus layer's. Exactly 1 for every layer of a
    shot without elevations, so unelevated shots render bit-identically.
    """
    h = {spec.layers[0].name: 0.0}
    acc = 0.0
    for layer in spec.layers[1:]:
        assert layer.kind == "cel"
        acc += layer.elevation_mm * 1e-3
        h[layer.name] = acc
    if all(v == 0.0 for v in h.values()):
        return dict.fromkeys(h, 1.0)
    hf = h[spec.lens.focus_layer]
    return {k: (object_distance_m - (v - hf)) / object_distance_m for k, v in h.items()}


def _sheet(z: float, half_w: float, half_h: float, shift: float = 0.0) -> Any:
    import mitsuba as mi

    return (
        mi.ScalarTransform4f()
        .translate([0.0, 0.0, z + shift])
        .rotate(axis=[1, 0, 0], angle=180)
        .scale([half_w, half_h, 1.0])
    )


def lamp_objects(spec: ShotSpec, z_focus: float, shift: float) -> dict[str, dict[str, Any]]:
    """Two tungsten top lights, left and right: the ordinary-rostrum arrangement."""
    import mitsuba as mi

    lamps = spec.stand.lamps
    x = lamps.height_m * math.tan(math.radians(lamps.angle_deg))
    out: dict[str, dict[str, Any]] = {}
    for name, px in (("lamp_left", -x), ("lamp_right", x)):
        out[name] = {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f()
            .look_at(
                origin=[float(px), 0.0, z_focus - lamps.height_m + shift],
                target=[0.0, 0.0, z_focus + shift],
                up=[0, 1, 0],
            )
            .scale([lamps.half_extent_m[0], lamps.half_extent_m[1], 1.0]),
            "emitter": blackbody_area_light(lamps.temperature_k),
        }
    return out


def _paint_surface(spec: ShotSpec) -> PaintSurfaceProxy:
    if spec.stand.paint_surface == "smooth_coated":
        return PaintSurfaceProxy("smooth_coated", "smooth_coated")
    return PaintSurfaceProxy("lambertian", "lambertian")


def _film(geom: Geometry, bands: list[BandSpec]) -> FilmSpec:
    return FilmSpec(width=geom.width, height=geom.height, bands=bands)


# Derived texture PNGs, content-addressed. Each distinct texture is written once per
# process into an immutable, read-only blob (temp file + atomic rename) in a private
# store; a frame's ``dest`` is a COPY of the blob (never a hard link, so chmod/overwrite of a
# dest cannot reach the store).
# Nothing ever writes through ``dest`` and no cache key points at ``dest``, so a later
# request can neither change what another key returns nor see another frame's bytes.
_STORE: Path | None = None


def _store_dir() -> Path:
    global _STORE
    if _STORE is None or not _STORE.exists():
        _STORE = Path(tempfile.mkdtemp(prefix="celcam-assets-"))
        atexit.register(shutil.rmtree, _STORE, ignore_errors=True)
    return _STORE


def _blob(key: tuple[object, ...] | None, make: Callable[[], np.ndarray]) -> Path:
    """The immutable blob holding the PNG of ``make()``. ``key`` is a content key (all
    inputs of ``make``) that lets a hit skip ``make``; ``None`` hashes the made bytes."""
    store = _store_dir()
    if key is not None:
        blob = store / (hashlib.sha256(repr(key).encode()).hexdigest() + ".png")
        if blob.exists():
            return blob
    array = make()
    if key is None:
        h = hashlib.sha256(repr((array.dtype.str, array.shape)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
        blob = store / (h.hexdigest() + ".bytes.png")
        if blob.exists():
            return blob
    tmp = store / f"tmp-{os.getpid()}-{uuid.uuid4().hex}.png"
    write_artwork_u8(array, tmp)
    tmp.chmod(0o444)
    os.replace(tmp, blob)
    return blob


def _cached_asset(
    key: tuple[object, ...] | None, dest: Path, make: Callable[[], np.ndarray]
) -> Path:
    """``dest`` holds the PNG ``make()`` would write, reusing an earlier identical write."""
    blob = _blob(key, make)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(blob, tmp)  # a copy: never shares an inode with the store
        os.replace(tmp, dest)  # atomic; replaces the name, never the old inode's bytes
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _pixel_digest(cel: ImportedCel) -> str:
    """Hash of the cel's current pixel arrays (ink colour, ink coverage, paint ids)."""
    h = hashlib.sha256()
    for a in (cel.ink_srgb, cel.ink_coverage, cel.paint_id):
        h.update(repr((a.dtype.str, a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _cel_key(cel: ImportedCel) -> tuple[object, ...]:
    """All inputs of the cel's textures. Keyed on the current pixels, not the source-file
    hashes, so a caller that edits an imported cel's arrays can never get textures of the
    unedited cel (or poison them for later imports). Hashing costs ~10 ms per 4K cel."""
    return (
        _pixel_digest(cel),
        tuple(sorted(cel.palette.items())),
        cel.coverage_declaration,
        cel.alpha_mode,
    )


def _cel_texture_files(cel: ImportedCel, asset_dir: Path) -> tuple[Path, Path]:
    """Derived paint and coverage PNGs of a cel (bytes identical to the old float path)."""
    base = _cel_key(cel)
    paint = _cached_asset(
        ("paint", *base),
        asset_dir / f"{cel.name}_paint.png",
        cel.reflectance_texels_u8,
    )
    mask = _cached_asset(
        ("coverage", *base),
        asset_dir / f"{cel.name}_coverage.png",
        lambda: _u8_mask(cel.coverage),
    )
    return paint, mask


def _u8_mask(on: np.ndarray) -> np.ndarray:
    """A boolean mask as the exact 0/255 RGB bytes the old 0/1 float encode produced."""
    return np.repeat(on.astype(np.uint8)[..., None] * np.uint8(255), 3, axis=-1)


def main_scene(
    spec: ShotSpec,
    geom: Geometry,
    bands: list[BandSpec],
    *,
    background_png: Path,
    cels: dict[str, ImportedCel],
    asset_dir: Path,
    spp: int,
    seed: int,
    sheet_hw: tuple[float, float],
    name: str = "shot_main",
) -> SceneSpec:
    """The reflected pass: lamps on, stack of background + cels (+ platen)."""

    zs = stack_z(spec)
    ks = elevation_scale(spec, geom.object_distance_m)
    half_w, half_h = sheet_hw
    sh = geom.shift(spec.lens.focus_offset_mm)
    carrier = late_cel_era_carrier_prior()
    objects: dict[str, dict[str, Any]] = {
        "table": {
            "type": "rectangle",
            "to_world": _sheet(
                zs[spec.layers[0].name] + TABLE_OFFSET_M, half_w * 3, half_h * 3, sh
            ),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "uniform", "value": spec.stand.table_reflectance},
            },
        },
        "background": {
            "type": "rectangle",
            "to_world": _sheet(
                zs[spec.layers[0].name],
                half_w * ks[spec.layers[0].name],
                half_h * ks[spec.layers[0].name],
                sh,
            ),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {
                    "type": "bitmap",
                    "filename": str(background_png),
                    "filter_type": "bilinear",
                    "raw": False,
                },
            },
        },
    }
    for layer in spec.layers[1:]:
        assert layer.kind == "cel"
        cel = cels[layer.name]
        asset = asset_dir / "assets"
        paint_path, mask_path = _cel_texture_files(cel, asset)
        sheet = build_synthetic_cel(
            layer.name,
            paint_path,
            mask_path,
            carrier,
            paint_path=paint_path,
            mask_path=mask_path,
            size_m=(2 * half_w, 2 * half_h),
            paint_surface=_paint_surface(spec),
        )
        k = ks[layer.name]
        sheet["to_world"] = _sheet(zs[layer.name], half_w * k, half_h * k, sh)
        objects[layer.name] = sheet
    if spec.stand.platen is not None:
        objects["platen"] = {
            "type": "rectangle",
            "to_world": _sheet(zs["platen"], half_w * 2, half_h * 2, sh),
            "bsdf": {
                "type": "thindielectric",
                "int_ior": spec.stand.platen.ior,
                "ext_ior": 1.0,
            },
        }
    objects.update(lamp_objects(spec, geom.z_focus, sh))
    return SceneSpec(
        name=name,
        description="front-lit cel stack through the compound lens (shot main pass)",
        seed=seed,
        film=_film(geom, bands),
        sensor=geom.sensor(spec.lens.focus_offset_mm),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(
            type="path", max_depth=stack_max_depth(spec), hide_emitters=True
        ),
        objects=objects,
    )


def meter_scene(
    spec: ShotSpec,
    geom: Geometry,
    bands: list[BandSpec],
    *,
    sheet_hw: tuple[float, float],
    spp: int,
    seed: int,
) -> SceneSpec:
    """An 18% reflectance card at the background plane under the same lamps and platen."""
    half_w, half_h = sheet_hw
    zs = stack_z(spec)
    sh = geom.shift(spec.lens.focus_offset_mm)
    objects: dict[str, dict[str, Any]] = {
        "card": {
            "type": "rectangle",
            "to_world": _sheet(0.0, half_w * 3, half_h * 3, sh),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "uniform", "value": METER_ALBEDO},
            },
        },
    }
    if spec.stand.platen is not None:
        objects["platen"] = {
            "type": "rectangle",
            "to_world": _sheet(zs["platen"], half_w * 2, half_h * 2, sh),
            "bsdf": {
                "type": "thindielectric",
                "int_ior": spec.stand.platen.ior,
                "ext_ior": 1.0,
            },
        }
    objects.update(lamp_objects(spec, geom.z_focus, sh))
    return SceneSpec(
        name="shot_meter_card",
        description="18% reflectance card metering the main pass",
        seed=seed,
        film=_film(geom, bands),
        sensor=geom.sensor(spec.lens.focus_offset_mm),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(
            type="path", max_depth=stack_max_depth(spec), hide_emitters=True
        ),
        objects=objects,
    )


def gel_transmission(gel: GelDecl, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Transmission of a gel on a wavelength grid (sRGB gels use the reflectance lift)."""
    if gel.srgb is not None:
        from celcam.scene.cel_import import parse_hex_colour
        from celcam.spectral.lift import lift_srgb_reflectance

        rgb = srgb_decode(np.array(parse_hex_colour(gel.srgb), dtype=np.float64) / 255.0)
        return np.asarray(
            lift_srgb_reflectance((float(rgb[0]), float(rgb[1]), float(rgb[2])))(wavelengths_nm)
        )
    assert gel.wavelengths_nm is not None and gel.transmission is not None
    return np.interp(
        wavelengths_nm,
        gel.wavelengths_nm,
        gel.transmission,
        left=0.0,
        right=0.0,
    )


def gel_lamp_spectrum(gel: GelDecl, temperature_k: float) -> dict[str, str]:
    """Backlight emission: Planck(T) x gel transmission, as an irregular spectrum.

    Normalised to the lamp's own 560 nm radiance. The absolute scale is irrelevant
    because every T-pass is rescaled to its declared ``exposure_ratio`` against a
    full-open render of the same lamp and gel.
    """
    from celcam.spectral.illuminants import planck_radiance

    wl = np.arange(360.0, 830.0 + 1e-9, 5.0)
    values = planck_radiance(wl, temperature_k) / planck_radiance(560.0, temperature_k)
    values = values * gel_transmission(gel, wl)
    return {
        "type": "irregular",
        "wavelengths": ", ".join(f"{w:.1f}" for w in wl),
        "values": ", ".join(f"{v:.9g}" for v in values),
    }


def t_scene(
    spec: ShotSpec,
    geom: Geometry,
    bands: list[BandSpec],
    tpass: TPass,
    *,
    opacity_png: Path | None,
    spp: int,
    seed: int,
    sheet_hw: tuple[float, float],
    name: str,
    defocus: bool = True,
    diffuse: bool = True,
) -> SceneSpec:
    """One T-light exposure: an inverse mask lit from below through a gel.

    ``opacity_png=None`` removes the mask (a full-open reference used only to fix the
    pass's exposure ratio). The mask is a holdout: opaque (absorbing) where the
    artwork is, open where the glow is; the lamp behind it is spatially uniform so
    the gel spectrum survives (see ``matte_sequence.write_matte_opacity``).
    """
    import mitsuba as mi

    if tpass.defocus_frame is not None or (
        tpass.diffusion is not None and tpass.diffusion.spread_frame is not None
    ):
        raise ValueError("t_scene needs a resolved pass (celcam.shot.tframe.resolve_tpass)")
    half_w, half_h = sheet_hw
    z = geom.z_focus
    offset = tpass.defocus_mm if defocus else 0.0
    focus_mm = spec.lens.focus_offset_mm + offset
    sh = geom.shift(focus_mm)
    objects: dict[str, dict[str, Any]] = {
        "lightbox": {
            "type": "rectangle",
            "to_world": _sheet(z + LIGHTBOX_OFFSET_M, half_w, half_h, sh),
            "emitter": {
                "type": "area",
                "radiance": gel_lamp_spectrum(tpass.gel, tpass.lamp_temperature_k),
            },
        }
    }
    if opacity_png is not None:
        objects["tmask"] = {
            "type": "rectangle",
            "to_world": _sheet(z, half_w, half_h, sh),
            "bsdf": {
                "type": "mask",
                "opacity": {
                    "type": "bitmap",
                    "filename": str(opacity_png),
                    "filter_type": "nearest",
                    "raw": True,
                },
                "nested": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}},
            },
        }
    if diffuse and tpass.diffusion is not None:
        d = tpass.diffusion
        objects["diffusion_sheet"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f()
            .translate([0.0, 0.0, geom.lens_front_z(focus_mm) + d.distance_mm * 1e-3])
            .scale([0.12, 0.12, d.thickness_mm * 1e-3 / 2.0]),
            "bsdf": {
                "type": "roughdielectric",
                "distribution": "beckmann",
                "alpha": d.alpha,
                "int_ior": d.ior,
                "ext_ior": 1.0,
            },
        }
    return SceneSpec(
        name=name,
        description="T-light second exposure: inverse mask lit through a gel",
        seed=seed,
        film=_film(geom, bands),
        sensor=geom.sensor(focus_mm),
        sampler=SamplerSpec(sample_count=spp),
        integrator=IntegratorSpec(type="path", max_depth=8, hide_emitters=False),
        objects=objects,
    )


def write_opacity_png(open_mask: np.ndarray, path: Path) -> Path:
    """Mask opacity (1 = opaque) from an open mask: exact 0/1 if boolean, else graded.

    The scene's mask passes each ray with probability ``1 - opacity``, so the expected
    exposure is linear in a graded mask.
    """
    if open_mask.dtype != np.bool_:
        level = np.rint((1.0 - open_mask) * 255.0).astype(np.uint8)
        graded = ("graded_opacity", hashlib.sha256(level.tobytes()).hexdigest(), level.shape)
        return _cached_asset(
            graded, Path(path), lambda: np.repeat(level[..., None], 3, axis=-1)
        )
    key = (
        "opacity",
        hashlib.sha256(np.packbits(open_mask).tobytes()).hexdigest(),
        open_mask.shape,
    )
    return _cached_asset(key, Path(path), lambda: _u8_mask(~open_mask))
