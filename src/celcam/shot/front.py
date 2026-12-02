"""Wire the lens-front filters (:mod:`celcam.optics.front_filter`) into shots.

A shot declares ``[lens] front_filters`` (on the lens for every exposure) and
``[[t_passes]] front_filters`` (added for that T-light pass only, e.g. a cross screen put
on for the backlit pass). A filter acts on one exposure's linear film-layer plate, so it
is applied per plate, in list order (lens-level first), before the plates are summed
(see :mod:`celcam.shot.plates`). The stored ``negative_exposure_*.exr`` plates stay
unfiltered.

Geometry comes from the shot's :class:`~celcam.shot.scene.Geometry`: image distance ``v``,
object distance ``u`` (both from the lens vertices) and the entrance-pupil diameter
``D = EFL / N``. Spectral weights (used by cross screens): layer sensitivity x blackbody
lamp (``stand.lamps.temperature_k`` for the main pass, the pass's
``lamp_temperature_k`` for a T pass) x, for a T pass, the gel transmission.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from celcam.optics.front_filter import (
    CrossScreenDecl,
    FogFilterDecl,
    FrontFilterGeometry,
    SpectralWeights,
    _kernel_shape,
    apply_front_filters,
    filter_psf_report,
)
from celcam.shot.scene import Geometry, gel_transmission
from celcam.shot.spec import GelDecl, ShotSpec

FloatArray = NDArray[np.float64]
Decl = FogFilterDecl | CrossScreenDecl

#: Wavelength grid of the spectral weights: 20 nm steps, 380-720 nm, samples below 1e-3 of
#: the peak dropped (the defaults of ``front_filter.tungsten_layer_weights``).
WEIGHT_GRID_NM = (380.0, 720.0, 20.0)
WEIGHT_FLOOR = 1e-3


def front_filter_geometry(geom: Geometry) -> FrontFilterGeometry:
    return FrontFilterGeometry(
        image_distance_mm=geom.image_distance_m * 1e3,
        object_distance_mm=geom.object_distance_m * 1e3,
        pupil_diameter_mm=geom.aperture_diameter_mm,
    )


def layer_weights(
    stock: Any, temperature_k: float, gel: GelDecl | None = None
) -> SpectralWeights:
    """Layer sensitivity x blackbody (x gel) weights ``(wavelengths_nm, weights[3, n])``."""
    from celcam.spectral.illuminants import planck_radiance

    lo, hi, step = WEIGHT_GRID_NM
    wl = np.arange(lo, hi + 0.5 * step, step)
    source = planck_radiance(wl, temperature_k)
    if gel is not None:
        source = source * gel_transmission(gel, wl)
    weights = stock.exposure_kernel(wl, scale=source).T
    keep = weights.max(axis=0) >= WEIGHT_FLOOR * weights.max()
    return wl[keep], weights[:, keep]


@dataclass(frozen=True)
class PlateFilterChain:
    """The ordered front filters of one exposure (a ``plates.PlateFilter``)."""

    decls: tuple[Decl, ...]
    geometry: FrontFilterGeometry
    weights: SpectralWeights
    weights_label: str

    def __call__(self, plate: FloatArray, pitch_um: float, geometry: Any = None) -> FloatArray:
        return apply_front_filters(plate, self.decls, self.geometry, pitch_um, self.weights)

    def report(self, frame_hw: tuple[int, int], pitch_um: float) -> dict[str, Any]:
        """Filters, parameters and per-filter kernel energy accounting for ``metrics.json``."""
        kernels = []
        for decl in self.decls:
            shape = _kernel_shape(decl, frame_hw, self.geometry, pitch_um, self.weights[0])
            kernel, info = filter_psf_report(decl, self.geometry, pitch_um, self.weights, shape)
            kernels.append(
                {
                    "kind": decl.kind,
                    "kernel_shape": list(shape),
                    "kernel_sum_per_layer": [float(kernel[i].sum()) for i in range(3)],
                    "accounting": jsonable(info),
                }
            )
        return {
            "filters": [d.model_dump(mode="json") for d in self.decls],
            "geometry": {
                "image_distance_mm": self.geometry.image_distance_mm,
                "object_distance_mm": self.geometry.object_distance_mm,
                "pupil_diameter_mm": self.geometry.pupil_diameter_mm,
            },
            "spectral_weights": self.weights_label,
            "pitch_um": pitch_um,
            "kernels": kernels,
        }


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def declared_filters(spec: ShotSpec) -> dict[str, list[Decl]]:
    """``{plate name: filters}``: lens-level filters, then the pass's own (T passes)."""
    lens = list(spec.lens.front_filters)
    out: dict[str, list[Decl]] = {"main": lens}
    for tp in spec.t_passes:
        out[tp.name] = [*lens, *tp.front_filters]
    return out


def build_plate_filters(
    spec: ShotSpec,
    geom: Geometry,
    stock: Any,
    filters: Mapping[str, Sequence[Decl]] | None = None,
) -> dict[str, list[PlateFilterChain]]:
    """Per-plate filter chains (only plates that have filters). ``filters`` replaces the
    shot's declared ``{plate: filters}`` (a refilm override)."""
    declared = (
        declared_filters(spec) if filters is None else {k: list(v) for k, v in filters.items()}
    )
    fg = front_filter_geometry(geom)
    out: dict[str, list[PlateFilterChain]] = {}
    passes = {tp.name: tp for tp in spec.t_passes}
    for name, decls in declared.items():
        if not decls:
            continue
        if name in passes:
            tp = passes[name]
            weights = layer_weights(stock, tp.lamp_temperature_k, tp.gel)
            label = f"stock layer sensitivity x blackbody {tp.lamp_temperature_k:g} K x gel"
        else:
            temp = spec.stand.lamps.temperature_k
            weights = layer_weights(stock, temp)
            label = f"stock layer sensitivity x blackbody {temp:g} K (stand lamps)"
        out[name] = [PlateFilterChain(tuple(decls), fg, weights, label)]
    return out


def filter_reports(
    chains: Mapping[str, Sequence[Any]], frame_hw: tuple[int, int], pitch_um: float
) -> dict[str, Any]:
    return {
        n: [
            c.report(frame_hw, pitch_um)
            if hasattr(c, "report")
            else {"callable": type(c).__name__}
            for c in cs
        ]
        for n, cs in chains.items()
    }
