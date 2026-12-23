"""Frame-relative T-light softening: resolve a fraction of the gate width to film-plane values.

``defocus_mm`` (film racked off focus) and the diffusion sheet's Beckmann ``alpha`` are
film-plane and angle quantities, so one setting blurs a 16 mm frame about twice as much,
relative to the frame, as an Academy frame. A shot may instead declare

* ``TPass.defocus_frame``: the geometric blur-circle **diameter** as a fraction of the
  gate width, and
* ``DiffusionDecl.spread_frame``: the per-axis RMS radius sigma of the sheet's point
  spread on the film, as a fraction of the gate width,

and this module resolves them against the actual lens and geometry. The resolved
film-plane values are what the Mitsuba scene sees (so scene hashes are those of the
equivalent absolute declaration) and are recorded in ``metrics.json``.

Defocus. A film plane displaced by ``delta`` from focus turns a point into a blur circle
of diameter ``c = delta * D_xp / z_xp``, with ``D_xp`` the exit-pupil diameter and
``z_xp`` the exit pupil to film distance (paraxial image of the stop through the lens
behind it). Aberrations and vignetting are not included.

Sheet. A slab with two rough faces deflects a ray by an RMS ``(n - 1) * alpha`` per axis
(small angle; a Beckmann face has per-axis slope sigma ``alpha / sqrt 2`` and the two
faces add in quadrature). A deflection ``theta`` at distance ``d`` in front of the lens
moves the apparent object point by ``theta * (u - d)`` and the image point by the
magnification ``v / u`` times that, so ``sigma_film = v * (n - 1) * alpha * (u - d) / u``
(``u``, ``v`` object and image distance from the lens vertices). ``SHEET_SIGMA_FACTOR``
scales it: 1.0 is the analytic value, replaced by a measured constant if the probe
(``probes/r7_frame_relative.py``) finds the analytic one off by more than 15 %.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from celcam.fixtures.lens import DATA as LENS_DATA
from celcam.optics.paraxial import refraction_matrix, translation_matrix
from celcam.optics.prescription import parse_pbrt_lens
from celcam.shot.scene import Geometry
from celcam.shot.spec import DiffusionDecl, TPass

#: Measured / analytic ratio of the sheet's film-plane sigma. The analytic small-angle model
#: under-predicts: ``probes/r7_frame_relative.py`` (2026-10-20, 512 px, 256 spp, night_street
#: geometry, f/5.6, sheet 30 mm in front, n 1.5) measured 1.320-1.376 (mean 1.354) over
#: alpha 0.004/0.008/0.016 on both formats, linear in alpha and format-independent, so a
#: constant replaces the analytic factor 1 (the off-by-35 % exceeds the 15 % bound). The
#: reason is not established (candidates: Beckmann tail/second-order refraction, oblique
#: path through the slab). Defocus matched the analytic model (1.01-1.13, the excess being
#: residual lens blur), so it carries no factor.
SHEET_SIGMA_FACTOR = 1.354
#: Resolved absolute values are rounded to these decimals so that a frame fraction written
#: to ~8 significant digits reproduces the same float (and scene hash) as the old
#: absolute declaration: 1 nm of film offset; 1e-9 of Beckmann alpha.
DEFOCUS_MM_DECIMALS = 6
ALPHA_DECIMALS = 9


@dataclass(frozen=True)
class ExitPupil:
    """Paraxial image of the stop through the lens behind it."""

    diameter_mm: float
    to_film_mm: float  # exit pupil to film (in-focus film plane), positive

    @property
    def ratio(self) -> float:
        """``D_xp / z_xp``: blur-circle diameter per unit film offset."""
        return self.diameter_mm / self.to_film_mm


def exit_pupil(geom: Geometry) -> ExitPupil:
    """Exit pupil of the shot lens at the shot's stop diameter and focus."""
    lens = parse_pbrt_lens(LENS_DATA)
    surfaces = list(lens.surfaces)
    stop_index = next(i for i, s in enumerate(surfaces) if s.is_stop)
    stop = surfaces[stop_index]
    # Matrix from the stop plane to the last vertex, in surface order.
    m = translation_matrix(stop.spacing_m, 1.0)
    n_before = _index_before(surfaces, stop_index)
    for s in surfaces[stop_index + 1 :]:
        m = refraction_matrix(n_before, s.index_after, s.radius_m) @ m
        n_before = s.index_after
        m = translation_matrix(s.spacing_m, n_before) @ m
    # The last spacing is the back focal run of the file, not lens length: drop it.
    last = surfaces[-1]
    m = np.linalg.inv(translation_matrix(last.spacing_m, n_before)) @ m
    a, b, c, d = (float(v) for v in m.ravel())
    s_img = -b / d  # image of the stop plane, from the last vertex (negative = virtual)
    mag = a + s_img * c
    return ExitPupil(
        diameter_mm=abs(mag) * geom.aperture_diameter_mm,
        to_film_mm=geom.image_distance_m * 1e3 - s_img * 1e3,
    )


def _index_before(surfaces: list[Any], stop_index: int) -> float:
    for s in reversed(surfaces[:stop_index]):
        if not s.is_stop:
            return float(s.index_after)
    return 1.0


def gate_width_mm(geom: Geometry) -> float:
    return geom.fmt.extents_mm(geom.width, geom.height)[0]


def defocus_mm_from_frame(frac: float, geom: Geometry) -> float:
    """Film offset whose geometric blur circle is ``frac`` of the gate width across."""
    return round(frac * gate_width_mm(geom) / exit_pupil(geom).ratio, DEFOCUS_MM_DECIMALS)


def frame_from_defocus_mm(defocus_mm: float, geom: Geometry) -> float:
    return defocus_mm * exit_pupil(geom).ratio / gate_width_mm(geom)


def blur_diameter_um(defocus_mm: float, geom: Geometry) -> float:
    return defocus_mm * exit_pupil(geom).ratio * 1e3


def defocus_magnification(defocus_mm: float, geom: Geometry) -> float:
    """Image size with the film racked ``defocus_mm`` off focus, relative to in focus.

    Each blur circle is centred on the ray through the middle of the exit pupil, and those
    rays keep spreading behind the focus: the soft image is also a larger one.
    """
    return 1.0 + defocus_mm / exit_pupil(geom).to_film_mm


def _sheet_sigma_per_alpha_mm(d: DiffusionDecl, geom: Geometry) -> float:
    """Film-plane sigma (mm) per unit Beckmann alpha."""
    u = geom.object_distance_m * 1e3
    v = geom.image_distance_m * 1e3
    return SHEET_SIGMA_FACTOR * v * (d.ior - 1.0) * (u - d.distance_mm) / u


def sheet_sigma_um(d: DiffusionDecl, alpha: float, geom: Geometry) -> float:
    """Predicted per-axis RMS radius (um) of the sheet's point spread on the film."""
    return alpha * _sheet_sigma_per_alpha_mm(d, geom) * 1e3


def alpha_from_spread_frame(frac: float, d: DiffusionDecl, geom: Geometry) -> float:
    return round(
        frac * gate_width_mm(geom) / _sheet_sigma_per_alpha_mm(d, geom), ALPHA_DECIMALS
    )


def spread_frame_from_alpha(alpha: float, d: DiffusionDecl, geom: Geometry) -> float:
    return alpha * _sheet_sigma_per_alpha_mm(d, geom) / gate_width_mm(geom)


def resolve_tpass(tp: TPass, geom: Geometry) -> tuple[TPass, dict[str, Any]]:
    """Absolute-form copy of ``tp`` for the scene, plus the record for ``metrics.json``."""
    defocus = tp.defocus_mm
    if tp.defocus_frame is not None:
        defocus = defocus_mm_from_frame(tp.defocus_frame, geom)
    diffusion = tp.diffusion
    sigma_um: float | None = None
    declared_spread = None
    if diffusion is not None:
        declared_spread = diffusion.spread_frame
        alpha = diffusion.alpha
        if diffusion.spread_frame is not None:
            alpha = alpha_from_spread_frame(diffusion.spread_frame, diffusion, geom)
        diffusion = diffusion.model_copy(update={"alpha": alpha, "spread_frame": None})
        sigma_um = sheet_sigma_um(diffusion, alpha, geom)
    resolved = tp.model_copy(
        update={"defocus_mm": defocus, "defocus_frame": None, "diffusion": diffusion}
    )
    record: dict[str, Any] = {
        "declared_defocus_frame": tp.defocus_frame,
        "declared_defocus_mm": None if tp.defocus_frame is not None else tp.defocus_mm,
        "declared_spread_frame": declared_spread,
        "resolved_defocus_mm": defocus,
        "resolved_blur_diameter_um": blur_diameter_um(defocus, geom),
        "resolved_diffusion_alpha": None if diffusion is None else diffusion.alpha,
        "predicted_sheet_sigma_um": sigma_um,
        "gate_width_mm": gate_width_mm(geom),
        "sheet_sigma_factor": SHEET_SIGMA_FACTOR,
    }
    return resolved, record
