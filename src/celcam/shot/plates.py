"""Plate bookkeeping shared by ``run_shot`` and ``refilm``: per-pass linear exposure plates.

Every pass is a linear film-layer exposure ``(h, w, 3)``. They are combined by
*summation of linear exposure before development* (a multiple exposure), never in
display space. Two things happen to a plate on the way to the sum:

* an optional **lens-front filter** (fog, cross screen: a filter in front of the lens
  acts on that exposure's image only, so it belongs to the plate, not to the sum),
  applied through the ``PlateFilter`` hook below; and
* an optional linear **exposure scale** (a ``--pass-scale`` of ``refilm``; always 1 in
  ``run_shot``), which is a change of that exposure's duration/lamp level.

Stored ``negative_exposure_<pass>.exr`` plates are the *unfiltered, unscaled* plates as
the lens and sheet produced them, so a filter or a scale can be re-applied from them.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class PlateFilter(Protocol):
    """A per-plate lens-front filter: ``(h, w, 3)`` linear exposure in, same shape out.

    ``pitch_um`` is the film-plane pitch of the plate; ``geometry`` is the shot's
    :class:`celcam.shot.scene.Geometry` (lens distances, field size, aperture).
    """

    def __call__(self, plate: FloatArray, pitch_um: float, geometry: Any) -> FloatArray: ...


#: ``{pass name or "*": [filters applied in order]}``. ``"*"`` applies to every plate.
PlateFilters = Mapping[str, Sequence[PlateFilter]]


def filtered_plate(
    name: str,
    plate: FloatArray,
    pitch_um: float,
    geometry: Any,
    filters: PlateFilters | None,
) -> FloatArray:
    """``plate`` through the lens-front filters declared for ``name`` (and ``"*"``)."""
    if not filters:
        return plate
    out = plate
    for flt in (*filters.get("*", ()), *filters.get(name, ())):
        out = np.asarray(flt(out, pitch_um, geometry), dtype=np.float64)
        if out.shape != plate.shape:
            raise ValueError(f"plate filter changed the shape of {name!r}: {plate.shape}")
    return out


def combine_plates(
    plates: Mapping[str, FloatArray],
    *,
    scales: Mapping[str, float] | None = None,
    filters: PlateFilters | None = None,
    pitch_um: float = 0.0,
    geometry: Any = None,
) -> tuple[FloatArray, dict[str, FloatArray]]:
    """Total linear exposure and the per-pass plates (filtered, then scaled) behind it."""
    scales = scales or {}
    unknown = set(scales) - set(plates)
    if unknown:
        raise ValueError(f"unknown pass(es) {sorted(unknown)}; plates are {sorted(plates)}")
    used: dict[str, FloatArray] = {}
    for name, plate in plates.items():
        used[name] = scales.get(name, 1.0) * filtered_plate(
            name, plate, pitch_um, geometry, filters
        )
    total = sum(used.values())
    assert isinstance(total, np.ndarray)
    return total, used


# ----------------------------------------------------------------- plate cache keys


def _manifest_payload(scene: Any) -> str:
    return json.dumps(scene.manifest_dict(), sort_keys=True)


def plate_cache_key(scene: Any, work: Path) -> str:
    """Location-independent hash of a scene for the plate cache.

    A scene's own ``content_hash`` includes the paths of the derived PNGs in
    ``<out_dir>/work/assets``, so the same scene rendered into another directory hashed
    differently and no cache could be shared between runs. Here the ``work`` prefix is
    replaced by a sentinel and the *bytes* of each referenced work asset (masks, cel
    paint and coverage) are hashed in, so the key follows what was rendered, not where.
    """
    payload = _manifest_payload(scene)
    work_s = str(work)
    digest = hashlib.sha256()
    digest.update(payload.replace(work_s, "<work>").encode())
    for rel in sorted(set(re.findall(re.escape(work_s) + r'/(assets/[^"]+)', payload))):
        path = Path(work_s) / rel
        digest.update(rel.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest() if path.exists() else b"?")
    return digest.hexdigest()[:16]


def legacy_plate_cache_keys(scene: Any, work: Path, other_work: Path) -> list[str]:
    """Pre-R7 keys (``scene.content_hash()``) the scene would have had if its ``work``
    directory were ``other_work``: lets a new run reuse plates cached by an old run.
    Tries ``other_work`` as given and as an absolute path."""
    payload = _manifest_payload(scene)
    out = []
    for cand in dict.fromkeys([str(other_work), str(other_work.resolve())]):
        out.append(hashlib.sha256(payload.replace(str(work), cand).encode()).hexdigest()[:16])
    return out
