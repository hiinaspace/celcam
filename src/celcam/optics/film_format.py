"""Declared film formats: the one place a film size is allowed to live.

The project's worst failure was a silent one. ``pixel_size_um`` was hardcoded to
10 um while the geometry gave 31.25, so every accepted halation and grain look
was 3.1x wrong and no tolerance noticed (``docs/CONVENTIONS.md``). The fix is
structural: a film chain cannot be built without a :class:`FilmFormat`, and the
pitch is *derived* from the format and the render width, never written by hand.

Pitch convention
----------------
Pixels are square. The pitch is ``gate_width_mm / width_px * 1000`` (that
expression order, so the legacy derivation reproduces bit for bit). The render
height must then be the integer nearest ``width * gate_height / gate_width``:
:data:`ASPECT_TOLERANCE_PX` is half a pixel of height, which is exactly the
rounding residual of choosing an integer height. A render outside that
tolerance is rejected unless the caller names a crop policy -- there is no
silent non-square pixel and no silent re-framing.

``crop="inscribe"`` declares that the render covers the largest centred
rectangle of the render's aspect that fits inside the gate (e.g. a square chart
on Academy uses the full gate height and a centred square of it). The pitch is
then ``min(gate_w / w, gate_h / h)``.

The legacy format
-----------------
:data:`LEGACY_20MM_DIAGONAL` is **not a period format**. It is the undeclared
20 mm diagonal every compound-lens benchmark used before p23-04, kept so that
historical benchmarks do not silently move. Its gate adopts the render's aspect
at a fixed 20 mm diagonal (``fixed_diagonal_mm=20``) -- exactly what
``CompoundLensSensor`` did -- so it has no aspect check. Its nominal 16 x 12 mm
gate is the 4:3 case and is informational only.

Orthographic benchmarks have no lens and so no derivable film size; their
historical 10 um pitch was a declaration. :data:`LEGACY_10UM_PITCH` states it
(``fixed_pitch_um=10``). It is honest about the cost: its "gate" grows with the
render size, i.e. it is **not a fixed negative**, and it fails the
cross-resolution oracle in ``tests/test_film_calibration.py`` by design. It is
also what several compound-lens benchmarks were still silently passing as a
positional ``10.0`` (``ordinary_rostrum``'s print path, ``dangerous_light_still``'s
halation delta, ``rostrum_envelope``, ``paint_surface_envelope``); they now
declare it by name, so that inconsistency is visible rather than fixed behind
the owner's back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

CropPolicy = Literal["exact", "inscribe"]

# Half a pixel of render height: the residual of rounding width/aspect to an
# integer. Anything larger is a framing decision and needs a crop policy.
ASPECT_TOLERANCE_PX = 0.5

_INCH_MM = 25.4


@dataclass(frozen=True)
class FilmFormat:
    """A camera gate, in film-plane millimetres."""

    name: str
    gate_width_mm: float
    gate_height_mm: float
    provenance: str
    period: bool = True
    # Legacy modes; at most one. Neither is a physical gate.
    fixed_diagonal_mm: float | None = None
    fixed_pitch_um: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a film format needs a name")
        if not (self.gate_width_mm > 0.0 and self.gate_height_mm > 0.0):
            raise ValueError("gate dimensions must be positive")
        if not self.provenance:
            raise ValueError("a film format must state where its gate comes from")
        if self.fixed_diagonal_mm is not None and self.fixed_pitch_um is not None:
            raise ValueError("a format is a fixed diagonal or a fixed pitch, not both")
        if self.is_legacy and self.period:
            raise ValueError(
                "a legacy (fixed diagonal / fixed pitch) format is not a period gate"
            )

    @property
    def is_legacy(self) -> bool:
        return self.fixed_diagonal_mm is not None or self.fixed_pitch_um is not None

    @property
    def diagonal_mm(self) -> float:
        return math.hypot(self.gate_width_mm, self.gate_height_mm)

    @property
    def aspect(self) -> float:
        return self.gate_width_mm / self.gate_height_mm

    def height_px(self, width: int) -> int:
        """The render height whose aspect matches the gate, for ``width``."""
        if width <= 0:
            raise ValueError("render width must be positive")
        return max(1, round(width / self.aspect))

    def extents_mm(
        self, width: int, height: int, crop: CropPolicy = "exact"
    ) -> tuple[float, float]:
        """Film-plane width and height, in mm, covered by a ``width x height`` render."""
        if width <= 0 or height <= 0:
            raise ValueError("render resolution must be positive")
        if self.fixed_diagonal_mm is not None:
            # Mirrors CompoundLensSensor exactly: the gate takes the render's
            # aspect at a constant diagonal.
            render_aspect = width / height
            film_height_mm = self.fixed_diagonal_mm / math.sqrt(
                1.0 + render_aspect * render_aspect
            )
            return render_aspect * film_height_mm, film_height_mm
        pitch_mm = self.pitch_um(width, height, crop) / 1000.0
        return width * pitch_mm, height * pitch_mm

    def pitch_um(self, width: int, height: int, crop: CropPolicy = "exact") -> float:
        """Micrometres of film per rendered pixel (square pixels)."""
        if width <= 0 or height <= 0:
            raise ValueError("render resolution must be positive")
        if self.fixed_diagonal_mm is not None:
            film_width_mm, _ = self.extents_mm(width, height)
            return film_width_mm / width * 1000.0
        if self.fixed_pitch_um is not None:
            return self.fixed_pitch_um
        if crop == "inscribe":
            return min(self.gate_width_mm / width, self.gate_height_mm / height) * 1000.0
        if crop != "exact":
            raise ValueError(f"unknown crop policy {crop!r}")
        expected_height = width / self.aspect
        if abs(height - expected_height) > ASPECT_TOLERANCE_PX:
            raise ValueError(
                f"{width}x{height} does not match the {self.name} gate "
                f"({self.gate_width_mm:.3f} x {self.gate_height_mm:.3f} mm, "
                f"height {expected_height:.2f} px at this width); "
                "render at FilmFormat.height_px(width) or declare crop='inscribe'"
            )
        return self.gate_width_mm / width * 1000.0

    def sensor_diagonal_mm(self, width: int, height: int, crop: CropPolicy = "exact") -> float:
        """The ``film_diagonal_mm`` to hand ``CompoundLensSensor`` for this render.

        The sensor derives its extents from a diagonal and the render aspect;
        this is the diagonal that makes those extents equal :meth:`extents_mm`.
        For the legacy format it is the declared 20 mm, bit for bit.
        """
        if self.fixed_diagonal_mm is not None:
            return self.fixed_diagonal_mm
        film_width_mm, film_height_mm = self.extents_mm(width, height, crop)
        return math.hypot(film_width_mm, film_height_mm)


def _inches(name: str, width_in: float, height_in: float, provenance: str) -> FilmFormat:
    return FilmFormat(
        name=name,
        gate_width_mm=width_in * _INCH_MM,
        gate_height_mm=height_in * _INCH_MM,
        provenance=provenance,
    )


# Camera apertures. The inch figures are the SMPTE camera-aperture values as
# commonly tabulated; the standards text is not in this repository, so they are
# stated rather than cited to a page. Their mm conversions are exact.
ACADEMY_35 = _inches(
    "academy_35",
    0.864,
    0.630,
    "SMPTE 59 35 mm Academy camera aperture, 0.864 x 0.630 in (21.95 x 16.00 mm)",
)
SUPER_35 = _inches(
    "super_35",
    0.980,
    0.735,
    "Super 35 full camera aperture, 0.980 x 0.735 in (24.89 x 18.67 mm)",
)
STANDARD_16 = _inches(
    "standard_16",
    0.404,
    0.295,
    "SMPTE 7 16 mm camera aperture, 0.404 x 0.295 in (10.26 x 7.49 mm)",
)
SUPER_16 = _inches(
    "super_16",
    0.493,
    0.292,
    "Super 16 camera aperture, 0.493 x 0.292 in (12.52 x 7.42 mm)",
)
LEGACY_20MM_DIAGONAL = FilmFormat(
    name="legacy_20mm_diagonal",
    gate_width_mm=16.0,
    gate_height_mm=12.0,
    provenance=(
        "NOT a period format: the undeclared 20 mm diagonal every compound-lens "
        "benchmark used before p23-04. The gate takes the render's aspect at a "
        "fixed 20 mm diagonal; 16 x 12 mm is the 4:3 case. Kept so historical "
        "benchmarks reproduce exactly."
    ),
    period=False,
    fixed_diagonal_mm=20.0,
)
LEGACY_10UM_PITCH = FilmFormat(
    name="legacy_10um_pitch",
    gate_width_mm=5.12,
    gate_height_mm=3.84,
    provenance=(
        "NOT a period format and NOT a fixed negative: the 10 um pitch hardcoded "
        "before p23-04 (orthographic benchmarks, and positional 10.0 in several "
        "compound-lens print paths). The gate is width x 10 um; 5.12 x 3.84 mm is "
        "the 512x384 case. Kept so historical outputs reproduce exactly."
    ),
    period=False,
    fixed_pitch_um=10.0,
)

FORMATS: dict[str, FilmFormat] = {
    f.name: f
    for f in (
        ACADEMY_35,
        SUPER_35,
        STANDARD_16,
        SUPER_16,
        LEGACY_20MM_DIAGONAL,
        LEGACY_10UM_PITCH,
    )
}


def film_format(name: str) -> FilmFormat:
    """Look a declared format up by name (``academy_35``, ``super_35``, ...)."""
    key = name.lower().replace("-", "_")
    if key not in FORMATS:
        raise ValueError(f"unknown film format {name!r}; expected one of {sorted(FORMATS)}")
    return FORMATS[key]
