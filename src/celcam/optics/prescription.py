"""Typed spherical-lens prescriptions and the PBRT four-column format.

The file format used by PBRT stores lengths in millimetres and describes each
surface from scene to film.  This module deliberately keeps that representation
at its boundary: consumers of a prescription should use the ``*_m`` properties,
which convert through :func:`celcam.units.mm` rather than repeating a scale
factor in an optical calculation.

The scalar indices in a PBRT prescription are monochromatic.  They are useful
for first-order geometry, but are not a glass catalogue and make no claim about
chromatic aberration.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from celcam.units import mm


class LensProvenance(BaseModel):
    """Source information that must travel with a lens prescription."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    source: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    commit: str | None = None
    citation: str | None = None
    notes: str | None = None


class LensSurface(BaseModel):
    """One PBRT-style spherical surface, with dimensions still in millimetres."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    radius_mm: float
    spacing_mm: float = Field(ge=0.0)
    index_after: float = Field(ge=0.0)
    aperture_diameter_mm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_surface(self) -> LensSurface:
        if self.radius_mm == 0.0 and self.index_after != 0.0:
            raise ValueError(
                "a radius-zero aperture stop must have index_after=0; "
                "plane refracting surfaces are not represented by this PBRT format"
            )
        if self.radius_mm != 0.0 and self.index_after == 0.0:
            raise ValueError("a refracting surface must have a positive index_after")
        return self

    @property
    def is_stop(self) -> bool:
        return self.radius_mm == 0.0

    @property
    def radius_m(self) -> float:
        return mm(self.radius_mm)

    @property
    def spacing_m(self) -> float:
        return mm(self.spacing_mm)

    @property
    def aperture_diameter_m(self) -> float:
        return mm(self.aperture_diameter_mm)


class LensPrescription(BaseModel):
    """An ordered, provenance-bearing spherical compound-lens prescription."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    provenance: LensProvenance
    surfaces: tuple[LensSurface, ...] = Field(min_length=1)

    @property
    def stop(self) -> LensSurface | None:
        return next((surface for surface in self.surfaces if surface.is_stop), None)

    @property
    def surface_count(self) -> int:
        return len(self.surfaces)

    def reversed(self) -> LensPrescription:
        """Return the same optical system viewed from its rear side.

        Reversing a prescription reverses the order, reverses the sign of each
        spherical radius, and changes each row's post-surface index to the
        medium that was before that surface.  The gap following a reversed row
        is the original gap preceding it.  Stop rows remain non-refracting.
        """

        before: list[float] = []
        current = 1.0
        for surface in self.surfaces:
            before.append(current)
            if not surface.is_stop:
                current = surface.index_after

        reversed_surfaces: list[LensSurface] = []
        for i in range(len(self.surfaces) - 1, -1, -1):
            original = self.surfaces[i]
            # The first reverse row has no preceding original gap.  At the rear
            # boundary the prescription's final spacing is normally zero.
            spacing = self.surfaces[i - 1].spacing_mm if i > 0 else 0.0
            index_after = 0.0 if original.is_stop else before[i]
            reversed_surfaces.append(
                LensSurface(
                    radius_mm=-original.radius_mm,
                    spacing_mm=spacing,
                    index_after=index_after,
                    aperture_diameter_mm=original.aperture_diameter_mm,
                )
            )
        return LensPrescription(
            name=f"{self.name} (reversed)",
            provenance=self.provenance,
            surfaces=tuple(reversed_surfaces),
        )


def _provenance_from_comments(comments: list[str], path: Path) -> LensProvenance:
    """Recover explicit ``Source`` fields from a prescription header."""

    text = " ".join(comment.strip() for comment in comments)
    commit_match = re.search(r"commit\s+([0-9a-f]{7,40})", text, re.IGNORECASE)
    source_match = next(
        (
            match
            for comment in comments
            if (match := re.match(r"Source:\s*(.+)", comment, re.IGNORECASE))
        ),
        None,
    )
    path_match = next(
        (
            match
            for comment in comments
            if (match := re.match(r"Source path:\s*(.+)", comment, re.IGNORECASE))
        ),
        None,
    )
    citation = None
    if "patent" in text.lower() or "Modern Lens Design" in text:
        citation = " ".join(comments[:3]).strip()
    return LensProvenance(
        source=source_match.group(1).strip() if source_match else "",
        source_path=(
            path_match.group(1).strip()
            if path_match and path_match.group(1).strip()
            else path.as_posix()
        ),
        commit=commit_match.group(1) if commit_match else None,
        citation=citation,
        notes="Scalar indices are monochromatic/no dispersion.",
    )


def parse_pbrt_lens(
    path: str | Path, provenance: LensProvenance | None = None
) -> LensPrescription:
    """Parse PBRT's ``radius spacing index aperture`` lens format.

    Blank lines and comments are ignored.  If no explicit provenance is passed,
    the standard PBRT source/commit header is parsed; a file without such a
    header is rejected rather than silently producing an anonymous lens.
    """

    source_path = Path(path)
    comments: list[str] = []
    surfaces: list[LensSurface] = []
    for line_number, raw_line in enumerate(source_path.read_text().splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            comments.append(line.removeprefix("#").strip())
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(
                f"{source_path}:{line_number}: expected four numeric columns, got {len(fields)}"
            )
        try:
            values = [float(value) for value in fields]
        except ValueError as exc:
            raise ValueError(f"{source_path}:{line_number}: non-numeric lens row") from exc
        surfaces.append(
            LensSurface(
                radius_mm=values[0],
                spacing_mm=values[1],
                index_after=values[2],
                aperture_diameter_mm=values[3],
            )
        )
    if not surfaces:
        raise ValueError(f"{source_path}: prescription contains no surfaces")
    if provenance is None:
        try:
            provenance = _provenance_from_comments(comments, source_path)
        except ValidationError as exc:
            raise ValueError(
                f"{source_path}: missing provenance; pass LensProvenance explicitly "
                "or add a source header"
            ) from exc
    return LensPrescription(
        name=source_path.stem,
        provenance=provenance,
        surfaces=tuple(surfaces),
    )


# Concise aliases used by callers that refer to the file format rather than its
# historical PBRT spelling.
load_pbrt_lens = parse_pbrt_lens
Surface = LensSurface
Prescription = LensPrescription
