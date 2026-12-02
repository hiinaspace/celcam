"""Two-term Cauchy dispersion fitted from patent ``n_d`` and Abbe ``V_d`` data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from celcam.optics.prescription import LensPrescription

FRAUNHOFER_F_NM = 486.1327
FRAUNHOFER_D_NM = 587.5618
FRAUNHOFER_C_NM = 656.2725


class AbbeGlass(BaseModel):
    """Visible-range Cauchy model constrained by ``n_d`` and ``V_d``."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    nd: float = Field(gt=1.0)
    vd: float = Field(gt=0.0)

    @property
    def cauchy_b_nm2(self) -> float:
        delta = (self.nd - 1.0) / self.vd
        return delta / (1.0 / FRAUNHOFER_F_NM**2 - 1.0 / FRAUNHOFER_C_NM**2)

    @property
    def cauchy_a(self) -> float:
        return self.nd - self.cauchy_b_nm2 / FRAUNHOFER_D_NM**2

    def index(self, wavelength_nm: Any) -> Any:
        return self.cauchy_a + self.cauchy_b_nm2 / (wavelength_nm * wavelength_nm)


class GlassAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    surface_index: int = Field(ge=0)
    nd: float = Field(gt=1.0)
    vd: float = Field(gt=0.0)

    @property
    def glass(self) -> AbbeGlass:
        return AbbeGlass(nd=self.nd, vd=self.vd)


class GlassCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    reference_wavelength_nm: float = Field(gt=0.0)
    assignments: tuple[GlassAssignment, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_surfaces(self) -> GlassCatalog:
        indices = [item.surface_index for item in self.assignments]
        if len(indices) != len(set(indices)):
            raise ValueError("glass assignments must have unique surface indices")
        return self

    def by_surface(self) -> dict[int, AbbeGlass]:
        return {item.surface_index: item.glass for item in self.assignments}

    def validate_for(self, prescription: LensPrescription) -> None:
        assigned = self.by_surface()
        expected = {
            index
            for index, surface in enumerate(prescription.surfaces)
            if not surface.is_stop and surface.index_after != 1.0
        }
        if set(assigned) != expected:
            raise ValueError(
                f"glass surfaces {sorted(assigned)} do not match {sorted(expected)}"
            )
        for index, glass in assigned.items():
            scalar = prescription.surfaces[index].index_after
            if abs(glass.nd - scalar) > 0.002:
                raise ValueError(
                    f"surface {index} patent nd={glass.nd} disagrees with prescription {scalar}"
                )


def load_glass_catalog(path: str | Path) -> GlassCatalog:
    return GlassCatalog.model_validate(json.loads(Path(path).read_text()))


def prescription_at_wavelength(
    prescription: LensPrescription, catalog: GlassCatalog, wavelength_nm: float
) -> LensPrescription:
    """Return a monochromatic prescription with catalog indices substituted."""
    catalog.validate_for(prescription)
    glasses = catalog.by_surface()
    return prescription.model_copy(
        update={
            "surfaces": tuple(
                surface.model_copy(update={"index_after": glasses[index].index(wavelength_nm)})
                if index in glasses
                else surface
                for index, surface in enumerate(prescription.surfaces)
            )
        }
    )
