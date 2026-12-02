from pathlib import Path

import numpy as np

from celcam.optics.dispersion import (
    FRAUNHOFER_C_NM,
    FRAUNHOFER_D_NM,
    FRAUNHOFER_F_NM,
    AbbeGlass,
    load_glass_catalog,
    prescription_at_wavelength,
)
from celcam.optics.prescription import parse_pbrt_lens

ROOT = Path(__file__).parents[1]


def test_cauchy_fit_reproduces_nd_and_abbe_number() -> None:
    glass = AbbeGlass(nd=1.67125, vd=47.1)
    assert np.isclose(glass.index(FRAUNHOFER_D_NM), glass.nd, atol=1e-15)
    measured_vd = (glass.index(FRAUNHOFER_D_NM) - 1.0) / (
        glass.index(FRAUNHOFER_F_NM) - glass.index(FRAUNHOFER_C_NM)
    )
    assert np.isclose(measured_vd, glass.vd, rtol=1e-14)
    assert glass.index(FRAUNHOFER_F_NM) > glass.nd > glass.index(FRAUNHOFER_C_NM)


def test_patent_catalog_covers_every_glass_medium() -> None:
    lens = parse_pbrt_lens(ROOT / "data/lenses/dgauss.50mm.dat")
    catalog = load_glass_catalog(ROOT / "data/lenses/dgauss.50mm.glass.json")
    catalog.validate_for(lens)
    at_d = prescription_at_wavelength(lens, catalog, FRAUNHOFER_D_NM)
    for assignment in catalog.assignments:
        assert np.isclose(
            at_d.surfaces[assignment.surface_index].index_after, assignment.nd, atol=1e-15
        )
