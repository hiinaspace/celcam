from pathlib import Path

import pytest
from pydantic import ValidationError

from celcam.optics.prescription import (
    LensPrescription,
    LensProvenance,
    LensSurface,
    parse_pbrt_lens,
)

DATA = Path(__file__).parents[1] / "data" / "lenses" / "dgauss.50mm.dat"


def provenance() -> LensProvenance:
    return LensProvenance(source="test", source_path="test.dat")


def test_parser_preserves_the_bundled_eleven_rows_and_provenance() -> None:
    lens = parse_pbrt_lens(DATA)
    assert lens.name == "dgauss.50mm"
    assert len(lens.surfaces) == 11
    assert lens.provenance.commit == "30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572"
    assert lens.surfaces[0].radius_mm == 29.475
    assert lens.surfaces[5].is_stop
    assert lens.surfaces[-1].spacing_mm == 0.0
    assert lens.surfaces[0].radius_m == 0.029475


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spacing_mm": -1.0},
        {"aperture_diameter_mm": 0.0},
        {"aperture_diameter_mm": -1.0},
        {"radius_mm": 0.0, "index_after": 1.5},
        {"radius_mm": 10.0, "index_after": 0.0},
    ],
)
def test_surface_rejects_invalid_geometry(kwargs: dict[str, float]) -> None:
    values = {
        "radius_mm": 10.0,
        "spacing_mm": 1.0,
        "index_after": 1.5,
        "aperture_diameter_mm": 10.0,
    }
    values.update(kwargs)
    with pytest.raises(ValidationError):
        LensSurface(**values)


def test_prescription_requires_provenance() -> None:
    with pytest.raises(ValidationError):
        LensPrescription(  # ty: ignore[missing-argument]
            name="anonymous",
            surfaces=(
                LensSurface(
                    radius_mm=10.0,
                    spacing_mm=0.0,
                    index_after=1.5,
                    aperture_diameter_mm=10.0,
                ),
            ),
        )


def test_explicit_provenance_overrides_header() -> None:
    supplied = LensProvenance(source="local mirror", source_path="mirror/lens.dat")
    lens = parse_pbrt_lens(DATA, supplied)
    assert lens.provenance == supplied


def test_reversal_preserves_surface_count_and_stop() -> None:
    lens = parse_pbrt_lens(DATA)
    reverse = lens.reversed()
    assert reverse.surface_count == lens.surface_count
    assert reverse.stop is not None
    assert reverse.stop.aperture_diameter_mm == lens.stop.aperture_diameter_mm
    assert reverse.surfaces[0].radius_mm == -lens.surfaces[-1].radius_mm
