"""Unit-level guards for the p1-06 scene builder.

The rendered acceptance checks live in ``f35_diffusion``.  These tests keep the
scene graph honest so a future refactor cannot silently replace physical
transport with an image-space effect.
"""

from __future__ import annotations

from typing import Any

import pytest

from celcam.determinism import configure
from celcam.scene.diffusion import diffusion_sheet_scene
from celcam.scene.spec import BandSpec


@pytest.fixture(autouse=True)
def _variant() -> None:
    configure()


def test_rough_sheet_records_beckmann_alpha() -> None:
    spec = diffusion_sheet_scene("rough", [BandSpec.flat("flat", 400, 700)], alpha=0.2)
    bsdf = spec.objects["sheet"]["bsdf"]
    assert bsdf == {
        "type": "roughdielectric",
        "distribution": "beckmann",
        "alpha": 0.2,
        "int_ior": 1.5,
        "ext_ior": 1.0,
    }
    assert spec.integrator.type == "path"


def test_scattering_slab_uses_sigma_t_and_albedo() -> None:
    spec = diffusion_sheet_scene(
        "slab",
        [BandSpec.flat("flat", 400, 700)],
        interface="null",
        thickness_m=0.4,
        sigma_a_per_m=1.0,
        sigma_s_per_m=3.0,
    )
    assert spec.objects["sheet"]["bsdf"] == {"type": "null"}
    assert spec.objects["sheet"]["interior"] == {
        "type": "homogeneous",
        "sigma_t": 4.0,
        "albedo": 0.75,
    }
    assert spec.integrator.type == "volpath"


@pytest.mark.parametrize(
    ("field", "value"),
    [("thickness_m", 0.0), ("alpha", -0.1), ("sigma_a_per_m", -1.0), ("sigma_s_per_m", -1.0)],
)
def test_diffusion_parameters_reject_nonphysical_values(field: str, value: float) -> None:
    kwargs: dict[str, Any] = {field: value}
    with pytest.raises(ValueError):
        diffusion_sheet_scene("invalid", [BandSpec.flat("flat", 400, 700)], **kwargs)
