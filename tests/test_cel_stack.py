"""Unit guards for the p1-04 cel-stack scene builder."""

from __future__ import annotations

import pytest

from celcam.determinism import configure
from celcam.scene.cel_stack import CelLayer, cel_stack_objects, cel_stack_scene
from celcam.scene.spec import BandSpec


@pytest.fixture(autouse=True)
def _variant() -> None:
    configure()


def test_layers_are_sorted_and_remain_plain_geometry() -> None:
    objects = cel_stack_objects([CelLayer("far", z=0.4), CelLayer("near", z=0.2)])
    assert list(objects) == ["receiver", "near", "far"]
    assert all(obj["type"] == "rectangle" for obj in objects.values())
    assert objects["near"]["bsdf"] == {"type": "null"}


def test_scene_records_hidden_emitter_policy() -> None:
    spec = cel_stack_scene(
        "stack",
        [BandSpec.flat("flat", 400, 700)],
        [CelLayer("carrier", z=0.2)],
        emitter={"type": "rectangle", "emitter": {"type": "area", "radiance": 1.0}},
    )
    assert spec.integrator.hide_emitters is True
    assert set(spec.objects) == {"receiver", "carrier", "emitter"}


def test_rejects_duplicate_or_nonseparated_layers() -> None:
    with pytest.raises(ValueError, match="unique"):
        cel_stack_objects([CelLayer("same", z=0.2), CelLayer("same", z=0.3)])
    with pytest.raises(ValueError, match="above"):
        cel_stack_objects([CelLayer("below", z=0.0)])
