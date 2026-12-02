"""Scene builders for separated cel layers.

The builder deliberately knows only about ordinary Mitsuba geometry and
materials.  A transparent carrier is a rectangle with a ``null`` BSDF and
paint is another rectangle with an ordinary opaque BSDF; there is no shadow
catcher, receiver mask, or compositor concept in this module.  This makes the
scene graph itself part of the p1-04 gate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)


@dataclass(frozen=True)
class CelLayer:
    """One rectangular cel layer.

    ``size`` is the full x/y extent in metres, ``center`` is its x/y centre,
    and ``z`` is the layer's distance above the receiver.  The material is a
    native Mitsuba BSDF dictionary, so this remains useful for a transparent
    carrier (``{"type": "null"}``) and for painted regions (for example a
    black diffuse patch) without introducing a second material API.
    """

    name: str
    z: float
    size: tuple[float, float] = (2.0, 2.0)
    center: tuple[float, float] = (0.0, 0.0)
    bsdf: Mapping[str, Any] = field(default_factory=lambda: {"type": "null"})

    def __post_init__(self) -> None:
        if not self.name or self.name in {"receiver", "emitter"}:
            raise ValueError("cel layer name must be non-empty and not reserved")
        if not isfinite(self.z):
            raise ValueError("cel layer z must be finite")
        if len(self.size) != 2 or any(not isfinite(v) or v <= 0 for v in self.size):
            raise ValueError("cel layer size must contain two positive finite values")
        if len(self.center) != 2 or any(not isfinite(v) for v in self.center):
            raise ValueError("cel layer center must contain two finite values")
        if self.bsdf.get("type") is None:
            raise ValueError("cel layer bsdf must be a Mitsuba plugin dictionary")

    def object_dict(self) -> dict[str, Any]:
        """Return the ordinary Mitsuba rectangle dictionary for this layer."""
        width, height = self.size
        x, y = self.center
        import mitsuba as mi

        return {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f()
            .translate([x, y, self.z])
            .scale([width / 2.0, height / 2.0, 1.0]),
            "bsdf": dict(self.bsdf),
        }


def cel_stack_objects(
    layers: Sequence[CelLayer],
    *,
    receiver_z: float = 0.0,
    receiver_size: tuple[float, float] = (2.0, 2.0),
    receiver_bsdf: Mapping[str, Any] | None = None,
    emitter: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the graph objects for a receiver, cel layers, and optional emitter.

    Layers are sorted by their physical ``z`` position, making the resulting
    object order deterministic while leaving each layer's explicit position
    unchanged.  The receiver is always an independent ordinary rectangle; a
    caller cannot accidentally turn it into a pre-darkened shadow texture.
    """
    if not isfinite(receiver_z):
        raise ValueError("receiver_z must be finite")
    if len(receiver_size) != 2 or any(not isfinite(v) or v <= 0 for v in receiver_size):
        raise ValueError("receiver_size must contain two positive finite values")
    if len({layer.name for layer in layers}) != len(layers):
        raise ValueError("cel layer names must be unique")
    if any(layer.z <= receiver_z for layer in layers):
        raise ValueError("cel layers must lie above the receiver")
    if emitter is not None and emitter.get("type") is None:
        raise ValueError("emitter must be a Mitsuba plugin dictionary")

    receiver_material = receiver_bsdf or {
        "type": "diffuse",
        "reflectance": {"type": "uniform", "value": 1.0},
    }
    rw, rh = receiver_size
    import mitsuba as mi

    objects: dict[str, dict[str, Any]] = {
        "receiver": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f()
            .translate([0.0, 0.0, receiver_z])
            .scale([rw / 2.0, rh / 2.0, 1.0]),
            "bsdf": dict(receiver_material),
        }
    }
    for layer in sorted(layers, key=lambda item: (item.z, item.name)):
        objects[layer.name] = layer.object_dict()
    if emitter is not None:
        objects["emitter"] = dict(emitter)
    return objects


def cel_stack_scene(
    name: str,
    bands: list[BandSpec],
    layers: Sequence[CelLayer],
    *,
    emitter: Mapping[str, Any] | None = None,
    width: int = 128,
    height: int = 128,
    sample_count: int = 1024,
    receiver_z: float = 0.0,
    receiver_size: tuple[float, float] = (2.0, 2.0),
    receiver_bsdf: Mapping[str, Any] | None = None,
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 6.0),
    hide_emitters: bool = True,
) -> SceneSpec:
    """Build a complete orthographic spectral scene containing separated cels.

    Scene lengths are metres.  The default ``box`` reconstruction filter is
    intentional: it leaves the pixel footprint explicit for edge measurements.
    ``hide_emitters`` affects only direct visibility from the sensor; area-light
    samples still illuminate the receiver and cast ordinary transport shadows.
    """
    if width <= 0 or height <= 0 or sample_count <= 0:
        raise ValueError("film dimensions and sample_count must be positive")
    objects = cel_stack_objects(
        layers,
        receiver_z=receiver_z,
        receiver_size=receiver_size,
        receiver_bsdf=receiver_bsdf,
        emitter=emitter,
    )
    return SceneSpec(
        name=name,
        description="separated cel layers with transport-generated shadows",
        film=FilmSpec(width=width, height=height, bands=bands),
        sensor=SensorSpec(type="orthographic", origin=list(sensor_origin)),
        sampler=SamplerSpec(sample_count=sample_count),
        integrator=IntegratorSpec(
            type="path", max_depth=6, rr_depth=1000, hide_emitters=hide_emitters
        ),
        objects=objects,
    )


# A descriptive alias for callers that prefer the verb in the task card.
build_cel_stack = cel_stack_scene
