from pathlib import Path

import numpy as np
import pytest

from celcam.optics.ghost import GhostPath, enumerate_double_reflections, trace_ghost_from_film
from celcam.optics.paraxial import cardinal_results
from celcam.optics.prescription import parse_pbrt_lens
from celcam.optics.raytrace import Ray

ROOT = Path(__file__).parents[1]


def test_double_reflection_enumeration_excludes_stop() -> None:
    lens = parse_pbrt_lens(ROOT / "data/lenses/dgauss.50mm.dat")
    paths = enumerate_double_reflections(lens)
    assert len(paths) == 45
    assert len({path.name for path in paths}) == 45
    assert all(5 not in (path.first_surface, path.second_surface) for path in paths)


def test_path_sequence_has_two_reflections_and_returns_toward_scene() -> None:
    lens = parse_pbrt_lens(ROOT / "data/lenses/dgauss.50mm.dat")
    path = GhostPath(6, 9)
    events = path.events(lens)
    assert [index for index, event in events if event == "reflect"] == [6, 9]
    assert events[0] == (10, "transmit")
    assert events[-1] == (0, "transmit")

    rear_z = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    film_z = rear_z + cardinal_results(lens).bfd_m
    result = trace_ghost_from_film(
        Ray(np.array([0.0, 0.0, film_z]), np.array([0.0, 0.0, -1.0])), lens, path
    )
    assert result.transmitted
    assert result.ray is not None
    np.testing.assert_allclose(result.ray.direction, [0.0, 0.0, -1.0], atol=1e-14)
    assert 0.0 < result.throughput < 1.0


def test_path_rejects_stop_and_reversed_pair() -> None:
    lens = parse_pbrt_lens(ROOT / "data/lenses/dgauss.50mm.dat")
    with pytest.raises(ValueError):
        GhostPath(5, 9).validate_for(lens)
    with pytest.raises(ValueError):
        GhostPath(9, 6).validate_for(lens)
