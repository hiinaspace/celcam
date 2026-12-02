"""Phase 18 field-aware ghost ranking tests."""

from itertools import pairwise

import numpy as np

from celcam.benchmark.ghost_ranking import build_canonical_flare_source, rank_ghost_paths
from celcam.fixtures.lens import DATA
from celcam.optics.prescription import parse_pbrt_lens


def test_ranking_covers_every_path_and_is_deterministic() -> None:
    lens = parse_pbrt_lens(DATA)
    first = rank_ghost_paths(lens)
    second = rank_ghost_paths(lens)
    assert first == second
    assert len(first) == 45
    assert all(a.score >= b.score for a, b in pairwise(first))
    assert all(5 not in row.surfaces for row in first)


def test_ranking_classifies_field_blocked_and_negligible_paths() -> None:
    rows = rank_ghost_paths(parse_pbrt_lens(DATA))
    classifications = {row.classification for row in rows}
    assert "render-candidate" in classifications
    assert "field-blocked" in classifications
    assert "negligible-oracle-throughput" in classifications
    assert rows[0].name == "g09_10"


def test_canonical_sun_is_supersampled_unit_energy_and_occludable() -> None:
    clear = build_canonical_flare_source(128)
    occluded = build_canonical_flare_source(128, occluded=True)
    assert clear.shape == (512, 512, 3)
    assert np.allclose(np.sum(clear, axis=(0, 1)), 1.0)
    assert np.allclose(np.sum(occluded, axis=(0, 1)), 1.0)
    assert np.count_nonzero(occluded) < np.count_nonzero(clear)
    assert not np.array_equal(clear, occluded)
