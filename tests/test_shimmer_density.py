"""Phase 21 shimmer density/envelope tests."""

import numpy as np
import pytest

from celcam.benchmark.shimmer_density import (
    BASE_COUNT,
    apply_energy_policy,
    generate_density_glints,
)
from celcam.benchmark.shimmer_mixtures import rasterize_mixture


def test_density_population_is_deterministic_and_nested() -> None:
    first, attempts = generate_density_glints(64, 0.7, count=80, seed=3)
    second, repeated_attempts = generate_density_glints(64, 0.7, count=80, seed=3)
    assert first == second
    assert attempts == repeated_attempts
    assert attempts >= len(first)
    assert first[:40] == second[:40]


def test_matched_total_policy_conserves_source_energy() -> None:
    master, _ = generate_density_glints(64, 1.0, count=80, seed=4)
    target = sum(glint.radiance for glint in master[:20])
    energies = []
    for count in (20, 40, 80):
        selected = apply_energy_policy(master[:count], "matched_total", target)
        source, errors = rasterize_mixture(64, selected, ["circle"] * count, np.zeros(count))
        energies.append(float(np.sum(source[..., 0])))
        assert np.max(errors) < 2e-15
    assert energies == pytest.approx([target] * 3, abs=2e-14)


def test_fixed_per_point_policy_exposes_energy_increase() -> None:
    master, _ = generate_density_glints(64, 0.5, count=80, seed=5)
    target = (
        sum(glint.radiance for glint in master[:BASE_COUNT])
        if len(master) >= BASE_COUNT
        else 1.0
    )
    low = apply_energy_policy(master[:20], "fixed_per_point", target)
    high = apply_energy_policy(master[:80], "fixed_per_point", target)
    assert sum(glint.radiance for glint in high) > sum(glint.radiance for glint in low)


def test_invalid_density_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="outside"):
        generate_density_glints(32, 1.0)
    with pytest.raises(ValueError, match="outside"):
        apply_energy_policy([], "hidden", 1.0)
