from __future__ import annotations

import numpy as np

from celcam.benchmark.highlight_optics import _axis_ratio, _diameter, _energy


def test_footprint_metrics_match_centered_geometric_oracles() -> None:
    yy, xx = np.indices((41, 41))
    disk = ((xx - 20) ** 2 + (yy - 20) ** 2 <= 6**2).astype(np.float64)
    broad = ((xx - 20) ** 2 + (yy - 20) ** 2 <= 10**2).astype(np.float64)
    disk = np.repeat(disk[..., None], 3, axis=-1)
    broad = np.repeat(broad[..., None], 3, axis=-1)
    assert _diameter(broad) > _diameter(disk)
    assert abs(_axis_ratio(disk) - 1.0) < 1e-12


def test_separate_linear_plates_have_exact_energy_accounting() -> None:
    direct = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    ghost = direct / 128.0
    assert abs(_energy(direct + ghost) - _energy(direct) - _energy(ghost)) < 1e-12
