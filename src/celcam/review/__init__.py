"""Human-review presentation tooling.

Renders nothing and grades nothing -- ``benchmark/`` owns the physics and the
tolerances. This package only lays out already-finished panels for a reviewer.
"""

from __future__ import annotations

from celcam.review.compare import ComparePanel, write_compare_viewer

__all__ = ["ComparePanel", "write_compare_viewer"]
