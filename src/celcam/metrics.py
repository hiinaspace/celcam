"""Image and scalar comparison metrics.

Everything the harness grades on funnels through here so that a tolerance means
the same thing in every fixture.

On the choice of metrics: plain MSE is useless across a physically-scaled
spectral pipeline, where a highlight may be 10⁴× a shadow and absolute error is
dominated entirely by the bright end. Relative error is what tracks "is this the
same picture", so the headline numbers are relative-MSE and relative-error
percentiles. The max is reported but is *not* the recommended gate: a single
fireflied pixel in a Monte Carlo render will trip it without indicating any real
regression. Gate on p99 and rel-MSE; read max as a diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from celcam.imageio import SpectralImage

# Guards division where the reference is legitimately near zero (unlit pixels).
# Absolute floor rather than a relative one, in scene radiance units.
EPS = 1e-6


@dataclass(frozen=True)
class ImageComparison:
    rel_mse: float
    rel_err_p50: float
    rel_err_p99: float
    rel_err_max: float
    abs_err_max: float
    mean_actual: float
    mean_reference: float
    channels: tuple[str, ...]

    def as_dict(self) -> dict[str, float | list[str]]:
        return {
            "rel_mse": self.rel_mse,
            "rel_err_p50": self.rel_err_p50,
            "rel_err_p99": self.rel_err_p99,
            "rel_err_max": self.rel_err_max,
            "abs_err_max": self.abs_err_max,
            "mean_actual": self.mean_actual,
            "mean_reference": self.mean_reference,
            "channels": list(self.channels),
        }


def compare_images(actual: SpectralImage, reference: SpectralImage) -> ImageComparison:
    """Compare two images that must agree on geometry and channel identity."""
    if set(actual.channels) != set(reference.channels):
        raise ValueError(
            f"channel mismatch: {list(actual.channels)} vs {list(reference.channels)}. "
            "Comparing these would silently misalign spectral bands."
        )
    if actual.data.shape != reference.data.shape:
        raise ValueError(f"shape mismatch: {actual.data.shape} vs {reference.data.shape}")

    # Align by name, not position. A fresh render carries bands in declaration
    # order while a golden read back from EXR carries them alphabetically (the
    # container sorts them), so positional comparison would report enormous
    # errors for two identical images whenever band names are not already sorted.
    order = [actual.channels.index(name) for name in reference.channels]
    a = actual.data[..., order].astype(np.float64)
    b = reference.data.astype(np.float64)
    denom = np.maximum(np.abs(b), EPS)
    rel = np.abs(a - b) / denom

    return ImageComparison(
        rel_mse=float(np.mean(((a - b) ** 2) / (b**2 + EPS))),
        rel_err_p50=float(np.percentile(rel, 50)),
        rel_err_p99=float(np.percentile(rel, 99)),
        rel_err_max=float(rel.max()),
        abs_err_max=float(np.abs(a - b).max()),
        mean_actual=float(a.mean()),
        mean_reference=float(b.mean()),
        channels=reference.channels,
    )


def rel_error(actual: float, expected: float) -> float:
    """Signed-magnitude relative error of a scalar measurement."""
    return abs(actual - expected) / max(abs(expected), EPS)


def _margin(err: float, tol: float) -> float:
    """How close a check came to failing, as a fraction of its tolerance.

    A zero tolerance is an exactness claim (bit-identical output, an ordering
    that must hold), so meeting it exactly is a margin of 0, not infinity.
    """
    if tol > 0:
        return err / tol
    return 0.0 if err == 0 else float("inf")


@dataclass
class CheckLog:
    """Accumulates named scalar assertions for one fixture.

    A fixture records every quantity it measured, whether or not it passed, so
    the manifest shows *how close* a passing check was. A check that has been
    passing at 0.98× its tolerance for weeks is a regression waiting to happen,
    and that is invisible if only failures are recorded.
    """

    entries: list[dict[str, object]] = field(default_factory=list)

    def check(
        self, name: str, measured: float, expected: float, tol: float, note: str = ""
    ) -> bool:
        err = rel_error(measured, expected)
        passed = err <= tol
        self.entries.append(
            {
                "name": name,
                "measured": measured,
                "expected": expected,
                "rel_err": err,
                "tol": tol,
                "margin": _margin(err, tol),
                "passed": passed,
                "note": note,
            }
        )
        return passed

    def check_absolute(
        self, name: str, measured: float, expected: float, tol: float, note: str = ""
    ) -> bool:
        """For quantities whose expected value is legitimately zero."""
        err = abs(measured - expected)
        passed = err <= tol
        self.entries.append(
            {
                "name": name,
                "measured": measured,
                "expected": expected,
                "abs_err": err,
                "tol": tol,
                "margin": _margin(err, tol),
                "passed": passed,
                "note": note,
            }
        )
        return passed

    @property
    def passed(self) -> bool:
        return all(bool(e["passed"]) for e in self.entries)

    @property
    def failures(self) -> list[dict[str, object]]:
        return [e for e in self.entries if not e["passed"]]
