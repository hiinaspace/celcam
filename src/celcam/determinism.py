"""Deterministic execution policy.

Every number this project reports must be reproducible from the manifest alone.
That requires pinning three things before any Mitsuba call: the variant, the
Dr.Jit thread count, and the sampler seed.

**Verified property (Phase 0):** Mitsuba's ``independent`` sampler seeds
per-pixel, so renders are bit-identical across thread counts. ``celcam
validate`` asserts this continuously via the ``determinism`` fixture — if it
ever fails, tolerances across the whole suite become suspect, because we would
no longer be comparing like with like between a developer's run and a golden.
"""

from __future__ import annotations

import os

# The project's working variant. Spectral because the entire charter is about
# spectral transport; _ad because Phase 6 wants differentiable rendering and
# switching variants later would invalidate every golden.
DEFAULT_VARIANT = "llvm_ad_spectral"

# Fixed unless a fixture deliberately sweeps it. Any seed is as good as any
# other; what matters is that it is recorded and not drawn from the clock.
DEFAULT_SEED = 0


def configure(variant: str = DEFAULT_VARIANT, thread_count: int | None = None) -> None:
    """Pin the Mitsuba variant and Dr.Jit thread count.

    Call before building or rendering any scene. Idempotent.

    ``thread_count=None`` means "leave Dr.Jit's default", which is the machine's
    core count. Renders are bit-identical either way (see module docstring), so
    this exists for throughput control and for the determinism fixture, not for
    correctness.
    """
    import drjit as dr
    import mitsuba as mi

    if variant not in mi.variants():
        raise RuntimeError(
            f"Mitsuba variant {variant!r} was not compiled into this build. "
            f"Available: {mi.variants()}"
        )
    mi.set_variant(variant)

    if thread_count is not None:
        if thread_count < 1:
            raise ValueError(f"thread_count must be >= 1, got {thread_count}")
        dr.set_thread_count(thread_count)


def thread_count() -> int:
    import drjit as dr

    return dr.thread_count()


def env_thread_override() -> int | None:
    """``CELCAM_THREADS`` override, for pinning throughput on a shared box.

    The dev container also runs other background sync/sweep loops, so a long fixture sweep may
    want to leave a core or two alone.
    """
    raw = os.environ.get("CELCAM_THREADS")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"CELCAM_THREADS must be an integer, got {raw!r}") from exc
