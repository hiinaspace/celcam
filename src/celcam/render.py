"""The render entry point.

Thin by design: build, render, attach channel names. Anything cleverer belongs
in a fixture or in the (future) lens/film stages, not here.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from celcam.imageio import SpectralImage, from_render
from celcam.scene.build import build
from celcam.scene.spec import SceneSpec


@dataclass(frozen=True)
class RenderResult:
    image: SpectralImage
    seconds: float
    spec: SceneSpec
    # The seed actually used, after any override. Carried out of the renderer
    # because `spec.seed` alone does not identify the render a sweep performed.
    seed: int

    @property
    def mean(self) -> float:
        return float(self.image.data.mean())


def render(spec: SceneSpec, seed: int | None = None) -> RenderResult:
    """Render a spec. Requires :func:`celcam.determinism.configure` first.

    ``seed`` overrides ``spec.seed`` for sweeps that need independent noise
    realisations (e.g. estimating Monte Carlo error). Anything that overrides it
    must record the override in the manifest, or the run stops being reproducible.
    """
    import drjit as dr
    import mitsuba as mi

    scene = build(spec)
    effective_seed = spec.seed if seed is None else seed

    start = time.perf_counter()
    result = mi.render(
        scene,
        spp=spec.sampler.sample_count,
        # ty: the stub declares seed as mi.UInt32; the runtime takes a Python int.
        seed=effective_seed,  # ty: ignore[invalid-argument-type]
    )
    dr.eval(result)
    dr.sync_thread()
    seconds = time.perf_counter() - start

    array = np.array(result)
    return RenderResult(
        image=from_render(array, spec.film.channel_names),
        seconds=seconds,
        spec=spec,
        seed=effective_seed,
    )


def render_chunked(
    spec: SceneSpec, chunks: Sequence[tuple[int, int]]
) -> tuple[SpectralImage, float]:
    """Render ``chunks = [(spp, seed), ...]`` of one spec against ONE built scene.

    Returns the spp-weighted mean over all chunks, a named ``SpectralImage`` (float32), and the
    seconds spent in transport. The scene (texture decode, spectral upsampling) is built
    once; each chunk is a separate ``mi.render`` call so the sample partition and seeds
    are exactly those of one :func:`render` call per chunk. Chunks are summed in float64 on
    the GPU and read back once.
    """
    import drjit as dr
    import mitsuba as mi

    scene = build(spec)
    total_spp = sum(n for n, _ in chunks)
    start = time.perf_counter()
    acc = None
    for n, seed in chunks:
        # ty: the stub declares seed as mi.UInt32; the runtime takes a Python int.
        # float64 accumulator: summing ~100 float32 chunks on the GPU would add rounding
        # the old host-side float64 sum did not have.
        piece = mi.TensorXf64(  # ty: ignore[call-non-callable]  (variant-dependent attribute)
            mi.render(scene, spp=n, seed=seed)  # ty: ignore[invalid-argument-type]
        ) * float(n)
        acc = piece if acc is None else acc + piece
        dr.eval(acc)
    assert acc is not None
    acc = acc / float(total_spp)
    dr.eval(acc)
    dr.sync_thread()
    seconds = time.perf_counter() - start
    return from_render(np.array(acc), spec.film.channel_names), seconds
