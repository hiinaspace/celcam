"""Fixtures that test the harness itself.

Everything else in this suite assumes reproducibility and assumes that spectral
bands mean what we think they mean. Those are the assumptions most likely to be
broken silently by a dependency upgrade, and least likely to be noticed, because
a slightly-different number reads as noise. So they get fixtures of their own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from celcam.determinism import DEFAULT_VARIANT, configure
from celcam.fixtures import FixtureContext, fixture
from celcam.imageio import read_exr, write_exr
from celcam.metrics import compare_images
from celcam.scene.spec import (
    BandSpec,
    FilmSpec,
    IntegratorSpec,
    SamplerSpec,
    SceneSpec,
    SensorSpec,
)

GOLDEN_DIR = Path(__file__).resolve().parents[3] / "tests" / "golden"


def _reference_scene(name: str = "golden_scene") -> SceneSpec:
    """A small scene with enough going on to notice a transport regression.

    Deliberately mixes a dielectric, a diffuse surface and an area light at 64×64,
    so the golden covers refraction, shadowing and spectral response together
    rather than testing one thing that the analytic fixtures already cover.
    """
    import mitsuba as mi

    return SceneSpec(
        name=name,
        description="dielectric sphere over a diffuse floor, lit by an area emitter",
        film=FilmSpec(
            width=64,
            height=64,
            bands=[
                BandSpec.triangular("b450", 450.0, 40.0),
                BandSpec.triangular("b550", 550.0, 40.0),
                BandSpec.triangular("b650", 650.0, 40.0),
            ],
        ),
        sensor=SensorSpec(fov=40.0, origin=[0.0, 1.2, 4.5], target=[0.0, 0.0, 0.0]),
        sampler=SamplerSpec(sample_count=128),
        integrator=IntegratorSpec(max_depth=8),
        objects={
            "floor": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f()
                .translate([0.0, -1.0, 0.0])
                .rotate(axis=[1, 0, 0], angle=-90)
                .scale(4.0),
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {"type": "uniform", "value": 0.4},
                },
            },
            "ball": {
                "type": "sphere",
                "radius": 0.7,
                "bsdf": {"type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0},
            },
            "lamp": {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f()
                .translate([1.5, 2.5, 1.5])
                .rotate(axis=[1, 0, 0], angle=90)
                .scale(0.6),
                "emitter": {
                    "type": "area",
                    "radiance": {"type": "uniform", "value": 12.0},
                },
            },
            # A dim ambient fill, purely so the golden is worth having: lit only
            # by the area emitter, most of the frame was black, and pixels at
            # zero cannot detect a regression. This lifts the floor and lets the
            # sphere refract a structured background.
            "env": {"type": "constant", "radiance": {"type": "uniform", "value": 0.6}},
        },
    )


@fixture(
    name="f20_determinism",
    description="Renders are bit-identical across reruns and thread counts",
)
def determinism(ctx: FixtureContext) -> None:
    """Two claims: rerunning is exact, and thread count does not perturb results.

    Mitsuba's ``independent`` sampler seeds per pixel, so parallelism should not
    change a single bit. If that ever stops being true, every tolerance in this
    suite becomes untrustworthy — a golden captured on 12 threads would no longer
    be reproducible on 1 — so this failing should be treated as suite-wide, not
    as one fixture's problem.
    """
    spec = SceneSpec(
        name="determinism_probe",
        description="small scene rendered repeatedly",
        film=FilmSpec(width=32, height=32, bands=[BandSpec.flat("flat", 400.0, 700.0)]),
        sensor=SensorSpec(fov=45.0, origin=[0.0, 0.0, 5.0]),
        sampler=SamplerSpec(sample_count=64),
        integrator=IntegratorSpec(max_depth=8),
        objects={
            "sphere": {
                "type": "sphere",
                "radius": 1.0,
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {"type": "uniform", "value": 0.6},
                },
            },
            "env": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}},
        },
    )

    configure(DEFAULT_VARIANT, thread_count=1)
    single = ctx.render(spec).image.data.copy()

    configure(DEFAULT_VARIANT, thread_count=8)
    multi = ctx.render(spec).image.data.copy()
    repeat = ctx.render(spec).image.data.copy()

    # Restore the default so later fixtures run at full speed.
    configure(DEFAULT_VARIANT, thread_count=None)

    ctx.log.check_absolute(
        "thread_count_max_difference",
        float(np.abs(single - multi).max()),
        0.0,
        tol=0.0,
        note="1 thread vs 8 threads must be bit-identical, not merely close",
    )
    ctx.log.check_absolute(
        "rerun_max_difference",
        float(np.abs(multi - repeat).max()),
        0.0,
        tol=0.0,
        note="same seed, same threads, must reproduce exactly",
    )


@fixture(
    name="f21_spectral_band_convention",
    description="specfilm bands stay unnormalised, and channel names survive EXR I/O",
    slow=True,
)
def spectral_band_convention(ctx: FixtureContext) -> None:
    """Two conventions this project's absolute radiometry depends on.

    1. Mitsuba's ``specfilm`` reports ``∫L(λ)S(λ)dλ``, *not* a weighted average.
       Every radiometric prediction in this suite folds in the band area, so if a
       future Mitsuba normalised its bands, all of them would shift together by
       a constant — which is exactly the kind of coherent change that reads as
       "someone changed the exposure" rather than as a bug.
    2. ``specfilm`` writes anonymous ``ch0..chN`` channels; we restore names on
       write. A golden with mislabelled bands is worse than no golden.
    """
    bands = [
        BandSpec.flat("narrow", 540.0, 560.0),  # area 20
        BandSpec.flat("wide", 400.0, 700.0),  # area 300
        BandSpec.triangular("tri", 550.0, 50.0),  # area 50
    ]
    spec = SceneSpec(
        name="band_convention",
        description="uniform environment viewed through three known bands",
        film=FilmSpec(width=8, height=8, bands=bands),
        sensor=SensorSpec(fov=45.0, origin=[0.0, 0.0, 5.0]),
        # Very high spp on a tiny image, for a reason worth knowing before Phase 4:
        # Mitsuba importance-samples wavelengths from the *combined* response of
        # all bands on the film, so a narrow band sharing a film with a wide one
        # receives few of them and converges far more slowly than its neighbours.
        # Measured here across 6 seeds: the 20 nm band's relative standard
        # deviation is 2.3% at 1024 spp, 1.4% at 8192, and 0.26% at 65536, while
        # the 300 nm band is at 0.01% throughout. Mean error is <=1e-3 everywhere,
        # so this is noise, not bias — confirmed by rendering the narrow band
        # alone, which is exact to float precision.
        #
        # Real emulsion layers are narrow and share a film, so this is the regime
        # Phase 4 lives in. Budget spp accordingly there.
        sampler=SamplerSpec(sample_count=65536),
        integrator=IntegratorSpec(max_depth=2),
        objects={"env": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}}},
    )
    result = ctx.render(spec)

    for band in bands:
        value = float(result.image.channel(band.name)[4, 4])
        # A uniform L=1 environment makes the band value equal its own area.
        # Tolerance source: wavelength-sampling noise on the narrowest band,
        # whose measured relative standard deviation at this spp is 0.26%.
        # 1e-2 is ~4 sigma — set from the convergence measurement above, not
        # fitted to whatever this particular seed happened to produce.
        ctx.log.check(
            f"band_{band.name}_equals_area",
            value,
            band.area,
            tol=1e-2,
            note=f"unnormalised band: value = L * area, area = {band.area:g} nm",
        )
        ctx.metrics[f"band_{band.name}"] = value
        ctx.log.check(
            f"band_{band.name}_mean_radiance",
            band.mean_radiance(value),
            1.0,
            tol=1e-2,
            note="dividing by band area recovers the scene's spectral radiance",
        )

    # The renderer emits bands in declaration order. Deliberately declared
    # non-alphabetically (narrow, wide, tri) so that an emitter which silently
    # sorted them would be caught here rather than by mislabelled spectra later.
    ctx.log.check_absolute(
        "render_band_order_is_declaration_order",
        float(list(result.image.channels) == [b.name for b in bands]),
        1.0,
        tol=0.0,
        note=f"channels were {list(result.image.channels)}",
    )

    path = write_exr(result.image, ctx.out_dir / "band_convention.exr")
    ctx.outputs.append(path)
    roundtrip = read_exr(path)

    # EXR sorts channels alphabetically in the container. That is fine — but only
    # because names travel with their own data. Verified per-channel by value,
    # not by position, because a permutation that broke the pairing would still
    # produce the right *set* of names.
    ctx.log.check_absolute(
        "exr_channel_order_is_alphabetical",
        float(list(roundtrip.channels) == sorted(b.name for b in bands)),
        1.0,
        tol=0.0,
        note=f"EXR returned {list(roundtrip.channels)}",
    )
    paired = all(
        float(roundtrip.channel(b.name)[4, 4]) == float(result.image.channel(b.name)[4, 4])
        for b in bands
    )
    ctx.log.check_absolute(
        "exr_roundtrip_preserves_name_data_pairing",
        float(paired),
        1.0,
        tol=0.0,
        note="each band's data must survive the container's reordering intact",
    )


@fixture(
    name="f22_golden_image",
    description="Reference render matches the committed golden",
    slow=True,
)
def golden_image(ctx: FixtureContext) -> None:
    """Regression guard over the full transport path.

    Unlike the analytic fixtures, this one cannot say *why* it failed — only that
    something changed. That is still worth having: it is the only fixture that
    would catch, say, a dielectric sampling change that preserves energy.

    Regenerate deliberately with ``celcam bless``, never casually. A blessed
    golden is a claim that the new image is correct, and the commit message
    should say why.
    """
    spec = _reference_scene()
    result = ctx.render(spec)
    ctx.save(result.image, "golden_candidate")

    golden_path = GOLDEN_DIR / "f22_reference.exr"
    if not golden_path.exists():
        raise AssertionError(
            f"no golden at {golden_path}. Create it with `celcam bless f22_golden_image` "
            "and commit it, having first satisfied yourself the image is right."
        )

    comparison = compare_images(result.image, read_exr(golden_path))
    ctx.metrics["golden_comparison"] = comparison.as_dict()

    # Determinism is exact (see f20), so a matching build reproduces the golden
    # bit for bit. The tolerance is not for noise — it is a small allowance for a
    # dependency rebuild changing float rounding. If this trips, look for a real
    # cause before blessing.
    ctx.log.check_absolute(
        "golden_rel_mse",
        comparison.rel_mse,
        0.0,
        tol=1e-8,
        note="expected bit-identical; any deviation deserves an explanation",
    )
    ctx.log.check_absolute(
        "golden_rel_err_p99",
        comparison.rel_err_p99,
        0.0,
        tol=1e-4,
        note="99th-percentile per-pixel relative error against the golden",
    )
