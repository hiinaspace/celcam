"""Analytic gate for the Phase 2 prescription and paraxial lens core.

This fixture intentionally does not render.  Its expected matrices are written
from the four scalar equations in the task card, independently of the
production composition routine; a shared matrix helper would only prove that
the helper agrees with itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import ValidationError

from celcam.fixtures import FixtureContext, fixture
from celcam.optics.dispersion import (
    FRAUNHOFER_C_NM,
    FRAUNHOFER_D_NM,
    FRAUNHOFER_F_NM,
    load_glass_catalog,
    prescription_at_wavelength,
)
from celcam.optics.paraxial import cardinal_results, finite_conjugate, system_matrix
from celcam.optics.prescription import (
    LensPrescription,
    LensProvenance,
    LensSurface,
    parse_pbrt_lens,
)
from celcam.optics.raytrace import Ray, ray_at_z, surface_vertices, trace_scene_to_film
from celcam.scene.spec import BandSpec, FilmSpec, SamplerSpec, SceneSpec, SensorSpec

DATA = Path(__file__).resolve().parents[3] / "data" / "lenses" / "dgauss.50mm.dat"
IDEAL_STOP = Path(__file__).resolve().parents[3] / "data" / "lenses" / "ideal-stop.dat"
GLASS_DATA = Path(__file__).resolve().parents[3] / "data" / "lenses" / "dgauss.50mm.glass.json"


def _provenance() -> LensProvenance:
    return LensProvenance(source="fixture", source_path="fixture.dat")


def _prescription(*surfaces: LensSurface, name: str = "fixture") -> LensPrescription:
    return LensPrescription(name=name, provenance=_provenance(), surfaces=surfaces)


def _surface(
    radius_m: float, spacing_m: float, index: float, aperture_m: float = 0.02
) -> LensSurface:
    return LensSurface(
        radius_mm=radius_m * 1000.0,
        spacing_mm=spacing_m * 1000.0,
        index_after=index,
        aperture_diameter_mm=aperture_m * 1000.0,
    )


def _manual_s(n1: float, n2: float, radius_m: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-(n2 - n1) / radius_m, 1.0]], dtype=np.float64)


def _manual_t(distance_m: float, n: float) -> np.ndarray:
    return np.array([[1.0, distance_m / n], [0.0, 1.0]], dtype=np.float64)


def _manual_system(*matrices: np.ndarray) -> np.ndarray:
    result = np.eye(2, dtype=np.float64)
    for matrix in matrices:
        result = matrix @ result
    return result


def _check_matrix(
    ctx: FixtureContext, name: str, actual: np.ndarray, expected: np.ndarray
) -> None:
    error = float(np.max(np.abs(actual - expected)))
    ctx.log.check_absolute(
        name,
        error,
        0.0,
        tol=5e-15,
        note="float64 paraxial matrix against independently written scalar matrices",
    )


@fixture(
    name="f40_paraxial_lens",
    description="PBRT prescription provenance and first-order compound-lens cardinal behavior",
)
def paraxial_lens(ctx: FixtureContext) -> None:
    lens = parse_pbrt_lens(DATA)
    ctx.log.check_absolute(
        "pbrt_surface_count",
        float(lens.surface_count),
        11.0,
        tol=0.0,
        note="official dgauss.50mm data has eleven ordered rows",
    )
    ctx.log.check_absolute(
        "pbrt_stop_count",
        float(sum(surface.is_stop for surface in lens.surfaces)),
        1.0,
        tol=0.0,
        note="radius=0/index=0 identifies the aperture stop",
    )
    ctx.log.check_absolute(
        "pbrt_provenance_commit",
        float(lens.provenance.commit == "30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572"),
        1.0,
        tol=0.0,
        note="source commit is preserved from the bundled PBRT header",
    )

    invalid = [
        lambda: LensPrescription(  # ty: ignore[missing-argument]
            name="missing", surfaces=lens.surfaces
        ),
        lambda: LensSurface(
            radius_mm=10.0, spacing_mm=-1.0, index_after=1.5, aperture_diameter_mm=10.0
        ),
        lambda: LensSurface(
            radius_mm=10.0, spacing_mm=1.0, index_after=1.5, aperture_diameter_mm=0.0
        ),
        lambda: LensSurface(
            radius_mm=0.0, spacing_mm=1.0, index_after=1.5, aperture_diameter_mm=10.0
        ),
    ]
    for i, make_invalid in enumerate(invalid):
        try:
            make_invalid()
        except ValidationError:
            rejected = 1.0
        else:
            rejected = 0.0
        ctx.log.check_absolute(
            f"invalid_prescription_{i}_rejected",
            rejected,
            1.0,
            tol=0.0,
            note="typed prescription rejects missing provenance and invalid surface geometry",
        )

    # Single spherical interface: C=-(n2-n1)/R, with A=1.
    n1, n2, radius = 1.0, 1.5, 0.1
    single = _prescription(_surface(radius, 0.0, n2))
    single_matrix = system_matrix(single)
    expected_single = _manual_s(n1, n2, radius)
    _check_matrix(ctx, "single_interface_matrix", single_matrix, expected_single)

    # Thin biconvex lens: the lens-maker equation is independently evaluated.
    n, r1, r2 = 1.5, 0.1, -0.1
    thin = _prescription(_surface(r1, 0.0, n), _surface(r2, 0.0, 1.0))
    thin_result = cardinal_results(thin)
    thin_f = 1.0 / ((n - 1.0) * (1.0 / r1 - 1.0 / r2))
    thin_expected = np.array([[1.0, 0.0], [-1.0 / thin_f, 1.0]])
    _check_matrix(ctx, "thin_lens_matrix", thin_result.matrix, thin_expected)
    ctx.log.check("thin_lens_efl", thin_result.efl_m, thin_f, 1e-14)

    # Thick lens: explicitly form S2*T*S1 and compare each cardinal value.
    thickness = 0.01
    thick = _prescription(_surface(r1, thickness, n), _surface(r2, 0.0, 1.0))
    thick_result = cardinal_results(thick)
    thick_expected = _manual_system(
        _manual_s(n, 1.0, r2), _manual_t(thickness, n), _manual_s(1.0, n, r1)
    )
    _check_matrix(ctx, "thick_lens_matrix", thick_result.matrix, thick_expected)
    ctx.log.check("thick_lens_efl", thick_result.efl_m, -1.0 / thick_expected[1, 0], 1e-14)
    ctx.log.check(
        "thick_lens_bfd",
        thick_result.bfd_m,
        -thick_expected[0, 0] / thick_expected[1, 0],
        1e-14,
    )

    # Two separated thin lenses, with the familiar combined power relation.
    f1, f2, separation = 0.1, 0.2, 0.03
    rr1, rr2 = 2.0 * (n - 1.0) * f1, 2.0 * (n - 1.0) * f2
    separated = _prescription(
        _surface(rr1, 0.0, n),
        _surface(-rr1, separation, 1.0),
        _surface(rr2, 0.0, n),
        _surface(-rr2, 0.0, 1.0),
    )
    separated_result = cardinal_results(separated)
    separated_power = 1.0 / f1 + 1.0 / f2 - separation / (f1 * f2)
    separated_expected = np.array(
        [
            [1.0 - separation / f1, separation],
            [-separated_power, 1.0 - separation / f2],
        ]
    )
    _check_matrix(
        ctx, "separated_thin_lenses_matrix", separated_result.matrix, separated_expected
    )
    ctx.log.check(
        "separated_thin_lenses_efl",
        separated_result.efl_m,
        1.0 / separated_power,
        1e-14,
    )

    reverse_result = cardinal_results(lens.reversed())
    ctx.log.check(
        "dgauss_reverse_reciprocal_efl",
        reverse_result.efl_m,
        cardinal_results(lens).efl_m,
        1e-14,
        note="reversal is a characterization reciprocity check, not a sourced target",
    )
    ctx.metrics["dgauss_efl_m"] = cardinal_results(lens).efl_m
    ctx.metrics["dgauss_bfd_m"] = cardinal_results(lens).bfd_m
    ctx.metrics["dgauss_reverse_efl_m"] = reverse_result.efl_m
    ctx.metrics["dgauss_reverse_bfd_m"] = reverse_result.bfd_m

    # An aperture stop has a real clear diameter, but no optical power.  Changing
    # that diameter leaves the first-order matrix unchanged; pupil geometry is
    # nevertheless retained in the typed surface for the sensor card.
    stop = lens.stop
    assert stop is not None
    narrowed = lens.model_copy(
        update={
            "surfaces": tuple(
                surface.model_copy(
                    update={"aperture_diameter_mm": stop.aperture_diameter_mm / 2.0}
                )
                if surface.is_stop
                else surface
                for surface in lens.surfaces
            )
        }
    )
    _check_matrix(
        ctx,
        "aperture_stop_has_no_power",
        system_matrix(lens),
        system_matrix(narrowed),
    )
    narrowed_stop = narrowed.stop
    assert narrowed_stop is not None
    ctx.log.check_absolute(
        "aperture_stop_changes_pupil_geometry",
        narrowed_stop.aperture_diameter_mm,
        stop.aperture_diameter_mm / 2.0,
        tol=0.0,
        note="clear diameter is retained for pupil sampling even though stop power is zero",
    )


def _exact_linearization(lens: LensPrescription, scale: float) -> np.ndarray:
    """Finite-amplitude Jacobian of the exact meridional tracer at the axis."""
    columns: list[list[float]] = []
    rear_z = surface_vertices(lens)[-1]
    launch_z = -0.01
    for height, angle in ((scale, 0.0), (0.0, scale)):
        # Launch so the un-refracted input ray has exactly `height` at z=0.
        origin_x = height + launch_z * np.tan(angle)
        ray = Ray(
            np.array([origin_x, 0.0, launch_z]),
            np.array([np.sin(angle), 0.0, np.cos(angle)]),
        )
        result = trace_scene_to_film(ray, lens)
        assert result.ray is not None, result.reason
        output_height = float(ray_at_z(result.ray, rear_z)[0])
        output_angle = float(np.arctan2(result.ray.direction[0], result.ray.direction[2]))
        columns.append([output_height / scale, output_angle / scale])
    return np.asarray(columns, dtype=np.float64).T


@fixture(
    name="f41_exact_lens",
    description="Exact spherical rays converge to the independent paraxial lens oracle",
)
def exact_lens(ctx: FixtureContext) -> None:
    lens = parse_pbrt_lens(DATA)
    expected = system_matrix(lens)
    coarse = _exact_linearization(lens, 1e-4)
    fine = _exact_linearization(lens, 5e-5)
    coarse_error = float(np.max(np.abs(coarse - expected)))
    fine_error = float(np.max(np.abs(fine - expected)))
    ctx.log.check_absolute(
        "exact_paraxial_matrix",
        fine_error,
        0.0,
        tol=2e-5,
        note="finite-amplitude exact Snell trace approaches independent reduced-ray matrix",
    )
    ctx.log.check_absolute(
        "quadratic_axis_convergence",
        fine_error / coarse_error,
        0.25,
        tol=0.08,
        note="halving axial perturbation quarters the leading symmetric-lens error",
    )
    ctx.metrics["coarse_matrix_error"] = coarse_error
    ctx.metrics["fine_matrix_error"] = fine_error


def _ideal_sensor_scene(
    *,
    name: str,
    exposure_time: float = 1.0,
    aperture_diameter_mm: float = 1.0,
    aperture_blades: int = 0,
    width: int = 1,
    film_diagonal_mm: float = 0.001,
    spp: int = 64,
) -> SceneSpec:
    return SceneSpec(
        name=name,
        description="constant-radiance field through a synthetic ideal circular aperture",
        film=FilmSpec(width=width, height=1, bands=[BandSpec.flat("flat", 400.0, 700.0)]),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 1.0],
            lens_file=str(IDEAL_STOP),
            film_diagonal_mm=film_diagonal_mm,
            film_distance_mm=50.0,
            aperture_diameter_mm=aperture_diameter_mm,
            aperture_blades=aperture_blades,
            exposure_time=exposure_time,
        ),
        sampler=SamplerSpec(sample_count=spp),
        objects={"environment": {"type": "constant", "radiance": 1.0}},
    )


@fixture(
    name="f42_lens_sensor_radiometry",
    description="Compound-lens sensor preserves shutter, pupil-area, and cos-fourth weights",
    slow=True,
)
def lens_sensor_radiometry(ctx: FixtureContext) -> None:
    base = ctx.render(_ideal_sensor_scene(name="base"), seed=0).image.channel("flat")[0, 0]
    double_time = ctx.render(
        _ideal_sensor_scene(name="double_time", exposure_time=2.0), seed=0
    ).image.channel("flat")[0, 0]
    half_aperture = ctx.render(
        _ideal_sensor_scene(name="half_aperture", aperture_diameter_mm=0.5), seed=0
    ).image.channel("flat")[0, 0]
    ctx.log.check(
        "shutter_time_linearity",
        float(double_time / base),
        2.0,
        tol=1e-6,
        note="identical samples isolate the explicit exposure-time factor",
    )
    ctx.log.check(
        "circular_pupil_area",
        float(half_aperture / base),
        0.25,
        tol=2e-4,
        note="halving unobstructed aperture diameter quarters its sampled area",
    )
    shape_circle = ctx.render(
        _ideal_sensor_scene(name="shape_circle", spp=65536), seed=3
    ).image.channel("flat")[0, 0]
    hexagonal = ctx.render(
        _ideal_sensor_scene(name="hexagonal", aperture_blades=6, spp=65536), seed=3
    ).image.channel("flat")[0, 0]
    expected_hexagon_ratio = 6.0 * np.sin(2.0 * np.pi / 6.0) / (2.0 * np.pi)
    ctx.log.check(
        "hexagonal_aperture_area",
        float(hexagonal / shape_circle),
        expected_hexagon_ratio,
        tol=5e-3,
        note="regular hexagon inscribed in the sampled circular clear aperture",
    )

    width = 33
    diagonal_mm = 40.0
    field = ctx.render(
        _ideal_sensor_scene(
            name="cos4_field",
            aperture_diameter_mm=0.02,
            width=width,
            film_diagonal_mm=diagonal_mm,
            spp=4096,
        ),
        seed=0,
    ).image.channel("flat")[0]
    centre = float(field[width // 2])
    pixel = 4
    # Pixel-average analytic cos^4 for a vanishing pupil. With a 33:1 film,
    # physical width differs from the diagonal by less than 0.05%.
    aspect = float(width)
    film_width = diagonal_mm * 1e-3 * aspect / np.sqrt(1.0 + aspect * aspect)
    x0 = (0.5 - (pixel + 1) / width) * film_width
    x1 = (0.5 - pixel / width) * film_width
    focal = 0.05

    def primitive(x: float) -> float:
        q = x / focal
        return focal * 0.5 * (np.arctan(q) + q / (1.0 + q * q))

    expected = (primitive(x1) - primitive(x0)) / (x1 - x0)
    ctx.log.check(
        "paraxial_cos4_falloff",
        float(field[pixel] / centre),
        expected,
        tol=2e-3,
        note=(
            "tiny pupil isolates pixel-averaged cos^4; probes/lens_sensor_convergence.py "
            "measured <=5.63e-4 error at 4096 spp over four seeds"
        ),
    )


def _exact_bfd(lens: LensPrescription, height: float = 1e-6) -> float:
    result = trace_scene_to_film(
        Ray(np.array([height, 0.0, -0.01]), np.array([0.0, 0.0, 1.0])), lens
    )
    assert result.ray is not None, result.reason
    ray = result.ray
    axis_t = -float(ray.origin[0]) / float(ray.direction[0])
    intercept_z = float((ray.origin + axis_t * ray.direction)[2])
    return intercept_z - surface_vertices(lens)[-1]


@fixture(
    name="f43_lens_dispersion",
    description="Patent glass data produces consistent longitudinal chromatic aberration",
)
def lens_dispersion(ctx: FixtureContext) -> None:
    base = parse_pbrt_lens(DATA)
    catalog = load_glass_catalog(GLASS_DATA)
    focal: dict[float, float] = {}
    for wavelength in (FRAUNHOFER_F_NM, FRAUNHOFER_D_NM, FRAUNHOFER_C_NM):
        lens = prescription_at_wavelength(base, catalog, wavelength)
        paraxial_bfd = cardinal_results(lens).bfd_m
        exact_bfd = _exact_bfd(lens)
        ctx.log.check(
            f"exact_paraxial_bfd_{wavelength:.1f}nm",
            exact_bfd,
            paraxial_bfd,
            tol=2e-8,
            note=(
                "one-micron marginal height isolates the paraxial limit of exact Snell tracing"
            ),
        )
        focal[wavelength] = paraxial_bfd
    ctx.log.check_absolute(
        "normal_dispersion_focus_order",
        float(focal[FRAUNHOFER_F_NM] < focal[FRAUNHOFER_D_NM] < focal[FRAUNHOFER_C_NM]),
        1.0,
        tol=0.0,
        note="patent glasses have normal dispersion: blue focuses closer than red",
    )
    ctx.metrics["blue_red_longitudinal_ca_m"] = focal[FRAUNHOFER_C_NM] - focal[FRAUNHOFER_F_NM]

    rendered = SceneSpec(
        name="dispersive_dgauss_smoke",
        description="patent-glass hero-wavelength paths through the real double-Gauss",
        film=FilmSpec(width=4, height=4, bands=[BandSpec.flat("flat", 400.0, 700.0)]),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 1.0],
            lens_file=str(DATA),
            glass_file=str(GLASS_DATA),
            film_diagonal_mm=10.0,
        ),
        sampler=SamplerSpec(sample_count=128),
        objects={"environment": {"type": "constant", "radiance": 1.0}},
    )
    # Exclude the first JIT specialization from the determinism comparison; the
    # ordinary gate is already warm by the time it repeats a scene.
    ctx.render(rendered, seed=4)
    first = ctx.render(rendered, seed=4).image.data
    second = ctx.render(rendered, seed=4).image.data
    ctx.log.check_absolute(
        "dispersive_sensor_repeatability",
        float(np.max(np.abs(first - second))),
        0.0,
        tol=1e-5,
        note=(
            "multithreaded float32 film accumulation varies by at most a few ULP; "
            "single-thread runs remain bit-exact"
        ),
    )
    ctx.log.check_absolute(
        "dispersive_sensor_nonzero",
        float(np.all(np.isfinite(first)) and np.mean(first) > 0.0),
        1.0,
        tol=0.0,
        note="real prescription transmits finite spectral radiance through the plugin",
    )


def _object_ray_image_height(
    lens: LensPrescription,
    object_distance: float,
    object_height: float,
    input_angle: float,
    image_distance: float,
) -> float:
    ray = Ray(
        np.array([object_height, 0.0, -object_distance]),
        np.array([np.sin(input_angle), 0.0, np.cos(input_angle)]),
    )
    result = trace_scene_to_film(ray, lens)
    assert result.ray is not None, result.reason
    image_z = surface_vertices(lens)[-1] + image_distance
    return float(ray_at_z(result.ray, image_z)[0])


@fixture(
    name="f44_lens_imaging",
    description="Finite focus, small-field distortion, and defocus match paraxial optics",
)
def lens_imaging(ctx: FixtureContext) -> None:
    lens = parse_pbrt_lens(DATA)
    object_distance = 2.0
    conjugate = finite_conjugate(lens, object_distance)
    angles = (-5e-5, 5e-5)
    heights = (1e-5, 2e-5)
    focused_means: list[float] = []
    for object_height in heights:
        image_heights = [
            _object_ray_image_height(
                lens,
                object_distance,
                object_height,
                angle,
                conjugate.image_distance_m,
            )
            for angle in angles
        ]
        mean_height = float(np.mean(image_heights))
        expected_height = conjugate.transverse_magnification * object_height
        ctx.log.check_absolute(
            f"finite_focus_{object_height:g}m",
            max(abs(value - expected_height) for value in image_heights),
            0.0,
            tol=3e-9,
            note="two exact rays meet at the Gaussian image plane in the near-axis limit",
        )
        focused_means.append(mean_height)
    ctx.log.check(
        "small_field_linearity",
        focused_means[1] / focused_means[0],
        heights[1] / heights[0],
        tol=2e-4,
        note="vanishing-field image height is linear; distortion is higher order",
    )

    defocus = 1e-3
    defocused = [
        _object_ray_image_height(
            lens,
            object_distance,
            0.0,
            angle,
            conjugate.image_distance_m + defocus,
        )
        for angle in angles
    ]
    matrix = system_matrix(lens)
    c, d = float(matrix[1, 0]), float(matrix[1, 1])
    expected_spread = abs(defocus * (c * object_distance + d) * (angles[1] - angles[0]))
    ctx.log.check(
        "defocus_circle_linear_limit",
        abs(defocused[1] - defocused[0]),
        expected_spread,
        tol=3e-4,
        note="small defocus blur follows the finite-conjugate ABCD coefficient",
    )
    ctx.metrics["object_distance_m"] = object_distance
    ctx.metrics["image_distance_m"] = conjugate.image_distance_m
    ctx.metrics["magnification"] = conjugate.transverse_magnification


@fixture(
    name="f45_off_axis_lens_image",
    description="A finite off-axis emitter lands at the paraxial compound-lens image position",
    slow=True,
)
def off_axis_lens_image(ctx: FixtureContext) -> None:
    spec, expected_x = _off_axis_scene(512)
    image = ctx.render(spec, seed=2).image.channel("flat")
    rows, columns = np.indices(image.shape)
    total = float(np.sum(image))
    measured_x = float(np.sum(columns * image) / total)
    measured_y = float(np.sum(rows * image) / total)
    ctx.log.check_absolute(
        "off_axis_centroid_x",
        measured_x,
        expected_x,
        tol=0.2,
        note=("probes/lens_imaging_convergence.py measured <=0.044 px error over four seeds"),
    )
    ctx.log.check_absolute(
        "off_axis_centroid_y",
        measured_y,
        (spec.film.height - 1) / 2.0,
        tol=0.1,
        note="axis symmetry keeps the vertical centroid centered",
    )
    ctx.metrics["expected_centroid_x"] = expected_x
    ctx.metrics["measured_centroid_x"] = measured_x


def _off_axis_scene(
    spp: int, *, object_height: float = 0.1, exposure_time: float = 1.0
) -> tuple[SceneSpec, float]:
    import mitsuba as mi

    lens = parse_pbrt_lens(DATA)
    object_distance = 2.0
    conjugate = finite_conjugate(lens, object_distance)
    lens_length = sum(surface.spacing_m for surface in lens.surfaces[:-1])
    object_z = conjugate.image_distance_m + lens_length + object_distance
    target = (
        mi.ScalarTransform4f()
        .translate([object_height, 0.0, object_z])
        .rotate(axis=[1.0, 0.0, 0.0], angle=180.0)
        .scale([0.01, 0.01, 1.0])
    )
    width, height = 64, 32
    film_diagonal_mm = 20.0
    spec = SceneSpec(
        name="off_axis_point",
        description="small emissive square at a finite conjugate through the real double-Gauss",
        film=FilmSpec(width=width, height=height, bands=[BandSpec.flat("flat", 400, 700)]),
        sensor=SensorSpec(
            type="compound_lens",
            origin=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 1.0],
            lens_file=str(DATA),
            film_diagonal_mm=film_diagonal_mm,
            film_distance_mm=conjugate.image_distance_m * 1000.0,
            exposure_time=exposure_time,
        ),
        sampler=SamplerSpec(sample_count=spp),
        objects={
            "point": {
                "type": "rectangle",
                "to_world": target,
                "emitter": {"type": "area", "radiance": 1.0},
            }
        },
    )
    aspect = width / height
    film_width = film_diagonal_mm * 1e-3 * aspect / np.sqrt(1.0 + aspect * aspect)
    image_x = conjugate.transverse_magnification * object_height
    expected_x = (0.5 - image_x / film_width) * width - 0.5
    return spec, expected_x
