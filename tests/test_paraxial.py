import numpy as np

from celcam.optics.paraxial import (
    cardinal_results,
    finite_conjugate,
    refraction_matrix,
    system_matrix,
    translation_matrix,
)
from celcam.optics.prescription import LensPrescription, LensProvenance, LensSurface


def p(*surfaces: LensSurface) -> LensPrescription:
    return LensPrescription(
        name="test",
        provenance=LensProvenance(source="test", source_path="test.dat"),
        surfaces=surfaces,
    )


def s(radius: float, spacing: float, index: float, aperture: float = 20.0) -> LensSurface:
    return LensSurface(
        radius_mm=radius,
        spacing_mm=spacing,
        index_after=index,
        aperture_diameter_mm=aperture,
    )


def test_translation_and_refraction_matrices_are_reduced_coordinates() -> None:
    np.testing.assert_allclose(translation_matrix(0.012, 1.5), [[1, 0.008], [0, 1]])
    np.testing.assert_allclose(refraction_matrix(1.0, 1.5, 0.1), [[1, 0], [-5, 1]])


def test_single_spherical_interface_matches_closed_form() -> None:
    n1, n2, radius = 1.0, 1.5, 0.1
    matrix = system_matrix(p(s(radius * 1000, 0.0, n2)))
    np.testing.assert_allclose(matrix, [[1.0, 0.0], [-(n2 - n1) / radius, 1.0]])


def test_cardinal_results_reject_unequal_output_medium() -> None:
    with np.testing.assert_raises_regex(ValueError, "exits into air"):
        cardinal_results(p(s(100.0, 0.0, 1.5)))


def test_thin_lens_matches_lensmaker_closed_form() -> None:
    n, r1, r2 = 1.5, 0.1, -0.1
    result = cardinal_results(p(s(r1 * 1000, 0.0, n), s(r2 * 1000, 0.0, 1.0)))
    focal = 1.0 / ((n - 1.0) * (1.0 / r1 - 1.0 / r2))
    np.testing.assert_allclose(result.effective_focal_length_m, focal, rtol=1e-14)
    np.testing.assert_allclose(result.matrix, [[1.0, 0.0], [-1.0 / focal, 1.0]], rtol=1e-14)


def test_thick_lens_matches_independent_closed_form() -> None:
    n, r1, r2, thickness = 1.5, 0.1, -0.1, 0.01
    result = cardinal_results(p(s(r1 * 1000, thickness * 1000, n), s(r2 * 1000, 0.0, 1.0)))
    # Multiplication is written out from the four scalar matrix entries here,
    # rather than calling system_matrix or any production composition helper.
    c1 = -(n - 1.0) / r1
    c2 = -(1.0 - n) / r2
    expected_c = c2 * (1.0 + thickness / n * c1) + c1
    expected_a = 1.0 + thickness / n * c1
    np.testing.assert_allclose(result.matrix[1, 0], expected_c, rtol=1e-14)
    np.testing.assert_allclose(result.matrix[0, 0], expected_a, rtol=1e-14)
    np.testing.assert_allclose(result.effective_focal_length_m, -1.0 / expected_c, rtol=1e-14)


def test_separated_thin_lenses_match_closed_form() -> None:
    n, f1, f2, separation = 1.5, 0.1, 0.2, 0.03
    r1, r2 = 2.0 * (n - 1.0) * f1, 2.0 * (n - 1.0) * f2
    result = cardinal_results(
        p(
            s(r1 * 1000, 0.0, n),
            s(-r1 * 1000, separation * 1000, 1.0),
            s(r2 * 1000, 0.0, n),
            s(-r2 * 1000, 0.0, 1.0),
        )
    )
    power = 1.0 / f1 + 1.0 / f2 - separation / (f1 * f2)
    expected_focal = 1.0 / power
    expected_a = 1.0 - separation / f1
    expected_b = separation
    expected_c = -power
    expected_d = 1.0 - separation / f2
    np.testing.assert_allclose(
        result.matrix, [[expected_a, expected_b], [expected_c, expected_d]], rtol=1e-14
    )
    np.testing.assert_allclose(result.effective_focal_length_m, expected_focal, rtol=1e-14)


def test_finite_thin_lens_conjugate_matches_gaussian_equation() -> None:
    n, focal, object_distance = 1.5, 0.1, 0.6
    radius = 2.0 * (n - 1.0) * focal
    prescription = p(s(radius * 1000, 0.0, n), s(-radius * 1000, 0.0, 1.0))
    result = finite_conjugate(prescription, object_distance)
    expected_image = 1.0 / (1.0 / focal - 1.0 / object_distance)
    np.testing.assert_allclose(result.image_distance_m, expected_image, rtol=1e-14)
    np.testing.assert_allclose(
        result.transverse_magnification, -expected_image / object_distance, rtol=1e-14
    )
