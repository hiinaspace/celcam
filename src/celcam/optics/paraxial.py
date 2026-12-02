"""First-order paraxial matrices for spherical compound lenses.

Coordinates are ``[y, u] = [height, n*theta]``.  All calculations here are in
metres, while :mod:`celcam.optics.prescription` keeps its PBRT input in
millimetres until these functions consume the explicit ``*_m`` properties.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from celcam.optics.prescription import LensPrescription

FloatMatrix = NDArray[np.float64]


def translation_matrix(distance_m: float, refractive_index: float) -> FloatMatrix:
    """Matrix for translation by ``distance_m`` in a medium of index ``n``."""
    if refractive_index <= 0.0:
        raise ValueError("translation requires a positive refractive index")
    return np.array([[1.0, distance_m / refractive_index], [0.0, 1.0]], dtype=np.float64)


def refraction_matrix(n1: float, n2: float, radius_m: float) -> FloatMatrix:
    """Matrix for refraction at signed spherical radius ``radius_m``."""
    if n1 <= 0.0 or n2 <= 0.0:
        raise ValueError("refractive indices must be positive")
    if radius_m == 0.0:
        raise ValueError("radius zero is reserved for an aperture stop")
    return np.array([[1.0, 0.0], [-(n2 - n1) / radius_m, 1.0]], dtype=np.float64)


def compose(matrices: list[FloatMatrix] | tuple[FloatMatrix, ...]) -> FloatMatrix:
    """Multiply optical matrices in physical ray order (rightmost first)."""
    result = np.eye(2, dtype=np.float64)
    for matrix in matrices:
        result = matrix @ result
    return result


@dataclass(frozen=True)
class CardinalResults:
    """First-order cardinal values for a system in equal-index air."""

    matrix: FloatMatrix
    effective_focal_length_m: float
    back_focal_distance_m: float

    @property
    def efl_m(self) -> float:
        return self.effective_focal_length_m

    @property
    def bfd_m(self) -> float:
        return self.back_focal_distance_m


@dataclass(frozen=True)
class ConjugateResults:
    """Finite object/image conjugates measured from the outer lens vertices."""

    object_distance_m: float
    image_distance_m: float
    transverse_magnification: float


def system_matrix(prescription: LensPrescription) -> FloatMatrix:
    """Compose refraction and translation matrices for a prescription."""
    matrices: list[FloatMatrix] = []
    n_before = 1.0
    for surface in prescription.surfaces:
        if not surface.is_stop:
            matrices.append(refraction_matrix(n_before, surface.index_after, surface.radius_m))
            n_before = surface.index_after
        matrices.append(translation_matrix(surface.spacing_m, n_before))
    return compose(matrices)


def cardinal_results(prescription: LensPrescription) -> CardinalResults:
    """Return air-to-air EFL ``-1/C`` and BFD ``-A/C`` for ``M=[[A,B],[C,D]]``.

    These scalar formulas assume that the prescription exits into air.  Keep
    unequal-index systems at the matrix level: their front/rear focal distances
    require the corresponding medium indices and should not be mislabeled BFD.
    """
    last_refracting = next(
        (surface for surface in reversed(prescription.surfaces) if not surface.is_stop),
        None,
    )
    if last_refracting is None or last_refracting.index_after != 1.0:
        raise ValueError("cardinal_results requires a prescription that exits into air")
    matrix = system_matrix(prescription)
    a, c = float(matrix[0, 0]), float(matrix[1, 0])
    if c == 0.0:
        efl = float("inf")
        bfd = float("inf")
    else:
        efl = -1.0 / c
        bfd = -a / c
    return CardinalResults(
        matrix=matrix, effective_focal_length_m=efl, back_focal_distance_m=bfd
    )


def paraxial_matrix(prescription: LensPrescription) -> FloatMatrix:
    """Compatibility spelling for :func:`system_matrix`."""
    return system_matrix(prescription)


def cardinal_points(prescription: LensPrescription) -> CardinalResults:
    """Compatibility spelling for :func:`cardinal_results`."""
    return cardinal_results(prescription)


def finite_conjugate(
    prescription: LensPrescription, object_distance_m: float
) -> ConjugateResults:
    """Return paraxial image distance and magnification for a real object plane."""
    if object_distance_m <= 0.0:
        raise ValueError("object distance must be positive")
    matrix = system_matrix(prescription)
    a, b, c, d = (float(value) for value in matrix.ravel())
    denominator = c * object_distance_m + d
    if denominator == 0.0:
        return ConjugateResults(object_distance_m, float("inf"), float("inf"))
    image_distance = -(a * object_distance_m + b) / denominator
    magnification = a + image_distance * c
    return ConjugateResults(object_distance_m, image_distance, magnification)
