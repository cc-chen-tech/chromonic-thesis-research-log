"""Even-Legendre wormlike-chain closure for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import (
    AngularGrid,
    axisymmetric_grid,
    onsager_legendre_eigenvalue,
)


@dataclass(frozen=True)
class Chapter5WLCBasis:
    """Orthonormal half-range even-Legendre basis and product tensors."""

    maximum_degree: int
    degrees: np.ndarray
    grid: AngularGrid
    basis_values: np.ndarray
    gaunt_tensors: np.ndarray
    onsager_eigenvalues: np.ndarray


@dataclass(frozen=True)
class Chapter5WLCPropagatorState:
    """Modal WLC propagator and segment ODFs for several contour lengths."""

    basis: Chapter5WLCBasis
    lengths: np.ndarray
    field_coefficients: np.ndarray
    persistence_length: float
    generator: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    log_partition_factors: np.ndarray
    segment_odf_coefficients: np.ndarray
    dominant_eigenvalue: float


def even_legendre_wlc_basis(
    maximum_degree: int,
    quadrature_points: int,
) -> Chapter5WLCBasis:
    """Build the even-Legendre WLC basis on ``mu in [0, 1]``."""

    if not isinstance(maximum_degree, (int, np.integer)):
        raise TypeError("maximum_degree must be an integer")
    if maximum_degree < 0 or maximum_degree % 2 != 0:
        raise ValueError("maximum_degree must be a nonnegative even integer")
    if quadrature_points < 2:
        raise ValueError("quadrature_points must be at least 2")
    degrees = np.arange(0, maximum_degree + 1, 2, dtype=int)
    grid = axisymmetric_grid(quadrature_points)
    basis_values = np.empty((len(degrees), len(grid.nodes)), dtype=float)
    for index, degree in enumerate(degrees):
        coefficients = np.zeros(degree + 1, dtype=float)
        coefficients[degree] = 1.0
        basis_values[index] = np.sqrt(2.0 * degree + 1.0) * (
            np.polynomial.legendre.legval(grid.nodes, coefficients)
        )
    gaunt = np.einsum(
        "kx,ix,jx,x->kij",
        basis_values,
        basis_values,
        basis_values,
        grid.weights,
        optimize=True,
    )
    eigenvalues = np.array(
        [
            onsager_legendre_eigenvalue(int(degree))
            for degree in degrees
        ],
        dtype=float,
    )
    return Chapter5WLCBasis(
        maximum_degree=maximum_degree,
        degrees=degrees,
        grid=grid,
        basis_values=basis_values,
        gaunt_tensors=gaunt,
        onsager_eigenvalues=eigenvalues,
    )


def _shifted_divided_difference(
    eigenvalues: np.ndarray,
    contour_length: float,
    dominant: float,
) -> np.ndarray:
    shifted = np.exp(contour_length * (eigenvalues - dominant))
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(eigenvalues[:, None]),
            np.abs(eigenvalues[None, :]),
        ),
    )
    near = np.abs(gaps) <= 1e-11 * scale
    result = np.empty_like(gaps)
    numerator = shifted[:, None] - shifted[None, :]
    np.divide(numerator, gaps, out=result, where=~near)
    midpoint = 0.5 * (
        eigenvalues[:, None] + eigenvalues[None, :]
    )
    result[near] = contour_length * np.exp(
        contour_length * (midpoint[near] - dominant)
    )
    return result


def evaluate_chapter5_wlc_propagator(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    field_coefficients: np.ndarray,
    persistence_length: float,
) -> Chapter5WLCPropagatorState:
    """Evaluate stable WLC partition factors and segment ODF modes."""

    lengths = np.asarray(lengths, dtype=float)
    field = np.asarray(field_coefficients, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(np.diff(lengths) <= 0.0):
        raise ValueError("lengths must be strictly increasing")
    expected_modes = len(basis.degrees) - 1
    if field.shape != (expected_modes,):
        raise ValueError("field_coefficients must contain every nonconstant mode")
    if np.any(~np.isfinite(field)):
        raise ValueError("field_coefficients must be finite")
    if not np.isfinite(persistence_length) or persistence_length <= 0.0:
        raise ValueError("persistence_length must be finite and positive")

    diffusion = -basis.degrees * (basis.degrees + 1.0) / (
        2.0 * persistence_length
    )
    multiplication = np.einsum(
        "k,kij->ij",
        field,
        basis.gaunt_tensors[1:],
        optimize=True,
    )
    generator = np.diag(diffusion) - multiplication
    eigenvalues, eigenvectors = np.linalg.eigh(generator)
    initial = np.zeros(len(basis.degrees), dtype=float)
    initial[0] = 1.0
    projection = eigenvectors.T @ initial
    dominant = float(eigenvalues[-1])
    transformed_perturbations = np.array(
        [
            eigenvectors.T @ (-tensor) @ eigenvectors
            for tensor in basis.gaunt_tensors
        ]
    )

    log_partitions = np.empty(len(lengths), dtype=float)
    segment_modes = np.empty(
        (len(lengths), len(basis.degrees)),
        dtype=float,
    )
    for row, contour_length in enumerate(lengths):
        shifted = np.exp(contour_length * (eigenvalues - dominant))
        scaled_partition = float(np.dot(projection * projection, shifted))
        if not np.isfinite(scaled_partition) or scaled_partition <= 0.0:
            raise ValueError("shifted WLC partition factor is not positive")
        log_partitions[row] = (
            contour_length * dominant + np.log(scaled_partition)
        )
        divided = _shifted_divided_difference(
            eigenvalues,
            float(contour_length),
            dominant,
        )
        for mode, perturbation in enumerate(transformed_perturbations):
            derivative = float(
                projection @ ((divided * perturbation) @ projection)
            )
            segment_modes[row, mode] = (
                -derivative / (scaled_partition * contour_length)
            )
    if np.any(~np.isfinite(segment_modes)):
        raise ValueError("WLC segment ODF coefficients are not finite")
    return Chapter5WLCPropagatorState(
        basis=basis,
        lengths=lengths.copy(),
        field_coefficients=field.copy(),
        persistence_length=float(persistence_length),
        generator=generator,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        log_partition_factors=log_partitions,
        segment_odf_coefficients=segment_modes,
        dominant_eigenvalue=dominant,
    )
