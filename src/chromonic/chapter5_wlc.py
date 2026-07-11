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
