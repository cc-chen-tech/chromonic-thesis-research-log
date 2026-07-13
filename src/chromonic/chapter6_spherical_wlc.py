"""Real-spherical-harmonic annealed WLC closure on the full sphere."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter6_spherical_entropy import (
    Chapter6SphereQuadrature,
    validate_chapter6_sphere_quadrature,
)
from chromonic.odf import onsager_legendre_eigenvalue


@dataclass(frozen=True)
class Chapter6SphericalWLCBasis:
    """Complete even-degree real spherical-harmonic Galerkin basis."""

    maximum_degree: int
    quadrature: Chapter6SphereQuadrature
    mode_degrees: np.ndarray
    mode_orders: np.ndarray
    basis_values: np.ndarray
    gram_matrix: np.ndarray
    gaunt_tensors: np.ndarray
    onsager_eigenvalues: np.ndarray
    axisymmetric_indices: np.ndarray
    gram_error: float


def _real_normalized_spherical_harmonic(
    degree: int,
    order: int,
    polar_nodes: np.ndarray,
    azimuths: np.ndarray,
) -> np.ndarray:
    magnitude = abs(int(order))
    coefficients = np.zeros(degree + 1, dtype=float)
    coefficients[degree] = 1.0
    derivative = np.polynomial.legendre.legder(coefficients, m=magnitude)
    associated = (
        (-1.0) ** magnitude
        * np.maximum(0.0, 1.0 - polar_nodes**2) ** (0.5 * magnitude)
        * np.polynomial.legendre.legval(polar_nodes, derivative)
    )
    log_ratio = math.lgamma(degree - magnitude + 1.0) - math.lgamma(
        degree + magnitude + 1.0
    )
    normalization = math.sqrt((2.0 * degree + 1.0) * math.exp(log_ratio))
    if magnitude:
        normalization *= math.sqrt(2.0)
    polar_part = normalization * associated[:, None]
    if order > 0:
        azimuth_part = np.cos(magnitude * azimuths)[None, :]
    elif order < 0:
        azimuth_part = np.sin(magnitude * azimuths)[None, :]
    else:
        azimuth_part = np.ones((1, len(azimuths)))
    return (polar_part * azimuth_part).ravel()


def chapter6_real_apolar_wlc_basis(
    maximum_degree: int,
    quadrature: Chapter6SphereQuadrature,
) -> Chapter6SphericalWLCBasis:
    """Build all real `(l,m)` modes for even `l` under `dOmega/(4 pi)`."""

    if isinstance(maximum_degree, (bool, np.bool_)) or not isinstance(
        maximum_degree,
        (int, np.integer),
    ):
        raise TypeError("maximum_degree must be an integer")
    cutoff = int(maximum_degree)
    if cutoff < 0 or cutoff % 2:
        raise ValueError("maximum_degree must be a nonnegative even integer")
    validate_chapter6_sphere_quadrature(quadrature)
    if (
        len(quadrature.polar_nodes) < 2 * cutoff + 2
        or len(quadrature.azimuths) < 4 * cutoff + 2
    ):
        raise ValueError("sphere quadrature is underresolved for maximum_degree")

    degrees: list[int] = []
    orders: list[int] = []
    values: list[np.ndarray] = []
    for degree in range(0, cutoff + 1, 2):
        for order in range(-degree, degree + 1):
            degrees.append(degree)
            orders.append(order)
            values.append(
                _real_normalized_spherical_harmonic(
                    degree,
                    order,
                    quadrature.polar_nodes,
                    quadrature.azimuths,
                )
            )
    mode_degrees = np.asarray(degrees, dtype=int)
    mode_orders = np.asarray(orders, dtype=int)
    basis_values = np.asarray(values, dtype=float)
    gram = np.einsum(
        "ax,bx,x->ab",
        basis_values,
        basis_values,
        quadrature.weights,
        optimize=True,
    )
    gram_error = float(np.max(np.abs(gram - np.eye(len(mode_degrees)))))
    if gram_error > 2e-10:
        raise ValueError("sphere quadrature is underresolved for harmonic Gram matrix")
    gaunt = np.einsum(
        "cx,ax,bx,x->cab",
        basis_values,
        basis_values,
        basis_values,
        quadrature.weights,
        optimize=True,
    )
    eigenvalues = np.array(
        [onsager_legendre_eigenvalue(int(degree)) for degree in mode_degrees]
    )
    return Chapter6SphericalWLCBasis(
        maximum_degree=cutoff,
        quadrature=quadrature,
        mode_degrees=mode_degrees,
        mode_orders=mode_orders,
        basis_values=basis_values,
        gram_matrix=gram,
        gaunt_tensors=gaunt,
        onsager_eigenvalues=eigenvalues,
        axisymmetric_indices=np.flatnonzero(mode_orders == 0),
        gram_error=gram_error,
    )
