"""Bordered Hessian checks for Chapter 4 isotropic free energies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import numpy as np

from chromonic.isotropic import IsotropicDistribution


@dataclass(frozen=True)
class BorderedHessianCheck:
    """Finite-dimensional bordered Hessian evidence."""

    matrix: np.ndarray
    free_energy_hessian: np.ndarray
    leading_minor_orders: Tuple[int, ...]
    leading_minors: Tuple[float, ...]
    tangent_eigenvalues: Tuple[float, ...]
    is_minimum: bool


def bordered_hessian_matrix(distribution: IsotropicDistribution) -> np.ndarray:
    """Construct the Chapter 4 bordered Hessian for one constraint.

    The free-energy Hessian block is

        k_B T * (delta_ij / n_j - 1 / N_m)

    with `k_B = 1`, so `k_B T = 1 / beta`.
    """

    lengths = distribution.lengths.astype(float)
    counts = distribution.aggregate_counts.astype(float)
    if np.any(counts <= 0):
        raise ValueError("all aggregate counts must be positive")

    aggregate_total = distribution.total_aggregates
    kbt = 1.0 / distribution.beta

    block = np.full((len(lengths), len(lengths)), -kbt / aggregate_total)
    block += np.diag(kbt / counts)

    matrix = np.zeros((len(lengths) + 1, len(lengths) + 1), dtype=float)
    matrix[0, 1:] = lengths
    matrix[1:, 0] = lengths
    matrix[1:, 1:] = block
    return matrix


def leading_principal_minors(matrix: np.ndarray, start_order: int = 3) -> Tuple[float, ...]:
    """Return leading principal minors from `start_order` through full order."""

    minors = []
    for order in range(start_order, matrix.shape[0] + 1):
        sign, logabs = np.linalg.slogdet(matrix[:order, :order])
        minors.append(float(sign * np.exp(logabs)))
    return tuple(minors)


def tangent_space_eigenvalues(distribution: IsotropicDistribution) -> Tuple[float, ...]:
    """Eigenvalues of the free-energy Hessian restricted to length conservation."""

    matrix = bordered_hessian_matrix(distribution)
    block = matrix[1:, 1:]
    lengths = distribution.lengths.astype(float)

    _, _, vh = np.linalg.svd(lengths.reshape(1, -1), full_matrices=True)
    tangent_basis = vh[1:].T
    projected = np.dot(tangent_basis.T, np.dot(block, tangent_basis))
    return tuple(float(value) for value in np.linalg.eigvalsh(projected))


def bordered_hessian_check(distribution: IsotropicDistribution, tolerance: float = 1e-10) -> BorderedHessianCheck:
    """Check the Chapter 4 finite bordered-Hessian minimum criteria."""

    matrix = bordered_hessian_matrix(distribution)
    minors = leading_principal_minors(matrix)
    orders = tuple(range(3, matrix.shape[0] + 1))
    tangent_values = tangent_space_eigenvalues(distribution)
    is_minimum = all(value < -tolerance for value in minors) and all(
        value > tolerance for value in tangent_values
    )

    return BorderedHessianCheck(
        matrix=matrix,
        free_energy_hessian=matrix[1:, 1:],
        leading_minor_orders=orders,
        leading_minors=minors,
        tangent_eigenvalues=tangent_values,
        is_minimum=is_minimum,
    )


def compare_hessian_checks(
    distributions: Mapping[str, IsotropicDistribution],
    tolerance: float = 1e-10,
) -> Dict[str, BorderedHessianCheck]:
    """Run the Chapter 4 bordered-Hessian check for named distributions."""

    return {
        name: bordered_hessian_check(distribution, tolerance=tolerance)
        for name, distribution in distributions.items()
    }
