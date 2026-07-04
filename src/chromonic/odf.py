"""Axisymmetric orientation-distribution utilities for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AngularGrid:
    """Quadrature grid for up-down symmetric ODFs over mu = cos(theta) in [0, 1]."""

    nodes: np.ndarray
    weights: np.ndarray


def axisymmetric_grid(num_points: int) -> AngularGrid:
    """Return a Gauss-Legendre grid over mu in [0, 1]."""

    if num_points < 2:
        raise ValueError("num_points must be at least 2")

    nodes, weights = np.polynomial.legendre.leggauss(num_points)
    return AngularGrid(nodes=0.5 * (nodes + 1.0), weights=0.5 * weights)


def integrate(grid: AngularGrid, values: np.ndarray) -> float:
    """Integrate an axisymmetric function over mu in [0, 1]."""

    values = np.asarray(values, dtype=float)
    if values.shape != grid.nodes.shape:
        raise ValueError("values must have the same shape as grid.nodes")
    return float(np.dot(grid.weights, values))


def legendre_p2(mu: np.ndarray) -> np.ndarray:
    """Second Legendre polynomial P2(mu)."""

    mu = np.asarray(mu, dtype=float)
    return 0.5 * (3.0 * mu * mu - 1.0)


def normalize_odf(grid: AngularGrid, values: np.ndarray) -> np.ndarray:
    """Normalize nonnegative ODF values so integral f(mu) dmu = 1."""

    values = np.asarray(values, dtype=float)
    if np.any(values < 0):
        raise ValueError("ODF values must be nonnegative")
    norm = integrate(grid, values)
    if norm <= 0:
        raise ValueError("ODF normalization must be positive")
    return values / norm


def uniform_odf(grid: AngularGrid) -> np.ndarray:
    """Return the isotropic ODF on the half-range angular grid."""

    return np.ones_like(grid.nodes)


def boltzmann_odf(grid: AngularGrid, potential: np.ndarray) -> np.ndarray:
    """Return normalized f(mu) proportional to exp[-potential(mu)]."""

    potential = np.asarray(potential, dtype=float)
    if potential.shape != grid.nodes.shape:
        raise ValueError("potential must have the same shape as grid.nodes")

    shifted = potential - float(np.min(potential))
    return normalize_odf(grid, np.exp(-shifted))


def nematic_order_parameter(grid: AngularGrid, distribution: np.ndarray) -> float:
    """Compute S = integral P2(mu) f(mu) dmu."""

    normalized = normalize_odf(grid, distribution)
    return integrate(grid, legendre_p2(grid.nodes) * normalized)


def orientational_entropy(grid: AngularGrid, distribution: np.ndarray) -> float:
    """Compute the relative orientational entropy integral f(mu) log f(mu) dmu."""

    normalized = normalize_odf(grid, distribution)
    positive = normalized > 0
    return integrate(grid, np.where(positive, normalized * np.log(normalized), 0.0))
