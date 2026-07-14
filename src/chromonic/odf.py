"""Axisymmetric orientation-distribution utilities for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class AngularGrid:
    """Quadrature grid for up-down symmetric ODFs over mu = cos(theta) in [0, 1]."""

    nodes: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class OnsagerIterationResult:
    """Convergence record for a one-species Onsager ODF solve."""

    distribution: np.ndarray
    free_energy_history: Tuple[float, ...]
    residual_history: Tuple[float, ...]
    order_parameter_history: Tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class LengthDependentOnsagerIterationResult:
    """Convergence record for length-dependent Onsager ODF updates."""

    distributions: np.ndarray
    residual_history: Tuple[float, ...]
    order_parameter_history: Tuple[Tuple[float, ...], ...]
    iterations: int
    converged: bool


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


def onsager_legendre_eigenvalue(degree: int) -> float:
    """Half-range eigenvalue of the apolar Onsager kernel on P_degree.

    The normalized axisymmetric operator used here is

        Kbar[f](mu) = integral_0^1 <|sin gamma|>_phi f(nu) dnu.

    Its even Legendre eigenvalues are one half of
    integral_{-1}^1 sqrt(1 - x^2) P_l(x) dx; odd modes vanish.
    """

    if not isinstance(degree, (int, np.integer)):
        raise TypeError("degree must be an integer")
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    if degree % 2 == 1:
        return 0.0

    polynomial = np.polynomial.legendre.Legendre.basis(int(degree)).convert(
        kind=np.polynomial.Polynomial
    )
    coefficients = polynomial.coef
    moments = np.zeros_like(coefficients, dtype=float)
    if len(moments) > 0:
        moments[0] = np.pi / 2.0
    for power in range(2, len(moments), 2):
        moments[power] = moments[power - 2] * (power - 1.0) / (power + 2.0)
    return 0.5 * float(np.dot(coefficients, moments))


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
    values = np.zeros_like(normalized)
    values[positive] = normalized[positive] * np.log(normalized[positive])
    return integrate(grid, values)


def onsager_kernel_matrix(grid: AngularGrid, azimuth_points: int = 192) -> np.ndarray:
    """Return the axisymmetric Onsager kernel action matrix.

    The continuous action is the azimuthally averaged excluded-volume kernel

        K[f](mu) = integral_0^1 <|sin gamma|>_phi f(mu') dmu',

    where gamma is the angle between two apolar rod axes.
    """

    if azimuth_points < 8:
        raise ValueError("azimuth_points must be at least 8")

    mu = grid.nodes
    transverse = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    phi = 2.0 * np.pi * np.arange(azimuth_points, dtype=float) / azimuth_points
    cos_phi = np.cos(phi)

    average = np.empty((len(mu), len(mu)), dtype=float)
    for i, mu_i in enumerate(mu):
        cos_gamma = (
            mu_i * mu[:, None]
            + transverse[i] * transverse[:, None] * cos_phi[None, :]
        )
        sin_gamma = np.sqrt(np.maximum(0.0, 1.0 - cos_gamma * cos_gamma))
        average[i, :] = np.mean(sin_gamma, axis=1)

    return average * grid.weights[None, :]


def onsager_field(
    grid: AngularGrid,
    distribution: np.ndarray,
    azimuth_points: int = 192,
) -> np.ndarray:
    """Apply the axisymmetric Onsager kernel to a normalized ODF."""

    normalized = normalize_odf(grid, distribution)
    matrix = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)
    return np.sum(matrix * normalized[None, :], axis=1)


def onsager_free_energy(
    grid: AngularGrid,
    distribution: np.ndarray,
    concentration: float,
    excluded_volume_scale: float = 1.0,
    azimuth_points: int = 192,
) -> float:
    """Compute a dimensionless one-species Onsager ODF free-energy functional."""

    if concentration < 0:
        raise ValueError("concentration must be nonnegative")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")

    normalized = normalize_odf(grid, distribution)
    entropy = orientational_entropy(grid, normalized)
    field = onsager_field(grid, normalized, azimuth_points=azimuth_points)
    interaction = integrate(grid, normalized * field)
    return entropy + concentration * excluded_volume_scale * interaction


def onsager_natural_iteration_step(
    grid: AngularGrid,
    distribution: np.ndarray,
    concentration: float,
    excluded_volume_scale: float = 1.0,
    damping: float = 1.0,
    azimuth_points: int = 192,
) -> np.ndarray:
    """Take one natural-iteration step for the one-species Onsager ODF problem."""

    if concentration < 0:
        raise ValueError("concentration must be nonnegative")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")

    normalized = normalize_odf(grid, distribution)
    field = onsager_field(grid, normalized, azimuth_points=azimuth_points)
    candidate = boltzmann_odf(grid, 2.0 * concentration * excluded_volume_scale * field)
    return normalize_odf(grid, (1.0 - damping) * normalized + damping * candidate)


def solve_onsager_odf(
    grid: AngularGrid,
    initial_distribution: np.ndarray,
    concentration: float,
    excluded_volume_scale: float = 1.0,
    damping: float = 0.25,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    azimuth_points: int = 192,
) -> OnsagerIterationResult:
    """Iterate the one-species Onsager ODF fixed point until residual tolerance."""

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    current = normalize_odf(grid, initial_distribution)
    energies = [
        onsager_free_energy(
            grid,
            current,
            concentration=concentration,
            excluded_volume_scale=excluded_volume_scale,
            azimuth_points=azimuth_points,
        )
    ]
    residuals = [float("inf")]
    order_parameters = [nematic_order_parameter(grid, current)]

    converged = False
    for _ in range(max_iterations):
        updated = onsager_natural_iteration_step(
            grid,
            current,
            concentration=concentration,
            excluded_volume_scale=excluded_volume_scale,
            damping=damping,
            azimuth_points=azimuth_points,
        )
        residual = float(np.max(np.abs(updated - current)))
        current = updated
        energies.append(
            onsager_free_energy(
                grid,
                current,
                concentration=concentration,
                excluded_volume_scale=excluded_volume_scale,
                azimuth_points=azimuth_points,
            )
        )
        residuals.append(residual)
        order_parameters.append(nematic_order_parameter(grid, current))
        if residual < tolerance:
            converged = True
            break

    return OnsagerIterationResult(
        distribution=current,
        free_energy_history=tuple(energies),
        residual_history=tuple(residuals),
        order_parameter_history=tuple(order_parameters),
        iterations=len(energies) - 1,
        converged=converged,
    )


def molecular_length_weights(lengths: np.ndarray, aggregate_counts: np.ndarray) -> np.ndarray:
    """Return molecular fractions w_l proportional to l n_l."""

    lengths = np.asarray(lengths, dtype=float)
    aggregate_counts = np.asarray(aggregate_counts, dtype=float)
    if lengths.shape != aggregate_counts.shape:
        raise ValueError("lengths and aggregate_counts must have the same shape")
    if np.any(lengths <= 0):
        raise ValueError("lengths must be positive")
    if np.any(aggregate_counts < 0):
        raise ValueError("aggregate_counts must be nonnegative")

    molecule_counts = lengths * aggregate_counts
    total = float(np.sum(molecule_counts))
    if total <= 0:
        raise ValueError("total molecule count must be positive")
    return molecule_counts / total


def _normalize_odf_stack(grid: AngularGrid, distributions: np.ndarray) -> np.ndarray:
    distributions = np.asarray(distributions, dtype=float)
    if distributions.ndim != 2 or distributions.shape[1] != len(grid.nodes):
        raise ValueError("distributions must have shape (num_lengths, num_grid_points)")
    return np.vstack([normalize_odf(grid, row) for row in distributions])


def length_dependent_onsager_field(
    grid: AngularGrid,
    distributions: np.ndarray,
    molecular_weights: np.ndarray,
    azimuth_points: int = 192,
) -> np.ndarray:
    """Compute H(mu) = sum_l w_l K[f_l](mu) for length-dependent ODFs."""

    normalized = _normalize_odf_stack(grid, distributions)
    molecular_weights = np.asarray(molecular_weights, dtype=float)
    if molecular_weights.shape != (normalized.shape[0],):
        raise ValueError("molecular_weights must match the number of length distributions")
    if np.any(molecular_weights < 0):
        raise ValueError("molecular_weights must be nonnegative")
    weight_total = float(np.sum(molecular_weights))
    if weight_total <= 0:
        raise ValueError("molecular_weights must have positive sum")
    molecular_weights = molecular_weights / weight_total

    field = np.zeros_like(grid.nodes, dtype=float)
    for weight, distribution in zip(molecular_weights, normalized):
        field += weight * onsager_field(grid, distribution, azimuth_points=azimuth_points)
    return field


def length_dependent_onsager_step(
    grid: AngularGrid,
    lengths: np.ndarray,
    distributions: np.ndarray,
    molecular_weights: np.ndarray,
    concentration: float,
    excluded_volume_scale: float = 1.0,
    damping: float = 1.0,
    azimuth_points: int = 192,
) -> np.ndarray:
    """Take one length-dependent Onsager ODF update with a shared field H(mu)."""

    lengths = np.asarray(lengths, dtype=float)
    normalized = _normalize_odf_stack(grid, distributions)
    if lengths.shape != (normalized.shape[0],):
        raise ValueError("lengths must match the number of length distributions")
    if np.any(lengths <= 0):
        raise ValueError("lengths must be positive")
    if concentration < 0:
        raise ValueError("concentration must be nonnegative")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")

    field = length_dependent_onsager_field(
        grid,
        normalized,
        molecular_weights,
        azimuth_points=azimuth_points,
    )
    updated = []
    for length, distribution in zip(lengths, normalized):
        candidate = boltzmann_odf(
            grid,
            2.0 * concentration * excluded_volume_scale * length * field,
        )
        updated.append(normalize_odf(grid, (1.0 - damping) * distribution + damping * candidate))
    return np.vstack(updated)


def length_dependent_order_parameters(grid: AngularGrid, distributions: np.ndarray) -> np.ndarray:
    """Return S_l for each length-dependent ODF row."""

    normalized = _normalize_odf_stack(grid, distributions)
    return np.array([nematic_order_parameter(grid, row) for row in normalized], dtype=float)


def solve_length_dependent_onsager_odf(
    grid: AngularGrid,
    lengths: np.ndarray,
    initial_distributions: np.ndarray,
    molecular_weights: np.ndarray,
    concentration: float,
    excluded_volume_scale: float = 1.0,
    damping: float = 0.25,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    azimuth_points: int = 192,
) -> LengthDependentOnsagerIterationResult:
    """Iterate length-dependent ODF updates until fixed-point residual tolerance."""

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    current = _normalize_odf_stack(grid, initial_distributions)
    residuals = [float("inf")]
    order_history = [tuple(length_dependent_order_parameters(grid, current))]

    converged = False
    for _ in range(max_iterations):
        updated = length_dependent_onsager_step(
            grid,
            lengths,
            current,
            molecular_weights,
            concentration=concentration,
            excluded_volume_scale=excluded_volume_scale,
            damping=damping,
            azimuth_points=azimuth_points,
        )
        residual = float(np.max(np.abs(updated - current)))
        current = updated
        residuals.append(residual)
        order_history.append(tuple(length_dependent_order_parameters(grid, current)))
        if residual < tolerance:
            converged = True
            break

    return LengthDependentOnsagerIterationResult(
        distributions=current,
        residual_history=tuple(residuals),
        order_parameter_history=tuple(order_history),
        iterations=len(residuals) - 1,
        converged=converged,
    )


def log_orientational_partition_factors(
    grid: AngularGrid,
    lengths: np.ndarray,
    field: np.ndarray,
    concentration: float,
    excluded_volume_scale: float = 1.0,
) -> np.ndarray:
    """Return log Z_l for factors Z_l = integral exp[-2 c l H(mu)] dmu."""

    lengths = np.asarray(lengths, dtype=float)
    field = np.asarray(field, dtype=float)
    if lengths.ndim != 1 or len(lengths) < 1:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(lengths <= 0):
        raise ValueError("lengths must be positive")
    if field.shape != grid.nodes.shape:
        raise ValueError("field must have the same shape as grid.nodes")
    if concentration < 0:
        raise ValueError("concentration must be nonnegative")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")

    factors = []
    log_weights = np.log(grid.weights)
    for length in lengths:
        values = log_weights - 2.0 * concentration * excluded_volume_scale * length * field
        offset = float(np.max(values))
        factors.append(offset + float(np.log(np.sum(np.exp(values - offset)))))
    return np.array(factors, dtype=float)
