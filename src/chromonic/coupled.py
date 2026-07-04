"""Coupled Chapter 5 solvers joining length distributions and ODFs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from chromonic.isotropic import IsotropicDistribution, log_factor_stack_distribution, stack_only_distribution
from chromonic.odf import (
    AngularGrid,
    length_dependent_onsager_field,
    length_dependent_order_parameters,
    log_orientational_partition_factors,
    molecular_length_weights,
    normalize_odf,
    solve_length_dependent_onsager_odf,
)


@dataclass(frozen=True)
class CoupledChapter5Result:
    """Convergence record for the coupled Chapter 5 length/ODF fixed point."""

    length_distribution: IsotropicDistribution
    distributions: np.ndarray
    log_factors: np.ndarray
    orientational_log_factors: np.ndarray
    external_log_factors: np.ndarray
    total_log_factors: np.ndarray
    lambda_history: Tuple[float, ...]
    average_length_history: Tuple[float, ...]
    outer_residual_history: Tuple[float, ...]
    inner_residual_history: Tuple[float, ...]
    order_parameter_history: Tuple[Tuple[float, ...], ...]
    outer_iterations: int
    converged: bool


def _normalize_initial_distributions(
    grid: AngularGrid,
    initial_distributions: np.ndarray,
    lmax: int,
) -> np.ndarray:
    initial_distributions = np.asarray(initial_distributions, dtype=float)
    if initial_distributions.shape != (lmax, len(grid.nodes)):
        raise ValueError("initial_distributions must have shape (lmax, num_grid_points)")
    return np.vstack([normalize_odf(grid, row) for row in initial_distributions])


def _validate_external_log_factors(
    external_log_factors: Optional[np.ndarray],
    lmax: int,
) -> np.ndarray:
    if external_log_factors is None:
        return np.zeros(lmax, dtype=float)
    external_log_factors = np.asarray(external_log_factors, dtype=float)
    if external_log_factors.shape != (lmax,):
        raise ValueError("external_log_factors must have shape (lmax,)")
    if not np.all(np.isfinite(external_log_factors)):
        raise ValueError("external_log_factors must be finite")
    return external_log_factors


def _damped_distribution(
    previous: IsotropicDistribution,
    candidate: IsotropicDistribution,
    damping: float,
) -> IsotropicDistribution:
    if not 0.0 < damping <= 1.0:
        raise ValueError("length_damping must be in (0, 1]")
    if previous.lengths.shape != candidate.lengths.shape:
        raise ValueError("previous and candidate distributions must have matching lengths")

    aggregate_counts = (
        (1.0 - damping) * previous.aggregate_counts + damping * candidate.aggregate_counts
    )
    return IsotropicDistribution(
        lengths=candidate.lengths.copy(),
        aggregate_counts=aggregate_counts,
        lambda_1=candidate.lambda_1,
        beta=candidate.beta,
        stacking_energy=candidate.stacking_energy,
    )


def solve_chapter5_coupled_fixed_point(
    grid: AngularGrid,
    total_molecules: float,
    beta: float,
    stacking_energy: float,
    lmax: int,
    concentration: float,
    initial_distributions: np.ndarray,
    odf_damping: float = 0.25,
    length_damping: float = 0.5,
    outer_tolerance: float = 1e-8,
    inner_tolerance: float = 1e-8,
    max_outer_iterations: int = 100,
    max_inner_iterations: int = 400,
    azimuth_points: int = 192,
    external_log_factors: Optional[np.ndarray] = None,
    excluded_volume_scale: float = 1.0,
) -> CoupledChapter5Result:
    """Solve the first coupled Chapter 5 fixed point numerically.

    The outer loop alternates between a length-dependent Onsager ODF solve and
    the orientational partition-factor update of the aggregate length law.
    """

    if total_molecules <= 0:
        raise ValueError("total_molecules must be positive")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")
    if concentration < 0:
        raise ValueError("concentration must be nonnegative")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if outer_tolerance <= 0 or inner_tolerance <= 0:
        raise ValueError("tolerances must be positive")
    if max_outer_iterations < 1 or max_inner_iterations < 1:
        raise ValueError("iteration counts must be at least 1")
    external_log_factors = _validate_external_log_factors(external_log_factors, lmax)

    current_distribution = stack_only_distribution(
        total_molecules=total_molecules,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    current_odfs = _normalize_initial_distributions(grid, initial_distributions, lmax)

    lambda_history = []
    average_length_history = []
    outer_residual_history = []
    inner_residual_history = []
    order_parameter_history = []
    orientational_log_factors = np.zeros(lmax, dtype=float)
    total_log_factors = external_log_factors.copy()

    converged = False
    for _ in range(max_outer_iterations):
        previous_weights = molecular_length_weights(
            current_distribution.lengths,
            current_distribution.aggregate_counts,
        )
        odf_result = solve_length_dependent_onsager_odf(
            grid,
            current_distribution.lengths,
            current_odfs,
            previous_weights,
            concentration=concentration,
            excluded_volume_scale=excluded_volume_scale,
            damping=odf_damping,
            tolerance=inner_tolerance,
            max_iterations=max_inner_iterations,
            azimuth_points=azimuth_points,
        )
        field = length_dependent_onsager_field(
            grid,
            odf_result.distributions,
            previous_weights,
            azimuth_points=azimuth_points,
        )
        orientational_log_factors = log_orientational_partition_factors(
            grid,
            current_distribution.lengths,
            field,
            concentration=concentration,
            excluded_volume_scale=excluded_volume_scale,
        )
        total_log_factors = orientational_log_factors + external_log_factors
        candidate_distribution = log_factor_stack_distribution(
            total_molecules=total_molecules,
            beta=beta,
            stacking_energy=stacking_energy,
            log_factors=total_log_factors,
        )
        updated_distribution = _damped_distribution(
            current_distribution,
            candidate_distribution,
            length_damping,
        )
        updated_weights = molecular_length_weights(
            updated_distribution.lengths,
            updated_distribution.aggregate_counts,
        )

        outer_residual = float(np.max(np.abs(updated_weights - previous_weights)))
        lambda_history.append(updated_distribution.lambda_1)
        average_length_history.append(updated_distribution.average_length)
        outer_residual_history.append(outer_residual)
        inner_residual_history.append(odf_result.residual_history[-1])
        order_parameter_history.append(
            tuple(length_dependent_order_parameters(grid, odf_result.distributions))
        )

        current_distribution = updated_distribution
        current_odfs = odf_result.distributions
        if outer_residual < outer_tolerance and odf_result.residual_history[-1] < inner_tolerance:
            converged = True
            break

    return CoupledChapter5Result(
        length_distribution=current_distribution,
        distributions=current_odfs,
        log_factors=total_log_factors,
        orientational_log_factors=orientational_log_factors,
        external_log_factors=external_log_factors,
        total_log_factors=total_log_factors,
        lambda_history=tuple(lambda_history),
        average_length_history=tuple(average_length_history),
        outer_residual_history=tuple(outer_residual_history),
        inner_residual_history=tuple(inner_residual_history),
        order_parameter_history=tuple(order_parameter_history),
        outer_iterations=len(outer_residual_history),
        converged=converged,
    )
