"""Finite-dimensional residuals for the Chapter 5 Onsager closure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import AngularGrid, onsager_kernel_matrix


@dataclass(frozen=True)
class Chapter5SinglePhaseResidual:
    """Residual pieces for the single-phase Chapter 5 Onsager closure."""

    field_update: np.ndarray
    field_residual: np.ndarray
    scalar_residual: float
    length_partition_factors: np.ndarray
    length_probabilities: np.ndarray
    h_excl_squared: float


def _validate_field(grid: AngularGrid, field: np.ndarray) -> np.ndarray:
    field = np.asarray(field, dtype=float)
    if field.shape != grid.nodes.shape:
        raise ValueError("field must have the same shape as grid.nodes")
    if not np.all(np.isfinite(field)):
        raise ValueError("field must be finite")
    return field


def evaluate_chapter5_single_phase_residual(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    beta_lambda_1: float,
    azimuth_points: int = 192,
) -> Chapter5SinglePhaseResidual:
    """Evaluate the finite Chapter 5 residual for a trial field and lambda."""

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    d_rho = float(d_rho)
    beta_lambda = float(beta_lambda_1)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(d_rho) or d_rho < 0.0:
        raise ValueError("d_rho must be finite and nonnegative")
    if not np.isfinite(beta_lambda):
        raise ValueError("beta_lambda_1 must be finite")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")

    field = _validate_field(grid, field)
    lengths = np.arange(1, lmax + 1, dtype=float)
    a = 2.0 * d_rho
    kernel = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)

    boltzmann = np.exp(-a * lengths[:, None] * field[None, :])
    z_l = boltzmann @ grid.weights
    length_partition_factors = np.exp(-beta_lambda * lengths) * z_l
    partition_sum = float(np.sum(length_partition_factors))
    if not np.isfinite(partition_sum) or partition_sum <= 0.0:
        raise ValueError("length partition sum must be finite and positive")

    field_numerator = np.zeros_like(field)
    for length, prefactor, row in zip(lengths, np.exp(-beta_lambda * lengths), boltzmann):
        field_numerator += length * prefactor * np.sum(kernel * row[None, :], axis=1)
    field_update = field_numerator / partition_sum
    field_residual = field - field_update

    length_probabilities = length_partition_factors / partition_sum
    conditional_field_average = (boltzmann * field[None, :]) @ grid.weights / z_l
    h_excl_squared = float(np.sum(length_probabilities * lengths * conditional_field_average))
    scalar_residual = float(-beta * stacking_energy + d_rho * h_excl_squared + np.log(partition_sum))

    return Chapter5SinglePhaseResidual(
        field_update=field_update,
        field_residual=field_residual,
        scalar_residual=scalar_residual,
        length_partition_factors=length_partition_factors,
        length_probabilities=length_probabilities,
        h_excl_squared=h_excl_squared,
    )
