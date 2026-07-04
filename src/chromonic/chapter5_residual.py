"""Finite-dimensional residuals for the Chapter 5 Onsager closure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from chromonic.odf import AngularGrid, integrate, legendre_p2, onsager_kernel_matrix


@dataclass(frozen=True)
class Chapter5SinglePhaseResidual:
    """Residual pieces for the single-phase Chapter 5 Onsager closure."""

    field_update: np.ndarray
    field_residual: np.ndarray
    scalar_residual: float
    length_partition_factors: np.ndarray
    length_probabilities: np.ndarray
    h_excl_squared: float


@dataclass(frozen=True)
class Chapter5SinglePhaseFixedPointResult:
    """Iteration record for a damped single-phase Chapter 5 fixed point."""

    field: np.ndarray
    beta_lambda_1: float
    residual_norm_history: Tuple[float, ...]
    scalar_residual_history: Tuple[float, ...]
    beta_lambda_history: Tuple[float, ...]
    p2_amplitude_history: Tuple[float, ...]
    anisotropy_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool


def _validate_field(grid: AngularGrid, field: np.ndarray) -> np.ndarray:
    field = np.asarray(field, dtype=float)
    if field.shape != grid.nodes.shape:
        raise ValueError("field must have the same shape as grid.nodes")
    if not np.all(np.isfinite(field)):
        raise ValueError("field must be finite")
    return field


def _p2_amplitude(grid: AngularGrid, field: np.ndarray) -> float:
    p2 = legendre_p2(grid.nodes)
    return integrate(grid, field * p2) / integrate(grid, p2 * p2)


def _anisotropy_norm(grid: AngularGrid, field: np.ndarray) -> float:
    mean_field = integrate(grid, field)
    return float(np.max(np.abs(field - mean_field)))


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


def solve_beta_lambda_for_chapter5_field(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    azimuth_points: int = 192,
    tolerance: float = 1e-12,
) -> float:
    """Solve the scalar Chapter 5 residual for beta lambda_1 at fixed field."""

    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    def scalar_residual(beta_lambda: float) -> float:
        return evaluate_chapter5_single_phase_residual(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            field=field,
            beta_lambda_1=beta_lambda,
            azimuth_points=azimuth_points,
        ).scalar_residual

    lo = -1.0
    hi = 1.0
    while scalar_residual(lo) < 0.0:
        lo *= 2.0
    while scalar_residual(hi) > 0.0:
        hi *= 2.0

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = scalar_residual(mid)
        if abs(value) < tol:
            return mid
        if value > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_chapter5_single_phase_fixed_point(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    initial_field: np.ndarray,
    damping: float = 0.25,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
    azimuth_points: int = 192,
) -> Chapter5SinglePhaseFixedPointResult:
    """Run a damped fixed-point iteration for the Chapter 5 single-phase closure."""

    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    field = _validate_field(grid, initial_field).copy()
    residual_norm_history = []
    scalar_residual_history = []
    beta_lambda_history = []
    p2_amplitude_history = [_p2_amplitude(grid, field)]
    anisotropy_norm_history = [_anisotropy_norm(grid, field)]
    converged = False

    for _ in range(max_iterations):
        beta_lambda = solve_beta_lambda_for_chapter5_field(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            field=field,
            azimuth_points=azimuth_points,
            tolerance=tol,
        )
        residual = evaluate_chapter5_single_phase_residual(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            field=field,
            beta_lambda_1=beta_lambda,
            azimuth_points=azimuth_points,
        )
        residual_norm = float(np.max(np.abs(residual.field_residual)))
        residual_norm_history.append(residual_norm)
        scalar_residual_history.append(residual.scalar_residual)
        beta_lambda_history.append(beta_lambda)
        if residual_norm < tol and abs(residual.scalar_residual) < tol:
            converged = True
            break
        field = (1.0 - damping) * field + damping * residual.field_update
        p2_amplitude_history.append(_p2_amplitude(grid, field))
        anisotropy_norm_history.append(_anisotropy_norm(grid, field))

    return Chapter5SinglePhaseFixedPointResult(
        field=field,
        beta_lambda_1=beta_lambda_history[-1],
        residual_norm_history=tuple(residual_norm_history),
        scalar_residual_history=tuple(scalar_residual_history),
        beta_lambda_history=tuple(beta_lambda_history),
        p2_amplitude_history=tuple(p2_amplitude_history),
        anisotropy_norm_history=tuple(anisotropy_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
    )
