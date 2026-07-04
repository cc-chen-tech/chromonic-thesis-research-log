"""Isotropic aggregate length-distribution models.

The first model implemented here is the Chapter 3 stacking-only polydisperse
model. The finite-cutoff equation is

    sum_l exp[-beta (J + lambda l)] = 1.

Once lambda is known, the aggregate distribution is proportional to
exp[-beta (J + lambda l)] and normalized by total molecule count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class IsotropicDistribution:
    """Finite-cutoff isotropic length distribution."""

    lengths: np.ndarray
    aggregate_counts: np.ndarray
    lambda_1: float
    beta: float
    stacking_energy: float
    theta: Optional[float] = None
    gamma: Optional[float] = None

    @property
    def total_molecules(self) -> float:
        return float(np.sum(self.lengths * self.aggregate_counts))

    @property
    def total_aggregates(self) -> float:
        return float(np.sum(self.aggregate_counts))

    @property
    def average_length(self) -> float:
        return self.total_molecules / self.total_aggregates

    @property
    def probabilities(self) -> np.ndarray:
        return self.aggregate_counts / self.total_aggregates


@dataclass(frozen=True)
class DerivativeIdentity:
    """Numerical check for Chapter 3 derivative identities."""

    model: str
    beta: float
    left_hand_side: float
    right_hand_side: float
    residual: float
    derivative_beta_lambda: float
    average_length: float


def _stack_only_log_residual(lambda_1: float, beta: float, stacking_energy: float, lmax: int) -> float:
    lengths = np.arange(1, lmax + 1, dtype=float)
    logs = -beta * (stacking_energy + lambda_1 * lengths)
    offset = float(np.max(logs))
    log_sum = offset + float(np.log(np.sum(np.exp(logs - offset))))
    return log_sum


def _log_factor_stack_residual(
    lambda_1: float,
    beta: float,
    stacking_energy: float,
    log_factors: np.ndarray,
) -> float:
    lengths = np.arange(1, len(log_factors) + 1, dtype=float)
    logs = log_factors - beta * (stacking_energy + lambda_1 * lengths)
    return _logsumexp(logs)


def _logsumexp(values: np.ndarray) -> float:
    offset = float(np.max(values))
    return offset + float(np.log(np.sum(np.exp(values - offset))))


def solve_lambda_stack_only(beta: float, stacking_energy: float, lmax: int) -> float:
    """Solve the finite-cutoff stacking-only constraint for lambda_1.

    The residual is monotone decreasing in lambda_1. Bisection is robust and
    transparent enough for the first research layer.
    """

    if beta <= 0:
        raise ValueError("beta must be positive")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")

    lo = -abs(stacking_energy) - 10.0 / beta - 10.0
    hi = abs(stacking_energy) + 10.0 / beta + 10.0

    while _stack_only_log_residual(lo, beta, stacking_energy, lmax) < 0:
        lo *= 2.0
    while _stack_only_log_residual(hi, beta, stacking_energy, lmax) > 0:
        hi *= 2.0

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = _stack_only_log_residual(mid, beta, stacking_energy, lmax)
        if abs(value) < 1e-13:
            return mid
        if value > 0:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def solve_lambda_log_factor_stack(beta: float, stacking_energy: float, log_factors: np.ndarray) -> float:
    """Solve the stacking constraint with finite length-dependent log factors.

    The constraint is

        sum_l exp[log_factor_l - beta (J + lambda_1 l)] = 1.
    """

    log_factors = np.asarray(log_factors, dtype=float)
    if beta <= 0:
        raise ValueError("beta must be positive")
    if log_factors.ndim != 1 or len(log_factors) < 1:
        raise ValueError("log_factors must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(log_factors)):
        raise ValueError("log_factors must be finite")

    lo = -abs(stacking_energy) - 10.0 / beta - 10.0
    hi = abs(stacking_energy) + 10.0 / beta + 10.0

    while _log_factor_stack_residual(lo, beta, stacking_energy, log_factors) < 0:
        lo *= 2.0
    while _log_factor_stack_residual(hi, beta, stacking_energy, log_factors) > 0:
        hi *= 2.0

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = _log_factor_stack_residual(mid, beta, stacking_energy, log_factors)
        if abs(value) < 1e-13:
            return mid
        if value > 0:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def _translation_log_residual(
    lambda_1: float,
    beta: float,
    stacking_energy: float,
    theta: float,
    lmax: int,
) -> float:
    lengths = np.arange(1, lmax + 1, dtype=float)
    log_weights = 1.5 * np.log(lengths) - beta * lambda_1 * lengths
    return (
        float(np.log(theta))
        - 1.5 * float(np.log(beta))
        - beta * stacking_energy
        + _logsumexp(log_weights)
    )


def solve_lambda_translation(beta: float, stacking_energy: float, theta: float, lmax: int) -> float:
    """Solve the Chapter 3.2 translation-energy constraint for lambda_1."""

    if beta <= 0:
        raise ValueError("beta must be positive")
    if theta <= 0:
        raise ValueError("theta must be positive")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")

    lo = -abs(stacking_energy) - 10.0 / beta - 10.0
    hi = abs(stacking_energy) + 10.0 / beta + 10.0

    while _translation_log_residual(lo, beta, stacking_energy, theta, lmax) < 0:
        lo *= 2.0
    while _translation_log_residual(hi, beta, stacking_energy, theta, lmax) > 0:
        hi *= 2.0

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = _translation_log_residual(mid, beta, stacking_energy, theta, lmax)
        if abs(value) < 1e-13:
            return mid
        if value > 0:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def _rotation_log_weight_terms(lambda_1: float, beta: float, gamma: float, lmax: int) -> np.ndarray:
    lengths = np.arange(1, lmax + 1, dtype=float)
    log_terms = np.empty_like(lengths)
    log_terms[0] = -beta * lambda_1
    tail = lengths[1:]
    log_terms[1:] = (
        float(np.log(gamma))
        + 3.0 * np.log(tail)
        + 2.0 * np.log(tail - 1.0)
        - beta * lambda_1 * tail
    )
    return log_terms


def _rotation_log_residual(
    lambda_1: float,
    beta: float,
    stacking_energy: float,
    theta: float,
    gamma: float,
    lmax: int,
) -> float:
    return (
        float(np.log(theta))
        - 3.0 * float(np.log(beta))
        - beta * stacking_energy
        + _logsumexp(_rotation_log_weight_terms(lambda_1, beta, gamma, lmax))
    )


def solve_lambda_rotation(
    beta: float,
    stacking_energy: float,
    theta: float,
    gamma: float,
    lmax: int,
) -> float:
    """Solve the Chapter 3.3 translation-plus-rotation constraint."""

    if beta <= 0:
        raise ValueError("beta must be positive")
    if theta <= 0:
        raise ValueError("theta must be positive")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if lmax < 2:
        raise ValueError("lmax must be at least 2 for the rotation model")

    lo = -abs(stacking_energy) - 10.0 / beta - 10.0
    hi = abs(stacking_energy) + 10.0 / beta + 10.0

    while _rotation_log_residual(lo, beta, stacking_energy, theta, gamma, lmax) < 0:
        lo *= 2.0
    while _rotation_log_residual(hi, beta, stacking_energy, theta, gamma, lmax) > 0:
        hi *= 2.0

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = _rotation_log_residual(mid, beta, stacking_energy, theta, gamma, lmax)
        if abs(value) < 1e-13:
            return mid
        if value > 0:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def stack_only_distribution(
    total_molecules: float,
    beta: float,
    stacking_energy: float,
    lmax: int,
) -> IsotropicDistribution:
    """Compute the finite-cutoff stacking-only isotropic distribution."""

    if total_molecules <= 0:
        raise ValueError("total_molecules must be positive")

    lambda_1 = solve_lambda_stack_only(beta, stacking_energy, lmax)
    lengths = np.arange(1, lmax + 1, dtype=float)
    weights = np.exp(-beta * (stacking_energy + lambda_1 * lengths))
    mean_length_per_aggregate = float(np.sum(lengths * weights) / np.sum(weights))
    total_aggregates = total_molecules / mean_length_per_aggregate
    aggregate_counts = total_aggregates * weights / np.sum(weights)

    return IsotropicDistribution(
        lengths=lengths,
        aggregate_counts=aggregate_counts,
        lambda_1=lambda_1,
        beta=beta,
        stacking_energy=stacking_energy,
    )


def log_factor_stack_distribution(
    total_molecules: float,
    beta: float,
    stacking_energy: float,
    log_factors: np.ndarray,
) -> IsotropicDistribution:
    """Compute a stack distribution with external length-dependent log factors."""

    if total_molecules <= 0:
        raise ValueError("total_molecules must be positive")

    log_factors = np.asarray(log_factors, dtype=float)
    lambda_1 = solve_lambda_log_factor_stack(beta, stacking_energy, log_factors)
    lengths = np.arange(1, len(log_factors) + 1, dtype=float)
    log_weights = log_factors - beta * (stacking_energy + lambda_1 * lengths)
    log_norm = _logsumexp(log_weights)
    probabilities = np.exp(log_weights - log_norm)
    mean_length_per_aggregate = float(np.sum(lengths * probabilities))
    total_aggregates = total_molecules / mean_length_per_aggregate
    aggregate_counts = total_aggregates * probabilities

    return IsotropicDistribution(
        lengths=lengths,
        aggregate_counts=aggregate_counts,
        lambda_1=lambda_1,
        beta=beta,
        stacking_energy=stacking_energy,
    )


def translation_distribution(
    total_molecules: float,
    beta: float,
    stacking_energy: float,
    theta: float,
    lmax: int,
) -> IsotropicDistribution:
    """Compute the Chapter 3.2 isotropic distribution with translation energy.

    `theta` is the reduced translational phase-space prefactor
    `V * (2 pi m / h^2)^(3/2)`, so the full temperature-dependent prefactor is
    `theta * beta^(-3/2)` when `k_B = 1`.
    """

    if total_molecules <= 0:
        raise ValueError("total_molecules must be positive")

    lambda_1 = solve_lambda_translation(beta, stacking_energy, theta, lmax)
    lengths = np.arange(1, lmax + 1, dtype=float)
    log_weights = 1.5 * np.log(lengths) - beta * lambda_1 * lengths
    log_norm = _logsumexp(log_weights)
    probabilities = np.exp(log_weights - log_norm)
    mean_length_per_aggregate = float(np.sum(lengths * probabilities))
    total_aggregates = total_molecules / mean_length_per_aggregate
    aggregate_counts = total_aggregates * probabilities

    return IsotropicDistribution(
        lengths=lengths,
        aggregate_counts=aggregate_counts,
        lambda_1=lambda_1,
        beta=beta,
        stacking_energy=stacking_energy,
        theta=theta,
    )


def rotation_distribution(
    total_molecules: float,
    beta: float,
    stacking_energy: float,
    theta: float,
    gamma: float,
    lmax: int,
) -> IsotropicDistribution:
    """Compute the Chapter 3.3 distribution with translation and rotation energy.

    `theta` is the temperature-independent prefactor. The full prefactor in
    Eq. 3.88 is `theta * beta^(-3)` when `k_B = 1`.
    """

    if total_molecules <= 0:
        raise ValueError("total_molecules must be positive")

    lambda_1 = solve_lambda_rotation(beta, stacking_energy, theta, gamma, lmax)
    lengths = np.arange(1, lmax + 1, dtype=float)
    log_weights = _rotation_log_weight_terms(lambda_1, beta, gamma, lmax)
    log_norm = _logsumexp(log_weights)
    probabilities = np.exp(log_weights - log_norm)
    mean_length_per_aggregate = float(np.sum(lengths * probabilities))
    total_aggregates = total_molecules / mean_length_per_aggregate
    aggregate_counts = total_aggregates * probabilities

    return IsotropicDistribution(
        lengths=lengths,
        aggregate_counts=aggregate_counts,
        lambda_1=lambda_1,
        beta=beta,
        stacking_energy=stacking_energy,
        theta=theta,
        gamma=gamma,
    )


def infinite_cutoff_average_length(beta: float, stacking_energy: float) -> float:
    """Large-cutoff benchmark from the thesis for stacking-only aggregation."""

    return float(1.0 + np.exp(beta * stacking_energy))


def _distribution_for_model(
    model: str,
    total_molecules: float,
    beta: float,
    stacking_energy: float,
    theta: Optional[float],
    gamma: Optional[float],
    lmax: int,
) -> IsotropicDistribution:
    if model == "stack":
        return stack_only_distribution(total_molecules, beta, stacking_energy, lmax)
    if model == "translation":
        if theta is None:
            raise ValueError("theta is required for the translation model")
        return translation_distribution(total_molecules, beta, stacking_energy, theta, lmax)
    if model == "rotation":
        if theta is None or gamma is None:
            raise ValueError("theta and gamma are required for the rotation model")
        return rotation_distribution(total_molecules, beta, stacking_energy, theta, gamma, lmax)
    raise ValueError(f"unknown isotropic model: {model}")


def _chapter3_identity_left_hand_side(model: str, beta: float, stacking_energy: float) -> float:
    if model == "stack":
        return stacking_energy
    if model == "translation":
        return stacking_energy + 1.5 / beta
    if model == "rotation":
        return stacking_energy + 3.0 / beta
    raise ValueError(f"unknown isotropic model: {model}")


def derivative_identity(
    model: str,
    beta: float,
    stacking_energy: float,
    total_molecules: float,
    lmax: int,
    theta: Optional[float] = None,
    gamma: Optional[float] = None,
    step: float = 1e-4,
) -> DerivativeIdentity:
    """Check Eq. 3.112-3.114 with a central finite difference.

    The checked form is

        left = - d(beta lambda_1) / d beta * <l>.

    `k_B` is set to 1, so `T = 1 / beta`.
    """

    if beta <= step:
        raise ValueError("beta must be larger than the finite-difference step")

    center = _distribution_for_model(
        model, total_molecules, beta, stacking_energy, theta, gamma, lmax
    )
    lower = _distribution_for_model(
        model, total_molecules, beta - step, stacking_energy, theta, gamma, lmax
    )
    upper = _distribution_for_model(
        model, total_molecules, beta + step, stacking_energy, theta, gamma, lmax
    )

    lower_beta_lambda = (beta - step) * lower.lambda_1
    upper_beta_lambda = (beta + step) * upper.lambda_1
    derivative = (upper_beta_lambda - lower_beta_lambda) / (2.0 * step)
    right_hand_side = -derivative * center.average_length
    left_hand_side = _chapter3_identity_left_hand_side(model, beta, stacking_energy)

    return DerivativeIdentity(
        model=model,
        beta=beta,
        left_hand_side=left_hand_side,
        right_hand_side=right_hand_side,
        residual=right_hand_side - left_hand_side,
        derivative_beta_lambda=derivative,
        average_length=center.average_length,
    )
