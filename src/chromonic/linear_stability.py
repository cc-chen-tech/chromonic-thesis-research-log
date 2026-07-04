"""Linear stability diagnostics for Chapter 5 Onsager closure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chapter5P2IsotropicBranchDiagnostic:
    """P2 linear-stability diagnostic for the Chapter 5 isotropic branch."""

    beta: float
    stacking_energy: float
    d_rho: float
    lmax: int
    alpha: float
    beta_lambda_1: float
    isotropic_field: float
    mean_length: float
    second_length_moment: float
    p2_gain: float

    @property
    def is_p2_unstable(self) -> bool:
        return self.p2_gain > 1.0


def _logsumexp(values: np.ndarray) -> float:
    offset = float(np.max(values))
    return offset + float(np.log(np.sum(np.exp(values - offset))))


def _moments_for_alpha(alpha: float, lmax: int) -> tuple[float, float, float]:
    lengths = np.arange(1, lmax + 1, dtype=float)
    log_weights = -float(alpha) * lengths
    log_s0 = _logsumexp(log_weights)
    probabilities = np.exp(log_weights - log_s0)
    mean_length = float(np.sum(lengths * probabilities))
    second_length_moment = float(np.sum(lengths * lengths * probabilities))
    return log_s0, mean_length, second_length_moment


def _chapter5_isotropic_alpha_residual(
    alpha: float,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
) -> float:
    log_s0, mean_length, _ = _moments_for_alpha(alpha, lmax)
    return float(-beta * stacking_energy + d_rho * (np.pi / 4.0) * mean_length * mean_length + log_s0)


def _solve_chapter5_isotropic_alpha(
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
) -> float:
    lo = -1.0
    hi = 1.0

    while _chapter5_isotropic_alpha_residual(lo, beta, stacking_energy, d_rho, lmax) < 0.0:
        lo *= 2.0
    while _chapter5_isotropic_alpha_residual(hi, beta, stacking_energy, d_rho, lmax) > 0.0:
        hi *= 2.0

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        value = _chapter5_isotropic_alpha_residual(mid, beta, stacking_energy, d_rho, lmax)
        if abs(value) < 1e-13:
            return mid
        if value > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def diagnose_chapter5_p2_isotropic_branch(
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
) -> Chapter5P2IsotropicBranchDiagnostic:
    """Evaluate the P2 gain on the Chapter 5 isotropic branch.

    The isotropic branch is parameterized by

        alpha = beta lambda_1 + 2 d rho H_0

    and satisfies

        -beta J + d rho (pi / 4) m_1^2 + log S_0 = 0.
    """

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    d_rho = float(d_rho)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(d_rho) or d_rho < 0.0:
        raise ValueError("d_rho must be finite and nonnegative")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")

    alpha = _solve_chapter5_isotropic_alpha(beta, stacking_energy, d_rho, lmax)
    _, mean_length, second_length_moment = _moments_for_alpha(alpha, lmax)
    isotropic_field = float((np.pi / 4.0) * mean_length)
    beta_lambda_1 = float(alpha - 2.0 * d_rho * isotropic_field)
    p2_gain = float(d_rho * np.pi * second_length_moment / 16.0)
    return Chapter5P2IsotropicBranchDiagnostic(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        alpha=alpha,
        beta_lambda_1=beta_lambda_1,
        isotropic_field=isotropic_field,
        mean_length=mean_length,
        second_length_moment=second_length_moment,
        p2_gain=p2_gain,
    )
