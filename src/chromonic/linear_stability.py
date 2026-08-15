"""Linear stability diagnostics for Chapter 5 Onsager closure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import onsager_legendre_eigenvalue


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


@dataclass(frozen=True)
class Chapter5CriticalP2Diagnostic:
    """Critical d_rho diagnostic for the Chapter 5 isotropic P2 instability."""

    beta: float
    stacking_energy: float
    lmax: int
    d_rho: float
    branch: Chapter5P2IsotropicBranchDiagnostic
    lower_branch: Chapter5P2IsotropicBranchDiagnostic
    upper_branch: Chapter5P2IsotropicBranchDiagnostic
    gain_residual: float


@dataclass(frozen=True)
class Chapter5P2LinearizedUpdateDiagnostic:
    """Linearized P2 amplitude update around the Chapter 5 isotropic branch."""

    branch: Chapter5P2IsotropicBranchDiagnostic
    initial_amplitude: float
    updated_amplitude: float
    growth_factor: float

    @property
    def grows(self) -> bool:
        return abs(self.updated_amplitude) > abs(self.initial_amplitude)


@dataclass(frozen=True)
class Chapter5LegendreModeStabilityPoint:
    """Linearized self-consistency ledger for one Legendre mode."""

    degree: int
    eigenfunction_family: str
    kernel_eigenvalue: float
    update_gain: float
    residual_jacobian_coefficient: float
    is_unstable: bool


@dataclass(frozen=True)
class Chapter5LegendreModeStabilityDiagnostic:
    """Legendre-mode stability ledger for the isotropic Chapter 5 branch."""

    branch: Chapter5P2IsotropicBranchDiagnostic
    points: tuple[Chapter5LegendreModeStabilityPoint, ...]
    leading_degree: int | None
    first_unstable_degree: int | None
    all_higher_modes_stable: bool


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


def solve_chapter5_critical_p2_d_rho(
    beta: float,
    stacking_energy: float,
    lmax: int,
    tolerance: float = 1e-12,
) -> Chapter5CriticalP2Diagnostic:
    """Solve for the d_rho where the isotropic branch has P2 gain one."""

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    tol = float(tolerance)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    lo = 0.0
    lower = diagnose_chapter5_p2_isotropic_branch(beta, stacking_energy, lo, lmax)
    hi = 1.0
    upper = diagnose_chapter5_p2_isotropic_branch(beta, stacking_energy, hi, lmax)
    while upper.p2_gain <= 1.0:
        lo = hi
        lower = upper
        hi *= 2.0
        upper = diagnose_chapter5_p2_isotropic_branch(beta, stacking_energy, hi, lmax)

    branch = upper
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        branch = diagnose_chapter5_p2_isotropic_branch(beta, stacking_energy, mid, lmax)
        residual = branch.p2_gain - 1.0
        if abs(residual) < tol:
            break
        if residual > 0.0:
            hi = mid
            upper = branch
        else:
            lo = mid
            lower = branch

    return Chapter5CriticalP2Diagnostic(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        d_rho=branch.d_rho,
        branch=branch,
        lower_branch=lower,
        upper_branch=upper,
        gain_residual=branch.p2_gain - 1.0,
    )


def diagnose_chapter5_p2_linearized_update(
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    initial_amplitude: float,
) -> Chapter5P2LinearizedUpdateDiagnostic:
    """Apply the Chapter 5 isotropic-branch linearized P2 update."""

    initial = float(initial_amplitude)
    if not np.isfinite(initial):
        raise ValueError("initial_amplitude must be finite")
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    updated = float(branch.p2_gain * initial)
    return Chapter5P2LinearizedUpdateDiagnostic(
        branch=branch,
        initial_amplitude=initial,
        updated_amplitude=updated,
        growth_factor=branch.p2_gain,
    )


def diagnose_chapter5_legendre_mode_stability(
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    degrees: tuple[int, ...] | list[int] = (2, 4, 6, 8),
    stability_tolerance: float = 1e-12,
) -> Chapter5LegendreModeStabilityDiagnostic:
    """Map the Onsager Legendre spectrum to Chapter 5 self-consistency gains."""

    if len(degrees) == 0:
        raise ValueError("degrees must be nonempty")
    tolerance = float(stability_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("stability_tolerance must be finite and nonnegative")
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )

    points = []
    for degree in degrees:
        if not isinstance(degree, (int, np.integer)):
            raise TypeError("degrees must contain integers")
        degree = int(degree)
        if degree < 2 or degree % 2 != 0:
            raise ValueError("degrees must contain even integers >= 2")
        eigenvalue = onsager_legendre_eigenvalue(degree)
        gain = -2.0 * branch.d_rho * eigenvalue * branch.second_length_moment
        residual = 1.0 - gain
        points.append(
            Chapter5LegendreModeStabilityPoint(
                degree=degree,
                eigenfunction_family="even Legendre P_l(mu)",
                kernel_eigenvalue=float(eigenvalue),
                update_gain=float(gain),
                residual_jacobian_coefficient=float(residual),
                is_unstable=bool(gain >= 1.0 - tolerance),
            )
        )

    leading = max(points, key=lambda point: point.update_gain)
    unstable = [point for point in points if point.is_unstable]
    first_unstable = min(unstable, key=lambda point: point.degree) if unstable else None
    higher = [point for point in points if point.degree > leading.degree]
    return Chapter5LegendreModeStabilityDiagnostic(
        branch=branch,
        points=tuple(points),
        leading_degree=leading.degree if points else None,
        first_unstable_degree=first_unstable.degree if first_unstable else None,
        all_higher_modes_stable=all(
            point.update_gain < 1.0 - tolerance for point in higher
        ),
    )
