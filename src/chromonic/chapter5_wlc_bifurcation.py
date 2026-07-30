"""Analytic isotropic bifurcation theory for the annealed Chapter 5 WLC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import onsager_legendre_eigenvalue


@dataclass(frozen=True)
class Chapter5WLCBifurcationState:
    """Finite-cutoff isotropic length state and diagonal angular spectrum."""

    molecular_density: float
    length_cutoff: int
    beta: float
    stacking_energy: float
    excluded_volume_scale: float
    persistence_length: float
    lengths: np.ndarray
    aggregate_densities: np.ndarray
    aggregate_density: float
    geometric_ratio: float
    lambda_effective: float
    mean_length: float
    molecular_density_residual: float
    angular_degrees: np.ndarray
    onsager_eigenvalues: np.ndarray
    modal_susceptibility_densities: np.ndarray
    modal_gains: np.ndarray
    modal_residual_eigenvalues: np.ndarray
    leading_degree: int


@dataclass(frozen=True)
class Chapter5WLCSpinodal:
    """One P2 isotropic spinodal on finite or infinite length support."""

    molecular_density: float
    geometric_ratio: float
    mean_length: float
    effective_susceptibility: float
    p2_gain: float
    spinodal_residual: float
    persistence_length: float
    length_cutoff: int | None


def wlc_single_chain_susceptibility(
    lengths: np.ndarray,
    angular_degree: int,
    persistence_length: float,
) -> np.ndarray:
    """Return the zero-field segment response to one Legendre field mode."""

    contours = np.asarray(lengths, dtype=float)
    if contours.ndim != 1 or len(contours) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(contours)) or np.any(contours <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if (
        not isinstance(angular_degree, (int, np.integer))
        or angular_degree <= 0
        or angular_degree % 2
    ):
        raise ValueError("angular_degree must be a positive even integer")
    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")

    relaxation_rate = (
        float(angular_degree * (angular_degree + 1))
        / (2.0 * persistence)
    )
    scaled_lengths = relaxation_rate * contours
    response_ratio = np.empty_like(scaled_lengths)
    small = scaled_lengths < 1e-3
    x = scaled_lengths[small]
    response_ratio[small] = (
        1.0
        - x / 3.0
        + x**2 / 12.0
        - x**3 / 60.0
        + x**4 / 360.0
    )
    x = scaled_lengths[~small]
    response_ratio[~small] = 2.0 * (x + np.expm1(-x)) / x**2
    return contours * response_ratio


def _finite_geometric_ratio(
    molecular_density: float,
    lengths: np.ndarray,
    beta_stacking_energy: float,
) -> float:
    prefactor = float(np.exp(-beta_stacking_energy))

    def mass(log_ratio: float) -> float:
        exponents = log_ratio * lengths
        if float(np.max(exponents)) > 700.0:
            return np.inf
        return float(np.dot(lengths, prefactor * np.exp(exponents)))

    lower = -1.0
    while mass(lower) >= molecular_density:
        lower *= 2.0
        if lower < -1024.0:
            raise RuntimeError("could not bracket the finite geometric ratio")
    upper = 0.0
    while mass(upper) <= molecular_density:
        upper += 1.0
        if upper * float(lengths[-1]) > 700.0:
            raise RuntimeError("could not bracket the finite geometric ratio")
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        if mass(midpoint) > molecular_density:
            upper = midpoint
        else:
            lower = midpoint
    return float(np.exp(0.5 * (lower + upper)))


def evaluate_chapter5_wlc_bifurcation(
    molecular_density: float,
    length_cutoff: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    angular_degrees: tuple[int, ...],
) -> Chapter5WLCBifurcationState:
    """Evaluate the exact finite-cutoff isotropic WLC modal gains."""

    density = float(molecular_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not isinstance(length_cutoff, (int, np.integer)) or length_cutoff < 1:
        raise ValueError("length_cutoff must be a positive integer")
    beta = float(beta)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    stacking_energy = float(stacking_energy)
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    excluded = float(excluded_volume_scale)
    if not np.isfinite(excluded) or excluded < 0.0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    degrees = np.asarray(angular_degrees, dtype=int)
    if (
        degrees.ndim != 1
        or len(degrees) == 0
        or np.any(degrees <= 0)
        or np.any(degrees % 2)
        or np.any(np.diff(degrees) <= 0)
    ):
        raise ValueError(
            "angular_degrees must be strictly increasing positive even integers"
        )

    lengths = np.arange(1, length_cutoff + 1, dtype=float)
    ratio = _finite_geometric_ratio(
        molecular_density=density,
        lengths=lengths,
        beta_stacking_energy=beta * stacking_energy,
    )
    aggregate_densities = (
        np.exp(-beta * stacking_energy) * ratio**lengths
    )
    actual_density = float(np.dot(lengths, aggregate_densities))
    aggregate_density = float(np.sum(aggregate_densities))
    eigenvalues = np.array(
        [onsager_legendre_eigenvalue(int(degree)) for degree in degrees],
        dtype=float,
    )
    susceptibility_densities = np.array(
        [
            np.dot(
                lengths * aggregate_densities,
                wlc_single_chain_susceptibility(
                    lengths=lengths,
                    angular_degree=int(degree),
                    persistence_length=persistence,
                ),
            )
            for degree in degrees
        ],
        dtype=float,
    )
    gains = -2.0 * excluded * eigenvalues * susceptibility_densities
    leading_index = int(np.argmax(gains))
    return Chapter5WLCBifurcationState(
        molecular_density=actual_density,
        length_cutoff=int(length_cutoff),
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded,
        persistence_length=persistence,
        lengths=lengths,
        aggregate_densities=aggregate_densities,
        aggregate_density=aggregate_density,
        geometric_ratio=ratio,
        lambda_effective=float(-np.log(ratio)),
        mean_length=actual_density / aggregate_density,
        molecular_density_residual=actual_density - density,
        angular_degrees=degrees,
        onsager_eigenvalues=eigenvalues,
        modal_susceptibility_densities=susceptibility_densities,
        modal_gains=gains,
        modal_residual_eigenvalues=1.0 - gains,
        leading_degree=int(degrees[leading_index]),
    )


def chapter5_wlc_infinite_susceptibility(
    geometric_ratio: float,
    angular_degree: int,
    persistence_length: float,
) -> float:
    """Return the exact molecular-weighted WLC response of a geometric tail."""

    ratio = float(geometric_ratio)
    if not np.isfinite(ratio) or not 0.0 < ratio < 1.0:
        raise ValueError("geometric_ratio must lie strictly between zero and one")
    if (
        not isinstance(angular_degree, (int, np.integer))
        or angular_degree <= 0
        or angular_degree % 2
    ):
        raise ValueError("angular_degree must be a positive even integer")
    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")

    extended = np.longdouble
    r = extended(ratio)
    rate = extended(angular_degree * (angular_degree + 1)) / (
        extended(2.0) * extended(persistence)
    )
    one_minus_decay = -np.expm1(-rate)
    one_minus_ratio_decay = -np.expm1(np.log(r) - rate)
    correction = (
        (extended(1.0) - r)
        * one_minus_decay
        / (rate * one_minus_ratio_decay)
    )
    susceptibility = extended(2.0) / rate * (extended(1.0) - correction)
    return float(susceptibility)


def _validate_spinodal_controls(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> tuple[float, float, float, float]:
    beta = float(beta)
    stacking_energy = float(stacking_energy)
    excluded = float(excluded_volume_scale)
    persistence = float(persistence_length)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(excluded) or excluded <= 0.0:
        raise ValueError("excluded_volume_scale must be finite and positive")
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    return beta, stacking_energy, excluded, persistence


def solve_chapter5_wlc_infinite_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5WLCSpinodal:
    """Solve the analytic infinite-support P2 instability equation."""

    beta, stacking_energy, excluded, persistence = _validate_spinodal_controls(
        beta,
        stacking_energy,
        excluded_volume_scale,
        persistence_length,
    )
    prefactor = float(np.exp(-beta * stacking_energy))
    kappa2 = float(onsager_legendre_eigenvalue(2))

    def evaluate(density: float) -> tuple[float, float, float, float]:
        reduced_density = density / prefactor
        mean_length = 0.5 * (
            1.0 + np.sqrt(1.0 + 4.0 * reduced_density)
        )
        ratio = 1.0 - 1.0 / mean_length
        susceptibility = chapter5_wlc_infinite_susceptibility(
            geometric_ratio=ratio,
            angular_degree=2,
            persistence_length=persistence,
        )
        gain = -2.0 * excluded * kappa2 * density * susceptibility
        return gain - 1.0, ratio, mean_length, susceptibility

    lower = np.finfo(float).eps
    upper = 1.0
    while evaluate(upper)[0] < 0.0:
        upper *= 2.0
        if not np.isfinite(upper):
            raise RuntimeError("could not bracket the infinite WLC spinodal")
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        if evaluate(midpoint)[0] > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    density = 0.5 * (lower + upper)
    residual, ratio, mean_length, susceptibility = evaluate(density)
    return Chapter5WLCSpinodal(
        molecular_density=float(density),
        geometric_ratio=float(ratio),
        mean_length=float(mean_length),
        effective_susceptibility=float(susceptibility),
        p2_gain=float(1.0 + residual),
        spinodal_residual=float(residual),
        persistence_length=persistence,
        length_cutoff=None,
    )


def solve_chapter5_wlc_finite_spinodal(
    length_cutoff: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5WLCSpinodal:
    """Solve the finite-cutoff P2 instability for convergence checks."""

    beta, stacking_energy, excluded, persistence = _validate_spinodal_controls(
        beta,
        stacking_energy,
        excluded_volume_scale,
        persistence_length,
    )
    if not isinstance(length_cutoff, (int, np.integer)) or length_cutoff < 1:
        raise ValueError("length_cutoff must be a positive integer")

    def evaluate(density: float) -> Chapter5WLCBifurcationState:
        return evaluate_chapter5_wlc_bifurcation(
            molecular_density=density,
            length_cutoff=int(length_cutoff),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded,
            persistence_length=persistence,
            angular_degrees=(2,),
        )

    lower = np.finfo(float).eps
    upper = 1.0
    while evaluate(upper).modal_gains[0] < 1.0:
        upper *= 2.0
        if not np.isfinite(upper):
            raise RuntimeError("could not bracket the finite WLC spinodal")
    for _ in range(120):
        midpoint = 0.5 * (lower + upper)
        if evaluate(midpoint).modal_gains[0] > 1.0:
            upper = midpoint
        else:
            lower = midpoint
    state = evaluate(0.5 * (lower + upper))
    susceptibility = (
        state.modal_susceptibility_densities[0] / state.molecular_density
    )
    gain = float(state.modal_gains[0])
    return Chapter5WLCSpinodal(
        molecular_density=state.molecular_density,
        geometric_ratio=state.geometric_ratio,
        mean_length=state.mean_length,
        effective_susceptibility=float(susceptibility),
        p2_gain=gain,
        spinodal_residual=gain - 1.0,
        persistence_length=persistence,
        length_cutoff=int(length_cutoff),
    )


def chapter5_wlc_rigid_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
) -> Chapter5WLCSpinodal:
    """Solve the exact infinite-support rigid-aggregate P2 condition."""

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    excluded = float(excluded_volume_scale)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(excluded) or excluded <= 0.0:
        raise ValueError("excluded_volume_scale must be finite and positive")
    prefactor = float(np.exp(-beta * stacking_energy))

    def residual(density: float) -> float:
        rigid_susceptibility = np.sqrt(1.0 + 4.0 * density / prefactor)
        return (
            excluded * np.pi * density * rigid_susceptibility / 16.0 - 1.0
        )

    lower = 0.0
    upper = 1.0
    while residual(upper) < 0.0:
        upper *= 2.0
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        if residual(midpoint) > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    density = 0.5 * (lower + upper)
    mean_length = 0.5 * (
        1.0 + np.sqrt(1.0 + 4.0 * density / prefactor)
    )
    ratio = 1.0 - 1.0 / mean_length
    susceptibility = 2.0 * mean_length - 1.0
    spinodal_residual = residual(density)
    return Chapter5WLCSpinodal(
        molecular_density=float(density),
        geometric_ratio=float(ratio),
        mean_length=float(mean_length),
        effective_susceptibility=float(susceptibility),
        p2_gain=float(1.0 + spinodal_residual),
        spinodal_residual=float(spinodal_residual),
        persistence_length=float(np.inf),
        length_cutoff=None,
    )


def chapter5_wlc_high_stiffness_spinodal(
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> float:
    """Return the P2 spinodal through first order in inverse persistence."""

    persistence = float(persistence_length)
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    rigid = chapter5_wlc_rigid_spinodal(
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
    )
    correction = (2.0 * rigid.mean_length - 1.0) / persistence
    return float(rigid.molecular_density * (1.0 + correction))


def chapter5_wlc_long_chain_spinodal_limit(
    excluded_volume_scale: float,
    persistence_length: float,
) -> float:
    """Return the long-geometric-chain flexible P2 spinodal limit."""

    excluded = float(excluded_volume_scale)
    persistence = float(persistence_length)
    if not np.isfinite(excluded) or excluded <= 0.0:
        raise ValueError("excluded_volume_scale must be finite and positive")
    if not np.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be finite and positive")
    return float(24.0 / (np.pi * excluded * persistence))
