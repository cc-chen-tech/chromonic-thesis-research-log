"""Weak-order length-fractionation laws for the annealed Chapter 5 WLC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCBasis,
    evaluate_chapter5_wlc_propagator,
)
from chromonic.chapter5_wlc_bifurcation import (
    chapter5_wlc_infinite_susceptibility,
    wlc_single_chain_susceptibility,
)


@dataclass(frozen=True)
class Chapter5WLCFractionationState:
    """Quadratic fixed-mass population and mean-length response."""

    lengths: np.ndarray
    aggregate_densities: np.ndarray
    angular_degree: int
    persistence_length: float
    molecular_density: float
    aggregate_density: float
    mean_length: float
    single_chain_susceptibilities: np.ndarray
    log_partition_coefficients: np.ndarray
    effective_susceptibility: float
    lambda_shift_coefficient: float
    population_log_shift_coefficients: np.ndarray
    molecular_mass_shift_residual: float
    last_depleted_length: float | None
    first_enriched_length: float | None
    mean_length_field_coefficient: float
    mean_length_order_coefficient: float


@dataclass(frozen=True)
class Chapter5WLCInfiniteFractionationState:
    """Closed geometric-tail weak-order fractionation coefficients."""

    geometric_ratio: float
    mean_length: float
    angular_degree: int
    persistence_length: float
    effective_susceptibility: float
    mean_length_field_coefficient: float
    mean_length_order_coefficient: float


@dataclass(frozen=True)
class Chapter5WLCImposedFieldMassState:
    """Exact WLC mass-action state in an externally imposed angular field."""

    molecular_density: float
    aggregate_density: float
    mean_length: float
    lambda_effective: float
    aggregate_densities: np.ndarray
    molecular_density_residual: float


def wlc_quadratic_log_partition_coefficient(
    lengths: np.ndarray,
    angular_degree: int,
    persistence_length: float,
) -> np.ndarray:
    """Return the coefficient of ``w_L**2`` in ``log Qbar_l``."""

    contours = np.asarray(lengths, dtype=float)
    susceptibility = wlc_single_chain_susceptibility(
        lengths=contours,
        angular_degree=angular_degree,
        persistence_length=persistence_length,
    )
    return 0.5 * contours * susceptibility


def evaluate_chapter5_wlc_finite_fractionation(
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    angular_degree: int,
    persistence_length: float,
) -> Chapter5WLCFractionationState:
    """Eliminate the quadratic multiplier shift at fixed molecular mass."""

    contours = np.asarray(lengths, dtype=float)
    densities = np.asarray(aggregate_densities, dtype=float)
    if contours.ndim != 1 or len(contours) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if densities.shape != contours.shape:
        raise ValueError("aggregate_densities must match lengths")
    if np.any(~np.isfinite(contours)) or np.any(contours <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(np.diff(contours) <= 0.0):
        raise ValueError("lengths must be strictly increasing")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("aggregate_densities must be finite and positive")

    susceptibilities = wlc_single_chain_susceptibility(
        lengths=contours,
        angular_degree=angular_degree,
        persistence_length=persistence_length,
    )
    partition_coefficients = 0.5 * contours * susceptibilities
    aggregate_density = float(np.sum(densities))
    molecular_density = float(np.dot(contours, densities))
    second_length_moment = float(np.dot(contours**2, densities))
    lambda_shift = float(
        np.dot(contours * densities, partition_coefficients)
        / second_length_moment
    )
    population_shifts = partition_coefficients - lambda_shift * contours
    mass_shift = float(np.dot(contours * densities, population_shifts))
    effective_susceptibility = float(
        np.dot(contours * densities, susceptibilities) / molecular_density
    )
    mean_length_field = float(
        lambda_shift * molecular_density / aggregate_density
        - np.dot(densities, partition_coefficients) / aggregate_density
    )
    numerical_scale = max(
        1.0,
        abs(lambda_shift * molecular_density / aggregate_density),
        abs(np.dot(densities, partition_coefficients) / aggregate_density),
    )
    if abs(mean_length_field) < 1e-14 * numerical_scale:
        mean_length_field = 0.0
    mean_length_order = float(
        5.0 * mean_length_field / effective_susceptibility**2
    )

    sign_tolerance = 1e-12 * max(1.0, float(np.max(np.abs(population_shifts))))
    depleted = contours[population_shifts < -sign_tolerance]
    enriched = contours[population_shifts > sign_tolerance]
    last_depleted = float(depleted[-1]) if len(depleted) else None
    first_enriched = float(enriched[0]) if len(enriched) else None
    return Chapter5WLCFractionationState(
        lengths=contours.copy(),
        aggregate_densities=densities.copy(),
        angular_degree=int(angular_degree),
        persistence_length=float(persistence_length),
        molecular_density=molecular_density,
        aggregate_density=aggregate_density,
        mean_length=molecular_density / aggregate_density,
        single_chain_susceptibilities=susceptibilities,
        log_partition_coefficients=partition_coefficients,
        effective_susceptibility=effective_susceptibility,
        lambda_shift_coefficient=lambda_shift,
        population_log_shift_coefficients=population_shifts,
        molecular_mass_shift_residual=mass_shift,
        last_depleted_length=last_depleted,
        first_enriched_length=first_enriched,
        mean_length_field_coefficient=mean_length_field,
        mean_length_order_coefficient=mean_length_order,
    )


def chapter5_wlc_rigid_fractionation_coefficient(
    mean_length: float,
) -> Chapter5WLCInfiniteFractionationState:
    """Return the exact rigid weak-order coefficients for a geometric tail."""

    mean = float(mean_length)
    if not np.isfinite(mean) or mean <= 1.0:
        raise ValueError("mean_length must be finite and greater than one")
    susceptibility = 2.0 * mean - 1.0
    field_coefficient = mean**2 * (mean - 1.0) / susceptibility
    order_coefficient = 5.0 * field_coefficient / susceptibility**2
    return Chapter5WLCInfiniteFractionationState(
        geometric_ratio=float(1.0 - 1.0 / mean),
        mean_length=mean,
        angular_degree=2,
        persistence_length=float(np.inf),
        effective_susceptibility=float(susceptibility),
        mean_length_field_coefficient=float(field_coefficient),
        mean_length_order_coefficient=float(order_coefficient),
    )


def evaluate_chapter5_wlc_infinite_fractionation(
    geometric_ratio: float,
    angular_degree: int,
    persistence_length: float,
) -> Chapter5WLCInfiniteFractionationState:
    """Evaluate the exact infinite-geometric weak-order coefficients."""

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

    mean_length = 1.0 / (1.0 - ratio)
    relaxation_rate = (
        float(angular_degree * (angular_degree + 1))
        / (2.0 * persistence)
    )
    susceptibility = chapter5_wlc_infinite_susceptibility(
        geometric_ratio=ratio,
        angular_degree=int(angular_degree),
        persistence_length=persistence,
    )
    if relaxation_rate / (1.0 - ratio) < 1e-5:
        rigid = chapter5_wlc_rigid_fractionation_coefficient(mean_length)
        field_coefficient = rigid.mean_length_field_coefficient
    else:
        extended = np.longdouble
        r = extended(ratio)
        a = extended(relaxation_rate)
        decay = np.exp(-a)
        denominator = extended(1.0) - r * decay
        first = extended(1.0) - decay * (extended(1.0) - r) / denominator
        second = (
            extended(1.0)
            / (extended(1.0) + r)
            * (
                extended(1.0)
                - decay
                * (extended(1.0) - r) ** 2
                / denominator**2
            )
        )
        field_coefficient = float((first - second) / a**2)
    order_coefficient = float(
        5.0 * field_coefficient / susceptibility**2
    )
    return Chapter5WLCInfiniteFractionationState(
        geometric_ratio=ratio,
        mean_length=float(mean_length),
        angular_degree=int(angular_degree),
        persistence_length=persistence,
        effective_susceptibility=float(susceptibility),
        mean_length_field_coefficient=float(field_coefficient),
        mean_length_order_coefficient=order_coefficient,
    )


def solve_chapter5_wlc_imposed_field_mass(
    basis: Chapter5WLCBasis,
    lengths: np.ndarray,
    molecular_density: float,
    field_coefficients: np.ndarray,
    beta: float,
    stacking_energy: float,
    persistence_length: float,
) -> Chapter5WLCImposedFieldMassState:
    """Solve only the annealed mass constraint in a prescribed WLC field."""

    contours = np.asarray(lengths, dtype=float)
    density = float(molecular_density)
    beta = float(beta)
    stacking_energy = float(stacking_energy)
    if contours.ndim != 1 or len(contours) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(contours)) or np.any(contours <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(np.diff(contours) <= 0.0):
        raise ValueError("lengths must be strictly increasing")
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")

    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=contours,
        field_coefficients=np.asarray(field_coefficients, dtype=float),
        persistence_length=persistence_length,
    )
    base_logs = -beta * stacking_energy + propagator.log_partition_factors

    def mass(lambda_effective: float) -> float:
        logs = base_logs - lambda_effective * contours
        if float(np.max(logs)) > 700.0:
            return np.inf
        return float(np.dot(contours, np.exp(logs)))

    lower = -1.0
    while mass(lower) < density:
        lower *= 2.0
    upper = 1.0
    while mass(upper) > density:
        upper *= 2.0
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        if mass(midpoint) > density:
            lower = midpoint
        else:
            upper = midpoint
    lambda_effective = 0.5 * (lower + upper)
    aggregate_densities = np.exp(
        base_logs - lambda_effective * contours
    )
    actual_density = float(np.dot(contours, aggregate_densities))
    aggregate_density = float(np.sum(aggregate_densities))
    return Chapter5WLCImposedFieldMassState(
        molecular_density=actual_density,
        aggregate_density=aggregate_density,
        mean_length=actual_density / aggregate_density,
        lambda_effective=float(lambda_effective),
        aggregate_densities=aggregate_densities,
        molecular_density_residual=actual_density - density,
    )
