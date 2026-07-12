"""Weak-order length-fractionation laws for the annealed Chapter 5 WLC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc_bifurcation import (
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
