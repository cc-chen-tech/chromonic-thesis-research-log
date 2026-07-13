"""Exact all-length fractionation laws for the annealed WLC binodal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import evaluate_chapter5_wlc_propagator
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfiniteCoexistenceRoot,
)


@dataclass(frozen=True)
class Chapter5WLCInfiniteFractionationLaw:
    """Length-resolved I-N preference from an exact-infinite coexistence root."""

    lengths: np.ndarray
    log_density_ratios: np.ndarray
    partition_log_density_ratios: np.ndarray
    orientation_log_partition_advantage: np.ndarray
    constant_field_density_penalty: np.ndarray
    physical_multiplier_mismatch: np.ndarray
    partition_reconstruction_errors: np.ndarray
    thermodynamic_reconstruction_errors: np.ndarray
    max_abs_partition_reconstruction_error: float
    max_abs_thermodynamic_reconstruction_error: float
    physical_multiplier_residual: float
    isotropic_mean_length: float
    nematic_mean_length: float
    mean_length_ratio: float
    isotropic_tail_exponent: float
    nematic_tail_exponent: float
    relative_tail_exponent: float
    dominant_projection_weight: float
    spectral_crossover_length: float
    last_depleted_length: int | None
    first_enriched_length: int | None
    single_sampled_crossover: bool
    tails_normalizable: bool


def _validate_lengths(lengths: np.ndarray) -> np.ndarray:
    values = np.asarray(lengths)
    if values.ndim != 1:
        raise ValueError("lengths must be one-dimensional")
    if values.size == 0:
        raise ValueError("lengths must be nonempty")
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("lengths must be integers")
    numeric = values.astype(float)
    if np.any(~np.isfinite(numeric)) or np.any(numeric != np.floor(numeric)):
        raise TypeError("lengths must be finite integers")
    integer = numeric.astype(int)
    if np.any(integer <= 0):
        raise ValueError("lengths must be positive")
    if np.any(np.diff(integer) <= 0):
        raise ValueError("lengths must be strictly increasing")
    return integer


def _spectral_log_partition(
    eigenvalues: np.ndarray,
    projection_weights: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray:
    positive = projection_weights > 0.0
    terms = (
        np.log(projection_weights[positive])[:, None]
        + np.outer(eigenvalues[positive], lengths)
    )
    maximum = np.max(terms, axis=0)
    return maximum + np.log(
        np.sum(np.exp(terms - maximum), axis=0)
    )


def evaluate_chapter5_wlc_infinite_fractionation(
    coexistence: Chapter5WLCInfiniteCoexistenceRoot,
    lengths: np.ndarray,
) -> Chapter5WLCInfiniteFractionationLaw:
    """Evaluate exact length-class ratios without a population cutoff."""

    if not coexistence.converged:
        raise ValueError("a converged infinite WLC coexistence root is required")
    if coexistence.transition_direction != "isotropic_to_nematic":
        raise ValueError("a physical isotropic-to-nematic crossing is required")
    integer_lengths = _validate_lengths(lengths)
    contour_lengths = integer_lengths.astype(float)
    result = coexistence.result
    isotropic = result.isotropic
    nematic = result.nematic.result
    state = nematic.state
    propagator = state.propagator
    weights = propagator.eigenvectors[0, :] ** 2

    log_partition = _spectral_log_partition(
        propagator.eigenvalues,
        weights,
        contour_lengths,
    )
    nematic_exponents = propagator.eigenvalues - nematic.lambda_effective
    log_nematic_without_stacking = _spectral_log_partition(
        nematic_exponents,
        weights,
        contour_lengths,
    )
    isotropic_log_ratio = float(np.log(isotropic.geometric_ratio))
    log_ratios = (
        log_nematic_without_stacking
        - contour_lengths * isotropic_log_ratio
    )

    finite_propagator = evaluate_chapter5_wlc_propagator(
        basis=state.basis,
        lengths=contour_lengths,
        field_coefficients=state.field_coefficients,
        persistence_length=propagator.persistence_length,
    )
    delta_lambda_effective = (
        nematic.lambda_effective - isotropic.lambda_effective
    )
    partition_ratios = (
        finite_propagator.log_partition_factors
        - contour_lengths * delta_lambda_effective
    )
    partition_errors = partition_ratios - log_ratios

    orientation_advantage = finite_propagator.log_partition_factors.copy()
    constant_penalty = -contour_lengths * (
        state.constant_field - isotropic.constant_field
    )
    physical_difference = nematic.physical_lambda - isotropic.physical_lambda
    multiplier_mismatch = -contour_lengths * physical_difference
    thermodynamic_ratios = (
        orientation_advantage + constant_penalty + multiplier_mismatch
    )
    thermodynamic_errors = thermodynamic_ratios - log_ratios

    tail_i = isotropic_log_ratio
    tail_n = float(np.max(nematic_exponents))
    relative_tail = float(tail_n - tail_i)
    dominant = float(np.max(propagator.eigenvalues))
    scale = max(1.0, abs(dominant))
    dominant_mask = np.abs(propagator.eigenvalues - dominant) <= 1e-12 * scale
    dominant_weight = float(np.sum(weights[dominant_mask]))
    spectral_crossover = float("nan")
    if dominant_weight > 0.0 and relative_tail > 0.0:
        spectral_crossover = float(-np.log(dominant_weight) / relative_tail)

    sign_scale = max(1.0, float(np.max(np.abs(log_ratios))))
    sign_tolerance = 1e-12 * sign_scale
    depleted_mask = log_ratios < -sign_tolerance
    enriched_mask = log_ratios > sign_tolerance
    depleted = integer_lengths[depleted_mask]
    enriched = integer_lengths[enriched_mask]
    first_enriched_index = (
        int(np.flatnonzero(enriched_mask)[0]) if np.any(enriched_mask) else None
    )
    single_crossover = bool(
        first_enriched_index is not None
        and np.all(log_ratios[:first_enriched_index] <= sign_tolerance)
        and np.all(log_ratios[first_enriched_index:] > sign_tolerance)
    )
    return Chapter5WLCInfiniteFractionationLaw(
        lengths=integer_lengths.copy(),
        log_density_ratios=log_ratios,
        partition_log_density_ratios=partition_ratios,
        orientation_log_partition_advantage=orientation_advantage,
        constant_field_density_penalty=constant_penalty,
        physical_multiplier_mismatch=multiplier_mismatch,
        partition_reconstruction_errors=partition_errors,
        thermodynamic_reconstruction_errors=thermodynamic_errors,
        max_abs_partition_reconstruction_error=float(
            np.max(np.abs(partition_errors))
        ),
        max_abs_thermodynamic_reconstruction_error=float(
            np.max(np.abs(thermodynamic_errors))
        ),
        physical_multiplier_residual=float(abs(physical_difference)),
        isotropic_mean_length=isotropic.mean_length,
        nematic_mean_length=state.mean_length,
        mean_length_ratio=float(state.mean_length / isotropic.mean_length),
        isotropic_tail_exponent=tail_i,
        nematic_tail_exponent=tail_n,
        relative_tail_exponent=relative_tail,
        dominant_projection_weight=dominant_weight,
        spectral_crossover_length=spectral_crossover,
        last_depleted_length=(int(depleted[-1]) if len(depleted) else None),
        first_enriched_length=(int(enriched[0]) if len(enriched) else None),
        single_sampled_crossover=single_crossover,
        tails_normalizable=bool(tail_i < 0.0 and tail_n < 0.0),
    )
