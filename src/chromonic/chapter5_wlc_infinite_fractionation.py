"""Exact all-length fractionation laws for the annealed WLC binodal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import evaluate_chapter5_wlc_propagator
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfiniteCoexistenceRoot,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    Chapter5WLCInfiniteRigidRefinement,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)
from chromonic.chapter5_wlc_rigid_fractionation import (
    evaluate_chapter5_wlc_rigid_fractionation_scaling,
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


@dataclass(frozen=True)
class Chapter5WLCInfiniteRigidFractionationPowers:
    """One persistence window of exact-infinite fractionation diagnostics."""

    left_persistence_length: float
    right_persistence_length: float
    left_law: Chapter5WLCInfiniteFractionationLaw
    right_law: Chapter5WLCInfiniteFractionationLaw
    mean_length_ratio_power: float
    mean_length_ratio_power_error: float
    relative_tail_limit: float
    left_relative_tail_error: float
    right_relative_tail_error: float
    left_predicted_mean_length_ratio: float
    right_predicted_mean_length_ratio: float
    left_predicted_crossover_length: float
    right_predicted_crossover_length: float
    left_sampled_crossover_to_mean: float
    right_sampled_crossover_to_mean: float
    left_spectral_crossover_to_mean: float
    right_spectral_crossover_to_mean: float
    left_fractionation_modal_error: float
    right_fractionation_modal_error: float
    fractionation_modal_tolerance: float
    fractionation_modal_converged: bool
    exponent_bound_satisfied: bool
    prefactors_converged: bool
    status: str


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
    if integer[0] != 1:
        raise ValueError("contiguous crossover lengths must start at one")
    if not np.array_equal(integer, np.arange(1, integer[-1] + 1)):
        raise ValueError("crossover lengths must be contiguous")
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
        np.any(depleted_mask)
        and first_enriched_index is not None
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


def _relative_change(left: float, right: float) -> float:
    return abs(right - left) / max(1e-12, abs(left), abs(right))


def evaluate_chapter5_wlc_infinite_fractionation_modal_error(
    refinement: Chapter5WLCInfiniteRigidRefinement,
    persistence_length: float,
    lengths: np.ndarray,
) -> float:
    """Return the paired angular-cutoff error of fractionation observables."""

    selected = sorted(
        (
            point
            for point in refinement.points
            if point.persistence_length == float(persistence_length)
        ),
        key=lambda point: point.maximum_degree,
    )
    if len(selected) != 2:
        raise ValueError("persistence endpoint must contain one modal pair")
    left = evaluate_chapter5_wlc_infinite_fractionation(
        selected[0].root,
        lengths,
    )
    right = evaluate_chapter5_wlc_infinite_fractionation(
        selected[1].root,
        lengths,
    )
    normalized_log_ratio_error = float(
        np.max(
            np.abs(right.log_density_ratios - left.log_density_ratios)
            / np.maximum.reduce(
                (
                    np.ones_like(left.log_density_ratios),
                    np.abs(left.log_density_ratios),
                    np.abs(right.log_density_ratios),
                )
            )
        )
    )
    errors = (
        _relative_change(left.mean_length_ratio, right.mean_length_ratio),
        _relative_change(
            left.relative_tail_exponent,
            right.relative_tail_exponent,
        ),
        _relative_change(
            left.dominant_projection_weight,
            right.dominant_projection_weight,
        ),
        _relative_change(
            left.spectral_crossover_length,
            right.spectral_crossover_length,
        ),
        normalized_log_ratio_error,
    )
    return float(max(errors))


def _final_rigid_point(
    refinement: Chapter5WLCInfiniteRigidRefinement,
    persistence_length: float,
):
    selected = [
        point
        for point in refinement.points
        if point.persistence_length == persistence_length
    ]
    if not selected:
        raise ValueError("requested persistence length is absent from refinement")
    return max(selected, key=lambda point: point.maximum_degree)


def evaluate_chapter5_wlc_infinite_rigid_fractionation_powers(
    refinement: Chapter5WLCInfiniteRigidRefinement,
    left_persistence_length: float,
    right_persistence_length: float,
    lengths: np.ndarray,
) -> Chapter5WLCInfiniteRigidFractionationPowers:
    """Compare exact fractionation with the parameter-free rigid asymptote."""

    if not refinement.finite_roots_converged:
        raise ValueError("converged exact-infinite roots are required")
    if not refinement.tails_normalizable:
        raise ValueError("normalizable exact-infinite tails are required")
    if not refinement.physical_crossings:
        raise ValueError("physical isotropic-to-nematic crossings are required")
    if not refinement.modal_cutoff_converged:
        raise ValueError("a converged angular modal cutoff is required")
    left_persistence = float(left_persistence_length)
    right_persistence = float(right_persistence_length)
    if not 0.0 < left_persistence < right_persistence:
        raise ValueError("persistence window endpoints must be increasing")
    left_point = _final_rigid_point(refinement, left_persistence)
    right_point = _final_rigid_point(refinement, right_persistence)
    left_law = evaluate_chapter5_wlc_infinite_fractionation(
        left_point.root,
        lengths,
    )
    right_law = evaluate_chapter5_wlc_infinite_fractionation(
        right_point.root,
        lengths,
    )
    if not (
        left_law.single_sampled_crossover
        and right_law.single_sampled_crossover
    ):
        raise ValueError("both endpoints require a unique sampled crossover")

    logarithmic_width = float(np.log(right_persistence / left_persistence))
    mean_power = float(
        np.log(right_law.mean_length_ratio / left_law.mean_length_ratio)
        / logarithmic_width
    )
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(
        beta=refinement.beta,
        stacking_energy=refinement.stacking_energy,
        excluded_volume_scale=refinement.excluded_volume_scale,
    )
    left_prediction = evaluate_chapter5_wlc_rigid_fractionation_scaling(
        asymptote,
        left_persistence,
    )
    right_prediction = evaluate_chapter5_wlc_rigid_fractionation_scaling(
        asymptote,
        right_persistence,
    )
    relative_limit = left_prediction.relative_tail_limit
    left_tail_error = abs(left_law.relative_tail_exponent - relative_limit)
    right_tail_error = abs(right_law.relative_tail_exponent - relative_limit)
    left_sampled_to_mean = float(
        left_law.first_enriched_length / left_law.nematic_mean_length
    )
    right_sampled_to_mean = float(
        right_law.first_enriched_length / right_law.nematic_mean_length
    )
    left_spectral_to_mean = float(
        left_law.spectral_crossover_length / left_law.nematic_mean_length
    )
    right_spectral_to_mean = float(
        right_law.spectral_crossover_length / right_law.nematic_mean_length
    )
    exponent_error = abs(mean_power - 0.5)
    exponent_bound = exponent_error < 0.06
    left_modal_error = evaluate_chapter5_wlc_infinite_fractionation_modal_error(
        refinement,
        left_persistence,
        lengths,
    )
    right_modal_error = evaluate_chapter5_wlc_infinite_fractionation_modal_error(
        refinement,
        right_persistence,
        lengths,
    )
    fractionation_modal_converged = bool(
        left_modal_error < refinement.modal_tolerance
        and right_modal_error < refinement.modal_tolerance
    )

    left_prefactor_errors = np.array(
        [
            abs(
                left_law.mean_length_ratio
                / left_prediction.mean_length_ratio
                - 1.0
            ),
            abs(
                left_law.spectral_crossover_length
                / left_prediction.finite_gap_crossover_length
                - 1.0
            ),
        ]
    )
    right_prefactor_errors = np.array(
        [
            abs(
                right_law.mean_length_ratio
                / right_prediction.mean_length_ratio
                - 1.0
            ),
            abs(
                right_law.spectral_crossover_length
                / right_prediction.finite_gap_crossover_length
                - 1.0
            ),
        ]
    )
    prefactors_converged = bool(
        np.all(right_prefactor_errors < 0.1)
        and np.all(right_prefactor_errors < left_prefactor_errors)
    )
    status = (
        "wlc_infinite_fractionation_exponent_converged"
        if exponent_bound and fractionation_modal_converged
        else "wlc_infinite_fractionation_preasymptotic"
    )
    return Chapter5WLCInfiniteRigidFractionationPowers(
        left_persistence_length=left_persistence,
        right_persistence_length=right_persistence,
        left_law=left_law,
        right_law=right_law,
        mean_length_ratio_power=mean_power,
        mean_length_ratio_power_error=exponent_error,
        relative_tail_limit=relative_limit,
        left_relative_tail_error=left_tail_error,
        right_relative_tail_error=right_tail_error,
        left_predicted_mean_length_ratio=left_prediction.mean_length_ratio,
        right_predicted_mean_length_ratio=right_prediction.mean_length_ratio,
        left_predicted_crossover_length=(
            left_prediction.finite_gap_crossover_length
        ),
        right_predicted_crossover_length=(
            right_prediction.finite_gap_crossover_length
        ),
        left_sampled_crossover_to_mean=left_sampled_to_mean,
        right_sampled_crossover_to_mean=right_sampled_to_mean,
        left_spectral_crossover_to_mean=left_spectral_to_mean,
        right_spectral_crossover_to_mean=right_spectral_to_mean,
        left_fractionation_modal_error=left_modal_error,
        right_fractionation_modal_error=right_modal_error,
        fractionation_modal_tolerance=refinement.modal_tolerance,
        fractionation_modal_converged=fractionation_modal_converged,
        exponent_bound_satisfied=exponent_bound,
        prefactors_converged=prefactors_converged,
        status=status,
    )
