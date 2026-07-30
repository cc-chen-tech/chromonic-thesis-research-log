"""Finite-amplitude length-fractionation laws for the annealed WLC model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc import (
    Chapter5WLCCoexistenceRoot,
    evaluate_chapter5_wlc_phase_residual,
)
from chromonic.chapter5_wlc_reduced_free_energy import (
    Chapter5WLCConstrainedState,
)


@dataclass(frozen=True)
class Chapter5WLCFractionationTangent:
    """Implicit fixed-density tangent of the annealed length distribution."""

    amplitude: float
    stable_variable_derivatives: np.ndarray
    field_derivatives: np.ndarray
    lambda_effective_derivative: float
    length_field_responses: np.ndarray
    log_population_derivatives: np.ndarray
    strengthening_log_population_derivatives: np.ndarray
    response_per_monomer: np.ndarray
    differentiated_residual_norm: float
    mass_derivative_residual: float
    mass_identity_lambda_derivative: float
    mean_log_length_derivative: float
    covariance_mean_log_length_derivative: float
    response_per_monomer_monotone: bool
    last_depleted_length: float | None
    first_enriched_length: float | None


@dataclass(frozen=True)
class Chapter5WLCCoexistenceFractionationLaw:
    """Exact finite-cutoff I-N population-ratio and spectral decomposition."""

    lengths: np.ndarray
    isotropic_aggregate_densities: np.ndarray
    nematic_aggregate_densities: np.ndarray
    log_density_ratios: np.ndarray
    orientation_log_partition_advantage: np.ndarray
    constant_field_density_penalty: np.ndarray
    physical_multiplier_mismatch: np.ndarray
    reconstruction_errors: np.ndarray
    max_abs_reconstruction_error: float
    physical_multiplier_residual: float
    isotropic_mean_length: float
    nematic_mean_length: float
    mean_length_ratio: float
    last_depleted_length: float | None
    first_enriched_length: float | None
    isotropic_tail_exponent: float
    nematic_tail_exponent: float
    relative_tail_exponent: float
    tails_normalizable: bool


def evaluate_chapter5_wlc_fractionation_tangent(
    constrained: Chapter5WLCConstrainedState,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    finite_difference_step: float = 1e-5,
    maier_saupe_strength: float = 0.0,
) -> Chapter5WLCFractionationTangent:
    """Differentiate the stable-mode saddle and annealed mass action."""

    if not constrained.converged:
        raise ValueError("a converged constrained WLC state is required")
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    state = constrained.phase.state
    basis = state.basis
    lengths = state.propagator.lengths
    density = state.molecular_density
    persistence_length = state.propagator.persistence_length
    amplitude = constrained.amplitude
    base_vector = np.concatenate(
        [state.field_coefficients[1:], [constrained.phase.lambda_effective]]
    )

    def stable_residual(value: float, vector: np.ndarray) -> np.ndarray:
        phase = evaluate_chapter5_wlc_phase_residual(
            basis=basis,
            lengths=lengths,
            molecular_density=density,
            field_coefficients=np.concatenate([[value], vector[:-1]]),
            lambda_effective=float(vector[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            persistence_length=persistence_length,
            maier_saupe_strength=maier_saupe_strength,
        )
        return np.concatenate(
            [phase.field_residuals[1:], [phase.relative_mass_residual]]
        )

    base_residual = stable_residual(amplitude, base_vector)
    jacobian = np.empty((base_residual.size, base_vector.size), dtype=float)
    for index in range(base_vector.size):
        step = finite_difference_step * max(1.0, abs(base_vector[index]))
        plus = base_vector.copy()
        minus = base_vector.copy()
        plus[index] += step
        minus[index] -= step
        jacobian[:, index] = (
            stable_residual(amplitude, plus)
            - stable_residual(amplitude, minus)
        ) / (2.0 * step)
    amplitude_step = finite_difference_step * max(1.0, abs(amplitude))
    amplitude_derivative = (
        stable_residual(amplitude + amplitude_step, base_vector)
        - stable_residual(amplitude - amplitude_step, base_vector)
    ) / (2.0 * amplitude_step)
    variable_derivatives = np.linalg.lstsq(
        jacobian,
        -amplitude_derivative,
        rcond=None,
    )[0]
    differentiated_residual = jacobian @ variable_derivatives + amplitude_derivative

    field_derivatives = np.concatenate([[1.0], variable_derivatives[:-1]])
    lambda_derivative = float(variable_derivatives[-1])
    length_field_responses = (
        state.segment_odf_coefficients[:, 1:] @ field_derivatives
    )
    log_population_derivatives = -lengths * (
        lambda_derivative + length_field_responses
    )
    densities = state.aggregate_densities
    aggregate_density = state.aggregate_density
    second_moment = float(np.dot(lengths**2, densities))
    mass_identity_lambda = float(
        -np.dot(lengths**2 * densities, length_field_responses)
        / second_moment
    )
    mass_derivative = float(
        np.dot(lengths * densities, log_population_derivatives) / density
    )
    mean_log_derivative = float(
        -np.dot(densities, log_population_derivatives) / aggregate_density
    )
    molecular_average = float(
        np.dot(lengths * densities, length_field_responses) / density
    )
    length_biased_average = float(
        np.dot(lengths**2 * densities, length_field_responses)
        / second_moment
    )
    covariance_mean_derivative = float(
        state.mean_length * (molecular_average - length_biased_average)
    )
    response_per_monomer = log_population_derivatives / lengths
    strengthening_derivatives = -log_population_derivatives
    scale = max(1.0, float(np.max(np.abs(strengthening_derivatives))))
    sign_tolerance = 1e-10 * scale
    depleted = lengths[strengthening_derivatives < -sign_tolerance]
    enriched = lengths[strengthening_derivatives > sign_tolerance]
    return Chapter5WLCFractionationTangent(
        amplitude=float(amplitude),
        stable_variable_derivatives=variable_derivatives,
        field_derivatives=field_derivatives,
        lambda_effective_derivative=lambda_derivative,
        length_field_responses=length_field_responses,
        log_population_derivatives=log_population_derivatives,
        strengthening_log_population_derivatives=strengthening_derivatives,
        response_per_monomer=response_per_monomer,
        differentiated_residual_norm=float(
            np.max(np.abs(differentiated_residual))
        ),
        mass_derivative_residual=mass_derivative,
        mass_identity_lambda_derivative=mass_identity_lambda,
        mean_log_length_derivative=mean_log_derivative,
        covariance_mean_log_length_derivative=covariance_mean_derivative,
        response_per_monomer_monotone=bool(
            np.all(np.diff(response_per_monomer) < 0.0)
            or np.all(np.diff(response_per_monomer) > 0.0)
        ),
        last_depleted_length=(float(depleted[-1]) if len(depleted) else None),
        first_enriched_length=(float(enriched[0]) if len(enriched) else None),
    )


def evaluate_chapter5_wlc_coexistence_fractionation(
    coexistence: Chapter5WLCCoexistenceRoot,
) -> Chapter5WLCCoexistenceFractionationLaw:
    """Factor the exact annealed I-N length-density ratio and tail slopes."""

    if not coexistence.converged:
        raise ValueError("a converged WLC coexistence root is required")
    result = coexistence.result
    isotropic = result.isotropic
    nematic = result.nematic.result
    lengths = nematic.state.propagator.lengths
    isotropic_densities = isotropic.functional.aggregate_densities
    nematic_densities = nematic.state.aggregate_densities
    if isotropic_densities.shape != lengths.shape:
        raise ValueError("isotropic and nematic length supports must match")

    log_ratios = np.log(nematic_densities / isotropic_densities)
    orientation_advantage = (
        nematic.state.propagator.log_partition_factors.copy()
    )
    isotropic_lambda_effective = float(-np.log(isotropic.geometric_ratio))
    isotropic_constant_field = float(
        isotropic_lambda_effective - isotropic.beta_lambda_1
    )
    constant_penalty = -(
        nematic.state.constant_field - isotropic_constant_field
    ) * lengths
    physical_residual = float(
        nematic.physical_lambda - isotropic.beta_lambda_1
    )
    multiplier_mismatch = -physical_residual * lengths
    reconstructed = (
        orientation_advantage + constant_penalty + multiplier_mismatch
    )
    reconstruction_errors = reconstructed - log_ratios

    sign_tolerance = 1e-10 * max(
        1.0,
        float(np.max(np.abs(log_ratios))),
    )
    depleted = lengths[log_ratios < -sign_tolerance]
    enriched = lengths[log_ratios > sign_tolerance]
    isotropic_mean = float(
        isotropic.functional.molecular_density
        / isotropic.functional.aggregate_density
    )
    nematic_mean = nematic.state.mean_length
    isotropic_tail = float(-isotropic_lambda_effective)
    nematic_tail = float(
        nematic.state.propagator.dominant_eigenvalue
        - nematic.lambda_effective
    )
    relative_tail = float(nematic_tail - isotropic_tail)
    return Chapter5WLCCoexistenceFractionationLaw(
        lengths=lengths.copy(),
        isotropic_aggregate_densities=isotropic_densities.copy(),
        nematic_aggregate_densities=nematic_densities.copy(),
        log_density_ratios=log_ratios,
        orientation_log_partition_advantage=orientation_advantage,
        constant_field_density_penalty=constant_penalty,
        physical_multiplier_mismatch=multiplier_mismatch,
        reconstruction_errors=reconstruction_errors,
        max_abs_reconstruction_error=float(
            np.max(np.abs(reconstruction_errors))
        ),
        physical_multiplier_residual=abs(physical_residual),
        isotropic_mean_length=isotropic_mean,
        nematic_mean_length=nematic_mean,
        mean_length_ratio=float(nematic_mean / isotropic_mean),
        last_depleted_length=(float(depleted[-1]) if len(depleted) else None),
        first_enriched_length=(float(enriched[0]) if len(enriched) else None),
        isotropic_tail_exponent=isotropic_tail,
        nematic_tail_exponent=nematic_tail,
        relative_tail_exponent=relative_tail,
        tails_normalizable=bool(isotropic_tail < 0.0 and nematic_tail < 0.0),
    )
