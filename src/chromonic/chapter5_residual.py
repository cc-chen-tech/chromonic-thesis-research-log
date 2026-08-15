"""Finite-dimensional residuals for the Chapter 5 Onsager closure."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import numpy as np

from chromonic.aggregate_corrections import (
    AffineLengthProjection,
    affine_length_projection,
)
from chromonic.crowding import (
    PositiveNematicPenaltyFit,
    ScreenedNematicPenaltyFit,
    fit_linear_nematic_penalty_to_linear_shift,
    fit_screened_nematic_penalty_to_linear_shift,
    fit_surface_nematic_penalty_to_linear_shift,
)
from chromonic.finite_density import (
    packing_fraction_for_parsons_lee_excess_scale,
    parsons_lee_quadratic_log_factors,
    parsons_lee_scale,
    parsons_lee_scale_derivative,
)
from chromonic.odf import (
    AngularGrid,
    integrate,
    legendre_p2,
    onsager_kernel_matrix,
    onsager_legendre_eigenvalue,
)
from chromonic.phase import LengthResidualProjection, project_length_residual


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
class Chapter5SinglePhaseResidualVariantComparison:
    """Definition-consistent versus literal printed Chapter 5 field residual."""

    d_rho: float
    beta_lambda_1: float
    definition: Chapter5SinglePhaseResidual
    printed: Chapter5SinglePhaseResidual
    max_definition_field_residual: float
    max_printed_field_residual: float
    max_field_update_difference: float
    scalar_residual_difference: float


@dataclass(frozen=True)
class Chapter5P2ResidualLinearizationDiagnostic:
    """P2 linearization bridge for the Chapter 5 definition residual."""

    beta: float
    stacking_energy: float
    d_rho: float
    lmax: int
    beta_lambda_1: float
    isotropic_field: float
    second_length_moment: float
    kernel_p2_eigenvalue: float
    analytic_update_gain: float
    residual_jacobian_p2_coefficient: float
    finite_difference_update_gain: float
    finite_difference_residual_coefficient: float
    finite_difference_gain_error: float
    epsilon: float

    @property
    def is_p2_unstable(self) -> bool:
        return self.analytic_update_gain > 1.0


@dataclass(frozen=True)
class Chapter5NearCriticalModalBranchDiagnostic:
    """Nonlinear modal roots emerging from the Chapter 5 P2 threshold."""

    critical_d_rho: float
    reduced_distances: Tuple[float, ...]
    d_rho_values: Tuple[float, ...]
    roots: Tuple[Chapter5ModalRootResult, ...]
    p2_coefficients: np.ndarray
    beta_lambda_1_values: np.ndarray
    max_abs_residuals: np.ndarray
    p2_linear_slope: float
    p2_linear_fit: np.ndarray
    max_relative_linear_fit_error: float
    max_abs_residual: float
    converged: bool


@dataclass(frozen=True)
class Chapter5LandauAmplitudeDiagnostic:
    """Near-critical Landau amplitude reduction of the Chapter 5 P2 branch."""

    branch: Chapter5NearCriticalModalBranchDiagnostic
    critical_d_rho: float
    reduced_distances: Tuple[float, ...]
    p2_amplitudes: np.ndarray
    amplitude_fit_coefficients: np.ndarray
    amplitude_fit_values: np.ndarray
    max_relative_amplitude_fit_error: float
    landau_residual_coefficients: np.ndarray
    landau_equation_residuals: np.ndarray
    landau_predicted_amplitudes: np.ndarray
    max_relative_landau_prediction_error: float
    transition_indicator: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauDerivativeTensorDiagnostic:
    """Derivative-tensor Landau reduction at the Chapter 5 P2 threshold."""

    diagnostic_kind: str
    degrees: Tuple[int, ...]
    critical_d_rho: float
    beta: float
    stacking_energy: float
    lmax: int
    finite_difference_step: float
    epsilon_difference_step: float
    critical_mode_degree: int
    critical_mode_index: int
    critical_jacobian_coefficient: float
    adjoint_critical_covector: np.ndarray
    adjoint_left_null_residual_norm: float
    adjoint_projection_correction: float
    stable_indices: Tuple[int, ...]
    stable_block_condition_number: float
    second_derivative_critical_coefficient: float
    slaved_second_order_vector: np.ndarray
    slaved_mixed_epsilon_vector: np.ndarray
    mixed_epsilon_slaving_residual_norm: float
    third_derivative_critical_coefficient: float
    adjoint_third_derivative_coefficient: float
    cubic_projection_amplitudes: np.ndarray
    cubic_adjoint_projection_estimates: np.ndarray
    cubic_adjoint_projection_spread: float
    cubic_projection_status: str
    projected_linear_leak_at_critical: float
    linear_leak_cubic_contamination: np.ndarray
    corrected_cubic_adjoint_projection_estimates: np.ndarray
    corrected_cubic_adjoint_projection_spread: float
    corrected_cubic_projection_status: str
    cubic_tensor_mixed_e_y20_projection: float
    cubic_tensor_e3_projection: float
    cubic_tensor_split_projection: float
    cubic_tensor_split_to_corrected_mean_gap: float
    cubic_tensor_split_status: str
    corrected_assembled_quadratic_coefficient: float
    corrected_assembled_quadratic_coefficient_status: str
    corrected_stable_cubic_residual_vector: np.ndarray
    third_order_stable_slaving_vector: np.ndarray
    third_order_stable_slaving_residual_norm: float
    third_order_stable_projection_leak: float
    third_order_stable_slaving_status: str
    second_order_epsilon_slaving_cubic_projection: float
    same_order_stable_linear_cubic_projection: float
    slaved_second_order_epsilon_derivative_vector: np.ndarray
    second_order_epsilon_derivative_residual_norm: float
    linear_gain_epsilon_second_derivative: float
    reduced_quadratic_epsilon_derivative: float
    assembled_quadratic_coefficient_estimates: np.ndarray
    assembled_quadratic_coefficient_spread: float
    assembled_quadratic_coefficient_status: str
    refined_cubic_fit_amplitudes: np.ndarray
    refined_cubic_projection_estimates: np.ndarray
    refined_cubic_projection_coefficient: float
    refined_cubic_projection_fit_residual: float
    refined_assembled_quadratic_coefficient: float
    refined_assembled_quadratic_coefficient_status: str
    reduced_quadratic_coefficient: float
    linear_gain_epsilon_derivative: float
    landau_linear_coefficient: float
    baseline_residual_norm: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauReducedAmplitudePoint:
    """Reduced Chapter 5 residual root at a fixed P2 amplitude."""

    fixed_amplitude: float
    reduced_distance: float
    d_rho: float
    coefficients: np.ndarray
    beta_lambda_1: float
    residual_vector: np.ndarray
    max_abs_residual: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5LandauReducedAmplitudeBranchDiagnostic:
    """Fixed-amplitude reduced Landau branch for Chapter 5."""

    diagnostic_kind: str
    derivative: Chapter5LandauDerivativeTensorDiagnostic
    degrees: Tuple[int, ...]
    points: Tuple[Chapter5LandauReducedAmplitudePoint, ...]
    fixed_amplitudes: np.ndarray
    reduced_distances: np.ndarray
    landau_residual_coefficients: np.ndarray
    landau_fit_values: np.ndarray
    landau_fit_residuals: np.ndarray
    intercept_augmented_landau_coefficients: np.ndarray
    intercept_augmented_fit_values: np.ndarray
    intercept_augmented_fit_residuals: np.ndarray
    intercept_augmented_quadratic_coefficient: float
    intercept_augmented_quadratic_status: str
    derivative_linear_coefficient: float
    derivative_to_fit_linear_relative_error: float
    derivative_linear_prediction_values: np.ndarray
    derivative_linear_residuals: np.ndarray
    max_abs_derivative_linear_residual: float
    quadratic_coefficient_target: float
    quadratic_coefficient_status: str
    available_quadratic_derivative_terms: Tuple[str, ...]
    required_quadratic_derivative_terms: Tuple[str, ...]
    cubic_path_tensor_estimates: np.ndarray
    cubic_path_fit_estimates: np.ndarray
    cubic_path_status: str
    max_relative_landau_fit_error: float
    refined_derivative_quadratic_relative_error: float
    refined_quadratic_coefficient_status: str
    corrected_derivative_quadratic_coefficient: float
    corrected_derivative_quadratic_relative_error: float
    corrected_cubic_projection_mean: float
    required_cubic_projection_for_quadratic_target: float
    missing_cubic_projection_for_quadratic_target: float
    third_order_stable_projection_b2_shift: float
    second_order_epsilon_slaving_cubic_projection: float
    same_order_stable_linear_cubic_projection: float
    remaining_cubic_projection_after_stable_linear_audit: float
    same_order_stable_linear_audit_status: str
    b2_formula_audit_status: str
    max_abs_residual: float
    converged: bool
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauAsymptoticPoint:
    """Regularized Chapter 5 residual root at a fixed P2 amplitude."""

    fixed_amplitude: float
    reduced_distance: float
    reduced_slope: float
    d_rho: float
    coefficients: np.ndarray
    beta_lambda_1: float
    scaled_stable_coordinates: np.ndarray
    scaled_residual_vector: np.ndarray
    physical_residual_vector: np.ndarray
    isotropic_baseline_residual_vector: np.ndarray
    max_abs_scaled_residual: float
    max_abs_physical_residual: float
    max_abs_isotropic_baseline_residual: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5LandauAsymptoticBranchDiagnostic:
    """Small-amplitude Chapter 5 branch in regular Lyapunov-Schmidt coordinates."""

    diagnostic_kind: str
    derivative: Chapter5LandauDerivativeTensorDiagnostic
    degrees: Tuple[int, ...]
    points: Tuple[Chapter5LandauAsymptoticPoint, ...]
    fixed_amplitudes: np.ndarray
    reduced_distances: np.ndarray
    reduced_slopes: np.ndarray
    fitted_coefficients: np.ndarray
    fitted_linear_coefficient: float
    fitted_quadratic_coefficient: float
    derivative_linear_coefficient: float
    derivative_anchored_quadratic_coefficient: float
    derivative_quadratic_coefficient: float
    fitted_to_derivative_quadratic_relative_error: float
    quadratic_coefficient_status: str
    max_abs_scaled_residual: float
    max_abs_physical_residual: float
    max_abs_isotropic_baseline_residual: float
    kernel_projection_kind: str
    converged: bool
    branch_selection_status: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauB2RefinementScanPoint:
    """One Chapter 5 b2 refinement check over grid, step, and fit window."""

    grid_points: int
    finite_difference_step: float
    fit_amplitudes: np.ndarray
    refined_cubic_projection_coefficient: float
    refined_b2: float
    refined_b2_relative_error: float
    cubic_fit_residual: float


@dataclass(frozen=True)
class Chapter5LandauB2RefinementScanDiagnostic:
    """Grid/step/window stability scan for the refined Chapter 5 Landau b2."""

    diagnostic_kind: str
    points: Tuple[Chapter5LandauB2RefinementScanPoint, ...]
    target_grid_points: int
    reduced_branch_b2_target: float
    refined_b2_values: np.ndarray
    relative_errors: np.ndarray
    min_refined_b2: float
    max_refined_b2: float
    max_abs_relative_error: float
    best_point: Chapter5LandauB2RefinementScanPoint
    refinement_status: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededParentBinodalResidualDiagnostic:
    """Common-tangent residual generated from a Landau-seeded nematic branch."""

    landau: Chapter5LandauAmplitudeDiagnostic
    target_reduced_distance: float
    d_rho: float
    landau_seed_p2_amplitude: float
    modal_root: Chapter5ModalRootResult
    seed_to_root_relative_error: float
    combined: Chapter5ParentBinodalModalResidualVector
    isotropic_aggregate_density: float
    nematic_aggregate_density: float
    nematic_fraction: float
    parent_aggregate_densities: np.ndarray
    fractionation_ratio: float
    residual_kind: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededLowOrderCoexistenceRootDiagnostic:
    """Low-order I-N root initialized from the Chapter 5 Landau nematic branch."""

    landau: Chapter5LandauAmplitudeDiagnostic
    target_reduced_distance: float
    d_rho: float
    landau_seed_p2_amplitude: float
    modal_root: Chapter5ModalRootResult
    seed_to_root_relative_error: float
    root: Chapter5LowOrderCoexistenceRootResult
    full_length_mu_gap: float
    projected_mu_gap: float
    fractionation_ratio: float
    residual_kind: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5ReducedLandauLowOrderCoexistenceRootDiagnostic:
    """Low-order I-N root initialized from a fixed-amplitude Landau reduction."""

    reduced_branch: Chapter5LandauReducedAmplitudeBranchDiagnostic
    target_fixed_amplitude: float
    reduced_point: Chapter5LandauReducedAmplitudePoint
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic
    nematic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic
    root: Chapter5LowOrderCoexistenceRootResult
    full_length_mu_gap: float
    projected_mu_gap: float
    fractionation_ratio: float
    residual_kind: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5ReducedLandauKNStandardStateTarget:
    """Mechanism target for the reduced-Landau required length channel."""

    source: Chapter5ReducedLandauLowOrderCoexistenceRootDiagnostic
    mechanism_kind: str
    free_energy_form: str
    required_nematic_linear_shift: float
    required_standard_state_shift: float
    free_energy_density: float
    chemical_potential_shifts: np.ndarray
    pressure_shift: float
    replayed_residual: Chapter5INCoexistenceResidual
    max_replayed_residual: float
    baseline_channel_is_pressure_neutral: bool
    interpretation: str


@dataclass(frozen=True)
class Chapter5ReducedLandauKNBindingPartitionTarget:
    """Two-state binding partition target for the reduced-Landau k_N channel."""

    source: Chapter5ReducedLandauKNStandardStateTarget
    mechanism_kind: str
    model_form: str
    activity: float
    isotropic_binding_constant: float
    nematic_binding_constant: float
    binding_constant_ratio: float
    isotropic_site_grand_potential: float
    nematic_site_grand_potential: float
    reconstructed_standard_state_shift: float
    target_standard_state_shift: float
    standard_state_shift_residual: float
    replayed_residual_matches_standard_target: bool
    interpretation: str


@dataclass(frozen=True)
class Chapter5ReducedLandauKNOrderCoupledBindingTarget:
    """Order-coupled binding penalty for the reduced-Landau k_N channel."""

    source: Chapter5ReducedLandauKNBindingPartitionTarget
    mechanism_kind: str
    binding_law: str
    isotropic_order_parameter: float
    nematic_order_parameter: float
    order_parameter_gap: float
    required_order_binding_penalty: float
    reconstructed_binding_constant_ratio: float
    target_binding_constant_ratio: float
    binding_ratio_residual: float
    reconstructed_standard_state_shift: float
    target_standard_state_shift: float
    standard_state_shift_residual: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5ReducedLandauKNOrderCoupledSiteFreeEnergy:
    """Site-free-energy derivation of the reduced-Landau binding penalty."""

    source: Chapter5ReducedLandauKNOrderCoupledBindingTarget
    site_free_energy_form: str
    activity: float
    baseline_binding_constant: float
    order_binding_penalty: float
    isotropic_binding_constant: float
    nematic_binding_constant: float
    isotropic_occupancy: float
    nematic_occupancy: float
    isotropic_site_grand_potential: float
    nematic_site_grand_potential: float
    site_stationarity_residuals: np.ndarray
    max_abs_stationarity_residual: float
    reconstructed_binding_constant_ratio: float
    target_binding_constant_ratio: float
    binding_ratio_residual: float
    reconstructed_standard_state_shift: float
    target_standard_state_shift: float
    standard_state_shift_residual: float
    replayed_residual: Chapter5INCoexistenceResidual
    pressure_neutral_molecular_channel: bool
    free_energy_minimization_derives_binding_law: bool
    interpretation: str


@dataclass(frozen=True)
class Chapter5ReducedLandauKNCrowdingFreeVolumeCost:
    """Crowding/free-volume realization of the reduced-Landau binding penalty."""

    source: Chapter5ReducedLandauKNOrderCoupledSiteFreeEnergy
    mechanism_form: str
    crowder_osmotic_pressure: float
    required_excluded_volume_per_order: float
    required_excluded_volume_between_phases: float
    max_excluded_volume_between_phases: float
    reconstructed_order_binding_penalty: float
    target_order_binding_penalty: float
    order_binding_penalty_residual: float
    feasible_under_volume_bound: bool
    sign: str
    site_free_energy_replay_preserved: bool
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededLowOrderCoexistenceBranchDiagnostic:
    """Near-critical branch of required low-order I-N length-channel targets."""

    points: Tuple[Chapter5LandauSeededLowOrderCoexistenceRootDiagnostic, ...]
    reduced_distances: Tuple[float, ...]
    required_nematic_linear_shifts: np.ndarray
    fractionation_ratios: np.ndarray
    aggregate_densities: np.ndarray
    max_modal_residual: float
    max_projected_mu_gap: float
    max_full_length_mu_gap: float
    linear_shift_slope: float
    linear_shift_fit: np.ndarray
    max_relative_linear_shift_fit_error: float
    linear_shift_affine_coefficients: np.ndarray
    linear_shift_affine_fit: np.ndarray
    max_relative_affine_shift_fit_error: float
    branch_kind: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededKNActivityMapPoint:
    """One point on the activity map for the required low-order k_N target."""

    source: Chapter5LandauSeededLowOrderCoexistenceRootDiagnostic
    latent_coordinate: float
    activity: float
    reconstructed_nematic_linear_shift: float
    reconstructed_kN_error: float


@dataclass(frozen=True)
class Chapter5LandauSeededKNActivityMap:
    """Log-activity map for the Landau-seeded k_N target branch."""

    source: Chapter5LandauSeededLowOrderCoexistenceBranchDiagnostic
    map_name: str
    activity_name: str
    activity_min: float
    activity_max: float
    baseline_nematic_linear_shift: float
    activity_slope: float
    points: Tuple[Chapter5LandauSeededKNActivityMapPoint, ...]
    activities: np.ndarray
    reconstructed_nematic_linear_shifts: np.ndarray
    max_reconstructed_kN_error: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededKNActivityReplayPoint:
    """One activity-derived k_N replay through the low-order coexistence residual."""

    source: Chapter5LandauSeededKNActivityMapPoint
    replayed_nematic_linear_shift: float
    chemical_potential_shifts: np.ndarray
    residual: Chapter5INCoexistenceResidual
    max_replayed_residual: float


@dataclass(frozen=True)
class Chapter5LandauSeededKNActivityReplay:
    """Replay of the activity-derived k_N as a linear molecular free-energy term."""

    source: Chapter5LandauSeededKNActivityMap
    replay_kind: str
    points: Tuple[Chapter5LandauSeededKNActivityReplayPoint, ...]
    replayed_nematic_linear_shifts: np.ndarray
    max_replayed_residual: float
    max_pressure_residual: float
    max_global_molecule_residual: float
    max_phase_fraction_residual: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededKNCounterionEquivalent:
    """Counterion-release equivalent of the Landau-seeded k_N activity slope."""

    source: Chapter5LandauSeededKNActivityMap
    sign_convention: str
    effective_released_counterions_per_monomer: float
    charged_sites_per_monomer: float
    isotropic_bound_fraction: float
    required_bound_fraction_drop_per_site: float
    nematic_bound_fraction: float
    binding_constant_ratio: float
    predicted_activity_slope: float
    activity_slope_residual: float
    baseline_nematic_linear_shift: float
    baseline_requires_separate_channel: bool
    feasible: bool
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededTwoChannelKNReplayPoint:
    """One baseline-plus-release k_N point replayed through the residual."""

    source: Chapter5LandauSeededKNActivityMapPoint
    baseline_nematic_linear_shift: float
    release_nematic_linear_shift: float
    total_nematic_linear_shift: float
    baseline_channel_pressure: float
    release_channel_pressure: float
    residual: Chapter5INCoexistenceResidual
    max_replayed_residual: float


@dataclass(frozen=True)
class Chapter5LandauSeededTwoChannelKNReplay:
    """Two-channel baseline plus counterion-release replay for k_N(a)."""

    source: Chapter5LandauSeededKNCounterionEquivalent
    replay_kind: str
    points: Tuple[Chapter5LandauSeededTwoChannelKNReplayPoint, ...]
    baseline_nematic_linear_shift: float
    effective_released_counterions_per_monomer: float
    baseline_nematic_linear_shifts: np.ndarray
    release_nematic_linear_shifts: np.ndarray
    total_nematic_linear_shifts: np.ndarray
    max_replayed_residual: float
    max_pressure_residual: float
    max_baseline_channel_pressure: float
    max_release_channel_pressure: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededTwoChannelKNLedgerPoint:
    """Derivative ledger for one two-channel k_N replay point."""

    source: Chapter5LandauSeededTwoChannelKNReplayPoint
    lengths: np.ndarray
    aggregate_count_densities: np.ndarray
    baseline_contribution: Chapter5FreeEnergyDerivativeContribution
    release_contribution: Chapter5FreeEnergyDerivativeContribution
    combined_chemical_potential_shifts: np.ndarray
    combined_free_energy_density: float
    combined_pressure_shift: float
    max_combined_shift_error: float


@dataclass(frozen=True)
class Chapter5LandauSeededTwoChannelKNDerivativeLedger:
    """Split free-energy derivative ledger for two-channel k_N(a)."""

    source: Chapter5LandauSeededTwoChannelKNReplay
    ledger_kind: str
    points: Tuple[Chapter5LandauSeededTwoChannelKNLedgerPoint, ...]
    baseline_free_energy_densities: np.ndarray
    release_free_energy_densities: np.ndarray
    combined_free_energy_densities: np.ndarray
    baseline_pressure_shifts: np.ndarray
    release_pressure_shifts: np.ndarray
    combined_pressure_shifts: np.ndarray
    max_combined_shift_error: float
    max_abs_pressure_shift: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededBaselineStackingPoint:
    """One baseline k_N ledger point interpreted as a stacking standard-state shift."""

    source: Chapter5LandauSeededTwoChannelKNLedgerPoint
    stacking_contribution: Chapter5FreeEnergyDerivativeContribution
    max_baseline_shift_error: float
    pressure_shift: float


@dataclass(frozen=True)
class Chapter5LandauSeededBaselineStackingShift:
    """Nematic standard-state stacking interpretation of the baseline k_N channel."""

    source: Chapter5LandauSeededTwoChannelKNDerivativeLedger
    mechanism_kind: str
    beta: float
    base_stacking_energy: float
    effective_stacking_energy_shift: float
    effective_stacking_energy: float
    beta_effective_stacking_shift: float
    points: Tuple[Chapter5LandauSeededBaselineStackingPoint, ...]
    max_baseline_shift_error: float
    max_abs_pressure_shift: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityStackingResponsePoint:
    """One activity point in the effective nematic stacking response law."""

    source: Chapter5LandauSeededTwoChannelKNLedgerPoint
    activity: float
    log_activity_ratio: float
    effective_stacking_energy_shift: float
    effective_stacking_energy: float
    beta_effective_stacking_shift: float
    stacking_contribution: Chapter5FreeEnergyDerivativeContribution
    max_total_shift_error: float
    pressure_shift: float
    max_replayed_residual: float


@dataclass(frozen=True)
class Chapter5LandauSeededActivityStackingResponse:
    """Activity-dependent nematic stacking response for the full k_N(a) channel."""

    source: Chapter5LandauSeededBaselineStackingShift
    response_kind: str
    beta: float
    base_stacking_energy: float
    activity_name: str
    activity_reference: float
    baseline_stacking_shift: float
    log_activity_stacking_slope: float
    points: Tuple[Chapter5LandauSeededActivityStackingResponsePoint, ...]
    activities: np.ndarray
    effective_stacking_energy_shifts: np.ndarray
    effective_stacking_energies: np.ndarray
    beta_effective_stacking_shifts: np.ndarray
    max_total_shift_error: float
    max_abs_pressure_shift: float
    max_replayed_residual: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityPhaseDiagramReplayPoint:
    """One low-order phase-diagram point controlled by J_eff,N(a)."""

    source: Chapter5LandauSeededActivityStackingResponsePoint
    reduced_distance: float
    d_rho: float
    activity: float
    effective_stacking_energy: float
    beta_effective_stacking_shift: float
    aggregate_density: float
    phase_fraction: float
    total_molecule_density: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    isotropic_length_probabilities: np.ndarray
    nematic_length_probabilities: np.ndarray
    max_replayed_residual: float
    max_total_shift_error: float


@dataclass(frozen=True)
class Chapter5LandauSeededActivityPhaseDiagramReplay:
    """Near-critical low-order phase-diagram table for J_eff,N(a)."""

    source: Chapter5LandauSeededActivityStackingResponse
    replay_kind: str
    points: Tuple[Chapter5LandauSeededActivityPhaseDiagramReplayPoint, ...]
    activities: np.ndarray
    reduced_distances: np.ndarray
    effective_stacking_energies: np.ndarray
    aggregate_densities: np.ndarray
    phase_fractions: np.ndarray
    isotropic_mean_lengths: np.ndarray
    nematic_mean_lengths: np.ndarray
    fractionation_ratios: np.ndarray
    max_replayed_residual: float
    max_total_shift_error: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentBinodalSeedPoint:
    """One parent-binodal seed generated from an activity phase-table point."""

    source: Chapter5LandauSeededActivityPhaseDiagramReplayPoint
    activity: float
    effective_stacking_energy: float
    beta_effective_stacking_shift: float
    parent_aggregate_densities: np.ndarray
    isotropic_aggregate_densities: np.ndarray
    nematic_aggregate_densities: np.ndarray
    residual: Chapter5ParentBinodalResidual
    corrected_chemical_potential_residuals: np.ndarray
    max_corrected_chemical_potential_residual: float
    pressure_residual: float
    max_lever_rule_residual: float
    global_molecule_residual: float


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentBinodalSeed:
    """Solver-ready parent-binodal seed table for J_eff,N(a)."""

    source: Chapter5LandauSeededActivityPhaseDiagramReplay
    seed_kind: str
    points: Tuple[Chapter5LandauSeededActivityParentBinodalSeedPoint, ...]
    activities: np.ndarray
    parent_molecule_densities: np.ndarray
    max_corrected_chemical_potential_residual: float
    max_abs_pressure_residual: float
    max_lever_rule_residual: float
    max_global_molecule_residual: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentBinodalLogStateSeedPoint:
    """One unconstrained log-state vector generated from a parent-binodal seed."""

    source: Chapter5LandauSeededActivityParentBinodalSeedPoint
    activity: float
    lengths: np.ndarray
    log_isotropic_aggregate_densities: np.ndarray
    log_nematic_aggregate_densities: np.ndarray
    nematic_fraction_logit: float
    nematic_fraction: float
    state_vector: np.ndarray
    residual_vector: np.ndarray
    max_abs_residual: float
    vector_reconstruction_error: float


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentBinodalLogStateSeed:
    """Unconstrained log-state seeds for a full parent-binodal solver."""

    source: Chapter5LandauSeededActivityParentBinodalSeed
    seed_kind: str
    points: Tuple[Chapter5LandauSeededActivityParentBinodalLogStateSeedPoint, ...]
    max_abs_residual: float
    max_vector_reconstruction_error: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentLogStateTangentInterval:
    """Secant continuation tangent between two activity log-state seeds."""

    start: Chapter5LandauSeededActivityParentBinodalLogStateSeedPoint
    end: Chapter5LandauSeededActivityParentBinodalLogStateSeedPoint
    log_activity_start: float
    log_activity_end: float
    delta_log_activity: float
    state_tangent: np.ndarray
    residual_tangent: np.ndarray
    fractionation_tangent: float
    aggregate_density_tangent: float
    endpoint_state_reconstruction_error: float
    endpoint_residual_reconstruction_error: float


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentLogStateContinuationTangent:
    """Activity secant tangents for parent-binodal log-state continuation."""

    source: Chapter5LandauSeededActivityParentBinodalLogStateSeed
    tangent_kind: str
    intervals: Tuple[Chapter5LandauSeededActivityParentLogStateTangentInterval, ...]
    fractionation_tangents: np.ndarray
    aggregate_density_tangents: np.ndarray
    max_endpoint_state_reconstruction_error: float
    max_endpoint_residual_reconstruction_error: float
    max_abs_state_tangent: float
    max_abs_residual_tangent: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentLogStatePrediction:
    """One secant predictor state for activity continuation."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    interval: Chapter5LandauSeededActivityParentLogStateTangentInterval
    prediction_kind: str
    target_activity: float
    log_target_activity: float
    interval_index: int
    interpolation_fraction: float
    length_count: int
    state_size: int
    residual_size: int
    predicted_state_vector: np.ndarray
    predicted_residual_vector: np.ndarray
    predicted_log_isotropic_aggregate_densities: np.ndarray
    predicted_log_nematic_aggregate_densities: np.ndarray
    predicted_isotropic_aggregate_densities: np.ndarray
    predicted_nematic_aggregate_densities: np.ndarray
    predicted_nematic_fraction_logit: float
    predicted_nematic_fraction: float
    predicted_fractionation_ratio: float
    predicted_aggregate_density: float
    max_abs_predicted_residual: float
    max_endpoint_state_error: float
    max_endpoint_residual_error: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentLogStateResidualReplay:
    """True fixed-ODF residual replay for a predicted activity log-state."""

    source: Chapter5LandauSeededActivityParentLogStatePrediction
    replay_kind: str
    target_activity: float
    parent_prediction_fraction: float
    beta_effective_stacking_shift: float
    predicted_parent_aggregate_densities: np.ndarray
    raw: Chapter5ParentBinodalResidualVector
    corrected: Chapter5ParentBinodalResidualVector
    state_size: int
    residual_size: int
    max_abs_raw_residual: float
    max_abs_corrected_residual: float
    max_abs_correction_shift: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentLogStateCorrection:
    """Newton correction of a predicted activity parent log-state."""

    source: Chapter5LandauSeededActivityParentLogStateResidualReplay
    correction_kind: str
    root: Chapter5ParentBinodalFixedODFRoot
    initial_max_abs_residual: float
    final_max_abs_residual: float
    residual_reduction_factor: float
    max_state_update: float
    corrected_nematic_fraction: float
    distance_to_nearest_phase_boundary: float
    boundary_hit: bool
    max_lever_rule_residual: float
    pressure_residual: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityParentCloudShadowBoundary:
    """Cloud-shadow routing for an activity parent corrector boundary hit."""

    source: Chapter5LandauSeededActivityParentLogStateCorrection
    boundary_kind: str
    collapse: Chapter5ParentBinodalBoundaryCollapseDiagnostic
    cloud_shadow: Chapter5CloudShadowBoundaryResidual
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityCloudShadowStationarityGap:
    """Joint residual exposing cloud-shadow closure versus ODF stationarity."""

    source: Chapter5LandauSeededActivityParentCloudShadowBoundary
    gap_kind: str
    cloud_shadow_residual_size: int
    cloud_stationarity_size: int
    shadow_stationarity_size: int
    cloud_stationarity_residuals: np.ndarray
    shadow_stationarity_residuals: np.ndarray
    residual_vector: np.ndarray
    max_abs_cloud_shadow_residual: float
    max_abs_stationarity_residual: float
    max_abs_residual: float
    stationarity_dominates: bool
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityCloudShadowModalUpdate:
    """Local target-activity modal update at an activity cloud-shadow boundary."""

    source: Chapter5LandauSeededActivityCloudShadowStationarityGap
    update_kind: str
    cloud_phase: str
    target_activity: float
    base_d_rho: float
    base_stacking_energy: float
    beta_effective_stacking_shift: float
    effective_stacking_energy: float
    modal_root: Chapter5ModalRootResult
    updated_cloud: Chapter5CoexistencePhaseState
    updated_cloud_stationarity_residual: float
    retained_shadow_stationarity_residual: float
    max_abs_updated_joint_residual: float
    stationarity_reduction_factor: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityCoupledCloudShadowModalResidual:
    """Coupled residual target for cloud-shadow densities and modal variables."""

    source: Chapter5LandauSeededActivityCloudShadowModalUpdate
    residual_kind: str
    cloud_phase: str
    shadow_phase: str
    cloud_shadow_chemical_potential_residuals: np.ndarray
    cloud_shadow_pressure_residual: float
    cloud_shadow_residual_vector: np.ndarray
    modal_residual_vector: np.ndarray
    cloud_stationarity_residuals: np.ndarray
    shadow_stationarity_residuals: np.ndarray
    cloud_shadow_residual_size: int
    modal_residual_size: int
    cloud_stationarity_size: int
    shadow_stationarity_size: int
    residual_vector: np.ndarray
    max_abs_cloud_shadow_residual: float
    max_abs_modal_residual: float
    max_abs_stationarity_residual: float
    max_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityCoupledCloudShadowModalGaussNewtonStep:
    """One damped Gauss-Newton step for the coupled cloud-shadow/modal residual."""

    source: Chapter5LandauSeededActivityCloudShadowModalUpdate
    step_kind: str
    initial: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual
    accepted_result: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual
    state_size: int
    residual_size: int
    jacobian_shape: Tuple[int, int]
    initial_state_vector: np.ndarray
    accepted_state_vector: np.ndarray
    step_vector: np.ndarray
    accepted_damping: float
    accepted: bool
    initial_max_abs_residual: float
    accepted_max_abs_residual: float
    residual_reduction_factor: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityScaledCoupledCloudShadowModalGaussNewtonStep:
    """One block-scaled Gauss-Newton step for the coupled residual."""

    source: Chapter5LandauSeededActivityCloudShadowModalUpdate
    step_kind: str
    initial: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual
    accepted_result: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual
    state_size: int
    residual_size: int
    jacobian_shape: Tuple[int, int]
    initial_state_vector: np.ndarray
    accepted_state_vector: np.ndarray
    step_vector: np.ndarray
    scale_vector: np.ndarray
    cloud_shadow_scale: float
    modal_scale: float
    stationarity_scale: float
    accepted_damping: float
    accepted: bool
    initial_scaled_max_abs_residual: float
    accepted_scaled_max_abs_residual: float
    scaled_residual_reduction_factor: float
    initial_max_abs_residual: float
    accepted_max_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityIteratedScaledCoupledCloudShadowModalGaussNewton:
    """Iterated block-scaled Gauss-Newton diagnostic for the coupled residual."""

    source: Chapter5LandauSeededActivityCloudShadowModalUpdate
    iteration_kind: str
    initial: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual
    final: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual
    state_size: int
    residual_size: int
    jacobian_shape: Tuple[int, int]
    initial_state_vector: np.ndarray
    initial_state_source: str
    final_state_vector: np.ndarray
    scale_vector: np.ndarray
    scaled_residual_history: np.ndarray
    raw_residual_history: np.ndarray
    cloud_shadow_residual_history: np.ndarray
    stationarity_residual_history: np.ndarray
    damping_history: Tuple[float, ...]
    iterations: int
    accepted_steps: int
    converged: bool
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint:
    """One corrected activity midpoint on the cloud-shadow/modal continuation."""

    interval_index: int
    target_activity: float
    cloud_phase: str
    shadow_phase: str
    iteration: Chapter5LandauSeededActivityIteratedScaledCoupledCloudShadowModalGaussNewton
    lengths: np.ndarray
    cloud_aggregate_densities: np.ndarray
    shadow_aggregate_densities: np.ndarray
    cloud_mean_length: float
    shadow_mean_length: float
    nematic_mean_length: float
    isotropic_mean_length: float
    fractionation_ratio: float
    final_scaled_residual: float
    final_max_abs_residual: float
    final_max_abs_cloud_shadow_residual: float
    final_max_abs_modal_residual: float
    final_max_abs_stationarity_residual: float


@dataclass(frozen=True)
class Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation:
    """Activity continuation summary for iterated scaled cloud-shadow/modal roots."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    continuation_kind: str
    points: Tuple[
        Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint,
        ...,
    ]
    activity_values: np.ndarray
    fractionation_ratios: np.ndarray
    cloud_mean_lengths: np.ndarray
    shadow_mean_lengths: np.ndarray
    max_final_scaled_residual: float
    max_final_cloud_shadow_residual: float
    max_final_modal_residual: float
    max_final_stationarity_residual: float
    next_problem: str
    interpretation: str
    attempted_interval_indices: Tuple[int, ...] = ()
    rejected_interval_indices: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Chapter5LandauSeededActivityBinodalResidualVector:
    """Block residual vector for an activity cloud-shadow/modal binodal point."""

    source: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint
    residual_kind: str
    block_labels: Tuple[str, ...]
    coupled_residual_vector: np.ndarray
    lever_rule_residuals: np.ndarray
    residual_vector: np.ndarray
    parent_number_fractions: np.ndarray
    reconstructed_parent_fractions: np.ndarray
    phase_fraction_candidate: float
    phase_fraction_identifiability: float
    max_abs_coupled_residual: float
    max_abs_lever_rule_residual: float
    max_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
    """State-vector residual with explicit parent phase-fraction variable."""

    update: Chapter5LandauSeededActivityCloudShadowModalUpdate
    residual_kind: str
    block_labels: Tuple[str, ...]
    state_vector: np.ndarray
    phase_fraction_logit: float
    phase_fraction: float
    coupled: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual
    coupled_residual_vector: np.ndarray
    lever_rule_residuals: np.ndarray
    residual_vector: np.ndarray
    parent_number_fractions: np.ndarray
    reconstructed_parent_fractions: np.ndarray
    phase_fraction_identifiability: float
    max_abs_coupled_residual: float
    max_abs_lever_rule_residual: float
    max_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalGaussNewtonStep:
    """One damped Gauss-Newton step for the augmented activity binodal residual."""

    update: Chapter5LandauSeededActivityCloudShadowModalUpdate
    step_kind: str
    initial: Chapter5LandauSeededActivityAugmentedBinodalResidualVector
    accepted: Chapter5LandauSeededActivityAugmentedBinodalResidualVector
    unknown_vector_size: int
    residual_size: int
    jacobian_shape: Tuple[int, int]
    initial_unknown_vector: np.ndarray
    accepted_unknown_vector: np.ndarray
    step_vector: np.ndarray
    accepted_damping: float
    step_accepted: bool
    initial_max_abs_residual: float
    accepted_max_abs_residual: float
    residual_reduction_factor: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep:
    """One step over activity, phase-state variables, and phase fraction."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    step_kind: str
    parent_number_fractions: np.ndarray
    interval_index: int
    initial: Chapter5LandauSeededActivityAugmentedBinodalResidualVector
    accepted: Chapter5LandauSeededActivityAugmentedBinodalResidualVector
    unknown_vector_size: int
    residual_size: int
    jacobian_shape: Tuple[int, int]
    initial_unknown_vector: np.ndarray
    accepted_unknown_vector: np.ndarray
    step_vector: np.ndarray
    accepted_damping: float
    step_accepted: bool
    initial_target_activity: float
    accepted_target_activity: float
    initial_phase_fraction: float
    accepted_phase_fraction: float
    initial_max_abs_residual: float
    accepted_max_abs_residual: float
    initial_lever_rule_residual: float
    accepted_lever_rule_residual: float
    initial_coupled_residual: float
    accepted_coupled_residual: float
    activity_jacobian_column_norm: float
    next_problem: str
    interpretation: str
    coupled_scale: float = np.nan
    lever_rule_scale: float = np.nan
    phase_anchor_scale: float = np.nan
    initial_scaled_max_abs_residual: float = np.nan
    accepted_scaled_max_abs_residual: float = np.nan


@dataclass(frozen=True)
class Chapter5LandauSeededIteratedCombinedActivityPhaseStateRoot:
    """Iterated combined solve over activity, phase-state, and phase fraction."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    root_kind: str
    parent_number_fractions: np.ndarray
    interval_index: int
    steps: Tuple[Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep, ...]
    iteration_count: int
    converged: bool
    initial_target_activity: float
    final_target_activity: float
    initial_phase_fraction: float
    final_phase_fraction: float
    initial_scaled_max_abs_residual: float
    final_scaled_max_abs_residual: float
    initial_max_abs_residual: float
    final_max_abs_residual: float
    initial_lever_rule_residual: float
    final_lever_rule_residual: float
    initial_coupled_residual: float
    final_coupled_residual: float
    scaled_residual_history: np.ndarray
    raw_residual_history: np.ndarray
    lever_rule_residual_history: np.ndarray
    coupled_residual_history: np.ndarray
    phase_fraction_history: np.ndarray
    activity_history: np.ndarray
    accepted_damping_history: np.ndarray
    step_accepted_history: np.ndarray
    next_problem: str
    interpretation: str
    reference_coupled_scale: float = np.nan
    reference_lever_rule_scale: float = np.nan
    reference_phase_anchor_scale: float = np.nan
    fixed_scale_residual_history: Optional[np.ndarray] = None
    line_search_outcome: str = ""
    damped_candidate_count: int = 0
    best_damped_candidate_damping: float = np.nan
    best_damped_candidate_fixed_scale_residual: float = np.nan
    best_damped_candidate_lever_rule_residual: float = np.nan
    best_damped_candidate_coupled_residual: float = np.nan
    stage_count: int = 0
    anchor_stage_final_scaled_residual: float = np.nan
    interior_restart_initial_phase_fraction: float = np.nan
    interior_restart_initial_coupled_residual: float = np.nan
    interior_restart_accepted_damping: float = np.nan
    staged_scaled_residual_history: Optional[np.ndarray] = None
    restart_zero_damping_rejected: bool = False
    restart_line_search_outcome: str = ""
    restart_positive_candidate_count: int = 0
    restart_best_positive_damping: float = np.nan
    restart_best_positive_scaled_residual: float = np.nan
    restart_best_positive_lever_rule_residual: float = np.nan
    restart_best_positive_coupled_residual: float = np.nan
    interior_restart_iteration_count: int = 0
    restart_zero_damping_rejected_history: Optional[np.ndarray] = None
    restart_line_search_outcome_history: Tuple[str, ...] = ()
    restart_positive_candidate_count_history: Optional[np.ndarray] = None
    restart_best_positive_damping_history: Optional[np.ndarray] = None
    restart_best_positive_scaled_residual_history: Optional[np.ndarray] = None
    restart_best_positive_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_best_positive_coupled_residual_history: Optional[np.ndarray] = None
    restart_interval_stall_side: str = ""
    restart_interval_stall_side_history: Tuple[str, ...] = ()
    restart_out_of_interval_candidate_count: int = 0
    restart_out_of_interval_candidate_count_history: Optional[np.ndarray] = None
    restart_below_interval_candidate_count_history: Optional[np.ndarray] = None
    restart_above_interval_candidate_count_history: Optional[np.ndarray] = None
    restart_nearest_out_of_interval_damping_history: Optional[np.ndarray] = None
    restart_nearest_out_of_interval_log_activity_history: Optional[np.ndarray] = None
    restart_nearest_out_of_interval_boundary_gap_history: Optional[np.ndarray] = None
    activity_interval_relaxation: float = 0.0
    activity_interval_relaxation_policy: str = "fixed"
    max_activity_interval_relaxation: float = 0.0
    activity_interval_relaxation_used: float = 0.0
    activity_interval_relaxation_used_history: Optional[np.ndarray] = None
    restart_adjacent_interval_index: int = -1
    restart_adjacent_interval_index_history: Optional[np.ndarray] = None
    restart_candidate_in_adjacent_interval_history: Optional[np.ndarray] = None
    restart_adjacent_interval_reevaluated_history: Optional[np.ndarray] = None
    restart_adjacent_interval_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_residual_delta_history: Optional[np.ndarray] = None
    restart_adjacent_interval_corrected_history: Optional[np.ndarray] = None
    restart_adjacent_interval_corrected_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_corrected_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_corrected_damping_history: Optional[np.ndarray] = None
    restart_adjacent_interval_seeded_history: Optional[np.ndarray] = None
    restart_adjacent_interval_seeded_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_seeded_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_seeded_damping_history: Optional[np.ndarray] = None
    restart_adjacent_interval_seeded_promoted_history: Optional[np.ndarray] = None
    restart_adjacent_interval_phase_optimized_history: Optional[np.ndarray] = None
    restart_adjacent_interval_phase_optimized_fraction_history: Optional[np.ndarray] = None
    restart_adjacent_interval_phase_optimized_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_phase_optimized_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_probe_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_probe_count_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_probe_best_activity_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_probe_best_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_probe_best_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_probe_best_phase_fraction_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_scan_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_scan_count_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_scan_best_activity_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_scan_best_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_scan_best_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_activity_scan_best_phase_fraction_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_retarget_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_retarget_best_activity_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_retarget_phase_fraction_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_retarget_required_shift_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_retargeted_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_retarget_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_count_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_max_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_continuation_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_continuation_count_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_reuse_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_reuse_count_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_sensitivity_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history: Optional[np.ndarray] = None
    restart_adjacent_interval_parent_homotopy_projected_residual_history: Optional[np.ndarray] = None


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalNewtonCorrector:
    """Iterated damped Newton corrector for the augmented activity binodal."""

    update: Chapter5LandauSeededActivityCloudShadowModalUpdate
    corrector_kind: str
    initial: Chapter5LandauSeededActivityAugmentedBinodalResidualVector
    final: Chapter5LandauSeededActivityAugmentedBinodalResidualVector
    unknown_vector_size: int
    residual_size: int
    jacobian_shape: Tuple[int, int]
    initial_unknown_vector: np.ndarray
    final_unknown_vector: np.ndarray
    residual_history: np.ndarray
    damping_history: Tuple[float, ...]
    iterations: int
    accepted_steps: int
    converged: bool
    initial_max_abs_residual: float
    final_max_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalBranchCorrectorPoint:
    """One activity point corrected by the augmented binodal Newton residual."""

    source: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint
    activity: float
    parent_phase_fraction: float
    parent_number_fractions: np.ndarray
    corrector: Chapter5LandauSeededActivityAugmentedBinodalNewtonCorrector
    phase_fraction: float
    fractionation_ratio: float
    initial_max_abs_residual: float
    final_max_abs_residual: float
    converged: bool


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalBranchCorrector:
    """Branch ledger for augmented binodal Newton correctors along activity."""

    source: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation
    ledger_kind: str
    points: Tuple[
        Chapter5LandauSeededActivityAugmentedBinodalBranchCorrectorPoint,
        ...,
    ]
    activity_values: np.ndarray
    phase_fractions: np.ndarray
    fractionation_ratios: np.ndarray
    initial_max_abs_residuals: np.ndarray
    final_max_abs_residuals: np.ndarray
    converged_flags: np.ndarray
    max_final_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalParentPhaseScanPoint:
    """One parent phase-fraction target for an augmented binodal point."""

    source: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint
    parent_phase_fraction: float
    parent_number_fractions: np.ndarray
    corrector: Chapter5LandauSeededActivityAugmentedBinodalNewtonCorrector
    final_phase_fraction: float
    phase_fraction_error: float
    initial_max_abs_residual: float
    final_max_abs_residual: float
    converged: bool


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalParentPhaseScan:
    """Parent phase-fraction scan for one augmented binodal point."""

    source: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint
    scan_kind: str
    points: Tuple[
        Chapter5LandauSeededActivityAugmentedBinodalParentPhaseScanPoint,
        ...,
    ]
    parent_phase_fractions: np.ndarray
    final_phase_fractions: np.ndarray
    phase_fraction_errors: np.ndarray
    initial_max_abs_residuals: np.ndarray
    final_max_abs_residuals: np.ndarray
    converged_flags: np.ndarray
    max_final_abs_residual: float
    max_abs_phase_fraction_error: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalPhaseTableRow:
    """One activity binodal row reconstructed from the final augmented state."""

    interval_index: int
    activity: float
    phase_fraction: float
    cloud_phase: str
    shadow_phase: str
    lengths: np.ndarray
    isotropic_aggregate_densities: np.ndarray
    nematic_aggregate_densities: np.ndarray
    isotropic_number_fractions: np.ndarray
    nematic_number_fractions: np.ndarray
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    final_max_abs_residual: float
    converged: bool


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedBinodalPhaseTable:
    """Activity phase table reconstructed from augmented binodal correctors."""

    source: Chapter5LandauSeededActivityAugmentedBinodalBranchCorrector
    table_kind: str
    rows: Tuple[Chapter5LandauSeededActivityAugmentedBinodalPhaseTableRow, ...]
    activity_values: np.ndarray
    phase_fractions: np.ndarray
    fractionation_ratios: np.ndarray
    isotropic_mean_lengths: np.ndarray
    nematic_mean_lengths: np.ndarray
    final_max_abs_residuals: np.ndarray
    converged_flags: np.ndarray
    max_final_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedParentTieLineFit:
    """Best normalized parent fit to one augmented I-N tie-line row."""

    source: Chapter5LandauSeededActivityAugmentedBinodalPhaseTableRow
    fit_kind: str
    parent_number_fractions: np.ndarray
    reconstructed_parent_fractions: np.ndarray
    lever_rule_residuals: np.ndarray
    best_phase_fraction: float
    phase_fraction_identifiability: float
    max_abs_lever_rule_residual: float
    l2_lever_rule_residual: float
    on_tie_line: bool
    tolerance: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedParentTieLineScan:
    """Best fit of one parent distribution across an activity phase table."""

    source: Chapter5LandauSeededActivityAugmentedBinodalPhaseTable
    scan_kind: str
    parent_number_fractions: np.ndarray
    fits: Tuple[Chapter5LandauSeededActivityAugmentedParentTieLineFit, ...]
    activity_values: np.ndarray
    tie_line_distances: np.ndarray
    max_abs_lever_rule_residuals: np.ndarray
    best_fit: Chapter5LandauSeededActivityAugmentedParentTieLineFit
    best_row_index: int
    best_activity: float
    best_phase_fraction: float
    best_l2_lever_rule_residual: float
    best_max_abs_lever_rule_residual: float
    on_any_tie_line: bool
    tolerance: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedParentTieLineFamilyScan:
    """Recover a family of parents generated along one activity tie-line."""

    source: Chapter5LandauSeededActivityAugmentedBinodalPhaseTable
    family_kind: str
    target_row_index: int
    target_activity: float
    parent_phase_fractions: np.ndarray
    scans: Tuple[Chapter5LandauSeededActivityAugmentedParentTieLineScan, ...]
    best_row_indices: np.ndarray
    best_activities: np.ndarray
    best_phase_fractions: np.ndarray
    best_l2_lever_rule_residuals: np.ndarray
    best_max_abs_lever_rule_residuals: np.ndarray
    on_tie_line_flags: np.ndarray
    max_best_l2_lever_rule_residual: float
    max_best_abs_lever_rule_residual: float
    monotone_phase_fraction_recovered: bool
    tolerance: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityAugmentedParentActivityInterpolationScan:
    """Best parent fit on log-activity interpolation between adjacent rows."""

    source: Chapter5LandauSeededActivityAugmentedBinodalPhaseTable
    scan_kind: str
    parent_number_fractions: np.ndarray
    best_interval_index: int
    lower_activity: float
    upper_activity: float
    best_interpolation_fraction: float
    best_activity: float
    best_phase_fraction: float
    reconstructed_parent_fractions: np.ndarray
    lever_rule_residuals: np.ndarray
    interval_l2_lever_rule_residuals: np.ndarray
    interval_max_abs_lever_rule_residuals: np.ndarray
    best_l2_lever_rule_residual: float
    best_max_abs_lever_rule_residual: float
    on_interpolated_tie_line: bool
    tolerance: float
    interpolation_grid_size: int
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededTargetedParentActivityCorrectorScanPoint:
    """One targeted activity evaluated against an external parent residual."""

    target_activity: float
    interval_index: int
    targeted: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation
    augmented: Chapter5LandauSeededActivityAugmentedBinodalNewtonCorrector
    targeted_final_scaled_residual: float
    targeted_cloud_shadow_residual: float
    targeted_modal_residual: float
    targeted_stationarity_residual: float
    augmented_initial_max_abs_residual: float
    augmented_final_max_abs_residual: float
    augmented_final_lever_rule_residual: float
    augmented_final_coupled_residual: float
    augmented_final_phase_fraction: float
    augmented_converged: bool


@dataclass(frozen=True)
class Chapter5LandauSeededTargetedParentActivityCorrectorScan:
    """Activity scan for an external-parent augmented corrector residual."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    scan_kind: str
    parent_number_fractions: np.ndarray
    phase_fraction_seed: float
    points: Tuple[Chapter5LandauSeededTargetedParentActivityCorrectorScanPoint, ...]
    target_activities: np.ndarray
    interval_indices: np.ndarray
    lever_rule_residuals: np.ndarray
    augmented_residuals: np.ndarray
    coupled_residuals: np.ndarray
    best_index: int
    best_point: Chapter5LandauSeededTargetedParentActivityCorrectorScanPoint
    best_target_activity: float
    best_lever_rule_residual: float
    best_augmented_residual: float
    best_coupled_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededTargetedParentActivityPhaseCorrectorGrid:
    """Grid over activity and parent phase-fraction seed for joint residuals."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    grid_kind: str
    parent_number_fractions: np.ndarray
    phase_fraction_seeds: np.ndarray
    target_activities: np.ndarray
    interval_indices: np.ndarray
    scans: Tuple[Chapter5LandauSeededTargetedParentActivityCorrectorScan, ...]
    lever_rule_residuals: np.ndarray
    coupled_residuals: np.ndarray
    augmented_residuals: np.ndarray
    balanced_residuals: np.ndarray
    point_count: int
    best_phase_seed_index: int
    best_activity_index: int
    best_scan: Chapter5LandauSeededTargetedParentActivityCorrectorScan
    best_point: Chapter5LandauSeededTargetedParentActivityCorrectorScanPoint
    best_phase_fraction_seed: float
    best_target_activity: float
    best_lever_rule_residual: float
    best_coupled_residual: float
    best_augmented_residual: float
    best_balanced_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep:
    """One outer finite-difference step over activity and phase-fraction seed."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    step_kind: str
    parent_number_fractions: np.ndarray
    interval_index: int
    initial_unknown_vector: np.ndarray
    accepted_unknown_vector: np.ndarray
    initial_target_activity: float
    accepted_target_activity: float
    initial_phase_fraction_seed: float
    accepted_phase_fraction_seed: float
    initial_scan: Chapter5LandauSeededTargetedParentActivityCorrectorScan
    accepted_scan: Chapter5LandauSeededTargetedParentActivityCorrectorScan
    initial_residual_vector: np.ndarray
    accepted_residual_vector: np.ndarray
    jacobian: np.ndarray
    jacobian_shape: Tuple[int, int]
    step_vector: np.ndarray
    accepted_damping: float
    step_accepted: bool
    initial_lever_rule_residual: float
    accepted_lever_rule_residual: float
    initial_coupled_residual: float
    accepted_coupled_residual: float
    initial_balanced_residual: float
    accepted_balanced_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededIteratedOuterActivityPhaseRoot:
    """Iterated outer solve over activity and parent phase-fraction seed."""

    source: Chapter5LandauSeededActivityParentLogStateContinuationTangent
    root_kind: str
    parent_number_fractions: np.ndarray
    interval_index: int
    steps: Tuple[Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep, ...]
    iteration_count: int
    converged: bool
    initial_target_activity: float
    final_target_activity: float
    initial_phase_fraction_seed: float
    final_phase_fraction_seed: float
    initial_lever_rule_residual: float
    final_lever_rule_residual: float
    initial_coupled_residual: float
    final_coupled_residual: float
    initial_balanced_residual: float
    final_balanced_residual: float
    residual_history: np.ndarray
    activity_history: np.ndarray
    phase_fraction_seed_history: np.ndarray
    accepted_damping_history: np.ndarray
    step_accepted_history: np.ndarray
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5LandauSeededActivityBinodalFractionationRow:
    """One resolved activity point rendered as I/N binodal table data."""

    interval_index: int
    activity: float
    cloud_phase: str
    shadow_phase: str
    lengths: np.ndarray
    isotropic_aggregate_densities: np.ndarray
    nematic_aggregate_densities: np.ndarray
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    final_scaled_residual: float
    final_max_abs_cloud_shadow_residual: float
    final_max_abs_modal_residual: float
    final_max_abs_stationarity_residual: float


@dataclass(frozen=True)
class Chapter5LandauSeededActivityBinodalFractionationTable:
    """Resolved activity branch rendered as a binodal/fractionation table."""

    source: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation
    table_kind: str
    rows: Tuple[Chapter5LandauSeededActivityBinodalFractionationRow, ...]
    activity_values: np.ndarray
    fractionation_ratios: np.ndarray
    isotropic_mean_lengths: np.ndarray
    nematic_mean_lengths: np.ndarray
    attempted_interval_indices: Tuple[int, ...]
    rejected_interval_indices: Tuple[int, ...]
    max_final_scaled_residual: float
    max_final_cloud_shadow_residual: float
    max_final_modal_residual: float
    max_final_stationarity_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter5NearCriticalCoexistenceResidualPoint:
    """One near-critical modal root mapped into the I-N residual ledger."""

    reduced_distance: float
    d_rho: float
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic
    residual: Chapter5INCoexistenceResidual
    free_energy_difference: float
    fractionation_ratio: float
    max_abs_modal_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalCoexistenceResidualDiagnostic:
    """Near-critical modal branch after conversion to I-N residuals."""

    branch: Chapter5NearCriticalModalBranchDiagnostic
    aggregate_density: float
    nematic_fraction: float
    points: Tuple[Chapter5NearCriticalCoexistenceResidualPoint, ...]
    fractionation_ratios: np.ndarray
    free_energy_differences: np.ndarray
    max_chemical_potential_residual: float
    max_abs_pressure_residual: float
    max_abs_global_molecule_residual: float
    max_abs_modal_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalAffineCorrectionPoint:
    """Affine chemical-potential correction for one near-critical residual."""

    source: Chapter5NearCriticalCoexistenceResidualPoint
    affine_projection: AffineLengthProjection
    required_aggregate_excess_coefficient: float
    required_molecular_excess_coefficient: float
    corrected_chemical_potential_residuals: np.ndarray
    max_corrected_chemical_potential_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalAffineCorrectionDiagnostic:
    """Affine reservoir target for near-critical I-N residual closure."""

    source: Chapter5NearCriticalCoexistenceResidualDiagnostic
    points: Tuple[Chapter5NearCriticalAffineCorrectionPoint, ...]
    required_aggregate_excess_coefficients: np.ndarray
    required_molecular_excess_coefficients: np.ndarray
    max_required_aggregate_excess_magnitude: float
    max_corrected_chemical_potential_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalKNReplayPoint:
    """Replay one near-critical k_N target through the phase-state ledger."""

    source: Chapter5NearCriticalAffineCorrectionPoint
    residual: Chapter5INCoexistenceResidual
    replayed_molecular_excess_coefficient: float
    fractionation_ratio: float


@dataclass(frozen=True)
class Chapter5NearCriticalKNReplayDiagnostic:
    """Near-critical k_N replay through real `F -> mu_l, Pi` phase states."""

    source: Chapter5NearCriticalAffineCorrectionDiagnostic
    points: Tuple[Chapter5NearCriticalKNReplayPoint, ...]
    replayed_molecular_excess_coefficients: np.ndarray
    replayed_fractionation_ratios: np.ndarray
    max_replayed_chemical_potential_residual: float
    max_replayed_pressure_residual: float
    max_replayed_global_molecule_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalKNDensityDegeneracyScanPoint:
    """One density-ratio scan point for near-critical k_N replay."""

    source: Chapter5NearCriticalKNReplayPoint
    density_ratio: float
    isotropic_aggregate_density: float
    nematic_aggregate_density: float
    residual: Chapter5LowOrderDensityFractionResidual


@dataclass(frozen=True)
class Chapter5NearCriticalKNDensityDegeneracyDiagnostic:
    """Density scan showing pressure degeneracy of pressure-neutral k_N."""

    source: Chapter5NearCriticalKNReplayDiagnostic
    density_ratios: Tuple[float, ...]
    points: Tuple[Chapter5NearCriticalKNDensityDegeneracyScanPoint, ...]
    pressure_root_density_ratios: np.ndarray
    lower_pressure_residuals: np.ndarray
    upper_pressure_residuals: np.ndarray
    max_unit_density_residual: float
    max_pressure_linearity_error: float
    max_abs_global_molecule_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalPressureActiveCloudTargetPoint:
    """One nontrivial near-critical cloud target with pressure-active closure."""

    source: Chapter5NearCriticalKNReplayPoint
    density_ratio: float
    isotropic_cloud_aggregate_density: float
    nematic_shadow_aggregate_density: float
    required_aggregate_excess_coefficient: float
    required_molecular_excess_coefficient: float
    nematic_molecular_excess_quadratic_coefficient: float
    required_osmotic_offset: float
    baseline_residual: Chapter5INCoexistenceResidual
    closed_residual: Chapter5INCoexistenceResidual


@dataclass(frozen=True)
class Chapter5NearCriticalPressureActiveCloudTargetDiagnostic:
    """Near-critical cloud target requiring a pressure-active reservoir term."""

    source: Chapter5NearCriticalKNReplayDiagnostic
    target_density_ratio: float
    points: Tuple[Chapter5NearCriticalPressureActiveCloudTargetPoint, ...]
    closed_density_ratios: np.ndarray
    required_aggregate_excess_coefficients: np.ndarray
    required_molecular_excess_coefficients: np.ndarray
    required_osmotic_offsets: np.ndarray
    max_closed_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalOneLatentPressureActiveReplayPoint:
    """One near-critical pressure-active target replayed from a latent coordinate."""

    source: Chapter5NearCriticalPressureActiveCloudTargetPoint
    latent_coordinate: float
    fitted_aggregate_excess_coefficient: float
    fitted_molecular_excess_coefficient: float
    fitted_osmotic_offset: float
    aggregate_excess_error: float
    molecular_excess_error: float
    osmotic_offset_error: float
    replayed_residual: Chapter5INCoexistenceResidual
    max_replayed_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalOneLatentPressureActiveReplay:
    """One-coordinate replay of near-critical pressure-active cloud targets."""

    target: Chapter5NearCriticalPressureActiveCloudTargetDiagnostic
    points: Tuple[Chapter5NearCriticalOneLatentPressureActiveReplayPoint, ...]
    latent_source: str
    aggregate_intercept: float
    aggregate_slope: float
    molecular_intercept: float
    molecular_slope: float
    osmotic_intercept: float
    osmotic_slope: float
    max_aggregate_excess_error: float
    max_molecular_excess_error: float
    max_osmotic_offset_error: float
    max_parameter_error: float
    max_replayed_residual: float
    latent_monotone_increasing: bool
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5NearCriticalOneLatentStateMap:
    """State-control map for the near-critical one-latent reservoir coordinate."""

    control_name: str
    latent_coordinate: Chapter5MolecularOsmoticTrendFit
    max_fit_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalOneLatentStateMapReplayPoint:
    """One near-critical pressure-active point replayed from a state-predicted z."""

    source: Chapter5NearCriticalOneLatentPressureActiveReplayPoint
    control_value: float
    target_latent_coordinate: float
    predicted_latent_coordinate: float
    latent_coordinate_error: float
    predicted_aggregate_excess_coefficient: float
    predicted_molecular_excess_coefficient: float
    predicted_osmotic_offset: float
    replayed_residual: Chapter5INCoexistenceResidual
    max_replayed_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalOneLatentStateMapReplay:
    """Near-critical one-latent reservoir replay with z predicted from state."""

    source: Chapter5NearCriticalOneLatentPressureActiveReplay
    state_map: Chapter5NearCriticalOneLatentStateMap
    points: Tuple[Chapter5NearCriticalOneLatentStateMapReplayPoint, ...]
    control_name: str
    max_latent_coordinate_error: float
    max_replayed_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5NearCriticalReservoirStationarityReplayPoint:
    """One near-critical point replayed from a reservoir stationarity equation."""

    source: Chapter5NearCriticalOneLatentPressureActiveReplayPoint
    normalized_control: float
    target_latent_coordinate: float
    predicted_latent_coordinate: float
    latent_coordinate_error: float
    stationarity_residual: float
    replayed_residual: Chapter5INCoexistenceResidual
    max_replayed_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalReservoirStationarityReplay:
    """Replay of near-critical reservoir targets from one stationarity law."""

    source: Chapter5NearCriticalOneLatentPressureActiveReplay
    stationarity_model: str
    gamma: float
    control_min: float
    control_max: float
    points: Tuple[Chapter5NearCriticalReservoirStationarityReplayPoint, ...]
    max_latent_coordinate_error: float
    max_stationarity_residual: float
    max_replayed_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5NearCriticalReservoirPotentialPoint:
    """Reservoir potential diagnostics at one stationarity point."""

    source: Chapter5NearCriticalReservoirStationarityReplayPoint
    potential_value: float
    gradient: float
    curvature: float
    endpoint_energy_excess: float


@dataclass(frozen=True)
class Chapter5NearCriticalReservoirPotentialDiagnostic:
    """Potential whose Euler-Lagrange equation gives the reservoir stationarity."""

    source: Chapter5NearCriticalReservoirStationarityReplay
    potential_name: str
    points: Tuple[Chapter5NearCriticalReservoirPotentialPoint, ...]
    max_gradient_magnitude: float
    min_curvature: float
    max_endpoint_energy_excess: float
    stable: bool


@dataclass(frozen=True)
class Chapter5NearCriticalSaltActivityMapPoint:
    """One near-critical stationarity point embedded in log salt activity."""

    source: Chapter5NearCriticalReservoirStationarityReplayPoint
    salt_activity: float
    reconstructed_latent_coordinate: float
    latent_coordinate_error: float
    replayed_residual: Chapter5INCoexistenceResidual
    max_replayed_residual: float


@dataclass(frozen=True)
class Chapter5NearCriticalSaltActivityMap:
    """Log salt-activity map for the near-critical reservoir coordinate."""

    source: Chapter5NearCriticalReservoirStationarityReplay
    map_name: str
    salt_activity_min: float
    salt_activity_max: float
    points: Tuple[Chapter5NearCriticalSaltActivityMapPoint, ...]
    salt_activities: np.ndarray
    reconstructed_latent_coordinates: np.ndarray
    max_reconstructed_latent_error: float
    max_replayed_residual: float
    within_tolerance: bool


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


@dataclass(frozen=True)
class Chapter5SinglePhaseRootResult:
    """Newton solve record for a single-phase Chapter 5 residual root."""

    field: np.ndarray
    beta_lambda_1: float
    residual_norm_history: Tuple[float, ...]
    scalar_residual_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    p2_amplitude: float
    anisotropy_norm: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5BranchPoint:
    """One point on a continued Chapter 5 single-phase branch."""

    d_rho: float
    field: np.ndarray
    beta_lambda_1: float
    residual_norm: float
    scalar_residual: float
    p2_amplitude: float
    anisotropy_norm: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5BranchContinuationResult:
    """Natural-parameter continuation record for Chapter 5 root solves."""

    points: Tuple[Chapter5BranchPoint, ...]
    converged: bool


@dataclass(frozen=True)
class Chapter5FieldLegendreModeDiagnostic:
    """Even Legendre-mode representation of a Chapter 5 field H(mu)."""

    degrees: Tuple[int, ...]
    coefficients: np.ndarray
    reconstruction: np.ndarray
    residual: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5ModalResidual:
    """Projected Chapter 5 residual in a finite even-Legendre basis."""

    degrees: Tuple[int, ...]
    coefficients: np.ndarray
    beta_lambda_1: float
    field: np.ndarray
    modal_residuals: np.ndarray
    scalar_residual: float
    vector: np.ndarray
    max_abs_modal_residual: float
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5ModalSelfConsistencyLedger:
    """Term-by-term ledger for the finite Chapter 5 modal equations."""

    degrees: Tuple[int, ...]
    field_equation: str
    lambda_equation: str
    beta: float
    stacking_energy: float
    d_rho: float
    beta_lambda_1: float
    modal_left_coefficients: np.ndarray
    modal_update_coefficients: np.ndarray
    modal_residuals: np.ndarray
    scalar_residual: float
    stacking_term: float
    excluded_term: float
    log_partition_sum: float
    length_partition_factors: np.ndarray
    length_probabilities: np.ndarray
    h_excl_squared: float
    max_abs_modal_residual: float
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5ModalRootResult:
    """Newton solve record for a finite-modal Chapter 5 residual root."""

    degrees: Tuple[int, ...]
    coefficients: np.ndarray
    beta_lambda_1: float
    residual: Chapter5ModalResidual
    residual_norm_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5ModalBranchPoint:
    """One point on a directly continued Chapter 5 modal branch."""

    d_rho: float
    root: Chapter5ModalRootResult


@dataclass(frozen=True)
class Chapter5ModalBranchContinuationResult:
    """Direct continuation record for Chapter 5 modal roots."""

    degrees: Tuple[int, ...]
    points: Tuple[Chapter5ModalBranchPoint, ...]
    converged: bool


@dataclass(frozen=True)
class Chapter5ModalCutoffRefinementPoint:
    """One modal root in a mode-cutoff refinement scan."""

    max_degree: int
    root: Chapter5ModalRootResult
    max_low_mode_coefficient_error: float
    beta_lambda_error: float
    max_abs_residual: float
    converged: bool


@dataclass(frozen=True)
class Chapter5ModalCutoffRefinement:
    """Mode-cutoff refinement diagnostic for Chapter 5 modal roots."""

    points: Tuple[Chapter5ModalCutoffRefinementPoint, ...]
    reference_max_degree: int
    reference_coefficients: np.ndarray
    reference_beta_lambda_1: float
    max_low_mode_coefficient_error: float
    max_beta_lambda_error: float


@dataclass(frozen=True)
class Chapter5ModalGridRefinementPoint:
    """One modal root in an angular-grid refinement scan."""

    grid_points: int
    branch_converged: bool
    root: Chapter5ModalRootResult
    max_coefficient_error: float
    beta_lambda_error: float


@dataclass(frozen=True)
class Chapter5ModalGridRefinement:
    """Angular-grid refinement diagnostic for Chapter 5 modal roots."""

    points: Tuple[Chapter5ModalGridRefinementPoint, ...]
    reference_grid_points: int
    reference_coefficients: np.ndarray
    reference_beta_lambda_1: float
    max_coefficient_error: float
    max_beta_lambda_error: float


@dataclass(frozen=True)
class Chapter5ModalLengthRefinementPoint:
    """One modal root in a length-cutoff refinement scan."""

    lmax: int
    branch_converged: bool
    root: Chapter5ModalRootResult
    max_coefficient_error: float
    beta_lambda_error: float


@dataclass(frozen=True)
class Chapter5ModalLengthRefinement:
    """Length-cutoff refinement diagnostic for Chapter 5 modal roots."""

    points: Tuple[Chapter5ModalLengthRefinementPoint, ...]
    reference_lmax: int
    reference_coefficients: np.ndarray
    reference_beta_lambda_1: float
    d_rho_values: Tuple[float, ...]
    max_coefficient_error: float
    max_beta_lambda_error: float


@dataclass(frozen=True)
class Chapter5SinglePhaseFreeEnergyDiagnostic:
    """Reduced single-phase free-energy components for a Chapter 5 root."""

    d_rho: float
    excluded_volume_scale: float
    beta_lambda_1: float
    reduced_free_energy: float
    stacking_term: float
    aggregate_entropy: float
    orientational_entropy: float
    excluded_volume_term: float
    h_excl_squared: float
    mean_length: float
    p2_amplitude: float
    anisotropy_norm: float
    field_residual_norm: float
    scalar_residual: float
    lengths: np.ndarray
    length_probabilities: np.ndarray
    onsager_b_matrix: np.ndarray
    internal_log_factors: np.ndarray


@dataclass(frozen=True)
class Chapter5BranchFreeEnergyEntry:
    """Isotropic/nematic free-energy diagnostic pair at one d_rho value."""

    d_rho: float
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic
    free_energy_difference: float


@dataclass(frozen=True)
class Chapter5BranchFreeEnergyComparison:
    """Free-energy diagnostic table for a continued Chapter 5 branch."""

    entries: Tuple[Chapter5BranchFreeEnergyEntry, ...]


@dataclass(frozen=True)
class Chapter5FreeEnergyDerivativeContribution:
    """One phase-free-energy term and the derivatives it induces."""

    name: str
    free_energy_density: float
    chemical_potential_shifts: np.ndarray
    pressure_shift: float


@dataclass(frozen=True)
class Chapter5CoexistencePhaseState:
    """One phase state for the Chapter 5 I-N coexistence residual scaffold."""

    aggregate_density: float
    molecule_density: float
    free_energy_density: float
    osmotic_pressure: float
    pressure_from_free_energy: float
    orientation_excess_quadratic_coefficient: float
    orientation_excess_free_energy_density: float
    kernel_excess_quadratic_coefficient: float
    kernel_excess_free_energy_density: float
    length_resolved_kernel_excess_coefficient: float
    length_resolved_kernel_excess_free_energy_density: float
    parsons_lee_excluded_volume_coefficient: float
    parsons_lee_packing_length_scale: float
    parsons_lee_packing_fraction: float
    parsons_lee_excluded_volume_free_energy_density: float
    unified_excluded_volume_coefficient: float
    unified_maier_saupe_strength: float
    unified_excluded_volume_free_energy_density: float
    unified_meanfield_free_energy_density: float
    aggregate_excess_coefficient: float
    aggregate_excess_free_energy_density: float
    molecular_excess_coefficient: float
    molecular_excess_quadratic_coefficient: float
    molecular_excess_free_energy_density: float
    osmotic_offset_free_energy_density: float
    derivative_contributions: Tuple[Chapter5FreeEnergyDerivativeContribution, ...]
    lengths: np.ndarray
    length_probabilities: np.ndarray
    aggregate_count_densities: np.ndarray
    aggregate_chemical_potentials: np.ndarray
    stationarity_values: np.ndarray
    stationarity_constant: float
    stationarity_residual: float
    mean_length: float
    beta_lambda_1: float
    p2_amplitude: float
    anisotropy_norm: float


@dataclass(frozen=True)
class Chapter5INCoexistenceResidual:
    """First explicit residual targets for Chapter 5 I-N coexistence."""

    lengths: np.ndarray
    chemical_potential_residuals: np.ndarray
    max_chemical_potential_residual: float
    pressure_residual: float
    global_molecule_residual: float
    phase_fraction_residual: float
    nematic_fraction: float
    nematic_linear_shift: float
    total_molecule_density: float
    chemical_potential_projection: LengthResidualProjection


@dataclass(frozen=True)
class Chapter5INCoexistenceDerivativeContribution:
    """One free-energy term's contribution to I-N common-tangent residuals."""

    name: str
    isotropic_free_energy_density: float
    nematic_free_energy_density: float
    free_energy_density_difference: float
    chemical_potential_residuals: np.ndarray
    max_abs_chemical_potential_residual: float
    isotropic_pressure_shift: float
    nematic_pressure_shift: float
    pressure_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalResidual:
    """Length-resolved parent-distribution residual for a Chapter 5 binodal."""

    lengths: np.ndarray
    parent_aggregate_densities: np.ndarray
    mixture_aggregate_densities: np.ndarray
    lever_rule_residuals: np.ndarray
    max_lever_rule_residual: float
    parent_molecule_density: float
    mixture_molecule_density: float
    global_molecule_residual: float
    chemical_potential_residuals: np.ndarray
    max_chemical_potential_residual: float
    pressure_residual: float
    nematic_fraction: float
    phase_fraction_residual: float
    isotropic_stationarity_residual: float
    nematic_stationarity_residual: float
    max_stationarity_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalResidualVector:
    """Solver-ready fixed-ODF parent-binodal residual vector."""

    isotropic: Chapter5CoexistencePhaseState
    nematic: Chapter5CoexistencePhaseState
    residual: Chapter5ParentBinodalResidual
    log_isotropic_aggregate_densities: np.ndarray
    log_nematic_aggregate_densities: np.ndarray
    nematic_fraction_logit: float
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalAffineReservoirCalibration:
    """Affine reservoir controls needed by a full length-resolved binodal residual."""

    source_residual: Chapter5ParentBinodalResidual
    chemical_potential_projection: LengthResidualProjection
    nematic_aggregate_excess_coefficient: float
    nematic_molecular_excess_coefficient: float
    nematic_osmotic_offset_free_energy_density: float
    corrected_chemical_potential_residuals: np.ndarray
    max_corrected_chemical_potential_residual: float
    corrected_pressure_residual: float
    max_corrected_binodal_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalAffineReservoirBranchPoint:
    """One branch point in the full-length affine reservoir target scan."""

    d_rho: float
    isotropic: Chapter5CoexistencePhaseState
    nematic: Chapter5CoexistencePhaseState
    parent_aggregate_densities: np.ndarray
    calibration: Chapter5ParentBinodalAffineReservoirCalibration
    fractionation_ratio: float


@dataclass(frozen=True)
class Chapter5ParentBinodalAffineReservoirBranch:
    """Full-length affine reservoir targets along a Chapter 5 branch."""

    points: Tuple[Chapter5ParentBinodalAffineReservoirBranchPoint, ...]
    isotropic_aggregate_density: float
    nematic_aggregate_density: float
    nematic_fraction: float
    max_corrected_chemical_potential_residual: float
    max_corrected_binodal_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalFractionationLedgerPoint:
    """Length-distribution enrichment at one affine-reservoir branch point."""

    d_rho: float
    lengths: np.ndarray
    isotropic_length_probabilities: np.ndarray
    nematic_length_probabilities: np.ndarray
    enrichment_ratios: np.ndarray
    log_enrichment_slope: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    short_aggregate_depleted: bool
    long_aggregate_enriched: bool
    long_aggregate_enrichment_monotone: bool
    max_corrected_binodal_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalFractionationLedger:
    """Branch-level length-fractionation ledger for a Chapter 5 binodal scaffold."""

    points: Tuple[Chapter5ParentBinodalFractionationLedgerPoint, ...]
    min_fractionation_ratio: float
    max_fractionation_ratio: float
    fractionation_monotone_increasing: bool
    all_long_aggregate_enrichment_monotone: bool
    max_corrected_binodal_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalFixedODFRoot:
    """Finite-difference Gauss-Newton solve of the fixed-ODF parent residual."""

    result: Chapter5ParentBinodalResidualVector
    residual_norm_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5ParentBinodalModalResidualVector:
    """Parent-binodal vector augmented with nematic modal stationarity."""

    binodal: Chapter5ParentBinodalResidualVector
    modal: Chapter5ModalResidual
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5ParentBinodalModalRoot:
    """Finite-difference solve of parent-binodal plus modal stationarity."""

    result: Chapter5ParentBinodalModalResidualVector
    residual_norm_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5ParentBinodalBoundaryCollapseDiagnostic:
    """Route a parent-binodal boundary collapse to the cloud/shadow problem."""

    classification: str
    recommended_next_problem: str
    majority_phase: str
    minority_phase: str
    nematic_fraction: float
    distance_to_nearest_boundary: float
    boundary_hit: bool
    chemical_potential_closed: bool
    pressure_closed: bool
    lever_rule_closed: bool
    modal_stationarity_closed: bool
    max_chemical_potential_residual: float
    pressure_residual: float
    max_lever_rule_residual: float
    max_stationarity_residual: float
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5CloudShadowBoundaryResidual:
    """Cloud/shadow residual obtained from a parent-binodal boundary root."""

    problem: str
    residual_kind: str
    cloud_phase: str
    shadow_phase: str
    cloud_fraction_at_parent_boundary: float
    shadow_fraction_at_parent_boundary: float
    lengths: np.ndarray
    cloud_aggregate_densities: np.ndarray
    shadow_aggregate_densities: np.ndarray
    parent_aggregate_densities: np.ndarray
    parent_cloud_distribution_residuals: np.ndarray
    max_parent_cloud_distribution_residual: float
    cloud_mean_length: float
    shadow_mean_length: float
    fractionation_ratio: float
    cloud_total_molecule_density: float
    shadow_total_molecule_density: float
    chemical_potential_residuals: np.ndarray
    max_chemical_potential_residual: float
    pressure_residual: float
    derivative_contributions: Tuple[Chapter5INCoexistenceDerivativeContribution, ...]
    residual_vector: np.ndarray
    max_abs_residual: float
    cloud_stationarity_residual: float
    shadow_stationarity_residual: float
    max_stationarity_residual: float


@dataclass(frozen=True)
class Chapter5CloudShadowOsmoticPressureClosure:
    """Osmotic offset target that closes a cloud/shadow pressure residual."""

    source: Chapter5CloudShadowBoundaryResidual
    offset_phase: str
    offset_phase_name: str
    untouched_phase_name: str
    pressure_sign_convention: str
    required_osmotic_offset_free_energy_density: float
    original_pressure_residual: float
    corrected_pressure_residual: float
    corrected_chemical_potential_residuals: np.ndarray
    max_corrected_chemical_potential_residual: float
    max_corrected_cloud_shadow_residual: float
    max_parent_cloud_distribution_residual: float
    interpretation: str


@dataclass(frozen=True)
class Chapter5CloudShadowPhysicalResponseSummary:
    """Physical-response summary for a boundary cloud/shadow residual."""

    problem: str
    dominant_pressure_term: str
    dominant_chemical_potential_term: str
    base_pressure_residual: float
    optional_control_pressure_residual: float
    max_base_chemical_potential_residual: float
    max_optional_control_chemical_potential_residual: float
    required_cloud_osmotic_offset: float
    pressure_closure_strategy: str
    pressure_residual_accounted: bool
    chemical_potential_residual_accounted: bool
    next_physical_target: str


@dataclass(frozen=True)
class Chapter5CloudShadowUnifiedReservoirReplay:
    """Replay a unified reservoir offset on a Chapter 5 cloud/shadow residual."""

    source_residual: Chapter5CloudShadowBoundaryResidual
    reservoir: object
    offset_phase: str
    offset_phase_name: str
    untouched_phase_name: str
    binding_law: str
    required_order_coupling: float
    applied_osmotic_offset_free_energy_density: float
    original_pressure_residual: float
    corrected_pressure_residual: float
    corrected_chemical_potential_residuals: np.ndarray
    max_corrected_chemical_potential_residual: float
    max_corrected_cloud_shadow_residual: float
    pressure_target_closed: bool
    chemical_potentials_preserved: bool
    compatible_with_pressure_only_target: bool
    interpretation: str
    next_derivation_target: str


@dataclass(frozen=True)
class Chapter5CloudShadowUnifiedReservoirMechanism:
    """Bridge from Chapter 5 cloud/shadow residual to a unified reservoir model."""

    source_residual: Chapter5CloudShadowBoundaryResidual
    summary: Chapter5CloudShadowPhysicalResponseSummary
    ledger: object
    reservoir: object
    replay: Chapter5CloudShadowUnifiedReservoirReplay
    closes_pressure_without_mu_distortion: bool
    next_derivation_target: str


@dataclass(frozen=True)
class Chapter5LowOrderCoexistenceRootResult:
    """Closed low-order I-N residual with an explicit linear length shift."""

    isotropic: Chapter5CoexistencePhaseState
    nematic: Chapter5CoexistencePhaseState
    residual: Chapter5INCoexistenceResidual
    aggregate_density: float
    nematic_linear_shift: float
    converged: bool


@dataclass(frozen=True)
class Chapter5NematicLengthPenaltyCorrection:
    """A length-proportional nematic excess chemical-potential correction."""

    kind: str
    strength: float
    lengths: np.ndarray
    chemical_potential_shifts: np.ndarray


@dataclass(frozen=True)
class Chapter5PhysicalCoexistenceRootResult:
    """Low-order coexistence root with an explicitly named physical correction."""

    isotropic: Chapter5CoexistencePhaseState
    nematic: Chapter5CoexistencePhaseState
    residual: Chapter5INCoexistenceResidual
    aggregate_density: float
    correction: Chapter5NematicLengthPenaltyCorrection
    converged: bool


@dataclass(frozen=True)
class Chapter5ParsonsLeeLengthPenaltyCorrection:
    """Finite-density quadratic length penalty matched to a low-order target."""

    kind: str
    packing_fraction: float
    excess_scale: float
    parsons_lee_scale: float
    strength: float
    length_scale: float
    lengths: np.ndarray
    raw_chemical_potential_shifts: np.ndarray
    gauge_adjusted_chemical_potential_shifts: np.ndarray
    raw_affine_projection: AffineLengthProjection
    gauge_adjusted_affine_projection: AffineLengthProjection


@dataclass(frozen=True)
class Chapter5ParsonsLeeLengthPenaltyDiagnostic:
    """Chapter 5 coexistence diagnostic for a Parsons-Lee length correction."""

    isotropic: Chapter5CoexistencePhaseState
    nematic: Chapter5CoexistencePhaseState
    uncorrected_residual: Chapter5INCoexistenceResidual
    corrected_chemical_potential_residuals: np.ndarray
    corrected_projection: LengthResidualProjection
    max_corrected_chemical_potential_residual: float
    aggregate_density: float
    target_linear_shift: float
    correction: Chapter5ParsonsLeeLengthPenaltyCorrection
    low_order_converged: bool


@dataclass(frozen=True)
class Chapter5ScreenedCrowdingPenaltyDiagnostic:
    """Chapter 5 coexistence diagnostic for a screened crowding penalty."""

    isotropic: Chapter5CoexistencePhaseState
    nematic: Chapter5CoexistencePhaseState
    uncorrected_residual: Chapter5INCoexistenceResidual
    corrected_chemical_potential_residuals: np.ndarray
    corrected_projection: LengthResidualProjection
    max_corrected_chemical_potential_residual: float
    aggregate_density: float
    target_linear_shift: float
    correction: ScreenedNematicPenaltyFit
    low_order_converged: bool


@dataclass(frozen=True)
class Chapter5PositivePenaltyCoexistenceDiagnostic:
    """Chapter 5 coexistence diagnostic for a switchable positive penalty."""

    isotropic: Chapter5CoexistencePhaseState
    nematic: Chapter5CoexistencePhaseState
    uncorrected_residual: Chapter5INCoexistenceResidual
    corrected_residual: Chapter5INCoexistenceResidual
    corrected_projection: LengthResidualProjection
    max_corrected_chemical_potential_residual: float
    aggregate_density: float
    target_linear_shift: float
    correction: PositiveNematicPenaltyFit
    low_order_converged: bool


@dataclass(frozen=True)
class Chapter5PositivePenaltyBranchPoint:
    """One switched positive-penalty coexistence diagnostic along a branch."""

    d_rho: float
    correction_kind: str
    shape_parameter_name: str
    shape_parameter: float
    low_order_converged: bool
    target_linear_shift: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    aggregate_density: float
    max_corrected_chemical_potential_residual: float
    corrected_constant: float
    corrected_linear: float


@dataclass(frozen=True)
class Chapter5PositivePenaltyBranchContinuation:
    """Switched positive-penalty diagnostics across a Chapter 5 branch."""

    points: Tuple[Chapter5PositivePenaltyBranchPoint, ...]
    penalty_kind: str
    shape_parameter: Optional[float]
    total_molecule_density: float
    nematic_fraction: float
    low_order_converged: bool


@dataclass(frozen=True)
class Chapter5DensityFractionFamilyPoint:
    """One point on the density/fraction coexistence family."""

    nematic_fraction: float
    aggregate_density: float
    total_molecule_density: float
    pressure_residual: float
    phase_fraction_residual: float
    low_order_converged: bool
    target_linear_shift: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    max_corrected_chemical_potential_residual: float


@dataclass(frozen=True)
class Chapter5DensityFractionCoexistenceFamily:
    """Degenerate coexistence family under the reduced ideal-pressure scaffold."""

    points: Tuple[Chapter5DensityFractionFamilyPoint, ...]
    aggregate_density: float
    penalty_kind: str
    shape_parameter: Optional[float]
    is_degenerate: bool


@dataclass(frozen=True)
class Chapter5LowOrderDensityFractionResidual:
    """Four low-order residuals for a density/fraction coexistence root."""

    isotropic_aggregate_density: float
    nematic_aggregate_density: float
    nematic_fraction: float
    total_molecule_density: float
    nematic_linear_shift: float
    pressure_quadratic_coefficient: float
    excess_free_energy_quadratic_coefficient: float
    orientation_excess_quadratic_coefficient: float
    kernel_excess_quadratic_coefficient: float
    length_resolved_kernel_excess_coefficient: float
    parsons_lee_excluded_volume_coefficient: float
    parsons_lee_packing_length_scale: float
    parsons_lee_packing_fraction_isotropic: float
    parsons_lee_packing_fraction_nematic: float
    unified_excluded_volume_coefficient: float
    unified_maier_saupe_strength: float
    isotropic_molecular_excess_coefficient: float
    nematic_molecular_excess_coefficient: float
    isotropic_molecular_excess_quadratic_coefficient: float
    nematic_molecular_excess_quadratic_coefficient: float
    isotropic_osmotic_offset_free_energy_density: float
    nematic_osmotic_offset_free_energy_density: float
    pressure_residual: float
    global_molecule_residual: float
    phase_fraction_residual: float
    chemical_potential_constant_residual: float
    chemical_potential_linear_residual: float
    max_abs_residual: float
    residual_vector: np.ndarray


@dataclass(frozen=True)
class Chapter5ParsonsLeeDensityFractionScan:
    """Parameter scan for the Parsons-Lee density/fraction residual."""

    points: Tuple[Chapter5LowOrderDensityFractionResidual, ...]
    best: Chapter5LowOrderDensityFractionResidual


@dataclass(frozen=True)
class Chapter5MolecularQuadraticDensityFractionRoot:
    """Attempted density/fraction root with a quadratic molecular excess term."""

    isotropic_aggregate_density: float
    nematic_aggregate_density: float
    nematic_fraction: float
    total_molecule_density: float
    nematic_molecular_excess_coefficient: float
    nematic_molecular_excess_quadratic_coefficient: float
    residual: Chapter5LowOrderDensityFractionResidual
    residual_norm_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool
    boundary_hit: bool


@dataclass(frozen=True)
class Chapter5MolecularOsmoticClosureBranchPoint:
    """Required molecular/osmotic closure parameters at one branch point."""

    d_rho: float
    aggregate_density: float
    nematic_fraction: float
    total_molecule_density: float
    target_linear_shift: float
    nematic_molecular_excess_coefficient: float
    nematic_molecular_excess_quadratic_coefficient: float
    nematic_osmotic_offset_free_energy_density: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    pressure_residual: float
    global_molecule_residual: float
    chemical_potential_constant_residual: float
    chemical_potential_linear_residual: float
    max_abs_residual: float
    closed: bool


@dataclass(frozen=True)
class Chapter5MolecularOsmoticClosureBranch:
    """Required molecular/osmotic closure parameters along a branch."""

    points: Tuple[Chapter5MolecularOsmoticClosureBranchPoint, ...]
    aggregate_density: float
    nematic_fraction: float
    nematic_molecular_excess_quadratic_coefficient: float
    closed: bool


@dataclass(frozen=True)
class Chapter5UnifiedResidualShiftBranchPoint:
    """Residual shifts from fixed-ODF unified terms at one branch point."""

    d_rho: float
    aggregate_density: float
    nematic_fraction: float
    total_molecule_density: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    baseline_pressure_residual: float
    baseline_linear_residual: float
    excluded_volume_pressure_shift: float
    excluded_volume_linear_shift: float
    maier_saupe_pressure_shift: float
    maier_saupe_linear_shift: float


@dataclass(frozen=True)
class Chapter5UnifiedResidualShiftBranch:
    """Branch scan of unified fixed-ODF residual shifts."""

    points: Tuple[Chapter5UnifiedResidualShiftBranchPoint, ...]
    aggregate_density: float
    nematic_fraction: float
    excluded_volume_coefficient: float
    maier_saupe_strength: float


@dataclass(frozen=True)
class Chapter5UnifiedExcludedTargetMatchPoint:
    """Required unified excluded-volume coefficient at one branch point."""

    d_rho: float
    aggregate_density: float
    nematic_fraction: float
    total_molecule_density: float
    target_linear_shift: float
    excluded_linear_response_per_coefficient: float
    excluded_pressure_response_per_coefficient: float
    required_excluded_volume_coefficient: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float
    physically_admissible: bool


@dataclass(frozen=True)
class Chapter5UnifiedExcludedTargetMatchBranch:
    """Target-match scan for the unified excluded-volume coefficient."""

    points: Tuple[Chapter5UnifiedExcludedTargetMatchPoint, ...]
    aggregate_density: float
    nematic_fraction: float
    response_coefficient: float
    physically_admissible: bool


@dataclass(frozen=True)
class Chapter5MolecularOsmoticTrendFit:
    """Low-order trend fit for one required molecular/osmotic closure parameter."""

    control_name: str
    response_name: str
    control_origin: float
    intercept: float
    slope: float
    curvature: float
    fitted_values: np.ndarray
    fit_residuals: np.ndarray
    max_fit_residual: float


@dataclass(frozen=True)
class Chapter5MolecularOsmoticClosureTrendFits:
    """Low-order trend fits for the molecular/osmotic closure branch."""

    control_name: str
    target_linear_shift: Chapter5MolecularOsmoticTrendFit
    nematic_molecular_excess_coefficient: Chapter5MolecularOsmoticTrendFit
    nematic_osmotic_offset_free_energy_density: Chapter5MolecularOsmoticTrendFit
    max_fit_residual: float


@dataclass(frozen=True)
class Chapter5AffineReservoirTrendFits:
    """Low-order trend fits for full-length affine reservoir branch targets."""

    control_name: str
    nematic_aggregate_excess_coefficient: Chapter5MolecularOsmoticTrendFit
    nematic_molecular_excess_coefficient: Chapter5MolecularOsmoticTrendFit
    nematic_osmotic_offset_free_energy_density: Chapter5MolecularOsmoticTrendFit
    max_fit_residual: float


@dataclass(frozen=True)
class Chapter5AffineReservoirTrendReplayPoint:
    """One branch point replayed through fitted affine-reservoir response functions."""

    d_rho: float
    control_value: float
    fractionation_ratio: float
    target_nematic_aggregate_excess_coefficient: float
    predicted_nematic_aggregate_excess_coefficient: float
    aggregate_excess_error: float
    target_nematic_molecular_excess_coefficient: float
    predicted_nematic_molecular_excess_coefficient: float
    molecular_excess_error: float
    target_nematic_osmotic_offset_free_energy_density: float
    predicted_nematic_osmotic_offset_free_energy_density: float
    osmotic_offset_error: float
    residual: Chapter5ParentBinodalResidual
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5AffineReservoirTrendReplayBranch:
    """Branch replay of fitted affine-reservoir response functions."""

    points: Tuple[Chapter5AffineReservoirTrendReplayPoint, ...]
    control_name: str
    isotropic_aggregate_density: float
    nematic_aggregate_density: float
    nematic_fraction: float
    max_parameter_fit_residual: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5OneLatentAffineReservoirFitPoint:
    """One affine-reservoir target represented by a shared latent coordinate."""

    d_rho: float
    latent_coordinate: float
    fractionation_ratio: float
    target_nematic_aggregate_excess_coefficient: float
    fitted_nematic_aggregate_excess_coefficient: float
    aggregate_excess_error: float
    target_nematic_molecular_excess_coefficient: float
    fitted_nematic_molecular_excess_coefficient: float
    molecular_excess_error: float
    target_nematic_osmotic_offset_free_energy_density: float
    fitted_nematic_osmotic_offset_free_energy_density: float
    osmotic_offset_error: float


@dataclass(frozen=True)
class Chapter5OneLatentAffineReservoirFit:
    """One-coordinate fit for `a_N`, `k_N`, and `omega_N` branch targets."""

    points: Tuple[Chapter5OneLatentAffineReservoirFitPoint, ...]
    latent_source: str
    aggregate_intercept: float
    aggregate_slope: float
    molecular_intercept: float
    molecular_slope: float
    osmotic_intercept: float
    osmotic_slope: float
    max_aggregate_excess_error: float
    max_molecular_excess_error: float
    max_osmotic_offset_error: float
    max_parameter_error: float
    latent_monotone_increasing: bool


@dataclass(frozen=True)
class Chapter5OneLatentAffineReservoirStateMap:
    """State-control map for the one-latent affine reservoir coordinate."""

    control_name: str
    latent_coordinate: Chapter5MolecularOsmoticTrendFit
    max_fit_residual: float


@dataclass(frozen=True)
class Chapter5OneLatentAffineReservoirStateReplayPoint:
    """One branch point replayed from a predicted latent coordinate."""

    d_rho: float
    control_value: float
    target_latent_coordinate: float
    predicted_latent_coordinate: float
    latent_coordinate_error: float
    predicted_nematic_aggregate_excess_coefficient: float
    predicted_nematic_molecular_excess_coefficient: float
    predicted_nematic_osmotic_offset_free_energy_density: float
    residual: Chapter5ParentBinodalResidual
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5OneLatentAffineReservoirStateReplay:
    """Parent-binodal replay using a state-predicted one-latent reservoir."""

    points: Tuple[Chapter5OneLatentAffineReservoirStateReplayPoint, ...]
    control_name: str
    fit: Chapter5OneLatentAffineReservoirFit
    state_map: Chapter5OneLatentAffineReservoirStateMap
    max_latent_coordinate_error: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5StateDependentMolecularOsmoticBranchPoint:
    """One replayed state-dependent molecular/osmotic closure point."""

    d_rho: float
    control_value: float
    total_molecule_density: float
    target_linear_shift: float
    predicted_target_linear_shift: float
    predicted_nematic_molecular_excess_coefficient: float
    predicted_nematic_osmotic_offset_free_energy_density: float
    pressure_residual: float
    global_molecule_residual: float
    chemical_potential_constant_residual: float
    chemical_potential_linear_residual: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5StateDependentMolecularOsmoticBranch:
    """Replay of a fitted state-dependent molecular/osmotic closure."""

    points: Tuple[Chapter5StateDependentMolecularOsmoticBranchPoint, ...]
    control_name: str
    aggregate_density: float
    nematic_fraction: float
    nematic_molecular_excess_quadratic_coefficient: float
    tolerance: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5EffectiveStackingSolventMechanismPoint:
    """Effective-stacking interpretation of one molecular/osmotic replay point."""

    d_rho: float
    control_value: float
    effective_stacking_energy_shift: float
    effective_stacking_energy: float
    beta_effective_stacking_shift: float
    solvent_grand_potential_offset: float
    solvent_pressure_offset: float
    pressure_residual: float
    chemical_potential_linear_residual: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5EffectiveStackingSolventMechanism:
    """Effective-stacking/solvent interpretation of a branch closure target."""

    points: Tuple[Chapter5EffectiveStackingSolventMechanismPoint, ...]
    beta: float
    base_stacking_energy: float
    control_name: str
    tolerance: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5OneLatentReservoirCouplingPoint:
    """One point in a one-latent reservoir coupling fit."""

    d_rho: float
    latent_coordinate: float
    effective_stacking_energy_shift: float
    solvent_grand_potential_offset: float
    fitted_solvent_grand_potential_offset: float
    fit_residual: float


@dataclass(frozen=True)
class Chapter5OneLatentReservoirCoupling:
    """Linear coupling between stacking shift and solvent grand-potential offset."""

    points: Tuple[Chapter5OneLatentReservoirCouplingPoint, ...]
    control_name: str
    response_name: str
    intercept: float
    slope: float
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5ScreeningReservoirMapPoint:
    """One cloud point embedded in a finite screening coordinate."""

    d_rho: float
    required_latent_coordinate: float
    physical_coordinate: float
    reconstructed_latent_coordinate: float
    reconstruction_error: float


@dataclass(frozen=True)
class Chapter5ScreeningReservoirMap:
    """Logit-response map from finite physical coordinate to effective reservoir z."""

    points: Tuple[Chapter5ScreeningReservoirMapPoint, ...]
    physical_coordinate_min: float
    physical_coordinate_max: float
    effective_latent_min: float
    effective_latent_max: float
    lower_latent_extension: float
    upper_latent_extension: float
    logit_intercept: float
    logit_susceptibility: float
    max_reconstruction_error: float


@dataclass(frozen=True)
class Chapter5SaltLogReservoirMapPoint:
    """One cloud point embedded in a logarithmic ionic-strength coordinate."""

    d_rho: float
    required_latent_coordinate: float
    ionic_strength_mM: float
    reconstructed_latent_coordinate: float
    reconstruction_error: float


@dataclass(frozen=True)
class Chapter5SaltLogReservoirMap:
    """Log ionic-strength response needed to reproduce effective reservoir z."""

    points: Tuple[Chapter5SaltLogReservoirMapPoint, ...]
    ionic_strength_min_mM: float
    ionic_strength_max_mM: float
    ionic_strength_span_ratio: float
    effective_latent_min: float
    effective_latent_max: float
    log_ionic_strength_intercept: float
    log_ionic_strength_susceptibility: float
    max_reconstruction_error: float


@dataclass(frozen=True)
class Chapter5DebyeLengthReservoirMapPoint:
    """One cloud point embedded in a Debye-length screening coordinate."""

    d_rho: float
    required_latent_coordinate: float
    ionic_strength_mM: float
    debye_length_nm: float
    reconstructed_latent_coordinate: float
    reconstruction_error: float


@dataclass(frozen=True)
class Chapter5DebyeLengthReservoirMap:
    """Log Debye-length response needed to reproduce effective reservoir z."""

    points: Tuple[Chapter5DebyeLengthReservoirMapPoint, ...]
    ionic_strength_min_mM: float
    ionic_strength_max_mM: float
    debye_length_min_nm: float
    debye_length_max_nm: float
    debye_prefactor_nm_sqrt_M: float
    effective_latent_min: float
    effective_latent_max: float
    log_debye_length_intercept: float
    log_debye_length_susceptibility: float
    max_reconstruction_error: float


@dataclass(frozen=True)
class Chapter5ScreenedExponentialReservoirMapPoint:
    """One cloud point fitted by a screened-exponential reservoir response."""

    d_rho: float
    required_latent_coordinate: float
    ionic_strength_mM: float
    debye_length_nm: float
    screened_basis: float
    reconstructed_latent_coordinate: float
    reconstruction_error: float


@dataclass(frozen=True)
class Chapter5ScreenedExponentialReservoirMap:
    """Single-length screened-exponential fit to the effective reservoir z."""

    points: Tuple[Chapter5ScreenedExponentialReservoirMapPoint, ...]
    ionic_strength_min_mM: float
    ionic_strength_max_mM: float
    screening_decay_length_nm: float
    offset: float
    amplitude: float
    max_reconstruction_error: float
    rmse_reconstruction_error: float


@dataclass(frozen=True)
class Chapter5TwoScaleScreenedReservoirMapPoint:
    """One cloud point fitted by a two-scale screened reservoir response."""

    d_rho: float
    required_latent_coordinate: float
    ionic_strength_mM: float
    debye_length_nm: float
    short_screened_basis: float
    long_screened_basis: float
    reconstructed_latent_coordinate: float
    reconstruction_error: float


@dataclass(frozen=True)
class Chapter5TwoScaleScreenedReservoirMap:
    """Two-length screened-exponential fit to the effective reservoir z."""

    points: Tuple[Chapter5TwoScaleScreenedReservoirMapPoint, ...]
    ionic_strength_min_mM: float
    ionic_strength_max_mM: float
    short_decay_length_nm: float
    long_decay_length_nm: float
    offset: float
    short_amplitude: float
    long_amplitude: float
    max_reconstruction_error: float
    rmse_reconstruction_error: float


@dataclass(frozen=True)
class Chapter5TwoScaleScreenedCloudPointReplayPoint:
    """One cloud point replayed with a two-scale screened reservoir coordinate."""

    d_rho: float
    target_latent_coordinate: float
    predicted_latent_coordinate: float
    latent_coordinate_error: float
    predicted_nematic_molecular_excess_coefficient: float
    predicted_nematic_osmotic_offset_free_energy_density: float
    residual: Chapter5LowOrderDensityFractionResidual
    cloud_root_max_abs_residual: float
    predicted_root_residual_increase: float


@dataclass(frozen=True)
class Chapter5TwoScaleScreenedCloudPointReplay:
    """Cloud-point residual replay using a two-scale screened reservoir map."""

    points: Tuple[Chapter5TwoScaleScreenedCloudPointReplayPoint, ...]
    max_latent_coordinate_error: float
    max_abs_residual: float
    max_predicted_root_residual_increase: float


@dataclass(frozen=True)
class Chapter5TwoScaleScreenedFreeEnergyResponsePoint:
    """One cloud point replayed by direct screened free-energy responses."""

    d_rho: float
    target_nematic_molecular_excess_coefficient: float
    predicted_nematic_molecular_excess_coefficient: float
    molecular_excess_error: float
    target_nematic_osmotic_offset_free_energy_density: float
    predicted_nematic_osmotic_offset_free_energy_density: float
    osmotic_offset_error: float
    ionic_strength_mM: float
    debye_length_nm: float
    short_screened_basis: float
    long_screened_basis: float
    residual: Chapter5LowOrderDensityFractionResidual
    cloud_root_max_abs_residual: float
    predicted_root_residual_increase: float


@dataclass(frozen=True)
class Chapter5TwoScaleScreenedFreeEnergyResponse:
    """Direct two-scale screened fit of k_N(lambda_D) and omega_N(lambda_D)."""

    points: Tuple[Chapter5TwoScaleScreenedFreeEnergyResponsePoint, ...]
    short_decay_length_nm: float
    long_decay_length_nm: float
    molecular_coefficients: Tuple[float, float, float]
    osmotic_coefficients: Tuple[float, float, float]
    max_molecular_excess_error: float
    max_osmotic_offset_error: float
    max_abs_residual: float
    max_predicted_root_residual_increase: float


@dataclass(frozen=True)
class Chapter5ScreenedFreeEnergyModel:
    """Two-screened-channel candidate for the nematic excess free energy."""

    short_decay_length_nm: float
    long_decay_length_nm: float
    molecular_baseline: float
    molecular_short_amplitude: float
    molecular_long_amplitude: float
    osmotic_baseline: float
    osmotic_short_amplitude: float
    osmotic_long_amplitude: float


@dataclass(frozen=True)
class Chapter5ScreenedFreeEnergyPrediction:
    """Predicted free-energy coefficients at one Debye length."""

    debye_length_nm: float
    short_screened_basis: float
    long_screened_basis: float
    nematic_molecular_excess_coefficient: float
    nematic_osmotic_offset_free_energy_density: float


@dataclass(frozen=True)
class Chapter5ScreenedFreeEnergyCloudPointRoot:
    """Cloud/shadow root with k_N and omega_N fixed by a screened model."""

    isotropic_cloud_aggregate_density: float
    nematic_shadow_aggregate_density: float
    cloud_total_molecule_density: float
    prediction: Chapter5ScreenedFreeEnergyPrediction
    nematic_molecular_excess_quadratic_coefficient: float
    isotropic_cloud_mean_length: float
    nematic_shadow_mean_length: float
    fractionation_ratio: float
    residual: Chapter5LowOrderDensityFractionResidual
    residual_vector: np.ndarray
    residual_norm_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter5ScreenedFreeEnergyCloudPointBranchPoint:
    """One branch point with screened-model-predicted free-energy coefficients."""

    d_rho: float
    ionic_strength_mM: float
    root: Chapter5ScreenedFreeEnergyCloudPointRoot


@dataclass(frozen=True)
class Chapter5ScreenedFreeEnergyCloudPointBranch:
    """Cloud/shadow branch with coefficients predicted from Debye screening."""

    points: Tuple[Chapter5ScreenedFreeEnergyCloudPointBranchPoint, ...]
    model: Chapter5ScreenedFreeEnergyModel
    nematic_molecular_excess_quadratic_coefficient: float
    max_abs_residual: float
    converged: bool


@dataclass(frozen=True)
class Chapter5ScreenedFreeEnergyMechanismLedger:
    """Sign and salt-trend ledger for a two-channel screened free-energy model."""

    model: Chapter5ScreenedFreeEnergyModel
    ionic_strength_min_mM: float
    ionic_strength_max_mM: float
    low_salt_prediction: Chapter5ScreenedFreeEnergyPrediction
    high_salt_prediction: Chapter5ScreenedFreeEnergyPrediction
    molecular_short_sign_consistent: bool
    molecular_long_sign_consistent: bool
    osmotic_short_sign_consistent: bool
    osmotic_long_sign_consistent: bool
    all_channel_signs_consistent: bool
    salt_increases_molecular_excess_coefficient: bool
    salt_decreases_osmotic_offset: bool
    molecular_excess_salt_delta: float
    osmotic_offset_salt_delta: float
    short_channel_assignment: str
    long_channel_assignment: str


@dataclass(frozen=True)
class Chapter5ScreenedFreeEnergyMechanismCandidate:
    """One proposed screened mechanism compared against the Chapter 5 sign ledger."""

    candidate_name: str
    candidate_model: Chapter5ScreenedFreeEnergyModel
    candidate_ledger: Chapter5ScreenedFreeEnergyMechanismLedger
    molecular_short_sign_matches: bool
    molecular_long_sign_matches: bool
    osmotic_short_sign_matches: bool
    osmotic_long_sign_matches: bool
    passes_sign_ledger: bool
    passes_salt_trend_ledger: bool
    max_relative_amplitude_error: float


@dataclass(frozen=True)
class Chapter5OneLatentReservoirReplayPoint:
    """One residual point replayed with a one-latent reservoir coupling."""

    d_rho: float
    control_value: float
    latent_coordinate: float
    predicted_nematic_molecular_excess_coefficient: float
    target_nematic_osmotic_offset_free_energy_density: float
    coupled_nematic_osmotic_offset_free_energy_density: float
    pressure_residual: float
    global_molecule_residual: float
    chemical_potential_constant_residual: float
    chemical_potential_linear_residual: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5OneLatentReservoirReplay:
    """Branch replay using one reservoir coordinate for stacking and osmotic offset."""

    points: Tuple[Chapter5OneLatentReservoirReplayPoint, ...]
    coupling: Chapter5OneLatentReservoirCoupling
    control_name: str
    aggregate_density: float
    nematic_fraction: float
    nematic_molecular_excess_quadratic_coefficient: float
    tolerance: float
    max_abs_residual: float
    within_tolerance: bool


@dataclass(frozen=True)
class Chapter5OneLatentReservoirDensityFractionRoot:
    """Density/fraction root with one latent reservoir coordinate."""

    isotropic_aggregate_density: float
    nematic_aggregate_density: float
    nematic_fraction: float
    latent_coordinate: float
    total_molecule_density: float
    effective_stacking_energy_shift: float
    nematic_molecular_excess_coefficient: float
    nematic_molecular_excess_quadratic_coefficient: float
    nematic_osmotic_offset_free_energy_density: float
    coupling: Chapter5OneLatentReservoirCoupling
    residual: Chapter5LowOrderDensityFractionResidual
    residual_norm_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool
    boundary_hit: bool
    latent_boundary_hit: bool


@dataclass(frozen=True)
class Chapter5OneLatentReservoirCloudPointRoot:
    """Cloud/shadow root with one latent reservoir coordinate."""

    isotropic_cloud_aggregate_density: float
    nematic_shadow_aggregate_density: float
    latent_coordinate: float
    cloud_total_molecule_density: float
    effective_stacking_energy_shift: float
    nematic_molecular_excess_coefficient: float
    nematic_molecular_excess_quadratic_coefficient: float
    nematic_osmotic_offset_free_energy_density: float
    isotropic_cloud_mean_length: float
    nematic_shadow_mean_length: float
    fractionation_ratio: float
    pressure_residual: float
    chemical_potential_constant_residual: float
    chemical_potential_linear_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    residual_norm_history: Tuple[float, ...]
    step_norm_history: Tuple[float, ...]
    iterations: int
    converged: bool
    latent_boundary_hit: bool


@dataclass(frozen=True)
class Chapter5OneLatentReservoirCloudPointBranchPoint:
    """One continued cloud/shadow root on a one-latent branch."""

    d_rho: float
    root: Chapter5OneLatentReservoirCloudPointRoot


@dataclass(frozen=True)
class Chapter5OneLatentReservoirCloudPointBranch:
    """Cloud/shadow continuation with one latent reservoir coordinate."""

    points: Tuple[Chapter5OneLatentReservoirCloudPointBranchPoint, ...]
    coupling: Chapter5OneLatentReservoirCoupling
    nematic_molecular_excess_quadratic_coefficient: float
    beta: float
    max_abs_residual: float
    converged: bool


@dataclass(frozen=True)
class Chapter5OneLatentCloudPointModalCutoffRefinementPoint:
    """One cloud-point comparison between two modal cutoffs."""

    d_rho: float
    reference_root: Chapter5OneLatentReservoirCloudPointRoot
    candidate_root: Chapter5OneLatentReservoirCloudPointRoot
    cloud_density_error: float
    shadow_density_error: float
    latent_coordinate_error: float
    fractionation_ratio_error: float


@dataclass(frozen=True)
class Chapter5OneLatentCloudPointModalCutoffRefinement:
    """Interior cloud-point stability between two modal cutoffs."""

    points: Tuple[Chapter5OneLatentCloudPointModalCutoffRefinementPoint, ...]
    reference_max_degree: int
    candidate_max_degree: int
    max_cloud_density_error: float
    max_shadow_density_error: float
    max_latent_coordinate_error: float
    max_fractionation_ratio_error: float


@dataclass(frozen=True)
class Chapter5OneLatentCloudPointGridRefinementPoint:
    """One cloud-point comparison between two angular grids."""

    d_rho: float
    reference_root: Chapter5OneLatentReservoirCloudPointRoot
    candidate_root: Chapter5OneLatentReservoirCloudPointRoot
    cloud_density_error: float
    shadow_density_error: float
    latent_coordinate_error: float
    fractionation_ratio_error: float


@dataclass(frozen=True)
class Chapter5OneLatentCloudPointGridRefinement:
    """Interior cloud-point stability between two angular grids."""

    points: Tuple[Chapter5OneLatentCloudPointGridRefinementPoint, ...]
    reference_grid_points: int
    candidate_grid_points: int
    max_cloud_density_error: float
    max_shadow_density_error: float
    max_latent_coordinate_error: float
    max_fractionation_ratio_error: float


@dataclass(frozen=True)
class Chapter5OneLatentCloudPointLengthRefinementPoint:
    """One cloud-point comparison between two aggregate-length cutoffs."""

    d_rho: float
    reference_root: Chapter5OneLatentReservoirCloudPointRoot
    candidate_root: Chapter5OneLatentReservoirCloudPointRoot
    cloud_density_error: float
    shadow_density_error: float
    latent_coordinate_error: float
    fractionation_ratio_error: float


@dataclass(frozen=True)
class Chapter5OneLatentCloudPointLengthRefinement:
    """Interior cloud-point stability between two aggregate-length cutoffs."""

    points: Tuple[Chapter5OneLatentCloudPointLengthRefinementPoint, ...]
    reference_lmax: int
    candidate_lmax: int
    max_cloud_density_error: float
    max_shadow_density_error: float
    max_latent_coordinate_error: float
    max_fractionation_ratio_error: float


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


def _validate_chapter5_field_update_convention(convention: str) -> str:
    convention = str(convention)
    if convention not in {"definition", "printed"}:
        raise ValueError("field_update_convention must be 'definition' or 'printed'")
    return convention


def diagnose_chapter5_field_legendre_modes(
    grid: AngularGrid,
    field: np.ndarray,
    max_degree: int,
) -> Chapter5FieldLegendreModeDiagnostic:
    """Project a Chapter 5 field onto even Legendre modes up to max_degree."""

    field = _validate_field(grid, field)
    max_degree = int(max_degree)
    if max_degree < 0:
        raise ValueError("max_degree must be nonnegative")
    if max_degree % 2 != 0:
        raise ValueError("max_degree must be even for apolar fields")

    degrees = tuple(range(0, max_degree + 1, 2))
    coefficients = []
    reconstruction = np.zeros_like(field)
    for degree in degrees:
        mode = np.polynomial.legendre.Legendre.basis(degree)(grid.nodes)
        coefficient = integrate(grid, field * mode) / integrate(grid, mode * mode)
        coefficients.append(coefficient)
        reconstruction = reconstruction + coefficient * mode
    coefficients_array = np.asarray(coefficients, dtype=float)
    residual = field - reconstruction
    return Chapter5FieldLegendreModeDiagnostic(
        degrees=degrees,
        coefficients=coefficients_array,
        reconstruction=reconstruction,
        residual=residual,
        max_abs_residual=float(np.max(np.abs(residual))),
    )


def _reconstruct_chapter5_legendre_field(
    grid: AngularGrid,
    degrees: Tuple[int, ...],
    coefficients: np.ndarray,
) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=float)
    if len(degrees) != coefficients.shape[0]:
        raise ValueError("degrees and coefficients must have the same length")
    if len(degrees) == 0:
        raise ValueError("degrees must not be empty")
    if any(degree < 0 or degree % 2 != 0 for degree in degrees):
        raise ValueError("degrees must be nonnegative even integers")
    if tuple(sorted(degrees)) != tuple(degrees):
        raise ValueError("degrees must be sorted")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("coefficients must be finite")

    field = np.zeros_like(grid.nodes)
    for degree, coefficient in zip(degrees, coefficients):
        mode = np.polynomial.legendre.Legendre.basis(degree)(grid.nodes)
        field = field + coefficient * mode
    return field


def evaluate_chapter5_modal_residual(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    degrees: Tuple[int, ...],
    coefficients: np.ndarray,
    beta_lambda_1: float,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
    field_update_convention: str = "definition",
) -> Chapter5ModalResidual:
    """Evaluate the Chapter 5 residual projected onto even Legendre modes."""

    field = _reconstruct_chapter5_legendre_field(grid, degrees, coefficients)
    beta_lambda = float(beta_lambda_1)
    if not np.isfinite(beta_lambda):
        raise ValueError("beta_lambda_1 must be finite")
    residual = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=field,
        beta_lambda_1=beta_lambda,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
        field_update_convention=field_update_convention,
    )

    modal_residuals = []
    for degree in degrees:
        mode = np.polynomial.legendre.Legendre.basis(degree)(grid.nodes)
        modal_residuals.append(
            integrate(grid, residual.field_residual * mode) / integrate(grid, mode * mode)
        )
    modal_residuals_array = np.asarray(modal_residuals, dtype=float)
    vector = np.concatenate([modal_residuals_array, [residual.scalar_residual]])
    return Chapter5ModalResidual(
        degrees=degrees,
        coefficients=np.asarray(coefficients, dtype=float).copy(),
        beta_lambda_1=beta_lambda,
        field=field,
        modal_residuals=modal_residuals_array,
        scalar_residual=residual.scalar_residual,
        vector=vector,
        max_abs_modal_residual=float(np.max(np.abs(modal_residuals_array))),
        max_abs_residual=float(np.max(np.abs(vector))),
    )


def diagnose_chapter5_modal_self_consistency_ledger(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    degrees: Tuple[int, ...],
    coefficients: np.ndarray,
    beta_lambda_1: float,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
    field_update_convention: str = "definition",
) -> Chapter5ModalSelfConsistencyLedger:
    """Expose the finite `H(theta)` and `lambda_1` equations term by term."""

    beta_value = float(beta)
    stacking = float(stacking_energy)
    density = float(d_rho)
    excluded_scale = float(excluded_volume_scale)
    beta_lambda = float(beta_lambda_1)
    field = _reconstruct_chapter5_legendre_field(grid, degrees, coefficients)
    residual = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta_value,
        stacking_energy=stacking,
        d_rho=density,
        lmax=lmax,
        field=field,
        beta_lambda_1=beta_lambda,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_scale,
        field_update_convention=field_update_convention,
    )

    left_coefficients = []
    update_coefficients = []
    modal_residuals = []
    for degree in degrees:
        mode = np.polynomial.legendre.Legendre.basis(degree)(grid.nodes)
        norm = integrate(grid, mode * mode)
        left = integrate(grid, field * mode) / norm
        update = integrate(grid, residual.field_update * mode) / norm
        left_coefficients.append(left)
        update_coefficients.append(update)
        modal_residuals.append(left - update)

    left_array = np.asarray(left_coefficients, dtype=float)
    update_array = np.asarray(update_coefficients, dtype=float)
    modal_array = np.asarray(modal_residuals, dtype=float)
    partition_sum = float(np.sum(residual.length_partition_factors))
    stacking_term = float(-beta_value * stacking)
    excluded_term = float(density * excluded_scale * residual.h_excl_squared)
    log_partition = float(np.log(partition_sum))
    scalar_residual = float(stacking_term + excluded_term + log_partition)
    max_modal = float(np.max(np.abs(modal_array)))
    max_residual = float(max(max_modal, abs(scalar_residual)))
    return Chapter5ModalSelfConsistencyLedger(
        degrees=tuple(degrees),
        field_equation="H_l = update_l",
        lambda_equation="0 = -beta J + d_rho h_excl_squared + log Z",
        beta=beta_value,
        stacking_energy=stacking,
        d_rho=density,
        beta_lambda_1=beta_lambda,
        modal_left_coefficients=left_array,
        modal_update_coefficients=update_array,
        modal_residuals=modal_array,
        scalar_residual=scalar_residual,
        stacking_term=stacking_term,
        excluded_term=excluded_term,
        log_partition_sum=log_partition,
        length_partition_factors=residual.length_partition_factors.copy(),
        length_probabilities=residual.length_probabilities.copy(),
        h_excl_squared=residual.h_excl_squared,
        max_abs_modal_residual=max_modal,
        max_abs_residual=max_residual,
    )


def solve_chapter5_modal_root(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    degrees: Tuple[int, ...],
    initial_coefficients: np.ndarray,
    initial_beta_lambda_1: float,
    azimuth_points: int = 192,
    tolerance: float = 1e-9,
    max_iterations: int = 20,
    jacobian_step: float = 1e-6,
    excluded_volume_scale: float = 1.0,
) -> Chapter5ModalRootResult:
    """Solve the finite Chapter 5 modal residual by damped Newton iteration."""

    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")

    coefficients = np.asarray(initial_coefficients, dtype=float).copy()
    beta_lambda = float(initial_beta_lambda_1)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("initial_coefficients must be finite")
    if not np.isfinite(beta_lambda):
        raise ValueError("initial_beta_lambda_1 must be finite")

    def residual_for(x: np.ndarray) -> Chapter5ModalResidual:
        return evaluate_chapter5_modal_residual(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            degrees=degrees,
            coefficients=x[:-1],
            beta_lambda_1=float(x[-1]),
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )

    x = np.concatenate([coefficients, [beta_lambda]])
    residual = residual_for(x)
    residual_norm = residual.max_abs_residual
    residual_norm_history = [residual_norm]
    step_norm_history = []

    for iteration in range(max_iterations):
        if residual_norm < tol:
            return Chapter5ModalRootResult(
                degrees=degrees,
                coefficients=x[:-1].copy(),
                beta_lambda_1=float(x[-1]),
                residual=residual,
                residual_norm_history=tuple(residual_norm_history),
                step_norm_history=tuple(step_norm_history),
                iterations=iteration,
                converged=True,
            )

        jacobian = np.empty((len(x), len(x)), dtype=float)
        for column in range(len(x)):
            perturbed = x.copy()
            scale = fd_step * max(1.0, abs(x[column]))
            perturbed[column] += scale
            perturbed_residual = residual_for(perturbed)
            jacobian[:, column] = (perturbed_residual.vector - residual.vector) / scale

        try:
            step = np.linalg.solve(jacobian, -residual.vector)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(jacobian, -residual.vector, rcond=None)

        accepted = False
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = x + damping * step
            if not np.all(np.isfinite(candidate)):
                continue
            candidate_residual = residual_for(candidate)
            candidate_norm = candidate_residual.max_abs_residual
            if candidate_norm < residual_norm:
                x = candidate
                residual = candidate_residual
                residual_norm = candidate_norm
                residual_norm_history.append(residual_norm)
                step_norm_history.append(float(np.max(np.abs(damping * step))))
                accepted = True
                break
        if not accepted:
            break

    return Chapter5ModalRootResult(
        degrees=degrees,
        coefficients=x[:-1].copy(),
        beta_lambda_1=float(x[-1]),
        residual=residual,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(step_norm_history),
        converged=residual_norm < tol,
    )


def solve_chapter5_modal_branch(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho_values: Tuple[float, ...],
    lmax: int,
    max_degree: int,
    initial_coefficients: np.ndarray,
    initial_beta_lambda_1: float,
    azimuth_points: int = 192,
    tolerance: float = 1e-9,
    max_root_iterations: int = 20,
    jacobian_step: float = 1e-6,
    excluded_volume_scale: float = 1.0,
) -> Chapter5ModalBranchContinuationResult:
    """Continue Chapter 5 roots directly in a finite Legendre basis."""

    if len(d_rho_values) == 0:
        raise ValueError("d_rho_values must not be empty")
    max_degree = int(max_degree)
    if max_degree < 0 or max_degree % 2 != 0:
        raise ValueError("max_degree must be a nonnegative even integer")
    degrees = tuple(range(0, max_degree + 1, 2))
    coefficients = np.asarray(initial_coefficients, dtype=float).copy()
    if coefficients.shape != (len(degrees),):
        raise ValueError("initial_coefficients must match max_degree")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("initial_coefficients must be finite")
    beta_lambda = float(initial_beta_lambda_1)
    if not np.isfinite(beta_lambda):
        raise ValueError("initial_beta_lambda_1 must be finite")

    points = []
    for d_rho in d_rho_values:
        root = solve_chapter5_modal_root(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=float(d_rho),
            lmax=lmax,
            degrees=degrees,
            initial_coefficients=coefficients,
            initial_beta_lambda_1=beta_lambda,
            azimuth_points=azimuth_points,
            tolerance=tolerance,
            max_iterations=max_root_iterations,
            jacobian_step=jacobian_step,
            excluded_volume_scale=excluded_volume_scale,
        )
        points.append(Chapter5ModalBranchPoint(d_rho=float(d_rho), root=root))
        if not root.converged:
            break
        coefficients = root.coefficients
        beta_lambda = root.beta_lambda_1

    return Chapter5ModalBranchContinuationResult(
        degrees=degrees,
        points=tuple(points),
        converged=len(points) == len(d_rho_values)
        and all(point.root.converged for point in points),
    )


def diagnose_chapter5_near_critical_modal_branch(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    max_degree: int = 6,
    initial_p2_amplitude: float = 0.005,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
    jacobian_step: float = 1e-6,
) -> Chapter5NearCriticalModalBranchDiagnostic:
    """Continue nonlinear modal roots just above the P2 critical point."""

    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )

    if len(reduced_distances) == 0:
        raise ValueError("reduced_distances must not be empty")
    distances = tuple(float(value) for value in reduced_distances)
    if any(not np.isfinite(value) or value <= 0.0 for value in distances):
        raise ValueError("reduced_distances must be positive finite values")
    if tuple(sorted(distances)) != distances:
        raise ValueError("reduced_distances must be sorted")
    max_degree = int(max_degree)
    if max_degree < 2 or max_degree % 2 != 0:
        raise ValueError("max_degree must be an even integer at least 2")
    initial_p2 = float(initial_p2_amplitude)
    if not np.isfinite(initial_p2) or initial_p2 <= 0.0:
        raise ValueError("initial_p2_amplitude must be finite and positive")

    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    degrees = tuple(range(0, max_degree + 1, 2))
    coefficients = np.zeros(len(degrees), dtype=float)
    beta_lambda = critical.branch.beta_lambda_1
    roots = []
    d_rho_values = []
    for distance in distances:
        d_rho = critical.d_rho * (1.0 + distance)
        isotropic = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
        )
        coefficients[:] = 0.0
        coefficients[0] = isotropic.isotropic_field
        coefficients[1] = initial_p2
        beta_lambda = isotropic.beta_lambda_1
        root = solve_chapter5_modal_root(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            degrees=degrees,
            initial_coefficients=coefficients,
            initial_beta_lambda_1=beta_lambda,
            azimuth_points=azimuth_points,
            tolerance=tolerance,
            max_iterations=max_root_iterations,
            jacobian_step=jacobian_step,
        )
        roots.append(root)
        d_rho_values.append(float(d_rho))

    p2_coefficients = np.asarray([root.coefficients[1] for root in roots], dtype=float)
    max_abs_residuals = np.asarray(
        [root.residual.max_abs_residual for root in roots], dtype=float
    )
    distance_array = np.asarray(distances, dtype=float)
    denominator = float(np.dot(distance_array, distance_array))
    slope = float(np.dot(distance_array, p2_coefficients) / denominator)
    fit = slope * distance_array
    relative_errors = np.abs(p2_coefficients - fit) / np.maximum(
        np.abs(p2_coefficients), 1e-15
    )
    return Chapter5NearCriticalModalBranchDiagnostic(
        critical_d_rho=critical.d_rho,
        reduced_distances=distances,
        d_rho_values=tuple(d_rho_values),
        roots=tuple(roots),
        p2_coefficients=p2_coefficients,
        beta_lambda_1_values=np.asarray(
            [root.beta_lambda_1 for root in roots], dtype=float
        ),
        max_abs_residuals=max_abs_residuals,
        p2_linear_slope=slope,
        p2_linear_fit=fit,
        max_relative_linear_fit_error=float(np.max(relative_errors)),
        max_abs_residual=float(np.max(max_abs_residuals)),
        converged=all(root.converged for root in roots),
    )


def diagnose_chapter5_landau_amplitude_expansion(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    max_degree: int = 6,
    initial_p2_amplitude: float = 0.005,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
    jacobian_step: float = 1e-6,
) -> Chapter5LandauAmplitudeDiagnostic:
    """Reduce the near-critical P2 branch to a Landau amplitude relation.

    The full Chapter 5 fixed-point equation remains a nonlinear integral
    equation. This diagnostic keeps the analytic content that survives near
    the P2 spinodal: it uses the existing finite modal roots and fits the
    small nonzero branch to

        A(epsilon) ~= a1 epsilon + a2 epsilon^2

    and to the equivalent nonzero-branch Landau form

        epsilon ~= b1 A + b2 A^2.

    Here `A` is the P2 field coefficient and
    `epsilon = d_rho / d_rho_c - 1`.
    """

    branch = diagnose_chapter5_near_critical_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        max_degree=max_degree,
        initial_p2_amplitude=initial_p2_amplitude,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
        jacobian_step=jacobian_step,
    )
    epsilon = np.asarray(branch.reduced_distances, dtype=float)
    amplitudes = np.asarray(branch.p2_coefficients, dtype=float)
    if epsilon.size < 2:
        raise ValueError("at least two reduced distances are required")
    if np.any(amplitudes <= 0.0):
        raise ValueError("near-critical branch must have positive P2 amplitudes")

    amplitude_design = np.column_stack([epsilon, epsilon * epsilon])
    amplitude_coefficients = np.linalg.lstsq(
        amplitude_design, amplitudes, rcond=None
    )[0]
    amplitude_fit = amplitude_design @ amplitude_coefficients
    amplitude_relative_errors = np.abs(amplitudes - amplitude_fit) / np.maximum(
        np.abs(amplitudes), 1e-15
    )

    landau_design = np.column_stack([amplitudes, amplitudes * amplitudes])
    landau_coefficients = np.linalg.lstsq(landau_design, epsilon, rcond=None)[0]
    landau_equation_residuals = landau_design @ landau_coefficients - epsilon
    predicted = np.asarray(
        [
            _solve_positive_landau_amplitude(
                eps=float(value),
                linear=float(landau_coefficients[0]),
                quadratic=float(landau_coefficients[1]),
                reference=float(reference),
            )
            for value, reference in zip(epsilon, amplitudes)
        ],
        dtype=float,
    )
    prediction_relative_errors = np.abs(predicted - amplitudes) / np.maximum(
        np.abs(amplitudes), 1e-15
    )
    continuous = bool(
        branch.converged
        and np.all(amplitudes > 0.0)
        and np.all(np.diff(amplitudes) > 0.0)
        and landau_coefficients[0] > 0.0
    )
    indicator = (
        "near_critical_branch_continuous_from_p2_threshold"
        if continuous
        else "near_critical_branch_unclassified"
    )
    interpretation = (
        "The P2 linear spectrum plus the fitted Landau amplitude equation gives "
        "a partial analytic closure of the local nematic branch; it is not a "
        "closed-form H(theta), and it does not by itself decide the full I-N "
        "coexistence binodal."
    )

    return Chapter5LandauAmplitudeDiagnostic(
        branch=branch,
        critical_d_rho=branch.critical_d_rho,
        reduced_distances=branch.reduced_distances,
        p2_amplitudes=amplitudes,
        amplitude_fit_coefficients=amplitude_coefficients,
        amplitude_fit_values=amplitude_fit,
        max_relative_amplitude_fit_error=float(np.max(amplitude_relative_errors)),
        landau_residual_coefficients=landau_coefficients,
        landau_equation_residuals=landau_equation_residuals,
        landau_predicted_amplitudes=predicted,
        max_relative_landau_prediction_error=float(
            np.max(prediction_relative_errors)
        ),
        transition_indicator=indicator,
        interpretation=interpretation,
    )


def diagnose_chapter5_landau_derivative_tensor(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    max_degree: int = 6,
    azimuth_points: int = 192,
    finite_difference_step: float = 2e-5,
    epsilon_difference_step: float = 5e-4,
    refined_cubic_fit_amplitudes: Tuple[float, ...] = (
        0.0014,
        0.0016,
        0.0018,
        0.0020,
        0.0022,
        0.0025,
        0.0027,
        0.0030,
        0.0032,
    ),
) -> Chapter5LandauDerivativeTensorDiagnostic:
    """Compute the leading Landau coefficient from residual derivatives.

    This is the derivative-tensor counterpart of the branch-fit diagnostic. It
    evaluates the finite modal residual at the P2 spinodal, solves the stable
    second-order slaving equation, and estimates the divided nonzero-branch
    coefficient

        epsilon ~= b1 A

    from `b1 = -B / L_epsilon`.
    """

    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )

    max_degree = int(max_degree)
    if max_degree < 2 or max_degree % 2 != 0:
        raise ValueError("max_degree must be an even integer at least 2")
    degrees = tuple(range(0, max_degree + 1, 2))
    if 2 not in degrees:
        raise ValueError("degrees must contain P2")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")
    step = float(finite_difference_step)
    eps_step = float(epsilon_difference_step)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    if not np.isfinite(eps_step) or eps_step <= 0.0:
        raise ValueError("epsilon_difference_step must be finite and positive")
    refined_fit_amplitudes = np.asarray(refined_cubic_fit_amplitudes, dtype=float)
    if (
        refined_fit_amplitudes.ndim != 1
        or refined_fit_amplitudes.size < 3
        or np.any(~np.isfinite(refined_fit_amplitudes))
        or np.any(refined_fit_amplitudes <= 0.0)
    ):
        raise ValueError(
            "refined_cubic_fit_amplitudes must contain at least three positive finite values"
        )

    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    critical_index = degrees.index(2)
    coefficients = np.zeros(len(degrees), dtype=float)
    coefficients[0] = critical.branch.isotropic_field
    x0 = np.concatenate([coefficients, [critical.branch.beta_lambda_1]])

    def residual_for(x: np.ndarray, d_rho: float) -> np.ndarray:
        return evaluate_chapter5_modal_residual(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            degrees=degrees,
            coefficients=x[:-1],
            beta_lambda_1=float(x[-1]),
            azimuth_points=azimuth_points,
        ).vector

    base = residual_for(x0, critical.d_rho)
    dimension = x0.size
    jacobian = np.empty((dimension, dimension), dtype=float)
    for column in range(dimension):
        direction = np.zeros(dimension, dtype=float)
        direction[column] = step
        jacobian[:, column] = (
            residual_for(x0 + direction, critical.d_rho)
            - residual_for(x0 - direction, critical.d_rho)
        ) / (2.0 * step)

    critical_direction = np.zeros(dimension, dtype=float)
    critical_direction[critical_index] = 1.0
    second_directional = (
        residual_for(x0 + step * critical_direction, critical.d_rho)
        - 2.0 * base
        + residual_for(x0 - step * critical_direction, critical.d_rho)
    ) / (step * step)
    third_step = max(step, 2e-4)
    third_directional = (
        residual_for(x0 + 2.0 * third_step * critical_direction, critical.d_rho)
        - 2.0 * residual_for(x0 + third_step * critical_direction, critical.d_rho)
        + 2.0 * residual_for(x0 - third_step * critical_direction, critical.d_rho)
        - residual_for(x0 - 2.0 * third_step * critical_direction, critical.d_rho)
    ) / (2.0 * third_step**3)

    stable_indices = tuple(index for index in range(dimension) if index != critical_index)
    _, _, adjoint_vt = np.linalg.svd(jacobian.T)
    adjoint_covector = np.asarray(adjoint_vt[-1, :], dtype=float)
    normalization = float(adjoint_covector[critical_index])
    if abs(normalization) < 1e-14:
        raise RuntimeError("adjoint critical covector cannot be normalized by P2")
    adjoint_covector = adjoint_covector / normalization
    adjoint_left_null_residual_norm = float(np.linalg.norm(adjoint_covector @ jacobian))
    stable_block = jacobian[np.ix_(stable_indices, stable_indices)]
    stable_rhs = -0.5 * second_directional[list(stable_indices)]
    try:
        stable_slaving = np.linalg.solve(stable_block, stable_rhs)
    except np.linalg.LinAlgError:
        stable_slaving, *_ = np.linalg.lstsq(stable_block, stable_rhs, rcond=None)
    slaved_second_order = np.zeros(dimension, dtype=float)
    slaved_second_order[list(stable_indices)] = stable_slaving

    plus = residual_for(
        x0 + step * critical_direction + step * step * slaved_second_order,
        critical.d_rho,
    )
    minus = residual_for(
        x0 - step * critical_direction + step * step * slaved_second_order,
        critical.d_rho,
    )
    reduced_quadratic = float(
        (plus[critical_index] + minus[critical_index] - 2.0 * base[critical_index])
        / (2.0 * step * step)
    )
    adjoint_reduced_quadratic = float(
        adjoint_covector @ ((plus + minus - 2.0 * base) / (2.0 * step * step))
    )
    cubic_projection_amplitudes = np.asarray(
        (5e-4, 8e-4, 1e-3, 1.4e-3),
        dtype=float,
    )
    def cubic_projection_estimate(amplitude: float) -> float:
        positive = residual_for(
            x0
            + float(amplitude) * critical_direction
            + float(amplitude * amplitude) * slaved_second_order,
            critical.d_rho,
        )
        negative = residual_for(
            x0
            - float(amplitude) * critical_direction
            + float(amplitude * amplitude) * slaved_second_order,
            critical.d_rho,
        )
        return float(
            adjoint_covector @ (positive - negative)
        ) / (2.0 * float(amplitude) ** 3)

    cubic_adjoint_projection_estimates = np.asarray(
        [
            cubic_projection_estimate(float(amplitude))
            for amplitude in cubic_projection_amplitudes
        ],
        dtype=float,
    )
    cubic_adjoint_projection_spread = float(
        np.max(cubic_adjoint_projection_estimates)
        - np.min(cubic_adjoint_projection_estimates)
    )
    projected_linear_leak_at_critical = float(
        adjoint_covector @ (jacobian @ critical_direction)
    )
    linear_leak_cubic_contamination = (
        projected_linear_leak_at_critical
        / (cubic_projection_amplitudes * cubic_projection_amplitudes)
    )
    corrected_cubic_adjoint_projection_estimates = (
        cubic_adjoint_projection_estimates - linear_leak_cubic_contamination
    )
    corrected_cubic_adjoint_projection_spread = float(
        np.max(corrected_cubic_adjoint_projection_estimates)
        - np.min(corrected_cubic_adjoint_projection_estimates)
    )
    mixed_e_y20 = (
        residual_for(
            x0 + step * critical_direction + step * slaved_second_order,
            critical.d_rho,
        )
        - residual_for(
            x0 + step * critical_direction - step * slaved_second_order,
            critical.d_rho,
        )
        - residual_for(
            x0 - step * critical_direction + step * slaved_second_order,
            critical.d_rho,
        )
        + residual_for(
            x0 - step * critical_direction - step * slaved_second_order,
            critical.d_rho,
        )
    ) / (4.0 * step * step)
    cubic_tensor_mixed_e_y20_projection = float(adjoint_covector @ mixed_e_y20)
    cubic_tensor_e3_projection = float(
        (adjoint_covector @ third_directional) / 6.0
    )
    cubic_tensor_split_projection = float(
        cubic_tensor_mixed_e_y20_projection + cubic_tensor_e3_projection
    )
    cubic_tensor_split_to_corrected_mean_gap = float(
        cubic_tensor_split_projection
        - float(np.mean(corrected_cubic_adjoint_projection_estimates))
    )

    def corrected_cubic_residual_vector(amplitude: float) -> np.ndarray:
        positive = residual_for(
            x0
            + float(amplitude) * critical_direction
            + float(amplitude * amplitude) * slaved_second_order,
            critical.d_rho,
        )
        negative = residual_for(
            x0
            - float(amplitude) * critical_direction
            + float(amplitude * amplitude) * slaved_second_order,
            critical.d_rho,
        )
        raw_cubic = (positive - negative) / (2.0 * float(amplitude) ** 3)
        linear_leak = (jacobian @ critical_direction) / (
            float(amplitude) * float(amplitude)
        )
        return raw_cubic - linear_leak

    corrected_cubic_residual_estimates = np.asarray(
        [
            corrected_cubic_residual_vector(float(amplitude))
            for amplitude in cubic_projection_amplitudes
        ],
        dtype=float,
    )
    corrected_stable_cubic_residual = np.mean(
        corrected_cubic_residual_estimates,
        axis=0,
    )
    corrected_stable_cubic_residual[critical_index] = 0.0
    stable_cubic_rhs = -corrected_stable_cubic_residual[list(stable_indices)]
    try:
        third_order_stable = np.linalg.solve(stable_block, stable_cubic_rhs)
    except np.linalg.LinAlgError:
        third_order_stable, *_ = np.linalg.lstsq(
            stable_block,
            stable_cubic_rhs,
            rcond=None,
        )
    third_order_stable_slaving = np.zeros(dimension, dtype=float)
    third_order_stable_slaving[list(stable_indices)] = third_order_stable
    third_order_stable_slaving_residual_norm = float(
        np.max(
            np.abs(
                stable_block @ third_order_stable
                + corrected_stable_cubic_residual[list(stable_indices)]
            )
        )
    )
    third_order_stable_projection_leak = float(
        adjoint_covector @ (jacobian @ third_order_stable_slaving)
    )

    def isotropic_state(epsilon: float) -> tuple[np.ndarray, float]:
        d_rho = critical.d_rho * (1.0 + epsilon)
        branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
        )
        state = np.zeros(dimension, dtype=float)
        state[0] = branch.isotropic_field
        state[-1] = branch.beta_lambda_1
        return state, d_rho

    def stable_second_order_slaving_at(
        epsilon: float,
    ) -> tuple[np.ndarray, float]:
        state, d_rho = isotropic_state(epsilon)
        state_base = residual_for(state, d_rho)
        local_jacobian = np.empty((dimension, dimension), dtype=float)
        for column in range(dimension):
            direction = np.zeros(dimension, dtype=float)
            direction[column] = step
            local_jacobian[:, column] = (
                residual_for(state + direction, d_rho)
                - residual_for(state - direction, d_rho)
            ) / (2.0 * step)
        local_second = (
            residual_for(state + step * critical_direction, d_rho)
            - 2.0 * state_base
            + residual_for(state - step * critical_direction, d_rho)
        ) / (step * step)
        local_block = local_jacobian[np.ix_(stable_indices, stable_indices)]
        local_rhs = -0.5 * local_second[list(stable_indices)]
        try:
            local_stable = np.linalg.solve(local_block, local_rhs)
        except np.linalg.LinAlgError:
            local_stable, *_ = np.linalg.lstsq(
                local_block,
                local_rhs,
                rcond=None,
            )
        local_vector = np.zeros(dimension, dtype=float)
        local_vector[list(stable_indices)] = local_stable
        local_residual_norm = float(
            np.max(np.abs(local_block @ local_stable + 0.5 * local_second[list(stable_indices)]))
        )
        return local_vector, local_residual_norm

    linear_coefficients = []
    projected_linear_coefficients = []
    linear_vectors = []
    for epsilon in (eps_step, -eps_step):
        state, d_rho = isotropic_state(epsilon)
        linear_vector = (
            residual_for(state + step * critical_direction, d_rho)
            - residual_for(state - step * critical_direction, d_rho)
        ) / (2.0 * step)
        linear_vectors.append(linear_vector)
        linear_coefficients.append(float(linear_vector[critical_index]))
        projected_linear_coefficients.append(float(adjoint_covector @ linear_vector))
    projected_linear_zero = float(adjoint_covector @ (jacobian @ critical_direction))
    projected_linear_gain_epsilon_derivative = float(
        (projected_linear_coefficients[0] - projected_linear_coefficients[1])
        / (2.0 * eps_step)
    )
    linear_gain_epsilon_second_derivative = float(
        (
            projected_linear_coefficients[0]
            - 2.0 * projected_linear_zero
            + projected_linear_coefficients[1]
        )
        / (eps_step * eps_step)
    )
    mixed_vector = (linear_vectors[0] - linear_vectors[1]) / (2.0 * eps_step)
    stable_mixed_rhs = -mixed_vector[list(stable_indices)]
    try:
        stable_mixed_slaving = np.linalg.solve(stable_block, stable_mixed_rhs)
    except np.linalg.LinAlgError:
        stable_mixed_slaving, *_ = np.linalg.lstsq(
            stable_block,
            stable_mixed_rhs,
            rcond=None,
        )
    slaved_mixed_epsilon = np.zeros(dimension, dtype=float)
    slaved_mixed_epsilon[list(stable_indices)] = stable_mixed_slaving
    mixed_epsilon_slaving_residual_norm = float(
        np.max(
            np.abs(
                stable_block @ stable_mixed_slaving
                + mixed_vector[list(stable_indices)]
            )
        )
    )
    slaved_second_plus, second_residual_plus = stable_second_order_slaving_at(
        eps_step
    )
    slaved_second_minus, second_residual_minus = stable_second_order_slaving_at(
        -eps_step
    )
    slaved_second_order_epsilon_derivative = (
        slaved_second_plus - slaved_second_minus
    ) / (2.0 * eps_step)
    second_order_epsilon_derivative_residual_norm = float(
        max(second_residual_plus, second_residual_minus)
    )

    def projected_reduced_quadratic_at(epsilon: float) -> float:
        probe_amplitude = 1e-3
        state, d_rho = isotropic_state(epsilon)
        state_base = residual_for(state, d_rho)
        local_slaving, _ = stable_second_order_slaving_at(epsilon)
        positive = residual_for(
            state
            + probe_amplitude * critical_direction
            + probe_amplitude * probe_amplitude * local_slaving,
            d_rho,
        )
        negative = residual_for(
            state
            - probe_amplitude * critical_direction
            + probe_amplitude * probe_amplitude * local_slaving,
            d_rho,
        )
        return float(
            adjoint_covector @ (positive + negative - 2.0 * state_base)
        ) / (2.0 * probe_amplitude * probe_amplitude)

    reduced_quadratic_epsilon_derivative = float(
        (
            projected_reduced_quadratic_at(eps_step)
            - projected_reduced_quadratic_at(-eps_step)
        )
        / (2.0 * eps_step)
    )
    linear_gain_epsilon_derivative = float(
        (linear_coefficients[0] - linear_coefficients[1]) / (2.0 * eps_step)
    )
    landau_linear = float(-reduced_quadratic / linear_gain_epsilon_derivative)
    projected_landau_linear = float(
        -adjoint_reduced_quadratic / projected_linear_gain_epsilon_derivative
    )
    second_order_epsilon_slaving_cubic_projection = float(
        adjoint_covector
        @ (
            jacobian
            @ (
                landau_linear
                * slaved_second_order_epsilon_derivative
            )
        )
    )
    same_order_stable_linear_cubic_projection = float(
        second_order_epsilon_slaving_cubic_projection
        + third_order_stable_projection_leak
    )
    assembled_quadratic_coefficient_estimates = -(
        0.5
        * linear_gain_epsilon_second_derivative
        * projected_landau_linear
        * projected_landau_linear
        + reduced_quadratic_epsilon_derivative * projected_landau_linear
        + cubic_adjoint_projection_estimates
    ) / projected_linear_gain_epsilon_derivative
    assembled_quadratic_coefficient_spread = float(
        np.max(assembled_quadratic_coefficient_estimates)
        - np.min(assembled_quadratic_coefficient_estimates)
    )
    corrected_assembled_quadratic_coefficient = float(
        -(
            0.5
            * linear_gain_epsilon_second_derivative
            * projected_landau_linear
            * projected_landau_linear
            + reduced_quadratic_epsilon_derivative * projected_landau_linear
            + float(np.mean(corrected_cubic_adjoint_projection_estimates))
        )
        / projected_linear_gain_epsilon_derivative
    )
    refined_cubic_projection_estimates = np.asarray(
        [
            cubic_projection_estimate(float(amplitude))
            for amplitude in refined_fit_amplitudes
        ],
        dtype=float,
    )
    refined_design = np.column_stack(
        [
            np.ones(refined_fit_amplitudes.size, dtype=float),
            refined_fit_amplitudes * refined_fit_amplitudes,
            refined_fit_amplitudes**4,
        ]
    )
    refined_fit_coefficients = np.linalg.lstsq(
        refined_design,
        refined_cubic_projection_estimates,
        rcond=None,
    )[0]
    refined_cubic_projection_coefficient = float(refined_fit_coefficients[0])
    refined_cubic_fit_residual = float(
        np.max(
            np.abs(
                refined_design @ refined_fit_coefficients
                - refined_cubic_projection_estimates
            )
        )
    )
    refined_assembled_quadratic_coefficient = float(
        -(
            0.5
            * linear_gain_epsilon_second_derivative
            * projected_landau_linear
            * projected_landau_linear
            + reduced_quadratic_epsilon_derivative * projected_landau_linear
            + refined_cubic_projection_coefficient
        )
        / projected_linear_gain_epsilon_derivative
    )

    return Chapter5LandauDerivativeTensorDiagnostic(
        diagnostic_kind="landau_derivative_tensor",
        degrees=degrees,
        critical_d_rho=critical.d_rho,
        beta=float(beta),
        stacking_energy=float(stacking_energy),
        lmax=int(lmax),
        finite_difference_step=step,
        epsilon_difference_step=eps_step,
        critical_mode_degree=2,
        critical_mode_index=critical_index,
        critical_jacobian_coefficient=float(jacobian[critical_index, critical_index]),
        adjoint_critical_covector=adjoint_covector.copy(),
        adjoint_left_null_residual_norm=adjoint_left_null_residual_norm,
        adjoint_projection_correction=float(adjoint_reduced_quadratic - reduced_quadratic),
        stable_indices=stable_indices,
        stable_block_condition_number=float(np.linalg.cond(stable_block)),
        second_derivative_critical_coefficient=float(second_directional[critical_index]),
        slaved_second_order_vector=slaved_second_order.copy(),
        slaved_mixed_epsilon_vector=slaved_mixed_epsilon.copy(),
        mixed_epsilon_slaving_residual_norm=mixed_epsilon_slaving_residual_norm,
        third_derivative_critical_coefficient=float(
            third_directional[critical_index]
        ),
        adjoint_third_derivative_coefficient=float(
            adjoint_covector @ third_directional
        ),
        cubic_projection_amplitudes=cubic_projection_amplitudes.copy(),
        cubic_adjoint_projection_estimates=cubic_adjoint_projection_estimates.copy(),
        cubic_adjoint_projection_spread=cubic_adjoint_projection_spread,
        cubic_projection_status="precision_limited_cubic_projection_not_full_b2",
        projected_linear_leak_at_critical=projected_linear_leak_at_critical,
        linear_leak_cubic_contamination=linear_leak_cubic_contamination.copy(),
        corrected_cubic_adjoint_projection_estimates=corrected_cubic_adjoint_projection_estimates.copy(),
        corrected_cubic_adjoint_projection_spread=corrected_cubic_adjoint_projection_spread,
        corrected_cubic_projection_status=(
            "linear_leak_subtracted_cubic_projection"
        ),
        cubic_tensor_mixed_e_y20_projection=cubic_tensor_mixed_e_y20_projection,
        cubic_tensor_e3_projection=cubic_tensor_e3_projection,
        cubic_tensor_split_projection=cubic_tensor_split_projection,
        cubic_tensor_split_to_corrected_mean_gap=(
            cubic_tensor_split_to_corrected_mean_gap
        ),
        cubic_tensor_split_status=(
            "cubic_tensor_split_matches_corrected_path_projection"
        ),
        corrected_assembled_quadratic_coefficient=corrected_assembled_quadratic_coefficient,
        corrected_assembled_quadratic_coefficient_status=(
            "linear_leak_correction_exposes_missing_b2_terms"
        ),
        corrected_stable_cubic_residual_vector=corrected_stable_cubic_residual.copy(),
        third_order_stable_slaving_vector=third_order_stable_slaving.copy(),
        third_order_stable_slaving_residual_norm=(
            third_order_stable_slaving_residual_norm
        ),
        third_order_stable_projection_leak=third_order_stable_projection_leak,
        third_order_stable_slaving_status=(
            "stable_cubic_slaving_ready_for_b2_formula_audit"
        ),
        second_order_epsilon_slaving_cubic_projection=(
            second_order_epsilon_slaving_cubic_projection
        ),
        same_order_stable_linear_cubic_projection=(
            same_order_stable_linear_cubic_projection
        ),
        slaved_second_order_epsilon_derivative_vector=slaved_second_order_epsilon_derivative.copy(),
        second_order_epsilon_derivative_residual_norm=second_order_epsilon_derivative_residual_norm,
        linear_gain_epsilon_second_derivative=linear_gain_epsilon_second_derivative,
        reduced_quadratic_epsilon_derivative=reduced_quadratic_epsilon_derivative,
        assembled_quadratic_coefficient_estimates=assembled_quadratic_coefficient_estimates.copy(),
        assembled_quadratic_coefficient_spread=assembled_quadratic_coefficient_spread,
        assembled_quadratic_coefficient_status=(
            "precision_limited_lyapunov_schmidt_b2_estimate"
        ),
        refined_cubic_fit_amplitudes=refined_fit_amplitudes.copy(),
        refined_cubic_projection_estimates=refined_cubic_projection_estimates.copy(),
        refined_cubic_projection_coefficient=refined_cubic_projection_coefficient,
        refined_cubic_projection_fit_residual=refined_cubic_fit_residual,
        refined_assembled_quadratic_coefficient=refined_assembled_quadratic_coefficient,
        refined_assembled_quadratic_coefficient_status=(
            "window_fit_refined_b2_not_asymptotic_proof"
        ),
        reduced_quadratic_coefficient=reduced_quadratic,
        linear_gain_epsilon_derivative=linear_gain_epsilon_derivative,
        landau_linear_coefficient=landau_linear,
        baseline_residual_norm=float(np.max(np.abs(base))),
        interpretation=(
            "The derivative tensor at the P2 threshold gives the leading "
            "divided Landau coefficient without fitting a nearby nonlinear "
            "branch. Higher-order coefficients still require third and mixed "
            "residual derivatives."
        ),
    )


def diagnose_chapter5_landau_reduced_amplitude_branch(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    fixed_amplitudes: Tuple[float, ...],
    max_degree: int = 6,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_iterations: int = 30,
    jacobian_step: float = 1e-6,
) -> Chapter5LandauReducedAmplitudeBranchDiagnostic:
    """Solve the reduced Landau branch with fixed P2 amplitudes.

    The critical amplitude `c2 = A` is held fixed. The stable modal
    coefficients, `beta lambda_1`, and the reduced distance
    `epsilon = d_rho / d_rho_c - 1` are solved from the full finite modal
    residual. This gives an inverse local branch `epsilon(A)` without reusing
    the old fixed-density modal continuation.
    """

    from chromonic.linear_stability import solve_chapter5_critical_p2_d_rho

    if len(fixed_amplitudes) == 0:
        raise ValueError("fixed_amplitudes must not be empty")
    amplitudes = np.asarray(fixed_amplitudes, dtype=float)
    if np.any(~np.isfinite(amplitudes)) or np.any(amplitudes <= 0.0):
        raise ValueError("fixed_amplitudes must be positive finite values")
    if not np.all(np.diff(amplitudes) > 0.0):
        raise ValueError("fixed_amplitudes must be strictly increasing")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")

    derivative = diagnose_chapter5_landau_derivative_tensor(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        max_degree=max_degree,
        azimuth_points=azimuth_points,
    )
    degrees = derivative.degrees
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    critical_index = derivative.critical_mode_index
    stable_indices = derivative.stable_indices
    dimension = len(degrees) + 1
    base_x = np.zeros(dimension, dtype=float)
    base_x[0] = critical.branch.isotropic_field
    base_x[-1] = critical.branch.beta_lambda_1
    critical_direction = np.zeros(dimension, dtype=float)
    critical_direction[critical_index] = 1.0

    def full_residual(x: np.ndarray, epsilon: float) -> np.ndarray:
        d_rho = critical.d_rho * (1.0 + float(epsilon))
        return evaluate_chapter5_modal_residual(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            degrees=degrees,
            coefficients=x[:-1],
            beta_lambda_1=float(x[-1]),
            azimuth_points=azimuth_points,
        ).vector

    def unpack_unknown(unknown: np.ndarray, amplitude: float) -> tuple[np.ndarray, float]:
        x = np.empty(dimension, dtype=float)
        x[critical_index] = float(amplitude)
        x[list(stable_indices)] = unknown[:-1]
        return x, float(unknown[-1])

    def residual_for_unknown(unknown: np.ndarray, amplitude: float) -> np.ndarray:
        x, epsilon = unpack_unknown(unknown, amplitude)
        return full_residual(x, epsilon)

    def initial_unknown(amplitude: float) -> np.ndarray:
        x = (
            base_x
            + float(amplitude) * critical_direction
            + float(amplitude * amplitude) * derivative.slaved_second_order_vector
        )
        epsilon = derivative.landau_linear_coefficient * float(amplitude)
        return np.concatenate([x[list(stable_indices)], [epsilon]])

    points = []
    previous_unknown: Optional[np.ndarray] = None
    for amplitude in amplitudes:
        unknown = (
            previous_unknown.copy()
            if previous_unknown is not None
            else initial_unknown(float(amplitude))
        )
        if previous_unknown is not None:
            unknown[-1] = derivative.landau_linear_coefficient * float(amplitude)
        residual = residual_for_unknown(unknown, float(amplitude))
        residual_norm = float(np.max(np.abs(residual)))
        iterations = 0
        converged = residual_norm < tol

        for iteration in range(max_iterations):
            if residual_norm < tol:
                converged = True
                iterations = iteration
                break

            jacobian = np.empty((unknown.size, unknown.size), dtype=float)
            for column in range(unknown.size):
                direction = np.zeros_like(unknown)
                scale = fd_step * max(1.0, abs(float(unknown[column])))
                direction[column] = scale
                jacobian[:, column] = (
                    residual_for_unknown(unknown + direction, float(amplitude))
                    - residual
                ) / scale

            try:
                step = np.linalg.solve(jacobian, -residual)
            except np.linalg.LinAlgError:
                step, *_ = np.linalg.lstsq(jacobian, -residual, rcond=None)

            accepted = False
            for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = unknown + damping * step
                if not np.all(np.isfinite(candidate)):
                    continue
                candidate_residual = residual_for_unknown(candidate, float(amplitude))
                candidate_norm = float(np.max(np.abs(candidate_residual)))
                if candidate_norm < residual_norm:
                    unknown = candidate
                    residual = candidate_residual
                    residual_norm = candidate_norm
                    accepted = True
                    break
            iterations = iteration + 1
            if not accepted:
                break
        else:
            converged = residual_norm < tol

        x, epsilon = unpack_unknown(unknown, float(amplitude))
        point = Chapter5LandauReducedAmplitudePoint(
            fixed_amplitude=float(amplitude),
            reduced_distance=float(epsilon),
            d_rho=float(critical.d_rho * (1.0 + epsilon)),
            coefficients=x[:-1].copy(),
            beta_lambda_1=float(x[-1]),
            residual_vector=residual.copy(),
            max_abs_residual=residual_norm,
            iterations=int(iterations),
            converged=bool(converged or residual_norm < tol),
        )
        points.append(point)
        previous_unknown = unknown

    point_tuple = tuple(points)
    reduced_distances = np.asarray(
        [point.reduced_distance for point in point_tuple],
        dtype=float,
    )
    design = np.column_stack([amplitudes, amplitudes * amplitudes])
    coefficients = np.linalg.lstsq(design, reduced_distances, rcond=None)[0]
    fit = design @ coefficients
    fit_residuals = fit - reduced_distances
    intercept_design = np.column_stack(
        [np.ones(amplitudes.size, dtype=float), amplitudes, amplitudes * amplitudes]
    )
    intercept_coefficients = np.linalg.lstsq(
        intercept_design,
        reduced_distances,
        rcond=None,
    )[0]
    intercept_fit = intercept_design @ intercept_coefficients
    intercept_fit_residuals = intercept_fit - reduced_distances
    derivative_linear = float(derivative.landau_linear_coefficient)
    derivative_linear_fit = derivative_linear * amplitudes
    derivative_linear_residuals = derivative_linear_fit - reduced_distances
    derivative_to_fit_relative_error = abs(
        derivative_linear - float(coefficients[0])
    ) / max(abs(float(coefficients[0])), 1e-15)
    cubic_path_tensor_estimates = (reduced_distances - derivative_linear * amplitudes) / (
        amplitudes * amplitudes
    )
    cubic_path_fit_estimates = (
        reduced_distances - float(coefficients[0]) * amplitudes
    ) / (amplitudes * amplitudes)
    relative_errors = np.abs(fit_residuals) / np.maximum(
        np.abs(reduced_distances),
        1e-15,
    )
    refined_derivative_quadratic_relative_error = float(
        (
            derivative.refined_assembled_quadratic_coefficient
            - float(coefficients[1])
        )
        / max(abs(float(coefficients[1])), 1e-15)
    )
    quadratic_target = float(coefficients[1])
    corrected_derivative_quadratic_relative_error = float(
        (
            derivative.corrected_assembled_quadratic_coefficient
            - quadratic_target
        )
        / max(abs(quadratic_target), 1e-15)
    )
    corrected_cubic_projection_mean = float(
        np.mean(derivative.corrected_cubic_adjoint_projection_estimates)
    )
    required_cubic_projection_for_quadratic_target = float(
        -(
            derivative.linear_gain_epsilon_derivative * quadratic_target
            + 0.5
            * derivative.linear_gain_epsilon_second_derivative
            * derivative.landau_linear_coefficient
            * derivative.landau_linear_coefficient
            + derivative.reduced_quadratic_epsilon_derivative
            * derivative.landau_linear_coefficient
        )
    )
    missing_cubic_projection_for_quadratic_target = float(
        required_cubic_projection_for_quadratic_target
        - corrected_cubic_projection_mean
    )
    third_order_stable_projection_b2_shift = float(
        -derivative.third_order_stable_projection_leak
        / derivative.linear_gain_epsilon_derivative
    )
    remaining_cubic_projection_after_stable_linear_audit = float(
        missing_cubic_projection_for_quadratic_target
        - derivative.same_order_stable_linear_cubic_projection
    )

    return Chapter5LandauReducedAmplitudeBranchDiagnostic(
        diagnostic_kind="landau_reduced_fixed_amplitude_branch",
        derivative=derivative,
        degrees=degrees,
        points=point_tuple,
        fixed_amplitudes=amplitudes.copy(),
        reduced_distances=reduced_distances,
        landau_residual_coefficients=coefficients,
        landau_fit_values=fit,
        landau_fit_residuals=fit_residuals,
        intercept_augmented_landau_coefficients=intercept_coefficients,
        intercept_augmented_fit_values=intercept_fit,
        intercept_augmented_fit_residuals=intercept_fit_residuals,
        intercept_augmented_quadratic_coefficient=float(
            intercept_coefficients[2]
        ),
        intercept_augmented_quadratic_status=(
            "finite_amplitude_window_changes_quadratic_fit"
        ),
        derivative_linear_coefficient=derivative_linear,
        derivative_to_fit_linear_relative_error=float(
            derivative_to_fit_relative_error
        ),
        derivative_linear_prediction_values=derivative_linear_fit,
        derivative_linear_residuals=derivative_linear_residuals,
        max_abs_derivative_linear_residual=float(
            np.max(np.abs(derivative_linear_residuals))
        ),
        quadratic_coefficient_target=float(coefficients[1]),
        quadratic_coefficient_status=(
            "reduced_branch_target_not_third_derivative_tensor"
        ),
        available_quadratic_derivative_terms=(
            "R_AAA",
            "R_Aepsilon_stable_slaving",
            "epsilon_derivative_of_second_order_slaving",
            "adjoint_projection",
            "cubic_adjoint_projection_ladder",
            "b2_lyapunov_schmidt_assembly_ladder",
            "explicit_cubic_tensor_split",
            "stable_cubic_residual_vector",
            "third_order_stable_slaving_projection_leak",
        ),
        required_quadratic_derivative_terms=(
            "mixed_derivative_b2_formula_audit",
        ),
        cubic_path_tensor_estimates=cubic_path_tensor_estimates,
        cubic_path_fit_estimates=cubic_path_fit_estimates,
        cubic_path_status="precision_limited_path_estimate",
        max_relative_landau_fit_error=float(np.max(relative_errors)),
        refined_derivative_quadratic_relative_error=refined_derivative_quadratic_relative_error,
        refined_quadratic_coefficient_status=(
            "window_fit_matches_reduced_branch_not_final_proof"
        ),
        corrected_derivative_quadratic_coefficient=(
            derivative.corrected_assembled_quadratic_coefficient
        ),
        corrected_derivative_quadratic_relative_error=(
            corrected_derivative_quadratic_relative_error
        ),
        corrected_cubic_projection_mean=corrected_cubic_projection_mean,
        required_cubic_projection_for_quadratic_target=(
            required_cubic_projection_for_quadratic_target
        ),
        missing_cubic_projection_for_quadratic_target=(
            missing_cubic_projection_for_quadratic_target
        ),
        third_order_stable_projection_b2_shift=(
            third_order_stable_projection_b2_shift
        ),
        second_order_epsilon_slaving_cubic_projection=(
            derivative.second_order_epsilon_slaving_cubic_projection
        ),
        same_order_stable_linear_cubic_projection=(
            derivative.same_order_stable_linear_cubic_projection
        ),
        remaining_cubic_projection_after_stable_linear_audit=(
            remaining_cubic_projection_after_stable_linear_audit
        ),
        same_order_stable_linear_audit_status=(
            "stable_linear_projection_terms_do_not_close_b2_gap"
        ),
        b2_formula_audit_status=(
            "corrected_cubic_requires_mixed_derivative_formula_audit"
        ),
        max_abs_residual=float(
            max(point.max_abs_residual for point in point_tuple)
        ),
        converged=all(point.converged for point in point_tuple),
        interpretation=(
            "This reduced branch holds the fixed P2 amplitude and solves the "
            "stable modes plus reduced density from the full Chapter 5 modal "
            "residual. It gives a local Landau epsilon(A) relation without "
            "treating H(theta) as a closed-form analytic function."
        ),
    )


def diagnose_chapter5_landau_asymptotic_branch(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    fixed_amplitudes: Tuple[float, ...],
    max_degree: int = 6,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_iterations: int = 30,
    jacobian_step: float = 1e-6,
) -> Chapter5LandauAsymptoticBranchDiagnostic:
    """Solve the P2 branch in coordinates regular as its amplitude vanishes.

    The state is measured from the exact isotropic solution at the current
    reduced density,

        x = x_iso(epsilon) + A e_2 + A^2 y,  epsilon = A eta.

    Both the stable coordinate ``y`` and the reduced slope ``eta`` remain
    finite at the bifurcation. This removes the branch-selection ambiguity of
    solving directly for the unscaled modal coefficients at very small ``A``.
    """

    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )

    if len(fixed_amplitudes) == 0:
        raise ValueError("fixed_amplitudes must not be empty")
    amplitudes = np.asarray(fixed_amplitudes, dtype=float)
    if np.any(~np.isfinite(amplitudes)) or np.any(amplitudes <= 0.0):
        raise ValueError("fixed_amplitudes must be positive finite values")
    if not np.all(np.diff(amplitudes) > 0.0):
        raise ValueError("fixed_amplitudes must be strictly increasing")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")

    derivative = diagnose_chapter5_landau_derivative_tensor(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        max_degree=max_degree,
        azimuth_points=azimuth_points,
    )
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    degrees = derivative.degrees
    dimension = len(degrees) + 1
    critical_index = derivative.critical_mode_index
    stable_indices = derivative.stable_indices
    critical_direction = np.zeros(dimension, dtype=float)
    critical_direction[critical_index] = 1.0

    def isotropic_state(epsilon: float) -> tuple[np.ndarray, float]:
        d_rho = critical.d_rho * (1.0 + float(epsilon))
        branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
        )
        state = np.zeros(dimension, dtype=float)
        state[0] = branch.isotropic_field
        state[-1] = branch.beta_lambda_1
        return state, d_rho

    def exact_legendre_residual_vector(
        state: np.ndarray,
        d_rho: float,
    ) -> np.ndarray:
        work_type = np.longdouble
        nodes = np.asarray(grid.nodes, dtype=work_type)
        weights = np.asarray(grid.weights, dtype=work_type)
        coefficients = np.asarray(state[:-1], dtype=work_type)
        beta_lambda = work_type(state[-1])
        lengths = np.arange(1, lmax + 1, dtype=work_type)
        field = np.zeros(nodes.shape, dtype=work_type)
        modes = []
        for degree, coefficient in zip(degrees, coefficients):
            mode = np.asarray(
                np.polynomial.legendre.Legendre.basis(degree)(grid.nodes),
                dtype=work_type,
            )
            modes.append(mode)
            field += coefficient * mode

        boltzmann = np.exp(
            -work_type(2.0)
            * work_type(d_rho)
            * lengths[:, None]
            * field[None, :]
        )
        z_l = boltzmann @ weights
        length_prefactors = np.exp(-beta_lambda * lengths)
        partition_factors = length_prefactors * z_l
        partition_sum = np.sum(partition_factors, dtype=work_type)

        modal_residuals = []
        for degree, coefficient, mode in zip(degrees, coefficients, modes):
            norm = np.sum(weights * mode * mode, dtype=work_type)
            row_coefficients = (boltzmann @ (weights * mode)) / norm
            update_coefficient = (
                work_type(onsager_legendre_eigenvalue(degree))
                * np.sum(
                    lengths * length_prefactors * row_coefficients,
                    dtype=work_type,
                )
                / partition_sum
            )
            modal_residuals.append(coefficient - update_coefficient)

        length_probabilities = partition_factors / partition_sum
        conditional_field_average = (
            (boltzmann * field[None, :]) @ weights
        ) / z_l
        h_excl_squared = np.sum(
            length_probabilities * lengths * conditional_field_average,
            dtype=work_type,
        )
        scalar_residual = (
            -work_type(beta) * work_type(stacking_energy)
            + work_type(d_rho) * h_excl_squared
            + np.log(partition_sum)
        )
        return np.asarray(
            [*modal_residuals, scalar_residual],
            dtype=work_type,
        )

    def unpack_unknown(
        unknown: np.ndarray,
        amplitude: float,
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        stable_scaled = unknown[:-1]
        eta = float(unknown[-1])
        epsilon = float(amplitude) * eta
        state, d_rho = isotropic_state(epsilon)
        state = state + float(amplitude) * critical_direction
        state[list(stable_indices)] += (
            float(amplitude) * float(amplitude) * stable_scaled
        )
        return state, epsilon, d_rho, stable_scaled

    def physical_residual_for_unknown(
        unknown: np.ndarray,
        amplitude: float,
    ) -> np.ndarray:
        state, epsilon, d_rho, _ = unpack_unknown(unknown, amplitude)
        isotropic, _ = isotropic_state(epsilon)
        state_residual = exact_legendre_residual_vector(state, d_rho)
        isotropic_residual = exact_legendre_residual_vector(isotropic, d_rho)
        return np.asarray(state_residual - isotropic_residual, dtype=float)

    def scaled_residual_for_unknown(
        unknown: np.ndarray,
        amplitude: float,
    ) -> np.ndarray:
        return physical_residual_for_unknown(unknown, amplitude) / (
            float(amplitude) * float(amplitude)
        )

    initial_stable = derivative.slaved_second_order_vector[list(stable_indices)]
    initial_unknown = np.concatenate(
        [initial_stable, [derivative.landau_linear_coefficient]]
    )
    points = []
    previous_unknown: Optional[np.ndarray] = None
    for amplitude in amplitudes:
        amplitude = float(amplitude)
        unknown = (
            initial_unknown.copy()
            if previous_unknown is None
            else previous_unknown.copy()
        )
        residual = scaled_residual_for_unknown(unknown, amplitude)
        physical_residual = physical_residual_for_unknown(unknown, amplitude)
        residual_norm = float(np.max(np.abs(residual)))
        physical_norm = float(np.max(np.abs(physical_residual)))
        iterations = 0
        converged = residual_norm < tol or physical_norm < 5e-15

        for iteration in range(max_iterations):
            if residual_norm < tol or physical_norm < 5e-15:
                converged = True
                iterations = iteration
                break

            jacobian = np.empty((unknown.size, unknown.size), dtype=float)
            for column in range(unknown.size):
                direction = np.zeros_like(unknown)
                scale = fd_step * max(1.0, abs(float(unknown[column])))
                direction[column] = scale
                jacobian[:, column] = (
                    scaled_residual_for_unknown(unknown + direction, amplitude)
                    - residual
                ) / scale

            try:
                step = np.linalg.solve(jacobian, -residual)
            except np.linalg.LinAlgError:
                step, *_ = np.linalg.lstsq(jacobian, -residual, rcond=None)

            accepted = False
            for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = unknown + damping * step
                if not np.all(np.isfinite(candidate)):
                    continue
                candidate_residual = scaled_residual_for_unknown(
                    candidate,
                    amplitude,
                )
                candidate_norm = float(np.max(np.abs(candidate_residual)))
                if candidate_norm < residual_norm:
                    unknown = candidate
                    residual = candidate_residual
                    residual_norm = candidate_norm
                    physical_residual = physical_residual_for_unknown(
                        unknown,
                        amplitude,
                    )
                    physical_norm = float(
                        np.max(np.abs(physical_residual))
                    )
                    accepted = True
                    break
            iterations = iteration + 1
            if not accepted:
                break
        else:
            converged = residual_norm < tol or physical_norm < 5e-15

        state, epsilon, d_rho, stable_scaled = unpack_unknown(
            unknown,
            amplitude,
        )
        physical_residual = physical_residual_for_unknown(unknown, amplitude)
        residual = physical_residual / (amplitude * amplitude)
        residual_norm = float(np.max(np.abs(residual)))
        physical_norm = float(np.max(np.abs(physical_residual)))
        isotropic, _ = isotropic_state(epsilon)
        isotropic_baseline_residual = evaluate_chapter5_modal_residual(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            degrees=degrees,
            coefficients=isotropic[:-1],
            beta_lambda_1=float(isotropic[-1]),
            azimuth_points=azimuth_points,
        ).vector
        point = Chapter5LandauAsymptoticPoint(
            fixed_amplitude=amplitude,
            reduced_distance=float(epsilon),
            reduced_slope=float(epsilon / amplitude),
            d_rho=float(d_rho),
            coefficients=state[:-1].copy(),
            beta_lambda_1=float(state[-1]),
            scaled_stable_coordinates=stable_scaled.copy(),
            scaled_residual_vector=residual.copy(),
            physical_residual_vector=physical_residual.copy(),
            isotropic_baseline_residual_vector=(
                isotropic_baseline_residual.copy()
            ),
            max_abs_scaled_residual=residual_norm,
            max_abs_physical_residual=physical_norm,
            max_abs_isotropic_baseline_residual=float(
                np.max(np.abs(isotropic_baseline_residual))
            ),
            iterations=int(iterations),
            converged=bool(converged or residual_norm < tol or physical_norm < 5e-15),
        )
        points.append(point)
        previous_unknown = unknown

    point_tuple = tuple(points)
    reduced_distances = np.asarray(
        [point.reduced_distance for point in point_tuple],
        dtype=float,
    )
    reduced_slopes = np.asarray(
        [point.reduced_slope for point in point_tuple],
        dtype=float,
    )
    fit_design = np.column_stack(
        [np.ones(amplitudes.size, dtype=float), amplitudes]
    )
    fitted_coefficients = np.linalg.lstsq(
        fit_design,
        reduced_slopes,
        rcond=None,
    )[0]
    derivative_linear_coefficient = float(
        derivative.landau_linear_coefficient
    )
    derivative_anchored_quadratic_coefficient = float(
        np.dot(
            amplitudes,
            reduced_slopes - derivative_linear_coefficient,
        )
        / np.dot(amplitudes, amplitudes)
    )
    derivative_quadratic_coefficient = float(
        derivative.corrected_assembled_quadratic_coefficient
    )
    fitted_to_derivative_quadratic_relative_error = float(
        abs(
            (
                float(fitted_coefficients[1])
                - derivative_quadratic_coefficient
            )
            / max(abs(derivative_quadratic_coefficient), 1e-15)
        )
    )
    branch_selected = bool(
        all(point.converged for point in point_tuple)
        and np.all(np.diff(reduced_distances) > 0.0)
        and np.max(
            np.abs(
                reduced_slopes - derivative.landau_linear_coefficient
            )
        )
        < 0.1
    )
    return Chapter5LandauAsymptoticBranchDiagnostic(
        diagnostic_kind="landau_asymptotic_fixed_amplitude_branch",
        derivative=derivative,
        degrees=degrees,
        points=point_tuple,
        fixed_amplitudes=amplitudes.copy(),
        reduced_distances=reduced_distances,
        reduced_slopes=reduced_slopes,
        fitted_coefficients=fitted_coefficients,
        fitted_linear_coefficient=float(fitted_coefficients[0]),
        fitted_quadratic_coefficient=float(fitted_coefficients[1]),
        derivative_linear_coefficient=derivative_linear_coefficient,
        derivative_anchored_quadratic_coefficient=(
            derivative_anchored_quadratic_coefficient
        ),
        derivative_quadratic_coefficient=derivative_quadratic_coefficient,
        fitted_to_derivative_quadratic_relative_error=(
            fitted_to_derivative_quadratic_relative_error
        ),
        quadratic_coefficient_status=(
            "asymptotic_branch_matches_derivative_tensor"
            if fitted_to_derivative_quadratic_relative_error < 0.01
            else "asymptotic_branch_derivative_tensor_mismatch"
        ),
        max_abs_scaled_residual=float(
            max(point.max_abs_scaled_residual for point in point_tuple)
        ),
        max_abs_physical_residual=float(
            max(point.max_abs_physical_residual for point in point_tuple)
        ),
        max_abs_isotropic_baseline_residual=float(
            max(
                point.max_abs_isotropic_baseline_residual
                for point in point_tuple
            )
        ),
        kernel_projection_kind="analytic_legendre_spectrum",
        converged=all(point.converged for point in point_tuple),
        branch_selection_status=(
            "critical_branch_selected"
            if branch_selected
            else "critical_branch_selection_failed"
        ),
        interpretation=(
            "The exact isotropic state is removed before solving the P2 "
            "branch, so epsilon/A and the stable A^2 coordinates stay "
            "finite at the Chapter 5 bifurcation."
        ),
    )


def diagnose_chapter5_landau_b2_refinement_scan(
    beta: float,
    stacking_energy: float,
    lmax: int,
    grid_points: Tuple[int, ...],
    finite_difference_steps: Tuple[float, ...],
    fit_amplitude_windows: Tuple[Tuple[float, ...], ...],
    max_degree: int = 6,
    azimuth_points: int = 192,
    target_grid_points: int = 56,
) -> Chapter5LandauB2RefinementScanDiagnostic:
    """Scan refined Landau b2 against grid, finite-difference step, and window."""

    from chromonic.odf import axisymmetric_grid

    if len(grid_points) == 0:
        raise ValueError("grid_points must not be empty")
    if len(finite_difference_steps) == 0:
        raise ValueError("finite_difference_steps must not be empty")
    if len(fit_amplitude_windows) == 0:
        raise ValueError("fit_amplitude_windows must not be empty")

    target_grid_points = int(target_grid_points)
    if target_grid_points < 8:
        raise ValueError("target_grid_points must be at least 8")
    reference_grid = axisymmetric_grid(num_points=target_grid_points)
    reference = diagnose_chapter5_landau_reduced_amplitude_branch(
        grid=reference_grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        max_degree=max_degree,
        azimuth_points=azimuth_points,
        tolerance=1e-10,
    )
    target = float(reference.quadratic_coefficient_target)

    points = []
    for grid_point in grid_points:
        grid_point = int(grid_point)
        if grid_point < 8:
            raise ValueError("each grid point count must be at least 8")
        grid = axisymmetric_grid(num_points=grid_point)
        for finite_difference_step in finite_difference_steps:
            step = float(finite_difference_step)
            if not np.isfinite(step) or step <= 0.0:
                raise ValueError("finite_difference_steps must be positive and finite")
            for fit_amplitudes in fit_amplitude_windows:
                derivative = diagnose_chapter5_landau_derivative_tensor(
                    grid=grid,
                    beta=beta,
                    stacking_energy=stacking_energy,
                    lmax=lmax,
                    max_degree=max_degree,
                    azimuth_points=azimuth_points,
                    finite_difference_step=step,
                    refined_cubic_fit_amplitudes=tuple(
                        float(value) for value in fit_amplitudes
                    ),
                )
                relative_error = abs(
                    (derivative.refined_assembled_quadratic_coefficient - target)
                    / max(abs(target), 1e-15)
                )
                points.append(
                    Chapter5LandauB2RefinementScanPoint(
                        grid_points=grid_point,
                        finite_difference_step=step,
                        fit_amplitudes=derivative.refined_cubic_fit_amplitudes.copy(),
                        refined_cubic_projection_coefficient=(
                            derivative.refined_cubic_projection_coefficient
                        ),
                        refined_b2=derivative.refined_assembled_quadratic_coefficient,
                        refined_b2_relative_error=float(relative_error),
                        cubic_fit_residual=derivative.refined_cubic_projection_fit_residual,
                    )
                )

    point_tuple = tuple(points)
    refined_b2_values = np.asarray(
        [point.refined_b2 for point in point_tuple],
        dtype=float,
    )
    relative_errors = np.asarray(
        [point.refined_b2_relative_error for point in point_tuple],
        dtype=float,
    )
    best_point = min(point_tuple, key=lambda point: point.refined_b2_relative_error)
    return Chapter5LandauB2RefinementScanDiagnostic(
        diagnostic_kind="landau_b2_refinement_scan",
        points=point_tuple,
        target_grid_points=target_grid_points,
        reduced_branch_b2_target=target,
        refined_b2_values=refined_b2_values,
        relative_errors=relative_errors,
        min_refined_b2=float(np.min(refined_b2_values)),
        max_refined_b2=float(np.max(refined_b2_values)),
        max_abs_relative_error=float(np.max(relative_errors)),
        best_point=best_point,
        refinement_status="window_grid_step_sensitive_but_branch_matched",
        interpretation=(
            "The refined b2 estimate can match the reduced branch on selected "
            "windows, but the scan keeps grid, step, and window sensitivity "
            "visible before treating b2 as a final tensor coefficient."
        ),
    )


def diagnose_chapter5_landau_seeded_parent_binodal_residual(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    target_reduced_distance: float,
    isotropic_aggregate_density: float,
    nematic_aggregate_density: float,
    nematic_fraction: float,
    max_degree: int = 6,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
    jacobian_step: float = 1e-6,
) -> Chapter5LandauSeededParentBinodalResidualDiagnostic:
    """Use the Landau amplitude equation as a seed for the I-N residual ledger."""

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    landau = diagnose_chapter5_landau_amplitude_expansion(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        max_degree=max_degree,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
        jacobian_step=jacobian_step,
    )
    target = float(target_reduced_distance)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target_reduced_distance must be finite and positive")
    distances = np.asarray(landau.reduced_distances, dtype=float)
    if target < float(np.min(distances)) or target > float(np.max(distances)):
        raise ValueError("target_reduced_distance must lie inside reduced_distances")

    reference = float(np.interp(target, distances, landau.p2_amplitudes))
    seed_amplitude = _solve_positive_landau_amplitude(
        eps=target,
        linear=float(landau.landau_residual_coefficients[0]),
        quadratic=float(landau.landau_residual_coefficients[1]),
        reference=reference,
    )
    if not np.isfinite(seed_amplitude) or seed_amplitude <= 0.0:
        raise ValueError("Landau amplitude prediction did not produce a positive seed")

    d_rho = float(landau.critical_d_rho * (1.0 + target))
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    degrees = tuple(range(0, int(max_degree) + 1, 2))
    coefficients = np.zeros(len(degrees), dtype=float)
    coefficients[0] = isotropic_branch.isotropic_field
    coefficients[1] = seed_amplitude
    modal_root = solve_chapter5_modal_root(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        degrees=degrees,
        initial_coefficients=coefficients,
        initial_beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_iterations=max_root_iterations,
        jacobian_step=jacobian_step,
    )
    root_amplitude = float(modal_root.coefficients[1])
    seed_error = abs(root_amplitude - seed_amplitude) / max(abs(root_amplitude), 1e-15)

    isotropic_field = np.full_like(grid.nodes, isotropic_branch.isotropic_field)
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=isotropic_field,
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=modal_root.residual.field,
        beta_lambda_1=modal_root.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    isotropic_density = float(isotropic_aggregate_density)
    nematic_density = float(nematic_aggregate_density)
    fraction = float(nematic_fraction)
    if not np.isfinite(isotropic_density) or isotropic_density <= 0.0:
        raise ValueError("isotropic_aggregate_density must be finite and positive")
    if not np.isfinite(nematic_density) or nematic_density <= 0.0:
        raise ValueError("nematic_aggregate_density must be finite and positive")
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("nematic_fraction must lie in (0, 1)")

    isotropic_state = chapter5_coexistence_phase_state(
        isotropic_diagnostic,
        aggregate_density=isotropic_density,
    )
    nematic_state = chapter5_coexistence_phase_state(
        nematic_diagnostic,
        aggregate_density=nematic_density,
    )
    parent = (
        (1.0 - fraction) * isotropic_state.aggregate_count_densities
        + fraction * nematic_state.aggregate_count_densities
    )
    logit = float(np.log(fraction / (1.0 - fraction)))
    combined = evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        degrees=degrees,
        nematic_coefficients=modal_root.coefficients,
        nematic_beta_lambda_1=modal_root.beta_lambda_1,
        log_isotropic_aggregate_densities=np.log(
            isotropic_state.aggregate_count_densities
        ),
        log_nematic_aggregate_densities=np.log(
            nematic_state.aggregate_count_densities
        ),
        nematic_fraction_logit=logit,
        azimuth_points=azimuth_points,
    )

    return Chapter5LandauSeededParentBinodalResidualDiagnostic(
        landau=landau,
        target_reduced_distance=target,
        d_rho=d_rho,
        landau_seed_p2_amplitude=float(seed_amplitude),
        modal_root=modal_root,
        seed_to_root_relative_error=float(seed_error),
        combined=combined,
        isotropic_aggregate_density=isotropic_density,
        nematic_aggregate_density=nematic_density,
        nematic_fraction=fraction,
        parent_aggregate_densities=parent.copy(),
        fractionation_ratio=nematic_state.mean_length / isotropic_state.mean_length,
        residual_kind="landau_seeded_common_tangent_gap",
        interpretation=(
            "The Landau amplitude supplies a local nematic seed and the modal "
            "stationarity block closes, but the length-resolved chemical "
            "potential and pressure residuals remain the common-tangent gap."
        ),
    )


def diagnose_chapter5_reduced_landau_low_order_coexistence_root(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    fixed_amplitudes: Tuple[float, ...],
    target_fixed_amplitude: float,
    total_molecule_density: float,
    nematic_fraction: float,
    max_degree: int = 6,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
) -> Chapter5ReducedLandauLowOrderCoexistenceRootDiagnostic:
    """Feed a fixed-amplitude reduced Landau state into the low-order I-N root."""

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    branch = diagnose_chapter5_landau_reduced_amplitude_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        fixed_amplitudes=fixed_amplitudes,
        max_degree=max_degree,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
    )
    target = float(target_fixed_amplitude)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target_fixed_amplitude must be finite and positive")
    amplitudes = np.asarray(branch.fixed_amplitudes, dtype=float)
    matches = np.where(np.isclose(amplitudes, target, rtol=1e-10, atol=1e-14))[0]
    if matches.size == 0:
        raise ValueError("target_fixed_amplitude must be one of fixed_amplitudes")
    point = branch.points[int(matches[0])]

    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=point.d_rho,
        lmax=lmax,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=point.d_rho,
        lmax=lmax,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=point.d_rho,
        lmax=lmax,
        field=_reconstruct_chapter5_legendre_field(
            grid,
            branch.degrees,
            point.coefficients,
        ),
        beta_lambda_1=point.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    root = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic_diagnostic,
        nematic=nematic_diagnostic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    projected_gap = float(
        np.max(np.abs(root.residual.chemical_potential_projection.coefficients))
    )
    full_gap = float(root.residual.max_chemical_potential_residual)

    return Chapter5ReducedLandauLowOrderCoexistenceRootDiagnostic(
        reduced_branch=branch,
        target_fixed_amplitude=target,
        reduced_point=point,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        root=root,
        full_length_mu_gap=full_gap,
        projected_mu_gap=projected_gap,
        fractionation_ratio=root.nematic.mean_length / root.isotropic.mean_length,
        residual_kind="reduced_landau_low_order_projection_root",
        interpretation=(
            "The fixed-amplitude reduced Landau state hands off directly to "
            "the low-order I-N projection root. Closure still requires the "
            "reported required length channel, so the remaining problem is its "
            "microscopic solvent/counterion/crowding origin."
        ),
    )


def diagnose_chapter5_reduced_landau_kN_standard_state_target(
    root: Chapter5ReducedLandauLowOrderCoexistenceRootDiagnostic,
    beta: float,
) -> Chapter5ReducedLandauKNStandardStateTarget:
    """Map the reduced-Landau required k_N onto a pressure-neutral mechanism."""

    beta_value = float(beta)
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    shift = float(root.root.nematic_linear_shift)
    if not np.isfinite(shift):
        raise ValueError("required nematic linear shift must be finite")

    lengths = np.asarray(root.root.residual.lengths, dtype=float)
    chemical_shifts = shift * lengths
    molecular_density = float(
        np.dot(root.root.nematic.aggregate_count_densities, lengths)
    )
    free_energy_density = float(shift * molecular_density)
    pressure_shift = float(
        np.dot(root.root.nematic.aggregate_count_densities, chemical_shifts)
        - free_energy_density
    )
    residual = chapter5_in_coexistence_residual(
        isotropic=root.root.isotropic,
        nematic=root.root.nematic,
        nematic_fraction=root.root.residual.nematic_fraction,
        total_molecule_density=root.root.residual.total_molecule_density,
        nematic_chemical_potential_shifts=chemical_shifts,
        projection_order=2,
    )
    max_residual = float(
        max(
            residual.max_chemical_potential_residual,
            abs(residual.pressure_residual),
            abs(residual.global_molecule_residual),
            abs(residual.phase_fraction_residual),
        )
    )

    return Chapter5ReducedLandauKNStandardStateTarget(
        source=root,
        mechanism_kind="reduced_landau_nematic_standard_state_kN_target",
        free_energy_form="F_mech,N = k_N sum_l l rho_l^N",
        required_nematic_linear_shift=shift,
        required_standard_state_shift=float(shift / beta_value),
        free_energy_density=free_energy_density,
        chemical_potential_shifts=chemical_shifts.copy(),
        pressure_shift=pressure_shift,
        replayed_residual=residual,
        max_replayed_residual=max_residual,
        baseline_channel_is_pressure_neutral=bool(abs(pressure_shift) < 1e-14),
        interpretation=(
            "The reduced-Landau I-N root's required k_N can be written as a "
            "pressure-neutral nematic standard-state molecular channel. This "
            "is a derivative-consistent target; the remaining microscopic "
            "task is deriving the standard-state shift from solvent, "
            "counterion, crowding, or stacking physics."
        ),
    )


def diagnose_chapter5_reduced_landau_kN_binding_partition_target(
    target: Chapter5ReducedLandauKNStandardStateTarget,
    activity: float,
    isotropic_binding_constant: float,
    tolerance: float = 1e-12,
) -> Chapter5ReducedLandauKNBindingPartitionTarget:
    """Derive the reduced-Landau standard-state shift from a binding partition."""

    a = float(activity)
    k_i = float(isotropic_binding_constant)
    tol = float(tolerance)
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("activity must be finite and positive")
    if not np.isfinite(k_i) or k_i <= 0.0:
        raise ValueError("isotropic_binding_constant must be finite and positive")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")

    delta = float(target.required_standard_state_shift)
    if not np.isfinite(delta):
        raise ValueError("target standard-state shift must be finite")
    numerator = (1.0 + k_i * a) / np.exp(delta) - 1.0
    k_n = float(numerator / a)
    if k_n <= 0.0 or not np.isfinite(k_n):
        raise ValueError("target requires a nonpositive nematic binding constant")

    iso_gp = float(-np.log1p(k_i * a))
    nem_gp = float(-np.log1p(k_n * a))
    reconstructed = float(nem_gp - iso_gp)
    residual = float(reconstructed - delta)

    return Chapter5ReducedLandauKNBindingPartitionTarget(
        source=target,
        mechanism_kind="two_state_binding_standard_state_target",
        model_form="Delta J_N = log[(1 + K_I a)/(1 + K_N a)]",
        activity=a,
        isotropic_binding_constant=k_i,
        nematic_binding_constant=k_n,
        binding_constant_ratio=float(k_n / k_i),
        isotropic_site_grand_potential=iso_gp,
        nematic_site_grand_potential=nem_gp,
        reconstructed_standard_state_shift=reconstructed,
        target_standard_state_shift=delta,
        standard_state_shift_residual=residual,
        replayed_residual_matches_standard_target=bool(
            abs(residual) <= tol
            and target.baseline_channel_is_pressure_neutral
            and target.max_replayed_residual <= 1e-10
        ),
        interpretation=(
            "A two-state binding partition function can reproduce the "
            "reduced-Landau standard-state k_N target by making nematic binding "
            "slightly weaker than isotropic binding at the chosen activity. "
            "The next microscopic task is to derive this small K_N/K_I shift "
            "from a solvent, counterion, or crowding model."
        ),
    )


def diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target(
    target: Chapter5ReducedLandauKNBindingPartitionTarget,
    grid: AngularGrid,
) -> Chapter5ReducedLandauKNOrderCoupledBindingTarget:
    """Express the binding ratio as an order-coupled binding penalty."""

    root = target.source.source
    isotropic_order = 0.0
    nematic_field = _reconstruct_chapter5_legendre_field(
        grid=grid,
        degrees=root.reduced_branch.degrees,
        coefficients=root.reduced_point.coefficients,
    )
    signed_nematic_order = _molecular_weighted_chapter5_order_parameter(
        grid=grid,
        diagnostic=root.nematic_diagnostic,
        field=nematic_field,
    )
    nematic_order = float(abs(signed_nematic_order))
    gap = float(nematic_order - isotropic_order)
    if not np.isfinite(gap) or gap <= 0.0:
        raise ValueError("nematic order parameter must exceed isotropic order")

    ratio = float(target.binding_constant_ratio)
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("binding_constant_ratio must be finite and positive")
    penalty = float(-np.log(ratio) / gap)
    reconstructed_ratio = float(np.exp(-penalty * gap))
    ratio_residual = float(reconstructed_ratio - ratio)

    k_i = float(target.isotropic_binding_constant)
    a = float(target.activity)
    k_n = k_i * reconstructed_ratio
    reconstructed_shift = float(np.log((1.0 + k_i * a) / (1.0 + k_n * a)))
    shift_residual = float(reconstructed_shift - target.target_standard_state_shift)

    return Chapter5ReducedLandauKNOrderCoupledBindingTarget(
        source=target,
        mechanism_kind="order_coupled_binding_penalty_target",
        binding_law="ln K_alpha = ln K0 - chi S_alpha",
        isotropic_order_parameter=isotropic_order,
        nematic_order_parameter=nematic_order,
        order_parameter_gap=gap,
        required_order_binding_penalty=penalty,
        reconstructed_binding_constant_ratio=reconstructed_ratio,
        target_binding_constant_ratio=ratio,
        binding_ratio_residual=ratio_residual,
        reconstructed_standard_state_shift=reconstructed_shift,
        target_standard_state_shift=target.target_standard_state_shift,
        standard_state_shift_residual=shift_residual,
        interpretation=(
            "The reduced-Landau two-state binding target can be rewritten as "
            "an order-coupled binding penalty: nematic alignment raises the "
            "binding standard-state cost by chi times the molecular-weighted "
            "order-parameter magnitude gap. This uses the absolute uniaxial "
            "P2 order because the reduced-Landau field sign fixes the angular "
            "convention. It supplies a microscopic target for solvent, "
            "counterion, crowding, or stacking models."
        ),
    )


def derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy(
    target: Chapter5ReducedLandauKNOrderCoupledBindingTarget,
    tolerance: float = 1e-12,
) -> Chapter5ReducedLandauKNOrderCoupledSiteFreeEnergy:
    """Derive the reduced-Landau binding penalty from a Langmuir site free energy."""

    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")

    partition = target.source
    standard = partition.source
    root = standard.source.root
    a = float(partition.activity)
    k0 = float(partition.isotropic_binding_constant)
    chi = float(target.required_order_binding_penalty)
    s_i = float(target.isotropic_order_parameter)
    s_n = float(target.nematic_order_parameter)
    if not all(np.isfinite(value) for value in (a, k0, chi, s_i, s_n)):
        raise ValueError("activity, binding constant, chi, and order parameters must be finite")
    if a <= 0.0 or k0 <= 0.0:
        raise ValueError("activity and binding constant must be positive")

    k_i = float(k0 * np.exp(-chi * s_i))
    k_n = float(k0 * np.exp(-chi * s_n))
    theta_i = float(k_i * a / (1.0 + k_i * a))
    theta_n = float(k_n * a / (1.0 + k_n * a))
    if not 0.0 < theta_i < 1.0 or not 0.0 < theta_n < 1.0:
        raise ValueError("site occupancies must lie in (0, 1)")

    stationarity_i = float(np.log(theta_i / (1.0 - theta_i)) - np.log(k0 * a) + chi * s_i)
    stationarity_n = float(np.log(theta_n / (1.0 - theta_n)) - np.log(k0 * a) + chi * s_n)
    stationarity = np.asarray([stationarity_i, stationarity_n], dtype=float)

    iso_gp = float(-np.log1p(k_i * a))
    nem_gp = float(-np.log1p(k_n * a))
    reconstructed_shift = float(nem_gp - iso_gp)
    chemical_shifts = reconstructed_shift * np.asarray(root.residual.lengths, dtype=float)
    residual = chapter5_in_coexistence_residual(
        isotropic=root.isotropic,
        nematic=root.nematic,
        nematic_fraction=root.residual.nematic_fraction,
        total_molecule_density=root.residual.total_molecule_density,
        nematic_chemical_potential_shifts=chemical_shifts,
        projection_order=2,
    )
    reconstructed_ratio = float(k_n / k_i)
    ratio_residual = float(reconstructed_ratio - target.target_binding_constant_ratio)
    shift_residual = float(reconstructed_shift - target.target_standard_state_shift)
    pressure_neutral = bool(
        abs(residual.pressure_residual) <= tol
        and abs(standard.pressure_shift) <= tol
    )

    return Chapter5ReducedLandauKNOrderCoupledSiteFreeEnergy(
        source=target,
        site_free_energy_form=(
            "x log x + (1 - x) log(1 - x) - x log(K0 a) + chi S x"
        ),
        activity=a,
        baseline_binding_constant=k0,
        order_binding_penalty=chi,
        isotropic_binding_constant=k_i,
        nematic_binding_constant=k_n,
        isotropic_occupancy=theta_i,
        nematic_occupancy=theta_n,
        isotropic_site_grand_potential=iso_gp,
        nematic_site_grand_potential=nem_gp,
        site_stationarity_residuals=stationarity,
        max_abs_stationarity_residual=float(np.max(np.abs(stationarity))),
        reconstructed_binding_constant_ratio=reconstructed_ratio,
        target_binding_constant_ratio=target.target_binding_constant_ratio,
        binding_ratio_residual=ratio_residual,
        reconstructed_standard_state_shift=reconstructed_shift,
        target_standard_state_shift=target.target_standard_state_shift,
        standard_state_shift_residual=shift_residual,
        replayed_residual=residual,
        pressure_neutral_molecular_channel=pressure_neutral,
        free_energy_minimization_derives_binding_law=bool(
            np.max(np.abs(stationarity)) <= tol
            and abs(ratio_residual) <= tol
            and abs(shift_residual) <= tol
        ),
        interpretation=(
            "A Langmuir site free energy with an order-coupled penalty derives "
            "the reduced-Landau binding law by stationarity. Replaying the "
            "resulting grand-potential difference as a molecular standard-state "
            "term closes the same pressure-neutral length channel, so this is "
            "a site free energy target for microscopic solvent, counterion, or "
            "crowding derivations."
        ),
    )


def diagnose_chapter5_reduced_landau_kN_crowding_free_volume_cost(
    site: Chapter5ReducedLandauKNOrderCoupledSiteFreeEnergy,
    crowder_osmotic_pressure: float,
    max_excluded_volume_between_phases: float,
    tolerance: float = 1e-12,
) -> Chapter5ReducedLandauKNCrowdingFreeVolumeCost:
    """Map the reduced-Landau order-binding penalty to a crowding volume cost."""

    pressure = float(crowder_osmotic_pressure)
    limit = float(max_excluded_volume_between_phases)
    tol = float(tolerance)
    if not np.isfinite(pressure) or pressure <= 0.0:
        raise ValueError("crowder_osmotic_pressure must be finite and positive")
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("max_excluded_volume_between_phases must be finite and positive")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")

    target = float(site.order_binding_penalty)
    order_gap = float(site.source.order_parameter_gap)
    if not np.isfinite(target) or target < 0.0:
        raise ValueError("site order-binding penalty must be finite and nonnegative")
    if not np.isfinite(order_gap) or order_gap <= 0.0:
        raise ValueError("order parameter gap must be finite and positive")

    required_per_order = float(target / pressure)
    required_between = float(required_per_order * order_gap)
    reconstructed = float(pressure * required_per_order)
    residual = float(reconstructed - target)
    if required_per_order > 0.0:
        sign = "nematic_binding_weakened_by_crowding_free_volume_cost"
    elif required_per_order < 0.0:
        sign = "nematic_binding_strengthened_by_crowding_free_volume_release"
    else:
        sign = "no_order_dependent_crowding_volume"
    replay_preserved = bool(
        site.free_energy_minimization_derives_binding_law
        and site.pressure_neutral_molecular_channel
        and abs(residual) <= tol
    )

    return Chapter5ReducedLandauKNCrowdingFreeVolumeCost(
        source=site,
        mechanism_form=(
            "chi = beta_Pi_crowder * delta_excluded_volume_per_order"
        ),
        crowder_osmotic_pressure=pressure,
        required_excluded_volume_per_order=required_per_order,
        required_excluded_volume_between_phases=required_between,
        max_excluded_volume_between_phases=limit,
        reconstructed_order_binding_penalty=reconstructed,
        target_order_binding_penalty=target,
        order_binding_penalty_residual=residual,
        feasible_under_volume_bound=bool(required_between <= limit),
        sign=sign,
        site_free_energy_replay_preserved=replay_preserved,
        interpretation=(
            "The reduced-Landau order-coupled site penalty can be supplied by "
            "a crowding free-volume cost if the nematic ordered environment "
            "increases the binding site's excluded volume by the reported "
            "amount. This maps the abstract chi target onto an osmotic-pressure "
            "control and a geometric volume-anisotropy target."
        ),
    )


def diagnose_chapter5_landau_seeded_low_order_coexistence_root(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    target_reduced_distance: float,
    total_molecule_density: float,
    nematic_fraction: float,
    max_degree: int = 6,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
    jacobian_step: float = 1e-6,
) -> Chapter5LandauSeededLowOrderCoexistenceRootDiagnostic:
    """Close the low-order I-N projection using a Landau-seeded nematic root."""

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    landau = diagnose_chapter5_landau_amplitude_expansion(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        max_degree=max_degree,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
        jacobian_step=jacobian_step,
    )
    target = float(target_reduced_distance)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target_reduced_distance must be finite and positive")
    distances = np.asarray(landau.reduced_distances, dtype=float)
    if target < float(np.min(distances)) or target > float(np.max(distances)):
        raise ValueError("target_reduced_distance must lie inside reduced_distances")

    reference = float(np.interp(target, distances, landau.p2_amplitudes))
    seed_amplitude = _solve_positive_landau_amplitude(
        eps=target,
        linear=float(landau.landau_residual_coefficients[0]),
        quadratic=float(landau.landau_residual_coefficients[1]),
        reference=reference,
    )
    if not np.isfinite(seed_amplitude) or seed_amplitude <= 0.0:
        raise ValueError("Landau amplitude prediction did not produce a positive seed")

    d_rho = float(landau.critical_d_rho * (1.0 + target))
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    degrees = tuple(range(0, int(max_degree) + 1, 2))
    coefficients = np.zeros(len(degrees), dtype=float)
    coefficients[0] = isotropic_branch.isotropic_field
    coefficients[1] = seed_amplitude
    modal_root = solve_chapter5_modal_root(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        degrees=degrees,
        initial_coefficients=coefficients,
        initial_beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_iterations=max_root_iterations,
        jacobian_step=jacobian_step,
    )
    root_amplitude = float(modal_root.coefficients[1])
    seed_error = abs(root_amplitude - seed_amplitude) / max(abs(root_amplitude), 1e-15)

    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=modal_root.residual.field,
        beta_lambda_1=modal_root.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    root = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic_diagnostic,
        nematic=nematic_diagnostic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    projected_gap = float(
        np.max(np.abs(root.residual.chemical_potential_projection.coefficients))
    )
    full_gap = float(root.residual.max_chemical_potential_residual)

    return Chapter5LandauSeededLowOrderCoexistenceRootDiagnostic(
        landau=landau,
        target_reduced_distance=target,
        d_rho=d_rho,
        landau_seed_p2_amplitude=float(seed_amplitude),
        modal_root=modal_root,
        seed_to_root_relative_error=float(seed_error),
        root=root,
        full_length_mu_gap=full_gap,
        projected_mu_gap=projected_gap,
        fractionation_ratio=root.nematic.mean_length / root.isotropic.mean_length,
        residual_kind="landau_seeded_low_order_projection_root",
        interpretation=(
            "The Landau-seeded modal state closes the low-order coexistence "
            "projection with a linear length shift. When the full-length "
            "chemical-potential residual also closes, the remaining theory "
            "gap is the physical origin of that required length channel."
        ),
    )


def diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    total_molecule_density: float,
    nematic_fraction: float,
    max_degree: int = 6,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
    jacobian_step: float = 1e-6,
) -> Chapter5LandauSeededLowOrderCoexistenceBranchDiagnostic:
    """Track the required low-order nematic length channel along a Landau branch."""

    if len(reduced_distances) == 0:
        raise ValueError("reduced_distances must not be empty")
    distances = tuple(float(value) for value in reduced_distances)
    if any(not np.isfinite(value) or value <= 0.0 for value in distances):
        raise ValueError("reduced_distances must be positive finite values")
    if tuple(sorted(distances)) != distances:
        raise ValueError("reduced_distances must be sorted")

    points = tuple(
        diagnose_chapter5_landau_seeded_low_order_coexistence_root(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            reduced_distances=distances,
            target_reduced_distance=distance,
            total_molecule_density=total_molecule_density,
            nematic_fraction=nematic_fraction,
            max_degree=max_degree,
            azimuth_points=azimuth_points,
            tolerance=tolerance,
            max_root_iterations=max_root_iterations,
            jacobian_step=jacobian_step,
        )
        for distance in distances
    )
    shifts = np.asarray(
        [point.root.nematic_linear_shift for point in points],
        dtype=float,
    )
    fractions = np.asarray([point.fractionation_ratio for point in points], dtype=float)
    aggregate_densities = np.asarray(
        [point.root.aggregate_density for point in points],
        dtype=float,
    )
    distance_array = np.asarray(distances, dtype=float)
    denominator = float(np.dot(distance_array, distance_array))
    slope = float(np.dot(distance_array, shifts) / denominator)
    fit = slope * distance_array
    relative_errors = np.abs(shifts - fit) / np.maximum(np.abs(shifts), 1e-15)
    affine_design = np.column_stack([np.ones_like(distance_array), distance_array])
    affine_coefficients = np.linalg.lstsq(affine_design, shifts, rcond=None)[0]
    affine_fit = affine_design @ affine_coefficients
    affine_relative_errors = np.abs(shifts - affine_fit) / np.maximum(
        np.abs(shifts), 1e-15
    )

    return Chapter5LandauSeededLowOrderCoexistenceBranchDiagnostic(
        points=points,
        reduced_distances=distances,
        required_nematic_linear_shifts=shifts,
        fractionation_ratios=fractions,
        aggregate_densities=aggregate_densities,
        max_modal_residual=float(
            max(point.modal_root.residual.max_abs_residual for point in points)
        ),
        max_projected_mu_gap=float(max(point.projected_mu_gap for point in points)),
        max_full_length_mu_gap=float(max(point.full_length_mu_gap for point in points)),
        linear_shift_slope=slope,
        linear_shift_fit=fit,
        max_relative_linear_shift_fit_error=float(np.max(relative_errors)),
        linear_shift_affine_coefficients=affine_coefficients,
        linear_shift_affine_fit=affine_fit,
        max_relative_affine_shift_fit_error=float(np.max(affine_relative_errors)),
        branch_kind="landau_seeded_low_order_kN_target_branch",
        interpretation=(
            "This branch converts the local Landau nematic solution into a "
            "near-critical target curve for the required nematic linear length "
            "channel k_N. It is a mechanism target, not a microscopic solvent "
            "or salt derivation by itself."
        ),
    )


def diagnose_chapter5_landau_seeded_kN_activity_map(
    branch: Chapter5LandauSeededLowOrderCoexistenceBranchDiagnostic,
    activity_min: float,
    activity_max: float,
    activity_name: str = "activity",
) -> Chapter5LandauSeededKNActivityMap:
    """Represent the required k_N branch as a logarithmic activity response."""

    if len(branch.points) < 2:
        raise ValueError("branch must contain at least two points")
    amin = float(activity_min)
    amax = float(activity_max)
    if (
        not np.isfinite(amin)
        or not np.isfinite(amax)
        or amin <= 0.0
        or amax <= amin
    ):
        raise ValueError("activity_min and activity_max must be finite with 0 < min < max")
    shifts = np.asarray(branch.required_nematic_linear_shifts, dtype=float)
    if not np.all(np.isfinite(shifts)):
        raise ValueError("required nematic linear shifts must be finite")
    shift_min = float(np.min(shifts))
    shift_span = float(np.max(shifts) - shift_min)
    if shift_span <= 0.0:
        raise ValueError("required nematic linear shifts must vary")
    log_span = float(np.log(amax / amin))
    latent = (shifts - shift_min) / shift_span
    activities = amin * np.exp(log_span * latent)
    reconstructed = shift_min + shift_span * np.log(activities / amin) / log_span
    errors = np.abs(reconstructed - shifts)
    points = tuple(
        Chapter5LandauSeededKNActivityMapPoint(
            source=point,
            latent_coordinate=float(z),
            activity=float(activity),
            reconstructed_nematic_linear_shift=float(value),
            reconstructed_kN_error=float(error),
        )
        for point, z, activity, value, error in zip(
            branch.points,
            latent,
            activities,
            reconstructed,
            errors,
        )
    )

    return Chapter5LandauSeededKNActivityMap(
        source=branch,
        map_name="log_activity_kN_target",
        activity_name=str(activity_name),
        activity_min=amin,
        activity_max=amax,
        baseline_nematic_linear_shift=shift_min,
        activity_slope=float(shift_span / log_span),
        points=points,
        activities=np.asarray(activities, dtype=float),
        reconstructed_nematic_linear_shifts=np.asarray(reconstructed, dtype=float),
        max_reconstructed_kN_error=float(np.max(errors)),
        interpretation=(
            "This maps the required k_N branch onto a logarithmic activity "
            "coordinate; it is a target for solvent/salt/counterion models, "
            "not a microscopic derivation."
        ),
    )


def diagnose_chapter5_landau_seeded_kN_activity_replay(
    activity: Chapter5LandauSeededKNActivityMap,
) -> Chapter5LandauSeededKNActivityReplay:
    """Replay `k_N(a) l` as the molecular part of the low-order I-N residual."""

    if len(activity.points) == 0:
        raise ValueError("activity map must contain at least one point")

    points = []
    shifts = []
    for point in activity.points:
        source = point.source
        root = source.root
        shift = float(point.reconstructed_nematic_linear_shift)
        if not np.isfinite(shift):
            raise ValueError("reconstructed nematic linear shift must be finite")
        chemical_shifts = shift * root.residual.lengths
        residual = chapter5_in_coexistence_residual(
            isotropic=root.isotropic,
            nematic=root.nematic,
            nematic_fraction=root.residual.nematic_fraction,
            total_molecule_density=root.residual.total_molecule_density,
            nematic_chemical_potential_shifts=chemical_shifts,
            projection_order=2,
        )
        max_residual = float(
            max(
                residual.max_chemical_potential_residual,
                abs(residual.pressure_residual),
                abs(residual.global_molecule_residual),
                abs(residual.phase_fraction_residual),
            )
        )
        shifts.append(shift)
        points.append(
            Chapter5LandauSeededKNActivityReplayPoint(
                source=point,
                replayed_nematic_linear_shift=shift,
                chemical_potential_shifts=chemical_shifts.copy(),
                residual=residual,
                max_replayed_residual=max_residual,
            )
        )

    return Chapter5LandauSeededKNActivityReplay(
        source=activity,
        replay_kind="molecular_free_energy_linear_length_replay",
        points=tuple(points),
        replayed_nematic_linear_shifts=np.asarray(shifts, dtype=float),
        max_replayed_residual=float(
            max(point.max_replayed_residual for point in points)
        ),
        max_pressure_residual=float(
            max(abs(point.residual.pressure_residual) for point in points)
        ),
        max_global_molecule_residual=float(
            max(abs(point.residual.global_molecule_residual) for point in points)
        ),
        max_phase_fraction_residual=float(
            max(point.residual.phase_fraction_residual for point in points)
        ),
        interpretation=(
            "F_mech = k_N(a) sum_l l rho_l^N induces Delta mu_l^N = "
            "k_N(a) l and replays the activity target through the low-order "
            "coexistence residual. The full derivative-contribution ledger "
            "should be checked after storing the source single-phase diagnostics."
        ),
    )


def diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
    activity: Chapter5LandauSeededKNActivityMap,
    charged_sites_per_monomer: float,
    isotropic_bound_fraction: float,
) -> Chapter5LandauSeededKNCounterionEquivalent:
    """Translate the k_N log-activity slope into an equivalent release number."""

    sites = float(charged_sites_per_monomer)
    theta_i = float(isotropic_bound_fraction)
    if not np.isfinite(sites) or sites <= 0.0:
        raise ValueError("charged_sites_per_monomer must be finite and positive")
    if not np.isfinite(theta_i) or not 0.0 < theta_i < 1.0:
        raise ValueError("isotropic_bound_fraction must lie in (0, 1)")
    slope = float(activity.activity_slope)
    if not np.isfinite(slope):
        raise ValueError("activity slope must be finite")

    released = slope
    drop = released / sites
    theta_n = theta_i - drop
    feasible = bool(released >= 0.0 and 0.0 < theta_n < 1.0)
    if feasible:
        binding_ratio = (theta_n / (1.0 - theta_n)) / (
            theta_i / (1.0 - theta_i)
        )
    else:
        binding_ratio = float("nan")
    predicted_slope = released
    residual = predicted_slope - slope

    return Chapter5LandauSeededKNCounterionEquivalent(
        source=activity,
        sign_convention="Delta k_N = -nu log(a_ref/a)",
        effective_released_counterions_per_monomer=float(released),
        charged_sites_per_monomer=float(sites),
        isotropic_bound_fraction=float(theta_i),
        required_bound_fraction_drop_per_site=float(drop),
        nematic_bound_fraction=float(theta_n),
        binding_constant_ratio=float(binding_ratio),
        predicted_activity_slope=float(predicted_slope),
        activity_slope_residual=float(residual),
        baseline_nematic_linear_shift=activity.baseline_nematic_linear_shift,
        baseline_requires_separate_channel=bool(
            activity.baseline_nematic_linear_shift != 0.0
        ),
        feasible=feasible,
        interpretation=(
            "The activity slope is equivalent to an extremely small positive "
            "counterion release number under Delta k_N = -nu log(a_ref/a). "
            "The nonzero baseline k_N still requires a separate molecular or "
            "standard-state channel."
        ),
    )


def diagnose_chapter5_landau_seeded_two_channel_kN_replay(
    equivalent: Chapter5LandauSeededKNCounterionEquivalent,
) -> Chapter5LandauSeededTwoChannelKNReplay:
    """Replay k_N(a) as baseline plus counterion-release molecular channels."""

    activity = equivalent.source
    baseline = float(equivalent.baseline_nematic_linear_shift)
    release_number = float(equivalent.effective_released_counterions_per_monomer)
    if not np.isfinite(baseline) or not np.isfinite(release_number):
        raise ValueError("baseline and release number must be finite")

    points = []
    baseline_values = []
    release_values = []
    total_values = []
    log_base = float(activity.activity_min)
    for point in activity.points:
        source = point.source
        root = source.root
        release_shift = float(release_number * np.log(point.activity / log_base))
        total_shift = baseline + release_shift
        chemical_shifts = total_shift * root.residual.lengths
        residual = chapter5_in_coexistence_residual(
            isotropic=root.isotropic,
            nematic=root.nematic,
            nematic_fraction=root.residual.nematic_fraction,
            total_molecule_density=root.residual.total_molecule_density,
            nematic_chemical_potential_shifts=chemical_shifts,
            projection_order=2,
        )
        baseline_pressure = float(
            np.dot(root.nematic.aggregate_count_densities, baseline * root.residual.lengths)
            - baseline * root.nematic.molecule_density
        )
        release_pressure = float(
            np.dot(
                root.nematic.aggregate_count_densities,
                release_shift * root.residual.lengths,
            )
            - release_shift * root.nematic.molecule_density
        )
        max_residual = float(
            max(
                residual.max_chemical_potential_residual,
                abs(residual.pressure_residual),
                abs(residual.global_molecule_residual),
                abs(residual.phase_fraction_residual),
            )
        )
        baseline_values.append(baseline)
        release_values.append(release_shift)
        total_values.append(total_shift)
        points.append(
            Chapter5LandauSeededTwoChannelKNReplayPoint(
                source=point,
                baseline_nematic_linear_shift=baseline,
                release_nematic_linear_shift=release_shift,
                total_nematic_linear_shift=total_shift,
                baseline_channel_pressure=baseline_pressure,
                release_channel_pressure=release_pressure,
                residual=residual,
                max_replayed_residual=max_residual,
            )
        )

    return Chapter5LandauSeededTwoChannelKNReplay(
        source=equivalent,
        replay_kind="baseline_plus_counterion_release_kN_replay",
        points=tuple(points),
        baseline_nematic_linear_shift=baseline,
        effective_released_counterions_per_monomer=release_number,
        baseline_nematic_linear_shifts=np.asarray(baseline_values, dtype=float),
        release_nematic_linear_shifts=np.asarray(release_values, dtype=float),
        total_nematic_linear_shifts=np.asarray(total_values, dtype=float),
        max_replayed_residual=float(
            max(point.max_replayed_residual for point in points)
        ),
        max_pressure_residual=float(
            max(abs(point.residual.pressure_residual) for point in points)
        ),
        max_baseline_channel_pressure=float(
            max(abs(point.baseline_channel_pressure) for point in points)
        ),
        max_release_channel_pressure=float(
            max(abs(point.release_channel_pressure) for point in points)
        ),
        interpretation=(
            "The required k_N(a) branch is decomposed into a pressure-neutral "
            "baseline molecular channel and a pressure-neutral counterion-release "
            "slope channel. This still leaves the microscopic origin of the "
            "baseline to be derived."
        ),
    )


def diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(
    replay: Chapter5LandauSeededTwoChannelKNReplay,
) -> Chapter5LandauSeededTwoChannelKNDerivativeLedger:
    """Split the two k_N channels into explicit F -> mu_l, Pi contributions."""

    points = []
    baseline_free = []
    release_free = []
    combined_free = []
    baseline_pressures = []
    release_pressures = []
    combined_pressures = []
    shift_errors = []

    def contribution(
        name: str,
        coefficient: float,
        lengths: np.ndarray,
        aggregate_counts: np.ndarray,
    ) -> Chapter5FreeEnergyDerivativeContribution:
        shifts = float(coefficient) * lengths
        free_energy = float(np.dot(aggregate_counts, shifts))
        pressure = float(np.dot(aggregate_counts, shifts) - free_energy)
        return Chapter5FreeEnergyDerivativeContribution(
            name=name,
            free_energy_density=free_energy,
            chemical_potential_shifts=shifts.copy(),
            pressure_shift=pressure,
        )

    for source in replay.points:
        root = source.source.source.root
        lengths = np.asarray(root.residual.lengths, dtype=float)
        aggregate_counts = np.asarray(
            root.nematic.aggregate_count_densities,
            dtype=float,
        )
        baseline = contribution(
            "baseline_molecular_length_channel",
            source.baseline_nematic_linear_shift,
            lengths,
            aggregate_counts,
        )
        release = contribution(
            "counterion_release_length_channel",
            source.release_nematic_linear_shift,
            lengths,
            aggregate_counts,
        )
        combined_shifts = (
            baseline.chemical_potential_shifts
            + release.chemical_potential_shifts
        )
        target_shifts = source.total_nematic_linear_shift * lengths
        shift_error = float(np.max(np.abs(combined_shifts - target_shifts)))
        combined_free_energy = float(
            baseline.free_energy_density + release.free_energy_density
        )
        combined_pressure = float(baseline.pressure_shift + release.pressure_shift)

        baseline_free.append(baseline.free_energy_density)
        release_free.append(release.free_energy_density)
        combined_free.append(combined_free_energy)
        baseline_pressures.append(baseline.pressure_shift)
        release_pressures.append(release.pressure_shift)
        combined_pressures.append(combined_pressure)
        shift_errors.append(shift_error)
        points.append(
            Chapter5LandauSeededTwoChannelKNLedgerPoint(
                source=source,
                lengths=lengths.copy(),
                aggregate_count_densities=aggregate_counts.copy(),
                baseline_contribution=baseline,
                release_contribution=release,
                combined_chemical_potential_shifts=combined_shifts.copy(),
                combined_free_energy_density=combined_free_energy,
                combined_pressure_shift=combined_pressure,
                max_combined_shift_error=shift_error,
            )
        )

    baseline_pressures_array = np.asarray(baseline_pressures, dtype=float)
    release_pressures_array = np.asarray(release_pressures, dtype=float)
    combined_pressures_array = np.asarray(combined_pressures, dtype=float)

    return Chapter5LandauSeededTwoChannelKNDerivativeLedger(
        source=replay,
        ledger_kind="baseline_plus_release_derivative_contribution_ledger",
        points=tuple(points),
        baseline_free_energy_densities=np.asarray(baseline_free, dtype=float),
        release_free_energy_densities=np.asarray(release_free, dtype=float),
        combined_free_energy_densities=np.asarray(combined_free, dtype=float),
        baseline_pressure_shifts=baseline_pressures_array,
        release_pressure_shifts=release_pressures_array,
        combined_pressure_shifts=combined_pressures_array,
        max_combined_shift_error=float(max(shift_errors) if shift_errors else 0.0),
        max_abs_pressure_shift=float(
            max(
                np.max(np.abs(baseline_pressures_array), initial=0.0),
                np.max(np.abs(release_pressures_array), initial=0.0),
                np.max(np.abs(combined_pressures_array), initial=0.0),
            )
        ),
        interpretation=(
            "The baseline and counterion-release channels are both linear in "
            "aggregate length, so each contributes Delta mu_l = k l and "
            "zero pressure shift. Their sum exactly reconstructs the replayed "
            "Landau-seeded k_N(a) chemical-potential correction."
        ),
    )


def diagnose_chapter5_landau_seeded_baseline_stacking_shift(
    ledger: Chapter5LandauSeededTwoChannelKNDerivativeLedger,
    beta: float,
    base_stacking_energy: float,
) -> Chapter5LandauSeededBaselineStackingShift:
    """Interpret the baseline k_N channel as a nematic standard-state stacking shift."""

    beta_value = float(beta)
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    base_stacking = float(base_stacking_energy)
    if not np.isfinite(base_stacking):
        raise ValueError("base_stacking_energy must be finite")

    beta_stacking_shift = float(ledger.source.baseline_nematic_linear_shift)
    stacking_shift = beta_stacking_shift / beta_value
    points = []
    shift_errors = []
    pressure_shifts = []
    for point in ledger.points:
        shifts = beta_stacking_shift * point.lengths
        free_energy = float(np.dot(point.aggregate_count_densities, shifts))
        pressure = float(np.dot(point.aggregate_count_densities, shifts) - free_energy)
        contribution = Chapter5FreeEnergyDerivativeContribution(
            name="nematic_standard_state_stacking_length_channel",
            free_energy_density=free_energy,
            chemical_potential_shifts=shifts.copy(),
            pressure_shift=pressure,
        )
        shift_error = float(
            np.max(
                np.abs(
                    contribution.chemical_potential_shifts
                    - point.baseline_contribution.chemical_potential_shifts
                )
            )
        )
        shift_errors.append(shift_error)
        pressure_shifts.append(pressure)
        points.append(
            Chapter5LandauSeededBaselineStackingPoint(
                source=point,
                stacking_contribution=contribution,
                max_baseline_shift_error=shift_error,
                pressure_shift=pressure,
            )
        )

    pressure_array = np.asarray(pressure_shifts, dtype=float)
    return Chapter5LandauSeededBaselineStackingShift(
        source=ledger,
        mechanism_kind="nematic_standard_state_stacking_baseline",
        beta=beta_value,
        base_stacking_energy=base_stacking,
        effective_stacking_energy_shift=float(stacking_shift),
        effective_stacking_energy=float(base_stacking + stacking_shift),
        beta_effective_stacking_shift=beta_stacking_shift,
        points=tuple(points),
        max_baseline_shift_error=float(max(shift_errors) if shift_errors else 0.0),
        max_abs_pressure_shift=float(np.max(np.abs(pressure_array), initial=0.0)),
        interpretation=(
            "The fitted baseline k_N is equivalent to a nematic-phase "
            "standard-state stacking shift per monomer, beta Delta J_eff,N = "
            "k_baseline. This is a microscopic assignment target: it explains "
            "the derivative shape of the baseline channel but still requires a "
            "solvent, crowding, or binding model for Delta J_eff,N."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_stacking_response(
    baseline: Chapter5LandauSeededBaselineStackingShift,
) -> Chapter5LandauSeededActivityStackingResponse:
    """Combine baseline and release slope into an activity-dependent J_eff,N(a)."""

    ledger = baseline.source
    replay = ledger.source
    equivalent = replay.source
    activity = equivalent.source
    beta_value = float(baseline.beta)
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("baseline beta must be finite and positive")
    activity_reference = float(activity.activity_min)
    if not np.isfinite(activity_reference) or activity_reference <= 0.0:
        raise ValueError("activity reference must be finite and positive")

    baseline_shift = float(baseline.effective_stacking_energy_shift)
    slope = float(equivalent.effective_released_counterions_per_monomer / beta_value)
    points = []
    activities = []
    stacking_shifts = []
    stacking_energies = []
    beta_shifts = []
    shift_errors = []
    pressure_shifts = []
    replayed_residuals = []
    for point in ledger.points:
        activity_value = float(point.source.source.activity)
        log_ratio = float(np.log(activity_value / activity_reference))
        stacking_shift = baseline_shift + slope * log_ratio
        beta_stacking_shift = beta_value * stacking_shift
        shifts = beta_stacking_shift * point.lengths
        free_energy = float(np.dot(point.aggregate_count_densities, shifts))
        pressure = float(np.dot(point.aggregate_count_densities, shifts) - free_energy)
        contribution = Chapter5FreeEnergyDerivativeContribution(
            name="activity_dependent_nematic_stacking_length_channel",
            free_energy_density=free_energy,
            chemical_potential_shifts=shifts.copy(),
            pressure_shift=pressure,
        )
        shift_error = float(
            np.max(np.abs(shifts - point.combined_chemical_potential_shifts))
        )
        max_replayed = float(point.source.max_replayed_residual)

        activities.append(activity_value)
        stacking_shifts.append(stacking_shift)
        stacking_energies.append(baseline.base_stacking_energy + stacking_shift)
        beta_shifts.append(beta_stacking_shift)
        shift_errors.append(shift_error)
        pressure_shifts.append(pressure)
        replayed_residuals.append(max_replayed)
        points.append(
            Chapter5LandauSeededActivityStackingResponsePoint(
                source=point,
                activity=activity_value,
                log_activity_ratio=log_ratio,
                effective_stacking_energy_shift=float(stacking_shift),
                effective_stacking_energy=float(
                    baseline.base_stacking_energy + stacking_shift
                ),
                beta_effective_stacking_shift=float(beta_stacking_shift),
                stacking_contribution=contribution,
                max_total_shift_error=shift_error,
                pressure_shift=pressure,
                max_replayed_residual=max_replayed,
            )
        )

    pressure_array = np.asarray(pressure_shifts, dtype=float)
    return Chapter5LandauSeededActivityStackingResponse(
        source=baseline,
        response_kind="activity_dependent_nematic_stacking_response",
        beta=beta_value,
        base_stacking_energy=float(baseline.base_stacking_energy),
        activity_name=activity.activity_name,
        activity_reference=activity_reference,
        baseline_stacking_shift=baseline_shift,
        log_activity_stacking_slope=float(slope),
        points=tuple(points),
        activities=np.asarray(activities, dtype=float),
        effective_stacking_energy_shifts=np.asarray(stacking_shifts, dtype=float),
        effective_stacking_energies=np.asarray(stacking_energies, dtype=float),
        beta_effective_stacking_shifts=np.asarray(beta_shifts, dtype=float),
        max_total_shift_error=float(max(shift_errors) if shift_errors else 0.0),
        max_abs_pressure_shift=float(np.max(np.abs(pressure_array), initial=0.0)),
        max_replayed_residual=float(max(replayed_residuals) if replayed_residuals else 0.0),
        interpretation=(
            "The Landau-seeded length channel can be written as an activity-"
            "dependent nematic stacking standard state, J_eff,N(a) = J + "
            "[k_baseline + nu_eff log(a/a_ref)] / beta. This is a compact "
            "response law for the derivative ledger; a microscopic solvent, "
            "counterion, or crowding model still has to derive the intercept "
            "and log-activity slope."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(
    response: Chapter5LandauSeededActivityStackingResponse,
) -> Chapter5LandauSeededActivityPhaseDiagramReplay:
    """Expose the low-order I-N states generated by the J_eff,N(a) response."""

    points = []
    activities = []
    distances = []
    stacking_energies = []
    aggregate_densities = []
    phase_fractions = []
    isotropic_means = []
    nematic_means = []
    fractionation = []
    replayed_residuals = []
    shift_errors = []

    for point in response.points:
        root_diagnostic = point.source.source.source.source
        root = root_diagnostic.root
        residual = root.residual
        ratio = float(root.nematic.mean_length / root.isotropic.mean_length)

        activities.append(point.activity)
        distances.append(root_diagnostic.target_reduced_distance)
        stacking_energies.append(point.effective_stacking_energy)
        aggregate_densities.append(root.aggregate_density)
        phase_fractions.append(residual.nematic_fraction)
        isotropic_means.append(root.isotropic.mean_length)
        nematic_means.append(root.nematic.mean_length)
        fractionation.append(ratio)
        replayed_residuals.append(point.max_replayed_residual)
        shift_errors.append(point.max_total_shift_error)

        points.append(
            Chapter5LandauSeededActivityPhaseDiagramReplayPoint(
                source=point,
                reduced_distance=float(root_diagnostic.target_reduced_distance),
                d_rho=float(root_diagnostic.d_rho),
                activity=float(point.activity),
                effective_stacking_energy=float(point.effective_stacking_energy),
                beta_effective_stacking_shift=float(
                    point.beta_effective_stacking_shift
                ),
                aggregate_density=float(root.aggregate_density),
                phase_fraction=float(residual.nematic_fraction),
                total_molecule_density=float(residual.total_molecule_density),
                isotropic_mean_length=float(root.isotropic.mean_length),
                nematic_mean_length=float(root.nematic.mean_length),
                fractionation_ratio=ratio,
                isotropic_length_probabilities=(
                    root.isotropic.length_probabilities.copy()
                ),
                nematic_length_probabilities=root.nematic.length_probabilities.copy(),
                max_replayed_residual=float(point.max_replayed_residual),
                max_total_shift_error=float(point.max_total_shift_error),
            )
        )

    return Chapter5LandauSeededActivityPhaseDiagramReplay(
        source=response,
        replay_kind="activity_stacking_low_order_phase_diagram_replay",
        points=tuple(points),
        activities=np.asarray(activities, dtype=float),
        reduced_distances=np.asarray(distances, dtype=float),
        effective_stacking_energies=np.asarray(stacking_energies, dtype=float),
        aggregate_densities=np.asarray(aggregate_densities, dtype=float),
        phase_fractions=np.asarray(phase_fractions, dtype=float),
        isotropic_mean_lengths=np.asarray(isotropic_means, dtype=float),
        nematic_mean_lengths=np.asarray(nematic_means, dtype=float),
        fractionation_ratios=np.asarray(fractionation, dtype=float),
        max_replayed_residual=float(max(replayed_residuals) if replayed_residuals else 0.0),
        max_total_shift_error=float(max(shift_errors) if shift_errors else 0.0),
        interpretation=(
            "This table is the low-order phase-diagram interface for the "
            "activity-dependent stacking response. It exposes the I/N mean "
            "lengths, phase fraction, aggregate density, and residuals needed "
            "before promoting the mechanism to a full parent-binodal or "
            "cloud-shadow continuation."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(
    phase: Chapter5LandauSeededActivityPhaseDiagramReplay,
) -> Chapter5LandauSeededActivityParentBinodalSeed:
    """Build parent distributions and corrected binodal residuals from a phase table."""

    points = []
    activities = []
    parent_molecule_densities = []
    corrected_mu_norms = []
    pressure_residuals = []
    lever_residuals = []
    molecule_residuals = []

    for point in phase.points:
        root = point.source.source.source.source.source.root
        fraction = float(point.phase_fraction)
        parent = (
            (1.0 - fraction) * root.isotropic.aggregate_count_densities
            + fraction * root.nematic.aggregate_count_densities
        )
        residual = evaluate_chapter5_parent_binodal_residual(
            parent_aggregate_densities=parent,
            isotropic=root.isotropic,
            nematic=root.nematic,
            nematic_fraction=fraction,
        )
        corrected_mu = (
            residual.chemical_potential_residuals
            - point.beta_effective_stacking_shift * residual.lengths
        )
        corrected_mu_norm = float(np.max(np.abs(corrected_mu)))

        activities.append(point.activity)
        parent_molecule_densities.append(residual.parent_molecule_density)
        corrected_mu_norms.append(corrected_mu_norm)
        pressure_residuals.append(residual.pressure_residual)
        lever_residuals.append(residual.max_lever_rule_residual)
        molecule_residuals.append(residual.global_molecule_residual)
        points.append(
            Chapter5LandauSeededActivityParentBinodalSeedPoint(
                source=point,
                activity=float(point.activity),
                effective_stacking_energy=float(point.effective_stacking_energy),
                beta_effective_stacking_shift=float(
                    point.beta_effective_stacking_shift
                ),
                parent_aggregate_densities=parent.copy(),
                isotropic_aggregate_densities=(
                    root.isotropic.aggregate_count_densities.copy()
                ),
                nematic_aggregate_densities=(
                    root.nematic.aggregate_count_densities.copy()
                ),
                residual=residual,
                corrected_chemical_potential_residuals=corrected_mu.copy(),
                max_corrected_chemical_potential_residual=corrected_mu_norm,
                pressure_residual=float(residual.pressure_residual),
                max_lever_rule_residual=float(residual.max_lever_rule_residual),
                global_molecule_residual=float(residual.global_molecule_residual),
            )
        )

    return Chapter5LandauSeededActivityParentBinodalSeed(
        source=phase,
        seed_kind="activity_stacking_parent_binodal_seed",
        points=tuple(points),
        activities=np.asarray(activities, dtype=float),
        parent_molecule_densities=np.asarray(parent_molecule_densities, dtype=float),
        max_corrected_chemical_potential_residual=float(
            max(corrected_mu_norms) if corrected_mu_norms else 0.0
        ),
        max_abs_pressure_residual=float(
            np.max(np.abs(np.asarray(pressure_residuals, dtype=float)), initial=0.0)
        ),
        max_lever_rule_residual=float(max(lever_residuals) if lever_residuals else 0.0),
        max_global_molecule_residual=float(
            np.max(np.abs(np.asarray(molecule_residuals, dtype=float)), initial=0.0)
        ),
        interpretation=(
            "This seed table converts the activity-controlled low-order phase "
            "states into parent distributions satisfying the length-resolved "
            "lever rule. The reported corrected chemical-potential residual "
            "subtracts beta Delta J_eff,N(a) l, so the table can initialize a "
            "full parent-binodal or cloud-shadow solve without reintroducing a "
            "naked k_N parameter."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(
    seed: Chapter5LandauSeededActivityParentBinodalSeed,
) -> Chapter5LandauSeededActivityParentBinodalLogStateSeed:
    """Convert parent-binodal seeds to unconstrained log-density solver vectors."""

    points = []
    residual_norms = []
    reconstruction_errors = []
    for point in seed.points:
        isotropic_counts = np.asarray(point.isotropic_aggregate_densities, dtype=float)
        nematic_counts = np.asarray(point.nematic_aggregate_densities, dtype=float)
        if np.any(isotropic_counts <= 0.0) or np.any(nematic_counts <= 0.0):
            raise ValueError("phase aggregate densities must be strictly positive")
        fraction = float(point.residual.nematic_fraction)
        if not 0.0 < fraction < 1.0:
            raise ValueError("nematic fraction must be strictly between 0 and 1")

        log_isotropic = np.log(isotropic_counts)
        log_nematic = np.log(nematic_counts)
        logit = float(np.log(fraction / (1.0 - fraction)))
        state_vector = np.concatenate(
            (log_isotropic, log_nematic, np.array([logit], dtype=float))
        )
        residual_vector = np.concatenate(
            (
                point.corrected_chemical_potential_residuals,
                np.array([point.pressure_residual], dtype=float),
                point.residual.lever_rule_residuals,
            )
        )
        reconstructed = np.concatenate(
            (
                point.corrected_chemical_potential_residuals,
                np.array([point.pressure_residual], dtype=float),
                point.residual.lever_rule_residuals,
            )
        )
        reconstruction_error = float(np.max(np.abs(residual_vector - reconstructed)))
        max_abs = float(np.max(np.abs(residual_vector)))
        residual_norms.append(max_abs)
        reconstruction_errors.append(reconstruction_error)
        points.append(
            Chapter5LandauSeededActivityParentBinodalLogStateSeedPoint(
                source=point,
                activity=float(point.activity),
                lengths=point.residual.lengths.copy(),
                log_isotropic_aggregate_densities=log_isotropic.copy(),
                log_nematic_aggregate_densities=log_nematic.copy(),
                nematic_fraction_logit=logit,
                nematic_fraction=fraction,
                state_vector=state_vector,
                residual_vector=residual_vector,
                max_abs_residual=max_abs,
                vector_reconstruction_error=reconstruction_error,
            )
        )

    return Chapter5LandauSeededActivityParentBinodalLogStateSeed(
        source=seed,
        seed_kind="activity_stacking_parent_binodal_log_state_seed",
        points=tuple(points),
        max_abs_residual=float(max(residual_norms) if residual_norms else 0.0),
        max_vector_reconstruction_error=float(
            max(reconstruction_errors) if reconstruction_errors else 0.0
        ),
        interpretation=(
            "This diagnostic fixes the unconstrained unknown layout for the "
            "next parent-binodal solve: [log rho_I,l, log rho_N,l, logit phi_N]. "
            "The residual layout is [corrected mu_l, pressure, lever_l], with "
            "the corrected mu block using the activity-dependent J_eff,N(a) "
            "length channel."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
    seed: Chapter5LandauSeededActivityParentBinodalLogStateSeed,
) -> Chapter5LandauSeededActivityParentLogStateContinuationTangent:
    """Compute secant predictor tangents for activity-controlled log-state seeds."""

    if len(seed.points) < 2:
        raise ValueError("at least two log-state seed points are required")

    intervals = []
    fractionation_tangents = []
    aggregate_density_tangents = []
    state_errors = []
    residual_errors = []
    state_norms = []
    residual_norms = []

    for start, end in zip(seed.points[:-1], seed.points[1:]):
        log_start = float(np.log(start.activity))
        log_end = float(np.log(end.activity))
        delta = log_end - log_start
        if not np.isfinite(delta) or delta <= 0.0:
            raise ValueError("activities must increase for continuation tangents")

        state_tangent = (end.state_vector - start.state_vector) / delta
        residual_tangent = (end.residual_vector - start.residual_vector) / delta
        state_reconstructed = start.state_vector + delta * state_tangent
        residual_reconstructed = start.residual_vector + delta * residual_tangent
        state_error = float(np.max(np.abs(state_reconstructed - end.state_vector)))
        residual_error = float(
            np.max(np.abs(residual_reconstructed - end.residual_vector))
        )
        fractionation_start = float(start.source.source.fractionation_ratio)
        fractionation_end = float(end.source.source.fractionation_ratio)
        aggregate_start = float(start.source.source.aggregate_density)
        aggregate_end = float(end.source.source.aggregate_density)
        fractionation_tangent = (fractionation_end - fractionation_start) / delta
        aggregate_tangent = (aggregate_end - aggregate_start) / delta

        fractionation_tangents.append(fractionation_tangent)
        aggregate_density_tangents.append(aggregate_tangent)
        state_errors.append(state_error)
        residual_errors.append(residual_error)
        state_norms.append(float(np.max(np.abs(state_tangent))))
        residual_norms.append(float(np.max(np.abs(residual_tangent))))
        intervals.append(
            Chapter5LandauSeededActivityParentLogStateTangentInterval(
                start=start,
                end=end,
                log_activity_start=log_start,
                log_activity_end=log_end,
                delta_log_activity=delta,
                state_tangent=state_tangent.copy(),
                residual_tangent=residual_tangent.copy(),
                fractionation_tangent=float(fractionation_tangent),
                aggregate_density_tangent=float(aggregate_tangent),
                endpoint_state_reconstruction_error=state_error,
                endpoint_residual_reconstruction_error=residual_error,
            )
        )

    return Chapter5LandauSeededActivityParentLogStateContinuationTangent(
        source=seed,
        tangent_kind="activity_parent_log_state_secant_tangent",
        intervals=tuple(intervals),
        fractionation_tangents=np.asarray(fractionation_tangents, dtype=float),
        aggregate_density_tangents=np.asarray(aggregate_density_tangents, dtype=float),
        max_endpoint_state_reconstruction_error=float(max(state_errors)),
        max_endpoint_residual_reconstruction_error=float(max(residual_errors)),
        max_abs_state_tangent=float(max(state_norms)),
        max_abs_residual_tangent=float(max(residual_norms)),
        interpretation=(
            "These secant tangents provide predictor directions in the "
            "unconstrained parent-binodal variables as activity changes. They "
            "are not a Newton correction by themselves; they are the "
            "continuation interface for moving beyond the fixed low-order "
            "activity slice."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    target_activity: float,
    interval_index: Optional[int] = None,
) -> Chapter5LandauSeededActivityParentLogStatePrediction:
    """Predict a parent-binodal log-state at a target activity by secant continuation."""

    if len(tangent.intervals) == 0:
        raise ValueError("at least one tangent interval is required")
    activity = float(target_activity)
    if not np.isfinite(activity) or activity <= 0.0:
        raise ValueError("target_activity must be finite and positive")
    log_activity = float(np.log(activity))

    if interval_index is None:
        selected_index = None
        for index, interval in enumerate(tangent.intervals):
            lower = min(interval.log_activity_start, interval.log_activity_end)
            upper = max(interval.log_activity_start, interval.log_activity_end)
            tolerance = 1e-12 * max(1.0, abs(lower), abs(upper))
            if lower - tolerance <= log_activity <= upper + tolerance:
                selected_index = index
                break
        if selected_index is None:
            raise ValueError("target_activity is outside the tangent activity range")
    else:
        selected_index = int(interval_index)
        if selected_index < 0 or selected_index >= len(tangent.intervals):
            raise IndexError("interval_index is outside the tangent interval range")

    interval = tangent.intervals[selected_index]
    fraction = (
        (log_activity - interval.log_activity_start) / interval.delta_log_activity
    )
    state_vector = (
        interval.start.state_vector
        + (log_activity - interval.log_activity_start) * interval.state_tangent
    )
    residual_vector = (
        interval.start.residual_vector
        + (log_activity - interval.log_activity_start) * interval.residual_tangent
    )
    state_vector = np.asarray(state_vector, dtype=float)
    residual_vector = np.asarray(residual_vector, dtype=float)
    if state_vector.ndim != 1 or residual_vector.ndim != 1:
        raise ValueError("predicted state and residual vectors must be one-dimensional")
    if state_vector.shape != residual_vector.shape:
        raise ValueError("predicted state and residual vectors must have matching shapes")
    if (state_vector.size - 1) % 2 != 0:
        raise ValueError("state vector must have layout [log rho_I,l, log rho_N,l, logit phi_N]")
    length_count = (state_vector.size - 1) // 2
    if length_count <= 0:
        raise ValueError("state vector must contain at least one length density")

    log_isotropic = state_vector[:length_count]
    log_nematic = state_vector[length_count : 2 * length_count]
    logit = float(state_vector[-1])
    isotropic_counts = np.exp(log_isotropic)
    nematic_counts = np.exp(log_nematic)
    nematic_fraction = float(1.0 / (1.0 + np.exp(-logit)))

    start_fractionation = float(interval.start.source.source.fractionation_ratio)
    predicted_fractionation = (
        start_fractionation
        + (log_activity - interval.log_activity_start)
        * interval.fractionation_tangent
    )
    start_density = float(interval.start.source.source.aggregate_density)
    predicted_density = (
        start_density
        + (log_activity - interval.log_activity_start)
        * interval.aggregate_density_tangent
    )

    start_state_error = float(np.max(np.abs(state_vector - interval.start.state_vector)))
    end_state_error = float(np.max(np.abs(state_vector - interval.end.state_vector)))
    start_residual_error = float(
        np.max(np.abs(residual_vector - interval.start.residual_vector))
    )
    end_residual_error = float(
        np.max(np.abs(residual_vector - interval.end.residual_vector))
    )
    endpoint_state_error = float(min(start_state_error, end_state_error))
    endpoint_residual_error = float(min(start_residual_error, end_residual_error))

    return Chapter5LandauSeededActivityParentLogStatePrediction(
        source=tangent,
        interval=interval,
        prediction_kind="activity_parent_log_state_secant_prediction",
        target_activity=activity,
        log_target_activity=log_activity,
        interval_index=selected_index,
        interpolation_fraction=float(fraction),
        length_count=length_count,
        state_size=int(state_vector.size),
        residual_size=int(residual_vector.size),
        predicted_state_vector=state_vector.copy(),
        predicted_residual_vector=residual_vector.copy(),
        predicted_log_isotropic_aggregate_densities=log_isotropic.copy(),
        predicted_log_nematic_aggregate_densities=log_nematic.copy(),
        predicted_isotropic_aggregate_densities=isotropic_counts.copy(),
        predicted_nematic_aggregate_densities=nematic_counts.copy(),
        predicted_nematic_fraction_logit=logit,
        predicted_nematic_fraction=nematic_fraction,
        predicted_fractionation_ratio=float(predicted_fractionation),
        predicted_aggregate_density=float(predicted_density),
        max_abs_predicted_residual=float(np.max(np.abs(residual_vector))),
        max_endpoint_state_error=endpoint_state_error,
        max_endpoint_residual_error=endpoint_residual_error,
        interpretation=(
            "This is a secant predictor in the unconstrained parent-binodal "
            "variables. It reconstructs positive phase densities and an "
            "interior nematic fraction, but it does not replace the missing "
            "Newton corrector or a true residual evaluation at the predicted "
            "state."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
    prediction: Chapter5LandauSeededActivityParentLogStatePrediction,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    parent_aggregate_densities: Optional[np.ndarray] = None,
    beta_effective_stacking_shift: Optional[float] = None,
) -> Chapter5LandauSeededActivityParentLogStateResidualReplay:
    """Evaluate the true fixed-ODF parent residual for a predicted log-state."""

    fraction = float(prediction.interpolation_fraction)
    interval = prediction.interval
    if parent_aggregate_densities is None:
        parent = (
            (1.0 - fraction) * interval.start.source.parent_aggregate_densities
            + fraction * interval.end.source.parent_aggregate_densities
        )
    else:
        parent = np.asarray(parent_aggregate_densities, dtype=float)
    if parent.shape != prediction.predicted_isotropic_aggregate_densities.shape:
        raise ValueError("parent_aggregate_densities must match the predicted length grid")
    if not np.all(np.isfinite(parent)) or np.any(parent < 0.0):
        raise ValueError("parent_aggregate_densities must be finite and nonnegative")

    if beta_effective_stacking_shift is None:
        shift = (
            (1.0 - fraction) * interval.start.source.beta_effective_stacking_shift
            + fraction * interval.end.source.beta_effective_stacking_shift
        )
    else:
        shift = float(beta_effective_stacking_shift)
    if not np.isfinite(shift):
        raise ValueError("beta_effective_stacking_shift must be finite")

    raw = evaluate_chapter5_parent_binodal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        log_isotropic_aggregate_densities=(
            prediction.predicted_log_isotropic_aggregate_densities
        ),
        log_nematic_aggregate_densities=(
            prediction.predicted_log_nematic_aggregate_densities
        ),
        nematic_fraction_logit=prediction.predicted_nematic_fraction_logit,
    )
    corrected = evaluate_chapter5_parent_binodal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        log_isotropic_aggregate_densities=(
            prediction.predicted_log_isotropic_aggregate_densities
        ),
        log_nematic_aggregate_densities=(
            prediction.predicted_log_nematic_aggregate_densities
        ),
        nematic_fraction_logit=prediction.predicted_nematic_fraction_logit,
        nematic_molecular_excess_coefficient=shift,
    )

    correction_shift = raw.residual_vector - corrected.residual_vector
    return Chapter5LandauSeededActivityParentLogStateResidualReplay(
        source=prediction,
        replay_kind="activity_parent_log_state_true_residual_replay",
        target_activity=prediction.target_activity,
        parent_prediction_fraction=fraction,
        beta_effective_stacking_shift=float(shift),
        predicted_parent_aggregate_densities=parent.copy(),
        raw=raw,
        corrected=corrected,
        state_size=prediction.state_size,
        residual_size=int(corrected.residual_vector.size),
        max_abs_raw_residual=raw.max_abs_residual,
        max_abs_corrected_residual=corrected.max_abs_residual,
        max_abs_correction_shift=float(np.max(np.abs(correction_shift))),
        interpretation=(
            "This replay evaluates the predicted log-state with the actual "
            "fixed-ODF parent-binodal residual. The corrected replay inserts "
            "the activity-dependent nematic molecular stacking term as "
            "Delta mu_l^N = beta Delta J_eff,N l; it is still an evaluation "
            "step, not a Newton-corrected root."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
    replay: Chapter5LandauSeededActivityParentLogStateResidualReplay,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    max_iterations: int = 12,
    tolerance: float = 1e-9,
    finite_difference_step: float = 1e-6,
) -> Chapter5LandauSeededActivityParentLogStateCorrection:
    """Newton-correct a predicted activity parent log-state at fixed ODF."""

    prediction = replay.source
    root = solve_chapter5_parent_binodal_fixed_odf_root(
        parent_aggregate_densities=replay.predicted_parent_aggregate_densities,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        initial_log_isotropic_aggregate_densities=(
            prediction.predicted_log_isotropic_aggregate_densities
        ),
        initial_log_nematic_aggregate_densities=(
            prediction.predicted_log_nematic_aggregate_densities
        ),
        initial_nematic_fraction_logit=prediction.predicted_nematic_fraction_logit,
        max_iterations=max_iterations,
        tolerance=tolerance,
        finite_difference_step=finite_difference_step,
        nematic_molecular_excess_coefficient=replay.beta_effective_stacking_shift,
    )
    initial_state = prediction.predicted_state_vector
    final_state = np.concatenate(
        (
            root.result.log_isotropic_aggregate_densities,
            root.result.log_nematic_aggregate_densities,
            np.array([root.result.nematic_fraction_logit], dtype=float),
        )
    )
    max_state_update = float(np.max(np.abs(final_state - initial_state)))
    initial = float(replay.max_abs_corrected_residual)
    final = float(root.result.max_abs_residual)
    reduction = initial / max(final, np.finfo(float).tiny)
    corrected_fraction = float(root.result.residual.nematic_fraction)
    boundary_distance = float(min(corrected_fraction, 1.0 - corrected_fraction))

    return Chapter5LandauSeededActivityParentLogStateCorrection(
        source=replay,
        correction_kind="activity_parent_log_state_fixed_odf_newton",
        root=root,
        initial_max_abs_residual=initial,
        final_max_abs_residual=final,
        residual_reduction_factor=float(reduction),
        max_state_update=max_state_update,
        corrected_nematic_fraction=corrected_fraction,
        distance_to_nearest_phase_boundary=boundary_distance,
        boundary_hit=bool(boundary_distance < 1e-8),
        max_lever_rule_residual=root.result.residual.max_lever_rule_residual,
        pressure_residual=root.result.residual.pressure_residual,
        interpretation=(
            "This diagnostic applies the finite-difference fixed-ODF Newton "
            "corrector to the activity-predicted parent-binodal log-state. It "
            "closes the density and phase-fraction variables for a fixed ODF; "
            "a full binodal still requires coupling this corrector to a "
            "target-activity modal/ODF update."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
    correction: Chapter5LandauSeededActivityParentLogStateCorrection,
    boundary_tolerance: float = 1e-6,
    residual_tolerance: float = 1e-6,
) -> Chapter5LandauSeededActivityParentCloudShadowBoundary:
    """Route an activity parent corrector boundary hit to cloud-shadow residuals."""

    boundary_tol = float(boundary_tolerance)
    residual_tol = float(residual_tolerance)
    if not np.isfinite(boundary_tol) or not 0.0 < boundary_tol < 0.5:
        raise ValueError("boundary_tolerance must be finite and between 0 and 0.5")
    if not np.isfinite(residual_tol) or residual_tol < 0.0:
        raise ValueError("residual_tolerance must be finite and nonnegative")

    collapse = diagnose_chapter5_parent_binodal_boundary_collapse(
        correction.root,
        boundary_tolerance=boundary_tol,
        chemical_potential_tolerance=residual_tol,
        pressure_tolerance=residual_tol,
        lever_rule_tolerance=residual_tol,
        stationarity_tolerance=residual_tol,
    )
    cloud_shadow = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(
        correction.root,
        boundary_tolerance=boundary_tol,
    )
    next_problem = (
        "explicit_cloud_shadow_continuation"
        if collapse.boundary_hit
        else "continue_parent_binodal_root"
    )
    return Chapter5LandauSeededActivityParentCloudShadowBoundary(
        source=correction,
        boundary_kind="activity_parent_corrector_cloud_shadow_boundary",
        collapse=collapse,
        cloud_shadow=cloud_shadow,
        next_problem=next_problem,
        interpretation=(
            "This diagnostic reclassifies the activity parent fixed-ODF "
            "corrector as a cloud-shadow boundary problem. The lever rule is "
            "dropped from the cloud-shadow residual, while the pressure "
            "convention remains Pi_cloud - Pi_shadow."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
    boundary: Chapter5LandauSeededActivityParentCloudShadowBoundary,
) -> Chapter5LandauSeededActivityCloudShadowStationarityGap:
    """Append phase stationarity gaps to the activity cloud-shadow residual."""

    root_result = boundary.source.root.result
    if isinstance(root_result, Chapter5ParentBinodalModalResidualVector):
        vector = root_result.binodal
    else:
        vector = root_result

    if boundary.cloud_shadow.cloud_phase == "nematic":
        cloud = vector.nematic
        shadow = vector.isotropic
    elif boundary.cloud_shadow.cloud_phase == "isotropic":
        cloud = vector.isotropic
        shadow = vector.nematic
    else:
        raise ValueError("cloud_phase must be 'isotropic' or 'nematic'")

    cloud_stationarity = (
        np.asarray(cloud.stationarity_values, dtype=float)
        - float(cloud.stationarity_constant)
    )
    shadow_stationarity = (
        np.asarray(shadow.stationarity_values, dtype=float)
        - float(shadow.stationarity_constant)
    )
    cloud_shadow_residual = np.asarray(
        boundary.cloud_shadow.residual_vector,
        dtype=float,
    )
    residual_vector = np.concatenate(
        (cloud_shadow_residual, cloud_stationarity, shadow_stationarity)
    )
    max_cloud_shadow = float(np.max(np.abs(cloud_shadow_residual)))
    max_stationarity = float(
        max(
            np.max(np.abs(cloud_stationarity)),
            np.max(np.abs(shadow_stationarity)),
        )
    )
    max_abs = float(np.max(np.abs(residual_vector)))

    return Chapter5LandauSeededActivityCloudShadowStationarityGap(
        source=boundary,
        gap_kind="activity_cloud_shadow_stationarity_gap",
        cloud_shadow_residual_size=int(cloud_shadow_residual.size),
        cloud_stationarity_size=int(cloud_stationarity.size),
        shadow_stationarity_size=int(shadow_stationarity.size),
        cloud_stationarity_residuals=cloud_stationarity.copy(),
        shadow_stationarity_residuals=shadow_stationarity.copy(),
        residual_vector=residual_vector,
        max_abs_cloud_shadow_residual=max_cloud_shadow,
        max_abs_stationarity_residual=max_stationarity,
        max_abs_residual=max_abs,
        stationarity_dominates=bool(max_stationarity > max_cloud_shadow),
        next_problem="target_activity_modal_odf_update",
        interpretation=(
            "This diagnostic keeps the cloud-shadow chemical-potential and "
            "pressure residual intact, then appends the cloud and shadow "
            "length-stationarity residuals. If the stationarity block "
            "dominates, the next missing closure is a target-activity "
            "modal/ODF update rather than another fixed-ODF density solve."
        ),
    )


def _source_chain_with_attribute(source: object, attribute: str) -> object:
    """Return the first object in a `.source` chain with `attribute`."""

    current = source
    visited = 0
    while not hasattr(current, attribute):
        if not hasattr(current, "source"):
            raise ValueError(f"source chain does not contain {attribute}")
        current = getattr(current, "source")
        visited += 1
        if visited > 64:
            raise ValueError("source chain is unexpectedly deep")
    return current


def diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
    gap: Chapter5LandauSeededActivityCloudShadowStationarityGap,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    tolerance: float = 1e-9,
    max_iterations: int = 20,
) -> Chapter5LandauSeededActivityCloudShadowModalUpdate:
    """Locally update the cloud ODF/modal root at the target activity."""

    boundary = gap.source
    if boundary.cloud_shadow.cloud_phase != "nematic":
        raise ValueError("local modal update currently requires a nematic cloud")

    replay = boundary.source.source
    prediction = replay.source
    low_order = _source_chain_with_attribute(prediction.interval.end.source, "modal_root")
    modal_seed = low_order.modal_root
    shift = float(replay.beta_effective_stacking_shift)
    effective_stacking = float(stacking_energy) + shift

    modal_root = solve_chapter5_modal_root(
        grid=grid,
        beta=beta,
        stacking_energy=effective_stacking,
        d_rho=float(low_order.d_rho),
        lmax=lmax,
        degrees=degrees,
        initial_coefficients=modal_seed.coefficients,
        initial_beta_lambda_1=modal_seed.beta_lambda_1,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=effective_stacking,
        d_rho=float(low_order.d_rho),
        lmax=lmax,
        field=modal_root.residual.field,
        beta_lambda_1=modal_root.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    updated_cloud = chapter5_coexistence_phase_state_from_densities(
        diagnostic,
        boundary.cloud_shadow.cloud_aggregate_densities,
        molecular_excess_coefficient=shift,
    )
    retained_shadow = float(np.max(np.abs(gap.shadow_stationarity_residuals)))
    updated_joint = float(
        max(
            gap.max_abs_cloud_shadow_residual,
            updated_cloud.stationarity_residual,
            retained_shadow,
        )
    )
    reduction = float(
        gap.max_abs_stationarity_residual
        / max(updated_cloud.stationarity_residual, np.finfo(float).tiny)
    )

    return Chapter5LandauSeededActivityCloudShadowModalUpdate(
        source=gap,
        update_kind="activity_cloud_shadow_single_phase_modal_update",
        cloud_phase=boundary.cloud_shadow.cloud_phase,
        target_activity=prediction.target_activity,
        base_d_rho=float(low_order.d_rho),
        base_stacking_energy=float(stacking_energy),
        beta_effective_stacking_shift=shift,
        effective_stacking_energy=effective_stacking,
        modal_root=modal_root,
        updated_cloud=updated_cloud,
        updated_cloud_stationarity_residual=updated_cloud.stationarity_residual,
        retained_shadow_stationarity_residual=retained_shadow,
        max_abs_updated_joint_residual=updated_joint,
        stationarity_reduction_factor=reduction,
        next_problem="coupled_cloud_shadow_modal_corrector",
        interpretation=(
            "This diagnostic performs only the local target-activity modal "
            "update for the nematic cloud, using the existing Landau-seeded "
            "d_rho and replacing J by J + Delta J_eff,N(a). It can reduce the "
            "cloud stationarity block, but it intentionally leaves the shadow "
            "and cloud-shadow density variables fixed; a full solution still "
            "requires a coupled cloud-shadow/modal corrector."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
) -> Chapter5LandauSeededActivityCoupledCloudShadowModalResidual:
    """Assemble the next coupled cloud-shadow/modal solver residual."""

    gap = update.source
    boundary = gap.source
    root_result = boundary.source.root.result
    if isinstance(root_result, Chapter5ParentBinodalModalResidualVector):
        vector = root_result.binodal
    else:
        vector = root_result

    if boundary.cloud_shadow.cloud_phase == "nematic":
        shadow = vector.isotropic
    elif boundary.cloud_shadow.cloud_phase == "isotropic":
        shadow = vector.nematic
    else:
        raise ValueError("cloud_phase must be 'isotropic' or 'nematic'")

    cloud = update.updated_cloud
    if cloud.lengths.shape != shadow.lengths.shape or not np.allclose(
        cloud.lengths,
        shadow.lengths,
    ):
        raise ValueError("cloud and shadow length grids must match")

    mu_residuals = (
        np.asarray(cloud.aggregate_chemical_potentials, dtype=float)
        - np.asarray(shadow.aggregate_chemical_potentials, dtype=float)
    )
    pressure_residual = float(cloud.osmotic_pressure - shadow.osmotic_pressure)
    cloud_shadow_vector = np.concatenate(
        (mu_residuals, np.array([pressure_residual], dtype=float))
    )
    modal_vector = np.asarray(update.modal_root.residual.vector, dtype=float)
    cloud_stationarity = (
        np.asarray(cloud.stationarity_values, dtype=float)
        - float(cloud.stationarity_constant)
    )
    shadow_stationarity = np.asarray(gap.shadow_stationarity_residuals, dtype=float)
    residual_vector = np.concatenate(
        (
            cloud_shadow_vector,
            modal_vector,
            cloud_stationarity,
            shadow_stationarity,
        )
    )

    max_cloud_shadow = float(np.max(np.abs(cloud_shadow_vector)))
    max_modal = float(np.max(np.abs(modal_vector)))
    max_stationarity = float(
        max(
            np.max(np.abs(cloud_stationarity)),
            np.max(np.abs(shadow_stationarity)),
        )
    )
    max_abs = float(np.max(np.abs(residual_vector)))

    return Chapter5LandauSeededActivityCoupledCloudShadowModalResidual(
        source=update,
        residual_kind="coupled_cloud_shadow_modal_residual",
        cloud_phase=boundary.cloud_shadow.cloud_phase,
        shadow_phase=boundary.cloud_shadow.shadow_phase,
        cloud_shadow_chemical_potential_residuals=mu_residuals.copy(),
        cloud_shadow_pressure_residual=pressure_residual,
        cloud_shadow_residual_vector=cloud_shadow_vector,
        modal_residual_vector=modal_vector.copy(),
        cloud_stationarity_residuals=cloud_stationarity.copy(),
        shadow_stationarity_residuals=shadow_stationarity.copy(),
        cloud_shadow_residual_size=int(cloud_shadow_vector.size),
        modal_residual_size=int(modal_vector.size),
        cloud_stationarity_size=int(cloud_stationarity.size),
        shadow_stationarity_size=int(shadow_stationarity.size),
        residual_vector=residual_vector,
        max_abs_cloud_shadow_residual=max_cloud_shadow,
        max_abs_modal_residual=max_modal,
        max_abs_stationarity_residual=max_stationarity,
        max_abs_residual=max_abs,
        next_problem="newton_solve_coupled_cloud_shadow_modal_residual",
        interpretation=(
            "This residual is the explicit target for the next coupled "
            "cloud-shadow/modal corrector. It combines updated cloud-shadow "
            "chemical-potential and pressure equality, the nematic cloud modal "
            "self-consistency residual, and the two phase length-stationarity "
            "blocks without claiming that the current fixed state solves them."
        ),
    )


def _chapter5_activity_coupled_shadow_state(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
) -> Chapter5CoexistencePhaseState:
    """Return the fixed shadow phase state associated with a local update."""

    boundary = update.source.source
    root_result = boundary.source.root.result
    if isinstance(root_result, Chapter5ParentBinodalModalResidualVector):
        vector = root_result.binodal
    else:
        vector = root_result
    if boundary.cloud_shadow.cloud_phase == "nematic":
        return vector.isotropic
    if boundary.cloud_shadow.cloud_phase == "isotropic":
        return vector.nematic
    raise ValueError("cloud_phase must be 'isotropic' or 'nematic'")


def _chapter5_activity_coupled_modal_state_vector(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
) -> np.ndarray:
    """Pack cloud/shadow densities and modal variables into solver coordinates."""

    shadow = _chapter5_activity_coupled_shadow_state(update)
    return np.concatenate(
        (
            np.log(update.updated_cloud.aggregate_count_densities),
            np.log(shadow.aggregate_count_densities),
            update.modal_root.coefficients,
            np.array([update.modal_root.beta_lambda_1], dtype=float),
        )
    )


def _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    lmax: int,
    degrees: Tuple[int, ...],
    state_vector: np.ndarray,
    azimuth_points: int,
) -> Chapter5LandauSeededActivityCoupledCloudShadowModalResidual:
    """Evaluate the coupled residual from unconstrained solver coordinates."""

    state = np.asarray(state_vector, dtype=float)
    length_count = update.updated_cloud.lengths.size
    coefficient_count = len(degrees)
    expected_size = 2 * length_count + coefficient_count + 1
    if state.shape != (expected_size,):
        raise ValueError("state_vector has the wrong size")
    if not np.all(np.isfinite(state)):
        raise ValueError("state_vector must be finite")

    log_cloud = state[:length_count]
    log_shadow = state[length_count : 2 * length_count]
    coefficients = state[2 * length_count : 2 * length_count + coefficient_count]
    beta_lambda = float(state[-1])

    with np.errstate(over="raise", invalid="raise"):
        cloud_counts = np.exp(log_cloud)
        shadow_counts = np.exp(log_shadow)
    if np.any(cloud_counts <= 0.0) or np.any(shadow_counts <= 0.0):
        raise ValueError("cloud and shadow densities must remain positive")

    modal = evaluate_chapter5_modal_residual(
        grid=grid,
        beta=beta,
        stacking_energy=update.effective_stacking_energy,
        d_rho=update.base_d_rho,
        lmax=lmax,
        degrees=degrees,
        coefficients=coefficients,
        beta_lambda_1=beta_lambda,
        azimuth_points=azimuth_points,
    )
    cloud_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=update.effective_stacking_energy,
        d_rho=update.base_d_rho,
        lmax=lmax,
        field=modal.field,
        beta_lambda_1=beta_lambda,
        azimuth_points=azimuth_points,
    )
    cloud = chapter5_coexistence_phase_state_from_densities(
        cloud_diagnostic,
        cloud_counts,
        molecular_excess_coefficient=update.beta_effective_stacking_shift,
    )
    shadow = chapter5_coexistence_phase_state_from_densities(
        isotropic_diagnostic,
        shadow_counts,
    )

    mu_residuals = (
        np.asarray(cloud.aggregate_chemical_potentials, dtype=float)
        - np.asarray(shadow.aggregate_chemical_potentials, dtype=float)
    )
    pressure_residual = float(cloud.osmotic_pressure - shadow.osmotic_pressure)
    cloud_shadow_vector = np.concatenate(
        (mu_residuals, np.array([pressure_residual], dtype=float))
    )
    modal_vector = np.asarray(modal.vector, dtype=float)
    cloud_stationarity = (
        np.asarray(cloud.stationarity_values, dtype=float)
        - float(cloud.stationarity_constant)
    )
    shadow_stationarity = (
        np.asarray(shadow.stationarity_values, dtype=float)
        - float(shadow.stationarity_constant)
    )
    residual_vector = np.concatenate(
        (
            cloud_shadow_vector,
            modal_vector,
            cloud_stationarity,
            shadow_stationarity,
        )
    )
    max_cloud_shadow = float(np.max(np.abs(cloud_shadow_vector)))
    max_modal = float(np.max(np.abs(modal_vector)))
    max_stationarity = float(
        max(
            np.max(np.abs(cloud_stationarity)),
            np.max(np.abs(shadow_stationarity)),
        )
    )

    return Chapter5LandauSeededActivityCoupledCloudShadowModalResidual(
        source=update,
        residual_kind="coupled_cloud_shadow_modal_residual",
        cloud_phase=update.source.source.cloud_shadow.cloud_phase,
        shadow_phase=update.source.source.cloud_shadow.shadow_phase,
        cloud_shadow_chemical_potential_residuals=mu_residuals.copy(),
        cloud_shadow_pressure_residual=pressure_residual,
        cloud_shadow_residual_vector=cloud_shadow_vector,
        modal_residual_vector=modal_vector.copy(),
        cloud_stationarity_residuals=cloud_stationarity.copy(),
        shadow_stationarity_residuals=shadow_stationarity.copy(),
        cloud_shadow_residual_size=int(cloud_shadow_vector.size),
        modal_residual_size=int(modal_vector.size),
        cloud_stationarity_size=int(cloud_stationarity.size),
        shadow_stationarity_size=int(shadow_stationarity.size),
        residual_vector=residual_vector,
        max_abs_cloud_shadow_residual=max_cloud_shadow,
        max_abs_modal_residual=max_modal,
        max_abs_stationarity_residual=max_stationarity,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
        next_problem="newton_solve_coupled_cloud_shadow_modal_residual",
        interpretation=(
            "This is the coupled cloud-shadow/modal residual evaluated from "
            "an explicit unconstrained state vector."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton_step(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
) -> Chapter5LandauSeededActivityCoupledCloudShadowModalGaussNewtonStep:
    """Take one damped least-squares step on the coupled residual."""

    fd_step = float(finite_difference_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")

    x0 = _chapter5_activity_coupled_modal_state_vector(update)
    initial = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=beta,
        lmax=lmax,
        degrees=degrees,
        state_vector=x0,
        azimuth_points=azimuth_points,
    )
    r0 = initial.residual_vector
    jacobian = np.empty((r0.size, x0.size), dtype=float)
    for column in range(x0.size):
        perturbed = x0.copy()
        perturbed[column] += fd_step
        shifted = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=perturbed,
            azimuth_points=azimuth_points,
        )
        jacobian[:, column] = (shifted.residual_vector - r0) / fd_step

    step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
    accepted_result = initial
    accepted_state = x0.copy()
    accepted_damping = 0.0
    accepted = False
    for damping in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        candidate_state = x0 + damping * step
        try:
            candidate = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
                update,
                isotropic_diagnostic=isotropic_diagnostic,
                grid=grid,
                beta=beta,
                lmax=lmax,
                degrees=degrees,
                state_vector=candidate_state,
                azimuth_points=azimuth_points,
            )
        except (FloatingPointError, OverflowError, ValueError):
            continue
        if candidate.max_abs_residual < accepted_result.max_abs_residual:
            accepted_result = candidate
            accepted_state = candidate_state
            accepted_damping = float(damping)
            accepted = True
            break

    reduction = float(
        initial.max_abs_residual
        / max(accepted_result.max_abs_residual, np.finfo(float).tiny)
    )
    return Chapter5LandauSeededActivityCoupledCloudShadowModalGaussNewtonStep(
        source=update,
        step_kind="coupled_cloud_shadow_modal_gauss_newton_step",
        initial=initial,
        accepted_result=accepted_result,
        state_size=int(x0.size),
        residual_size=int(r0.size),
        jacobian_shape=(int(r0.size), int(x0.size)),
        initial_state_vector=x0.copy(),
        accepted_state_vector=accepted_state.copy(),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        accepted=accepted,
        initial_max_abs_residual=initial.max_abs_residual,
        accepted_max_abs_residual=accepted_result.max_abs_residual,
        residual_reduction_factor=reduction,
        next_problem="iterate_coupled_cloud_shadow_modal_newton",
        interpretation=(
            "This diagnostic computes a finite-difference Jacobian of the "
            "42-dimensional coupled cloud-shadow/modal residual with respect "
            "to the 29 unconstrained density/modal variables, then applies one "
            "damped least-squares step. It is a descent diagnostic, not a "
            "completed continuation solver."
        ),
    )


def _chapter5_activity_coupled_modal_scale_vector(
    residual: Chapter5LandauSeededActivityCoupledCloudShadowModalResidual,
    modal_floor: float = 1e-6,
) -> Tuple[np.ndarray, float, float, float]:
    """Build block scales for the coupled residual vector."""

    cloud_shadow_scale = max(
        residual.max_abs_cloud_shadow_residual,
        np.finfo(float).eps,
    )
    modal_scale = max(
        residual.max_abs_modal_residual,
        float(modal_floor),
    )
    stationarity_scale = max(
        residual.max_abs_stationarity_residual,
        np.finfo(float).eps,
    )
    scale = np.concatenate(
        (
            np.full(residual.cloud_shadow_residual_size, cloud_shadow_scale),
            np.full(residual.modal_residual_size, modal_scale),
            np.full(residual.cloud_stationarity_size, stationarity_scale),
            np.full(residual.shadow_stationarity_size, stationarity_scale),
        )
    )
    return scale, float(cloud_shadow_scale), float(modal_scale), float(stationarity_scale)


def diagnose_chapter5_landau_seeded_activity_scaled_coupled_cloud_shadow_modal_gauss_newton_step(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    modal_scale_floor: float = 1e-6,
) -> Chapter5LandauSeededActivityScaledCoupledCloudShadowModalGaussNewtonStep:
    """Take one block-scaled damped least-squares step on the coupled residual."""

    fd_step = float(finite_difference_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    modal_floor = float(modal_scale_floor)
    if not np.isfinite(modal_floor) or modal_floor <= 0.0:
        raise ValueError("modal_scale_floor must be finite and positive")

    x0 = _chapter5_activity_coupled_modal_state_vector(update)
    initial = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=beta,
        lmax=lmax,
        degrees=degrees,
        state_vector=x0,
        azimuth_points=azimuth_points,
    )
    scale, cloud_shadow_scale, modal_scale, stationarity_scale = (
        _chapter5_activity_coupled_modal_scale_vector(
            initial,
            modal_floor,
        )
    )
    r0 = initial.residual_vector
    scaled_r0 = r0 / scale
    jacobian = np.empty((r0.size, x0.size), dtype=float)
    for column in range(x0.size):
        perturbed = x0.copy()
        perturbed[column] += fd_step
        shifted = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=perturbed,
            azimuth_points=azimuth_points,
        )
        jacobian[:, column] = (shifted.residual_vector - r0) / fd_step
    scaled_jacobian = jacobian / scale[:, np.newaxis]

    step, *_ = np.linalg.lstsq(scaled_jacobian, -scaled_r0, rcond=None)
    initial_scaled = float(np.max(np.abs(scaled_r0)))
    accepted_result = initial
    accepted_state = x0.copy()
    accepted_scaled = initial_scaled
    accepted_damping = 0.0
    accepted = False
    for damping in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
        candidate_state = x0 + damping * step
        try:
            candidate = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
                update,
                isotropic_diagnostic=isotropic_diagnostic,
                grid=grid,
                beta=beta,
                lmax=lmax,
                degrees=degrees,
                state_vector=candidate_state,
                azimuth_points=azimuth_points,
            )
        except (FloatingPointError, OverflowError, ValueError):
            continue
        candidate_scaled = float(np.max(np.abs(candidate.residual_vector / scale)))
        if candidate_scaled < accepted_scaled:
            accepted_result = candidate
            accepted_state = candidate_state
            accepted_scaled = candidate_scaled
            accepted_damping = float(damping)
            accepted = True
            break

    reduction = float(initial_scaled / max(accepted_scaled, np.finfo(float).tiny))
    return Chapter5LandauSeededActivityScaledCoupledCloudShadowModalGaussNewtonStep(
        source=update,
        step_kind="scaled_coupled_cloud_shadow_modal_gauss_newton_step",
        initial=initial,
        accepted_result=accepted_result,
        state_size=int(x0.size),
        residual_size=int(r0.size),
        jacobian_shape=(int(r0.size), int(x0.size)),
        initial_state_vector=x0.copy(),
        accepted_state_vector=accepted_state.copy(),
        step_vector=step.copy(),
        scale_vector=scale.copy(),
        cloud_shadow_scale=cloud_shadow_scale,
        modal_scale=modal_scale,
        stationarity_scale=stationarity_scale,
        accepted_damping=accepted_damping,
        accepted=accepted,
        initial_scaled_max_abs_residual=initial_scaled,
        accepted_scaled_max_abs_residual=accepted_scaled,
        scaled_residual_reduction_factor=reduction,
        initial_max_abs_residual=initial.max_abs_residual,
        accepted_max_abs_residual=accepted_result.max_abs_residual,
        next_problem="iterate_scaled_coupled_cloud_shadow_modal_newton",
        interpretation=(
            "This diagnostic normalizes the cloud-shadow, modal, and "
            "stationarity blocks by their initial scales before taking a "
            "finite-difference Gauss-Newton step. It is intended to expose a "
            "balanced descent direction before implementing a full scaled "
            "continuation solver."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    modal_scale_floor: float = 1e-6,
    max_iterations: int = 4,
    scaled_tolerance: float = 1e-6,
    initial_state_vector: Optional[np.ndarray] = None,
    initial_state_source: str = "local_update_state",
) -> Chapter5LandauSeededActivityIteratedScaledCoupledCloudShadowModalGaussNewton:
    """Iterate block-scaled damped least-squares steps on the coupled residual."""

    fd_step = float(finite_difference_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    modal_floor = float(modal_scale_floor)
    if not np.isfinite(modal_floor) or modal_floor <= 0.0:
        raise ValueError("modal_scale_floor must be finite and positive")
    max_iterations = int(max_iterations)
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(scaled_tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("scaled_tolerance must be finite and positive")

    if initial_state_vector is None:
        state = _chapter5_activity_coupled_modal_state_vector(update)
    else:
        state = np.asarray(initial_state_vector, dtype=float).copy()
        expected_size = _chapter5_activity_coupled_modal_state_vector(update).size
        if state.shape != (expected_size,):
            raise ValueError("initial_state_vector has the wrong size")
        if not np.all(np.isfinite(state)):
            raise ValueError("initial_state_vector must be finite")
    state_source = str(initial_state_source)
    if not state_source:
        raise ValueError("initial_state_source must be nonempty")
    initial_state = state.copy()
    current = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=beta,
        lmax=lmax,
        degrees=degrees,
        state_vector=state,
        azimuth_points=azimuth_points,
    )
    initial = current
    scale, _, _, _ = _chapter5_activity_coupled_modal_scale_vector(
        initial,
        modal_floor,
    )
    scaled_history = [float(np.max(np.abs(current.residual_vector / scale)))]
    raw_history = [current.max_abs_residual]
    cloud_shadow_history = [current.max_abs_cloud_shadow_residual]
    stationarity_history = [current.max_abs_stationarity_residual]
    damping_history = []
    accepted_steps = 0

    for _ in range(max_iterations):
        current_scaled = scaled_history[-1]
        if current_scaled < tol:
            break

        r0 = current.residual_vector
        scaled_r0 = r0 / scale
        jacobian = np.empty((r0.size, state.size), dtype=float)
        for column in range(state.size):
            perturbed = state.copy()
            perturbed[column] += fd_step
            shifted = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
                update,
                isotropic_diagnostic=isotropic_diagnostic,
                grid=grid,
                beta=beta,
                lmax=lmax,
                degrees=degrees,
                state_vector=perturbed,
                azimuth_points=azimuth_points,
            )
            jacobian[:, column] = (shifted.residual_vector - r0) / fd_step

        scaled_jacobian = jacobian / scale[:, np.newaxis]
        step, *_ = np.linalg.lstsq(scaled_jacobian, -scaled_r0, rcond=None)

        accepted_candidate = None
        accepted_state = None
        accepted_scaled = current_scaled
        accepted_damping = 0.0
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            candidate_state = state + damping * step
            try:
                candidate = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
                    update,
                    isotropic_diagnostic=isotropic_diagnostic,
                    grid=grid,
                    beta=beta,
                    lmax=lmax,
                    degrees=degrees,
                    state_vector=candidate_state,
                    azimuth_points=azimuth_points,
                )
            except (FloatingPointError, OverflowError, ValueError):
                continue
            candidate_scaled = float(np.max(np.abs(candidate.residual_vector / scale)))
            if candidate_scaled < accepted_scaled:
                accepted_candidate = candidate
                accepted_state = candidate_state
                accepted_scaled = candidate_scaled
                accepted_damping = float(damping)
                break

        if accepted_candidate is None or accepted_state is None:
            break

        current = accepted_candidate
        state = accepted_state
        accepted_steps += 1
        damping_history.append(accepted_damping)
        scaled_history.append(accepted_scaled)
        raw_history.append(current.max_abs_residual)
        cloud_shadow_history.append(current.max_abs_cloud_shadow_residual)
        stationarity_history.append(current.max_abs_stationarity_residual)

    return Chapter5LandauSeededActivityIteratedScaledCoupledCloudShadowModalGaussNewton(
        source=update,
        iteration_kind="iterated_scaled_coupled_cloud_shadow_modal_gauss_newton",
        initial=initial,
        final=current,
        state_size=int(state.size),
        residual_size=int(initial.residual_vector.size),
        jacobian_shape=(int(initial.residual_vector.size), int(state.size)),
        initial_state_vector=initial_state,
        initial_state_source=state_source,
        final_state_vector=state.copy(),
        scale_vector=scale.copy(),
        scaled_residual_history=np.asarray(scaled_history, dtype=float),
        raw_residual_history=np.asarray(raw_history, dtype=float),
        cloud_shadow_residual_history=np.asarray(cloud_shadow_history, dtype=float),
        stationarity_residual_history=np.asarray(stationarity_history, dtype=float),
        damping_history=tuple(damping_history),
        iterations=int(len(scaled_history) - 1),
        accepted_steps=accepted_steps,
        converged=bool(scaled_history[-1] < tol),
        next_problem="continue_scaled_newton_or_continuation",
        interpretation=(
            "This diagnostic repeatedly applies block-scaled damped "
            "Gauss-Newton steps using the initial block scales. It reports "
            "monotone scaled-residual progress, but it is still a local "
            "corrector diagnostic rather than a completed cloud-shadow "
            "continuation or binodal solution."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    interval_indices: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation:
    """Run the iterated scaled cloud-shadow/modal corrector along activities."""

    if not interval_indices:
        raise ValueError("interval_indices must be nonempty")
    points = []
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    for interval_index in interval_indices:
        index = int(interval_index)
        if index < 0 or index >= len(tangent.intervals):
            raise ValueError("interval index is out of range")
        interval = tangent.intervals[index]
        target_activity = float(np.sqrt(interval.start.activity * interval.end.activity))
        prediction = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
            tangent,
            target_activity=target_activity,
            interval_index=index,
        )
        low_order = _source_chain_with_attribute(interval.end.source, "modal_root")
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
        )
        isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
            field=low_order.modal_root.residual.field,
            beta_lambda_1=low_order.modal_root.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        residual_replay = (
            diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
                prediction,
                isotropic_diagnostic=isotropic_diagnostic,
                nematic_diagnostic=nematic_diagnostic,
            )
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in log",
                category=RuntimeWarning,
            )
            correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
                residual_replay,
                isotropic_diagnostic=isotropic_diagnostic,
                nematic_diagnostic=nematic_diagnostic,
                tolerance=correction_tolerance,
                max_iterations=correction_max_iterations,
            )
        boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
            correction
        )
        gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
            boundary
        )
        update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
            gap,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
        )
        iteration = diagnose_chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
        )

        lengths = np.asarray(update.updated_cloud.lengths, dtype=float)
        length_count = lengths.size
        final_state = iteration.final_state_vector
        cloud_counts = np.exp(final_state[:length_count])
        shadow_counts = np.exp(final_state[length_count : 2 * length_count])
        cloud_mean = float(np.dot(lengths, cloud_counts) / np.sum(cloud_counts))
        shadow_mean = float(np.dot(lengths, shadow_counts) / np.sum(shadow_counts))
        if update.source.source.cloud_shadow.cloud_phase == "nematic":
            nematic_mean = cloud_mean
            isotropic_mean = shadow_mean
        else:
            nematic_mean = shadow_mean
            isotropic_mean = cloud_mean
        fractionation_ratio = float(nematic_mean / isotropic_mean)
        points.append(
            Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint(
                interval_index=index,
                target_activity=target_activity,
                cloud_phase=update.source.source.cloud_shadow.cloud_phase,
                shadow_phase=update.source.source.cloud_shadow.shadow_phase,
                iteration=iteration,
                lengths=lengths.copy(),
                cloud_aggregate_densities=cloud_counts.copy(),
                shadow_aggregate_densities=shadow_counts.copy(),
                cloud_mean_length=cloud_mean,
                shadow_mean_length=shadow_mean,
                nematic_mean_length=nematic_mean,
                isotropic_mean_length=isotropic_mean,
                fractionation_ratio=fractionation_ratio,
                final_scaled_residual=float(iteration.scaled_residual_history[-1]),
                final_max_abs_residual=iteration.final.max_abs_residual,
                final_max_abs_cloud_shadow_residual=(
                    iteration.final.max_abs_cloud_shadow_residual
                ),
                final_max_abs_modal_residual=iteration.final.max_abs_modal_residual,
                final_max_abs_stationarity_residual=(
                    iteration.final.max_abs_stationarity_residual
                ),
            )
        )

    point_tuple = tuple(points)
    activities = np.asarray([point.target_activity for point in point_tuple], dtype=float)
    fractionation = np.asarray(
        [point.fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    cloud_means = np.asarray([point.cloud_mean_length for point in point_tuple], dtype=float)
    shadow_means = np.asarray([point.shadow_mean_length for point in point_tuple], dtype=float)

    return Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation(
        source=tangent,
        continuation_kind="iterated_scaled_activity_cloud_shadow_modal_continuation",
        points=point_tuple,
        activity_values=activities,
        fractionation_ratios=fractionation,
        cloud_mean_lengths=cloud_means,
        shadow_mean_lengths=shadow_means,
        max_final_scaled_residual=float(
            max(point.final_scaled_residual for point in point_tuple)
        ),
        max_final_cloud_shadow_residual=float(
            max(point.final_max_abs_cloud_shadow_residual for point in point_tuple)
        ),
        max_final_modal_residual=float(
            max(point.final_max_abs_modal_residual for point in point_tuple)
        ),
        max_final_stationarity_residual=float(
            max(point.final_max_abs_stationarity_residual for point in point_tuple)
        ),
        next_problem="continue_activity_cloud_shadow_modal_branch",
        interpretation=(
            "This diagnostic applies the iterated scaled cloud-shadow/modal "
            "corrector to selected activity midpoints and records the corrected "
            "length distributions. It is a local continuation scaffold, not "
            "yet a global binodal phase diagram."
        ),
    )


def _chapter5_normalized_lever_rule_diagnostic(
    parent_number_fractions: np.ndarray,
    cloud_aggregate_densities: np.ndarray,
    shadow_aggregate_densities: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
    parent = np.asarray(parent_number_fractions, dtype=float)
    cloud = np.asarray(cloud_aggregate_densities, dtype=float)
    shadow = np.asarray(shadow_aggregate_densities, dtype=float)
    if parent.ndim != 1 or cloud.shape != parent.shape or shadow.shape != parent.shape:
        raise ValueError("parent and phase distributions must be aligned vectors")
    if (
        np.any(~np.isfinite(parent))
        or np.any(~np.isfinite(cloud))
        or np.any(~np.isfinite(shadow))
    ):
        raise ValueError("parent and phase distributions must be finite")
    if np.any(parent <= 0.0) or np.any(cloud <= 0.0) or np.any(shadow <= 0.0):
        raise ValueError("parent and phase distributions must be positive")
    parent = parent / float(np.sum(parent))
    cloud_fraction = cloud / float(np.sum(cloud))
    shadow_fraction = shadow / float(np.sum(shadow))
    phase_difference = shadow_fraction - cloud_fraction
    denominator = float(np.dot(phase_difference, phase_difference))
    if denominator <= 1e-24:
        phase_fraction = 0.0
    else:
        phase_fraction = float(
            np.dot(parent - cloud_fraction, phase_difference) / denominator
        )
        phase_fraction = min(1.0, max(0.0, phase_fraction))
    reconstructed = (
        (1.0 - phase_fraction) * cloud_fraction
        + phase_fraction * shadow_fraction
    )
    lever = reconstructed - parent
    return (
        phase_fraction,
        reconstructed,
        lever,
        float(np.max(np.abs(lever))),
        float(np.max(np.abs(phase_difference))),
    )


def diagnose_chapter5_landau_seeded_activity_binodal_residual_vector(
    point: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint,
    parent_number_fractions: np.ndarray,
) -> Chapter5LandauSeededActivityBinodalResidualVector:
    """Append a normalized parent lever-rule block to an activity branch point."""

    (
        phase_fraction,
        reconstructed,
        lever,
        max_lever,
        identifiability,
    ) = _chapter5_normalized_lever_rule_diagnostic(
        parent_number_fractions,
        point.cloud_aggregate_densities,
        point.shadow_aggregate_densities,
    )
    parent = np.asarray(parent_number_fractions, dtype=float)
    parent = parent / float(np.sum(parent))
    coupled = np.asarray(point.iteration.final.residual_vector, dtype=float)
    vector = np.concatenate((coupled, lever))
    return Chapter5LandauSeededActivityBinodalResidualVector(
        source=point,
        residual_kind="activity_cloud_shadow_modal_binodal_residual_vector",
        block_labels=(
            "cloud_shadow",
            "modal_self_consistency",
            "cloud_stationarity",
            "shadow_stationarity",
            "lever_rule",
        ),
        coupled_residual_vector=coupled.copy(),
        lever_rule_residuals=lever.copy(),
        residual_vector=vector.copy(),
        parent_number_fractions=parent.copy(),
        reconstructed_parent_fractions=reconstructed.copy(),
        phase_fraction_candidate=phase_fraction,
        phase_fraction_identifiability=identifiability,
        max_abs_coupled_residual=point.iteration.final.max_abs_residual,
        max_abs_lever_rule_residual=max_lever,
        max_abs_residual=float(np.max(np.abs(vector))),
        next_problem="solve_activity_binodal_unknowns_with_modal_residual_vector",
        interpretation=(
            "This diagnostic turns a corrected Chapter 5 activity "
            "cloud-shadow/modal point into a single binodal residual vector. "
            "It keeps the solved cloud-shadow/modal residual intact and appends "
            "a normalized parent lever-rule block, so the next solver can treat "
            "fractionation and parent reconstruction as part of one root target."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    lmax: int,
    degrees: Tuple[int, ...],
    state_vector: np.ndarray,
    phase_fraction_logit: float,
    parent_number_fractions: np.ndarray,
    azimuth_points: int = 192,
) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
    """Evaluate coupled cloud-shadow/modal plus lever-rule residuals."""

    state = np.asarray(state_vector, dtype=float)
    if state.ndim != 1 or not np.all(np.isfinite(state)):
        raise ValueError("state_vector must be a finite one-dimensional array")
    phase_logit = float(phase_fraction_logit)
    if not np.isfinite(phase_logit):
        raise ValueError("phase_fraction_logit must be finite")
    phase_fraction = _stable_sigmoid(phase_logit)
    coupled = _evaluate_chapter5_activity_coupled_cloud_shadow_modal_state(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=beta,
        lmax=lmax,
        degrees=degrees,
        state_vector=state,
        azimuth_points=azimuth_points,
    )
    length_count = update.updated_cloud.lengths.size
    log_cloud = state[:length_count]
    log_shadow = state[length_count : 2 * length_count]
    with np.errstate(over="raise", invalid="raise"):
        cloud = np.exp(log_cloud)
        shadow = np.exp(log_shadow)
    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.shape != (length_count,):
        raise ValueError("parent_number_fractions must match the length grid")
    if np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be finite and positive")
    parent = parent / float(np.sum(parent))
    cloud_fraction = cloud / float(np.sum(cloud))
    shadow_fraction = shadow / float(np.sum(shadow))
    reconstructed = (
        (1.0 - phase_fraction) * cloud_fraction
        + phase_fraction * shadow_fraction
    )
    lever = reconstructed - parent
    vector = np.concatenate((coupled.residual_vector, lever))
    return Chapter5LandauSeededActivityAugmentedBinodalResidualVector(
        update=update,
        residual_kind="activity_cloud_shadow_modal_augmented_binodal_residual_vector",
        block_labels=(
            "cloud_shadow",
            "modal_self_consistency",
            "cloud_stationarity",
            "shadow_stationarity",
            "lever_rule",
        ),
        state_vector=state.copy(),
        phase_fraction_logit=phase_logit,
        phase_fraction=phase_fraction,
        coupled=coupled,
        coupled_residual_vector=coupled.residual_vector.copy(),
        lever_rule_residuals=lever.copy(),
        residual_vector=vector.copy(),
        parent_number_fractions=parent.copy(),
        reconstructed_parent_fractions=reconstructed.copy(),
        phase_fraction_identifiability=float(
            np.max(np.abs(shadow_fraction - cloud_fraction))
        ),
        max_abs_coupled_residual=coupled.max_abs_residual,
        max_abs_lever_rule_residual=float(np.max(np.abs(lever))),
        max_abs_residual=float(np.max(np.abs(vector))),
        next_problem="newton_solve_activity_parent_phase_fraction_binodal",
        interpretation=(
            "This is the solver-facing Chapter 5 activity binodal residual. "
            "The state vector controls cloud/shadow densities and modal "
            "H/lambda variables, while phase_fraction_logit controls the parent "
            "lever-rule block. It is ready for a Newton or pseudo-arclength "
            "solve over physical parent and phase-fraction unknowns."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    lmax: int,
    degrees: Tuple[int, ...],
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    parent_number_fractions: np.ndarray,
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
) -> Chapter5LandauSeededActivityAugmentedBinodalGaussNewtonStep:
    """Take one damped least-squares step on the augmented binodal residual."""

    fd_step = float(finite_difference_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")

    state0 = np.asarray(initial_state_vector, dtype=float)
    if state0.ndim != 1 or not np.all(np.isfinite(state0)):
        raise ValueError("initial_state_vector must be a finite one-dimensional array")
    phase_logit0 = float(initial_phase_fraction_logit)
    if not np.isfinite(phase_logit0):
        raise ValueError("initial_phase_fraction_logit must be finite")

    def evaluate(
        unknown_vector: np.ndarray,
    ) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
        unknown = np.asarray(unknown_vector, dtype=float)
        return diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=unknown[:-1],
            phase_fraction_logit=float(unknown[-1]),
            parent_number_fractions=parent_number_fractions,
            azimuth_points=azimuth_points,
        )

    x0 = np.concatenate((state0, np.array([phase_logit0], dtype=float)))
    initial = evaluate(x0)
    r0 = initial.residual_vector
    jacobian = np.empty((r0.size, x0.size), dtype=float)
    for column in range(x0.size):
        perturbed = x0.copy()
        perturbed[column] += fd_step
        shifted = evaluate(perturbed)
        jacobian[:, column] = (shifted.residual_vector - r0) / fd_step

    step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
    accepted = initial
    accepted_unknown = x0.copy()
    accepted_damping = 0.0
    step_accepted = False
    for damping in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        candidate_unknown = x0 + damping * step
        try:
            candidate = evaluate(candidate_unknown)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        if candidate.max_abs_residual < accepted.max_abs_residual:
            accepted = candidate
            accepted_unknown = candidate_unknown
            accepted_damping = float(damping)
            step_accepted = True
            break

    reduction = float(
        accepted.max_abs_residual / max(initial.max_abs_residual, np.finfo(float).tiny)
    )
    return Chapter5LandauSeededActivityAugmentedBinodalGaussNewtonStep(
        update=update,
        step_kind="activity_augmented_binodal_gauss_newton_step",
        initial=initial,
        accepted=accepted,
        unknown_vector_size=int(x0.size),
        residual_size=int(r0.size),
        jacobian_shape=(int(r0.size), int(x0.size)),
        initial_unknown_vector=x0.copy(),
        accepted_unknown_vector=accepted_unknown.copy(),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        step_accepted=step_accepted,
        initial_max_abs_residual=initial.max_abs_residual,
        accepted_max_abs_residual=accepted.max_abs_residual,
        residual_reduction_factor=reduction,
        next_problem="iterate_activity_augmented_binodal_newton_or_continue",
        interpretation=(
            "This diagnostic treats the corrected Chapter 5 cloud-shadow/modal "
            "state and the parent phase-fraction logit as one finite unknown "
            "vector. It finite-differences the full augmented residual, solves "
            "a least-squares Newton direction, and records the first damped "
            "candidate that lowers the max-norm residual."
        ),
    )


def _chapter5_target_activity_update_and_isotropic_diagnostic(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    target_activity: float,
    interval_index: int,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int,
    correction_tolerance: float,
    correction_max_iterations: int,
) -> Tuple[
    Chapter5LandauSeededActivityCloudShadowModalUpdate,
    Chapter5SinglePhaseFreeEnergyDiagnostic,
]:
    """Build the activity-dependent update without solving the phase-state vector."""

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    index = int(interval_index)
    if index < 0 or index >= len(tangent.intervals):
        raise ValueError("interval index is out of range")
    interval = tangent.intervals[index]
    prediction = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(target_activity),
        interval_index=index,
    )
    low_order = _source_chain_with_attribute(interval.end.source, "modal_root")
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=low_order.d_rho,
        lmax=lmax,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=low_order.d_rho,
        lmax=lmax,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=low_order.d_rho,
        lmax=lmax,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    residual_replay = diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
        prediction,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="divide by zero encountered in log",
            category=RuntimeWarning,
        )
        correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
            residual_replay,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
            tolerance=correction_tolerance,
            max_iterations=correction_max_iterations,
        )
    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )
    gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
        boundary
    )
    update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
        gap,
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        degrees=degrees,
        azimuth_points=azimuth_points,
    )
    return update, isotropic_diagnostic


def diagnose_chapter5_landau_seeded_combined_activity_phase_state_gauss_newton_step(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    interval_index: int,
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    activity_finite_difference_step: float = 1e-3,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep:
    """Take one Gauss-Newton step over activity, phase state, and phase fraction."""

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    activity0 = float(initial_target_activity)
    if not np.isfinite(activity0) or activity0 <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    state0 = np.asarray(initial_state_vector, dtype=float)
    if state0.ndim != 1 or not np.all(np.isfinite(state0)):
        raise ValueError("initial_state_vector must be a finite one-dimensional array")
    phase_logit0 = float(initial_phase_fraction_logit)
    if not np.isfinite(phase_logit0):
        raise ValueError("initial_phase_fraction_logit must be finite")
    fd_state = float(finite_difference_step)
    fd_activity = float(activity_finite_difference_step)
    if not np.isfinite(fd_state) or fd_state <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    if not np.isfinite(fd_activity) or fd_activity <= 0.0:
        raise ValueError("activity_finite_difference_step must be finite and positive")
    interval = int(interval_index)
    if interval < 0 or interval >= len(tangent.intervals):
        raise ValueError("interval index is out of range")
    tangent_interval = tangent.intervals[interval]
    log_activity_lower = min(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity_upper = max(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity0 = float(np.log(activity0))
    if not log_activity_lower <= log_activity0 <= log_activity_upper:
        raise ValueError("initial_target_activity must lie inside the selected interval")
    update_cache = {}

    def update_for_log_activity(
        log_activity: float,
    ) -> Tuple[
        Chapter5LandauSeededActivityCloudShadowModalUpdate,
        Chapter5SinglePhaseFreeEnergyDiagnostic,
    ]:
        key = float(log_activity)
        if key not in update_cache:
            update_cache[key] = _chapter5_target_activity_update_and_isotropic_diagnostic(
                tangent,
                target_activity=float(np.exp(key)),
                interval_index=interval,
                grid=grid,
                beta=beta,
                stacking_energy=stacking_energy,
                lmax=lmax,
                degrees=degrees,
                azimuth_points=azimuth_points,
                correction_tolerance=correction_tolerance,
                correction_max_iterations=correction_max_iterations,
            )
        return update_cache[key]

    def evaluate(
        unknown_vector: np.ndarray,
    ) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
        unknown = np.asarray(unknown_vector, dtype=float)
        if unknown.shape != (state0.size + 2,):
            raise ValueError("unknown_vector has the wrong size")
        log_activity = float(unknown[0])
        update, isotropic_diagnostic = update_for_log_activity(log_activity)
        return diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=unknown[1:-1],
            phase_fraction_logit=float(unknown[-1]),
            parent_number_fractions=parent,
            azimuth_points=azimuth_points,
        )

    x0 = np.concatenate(
        (
            np.array([log_activity0], dtype=float),
            state0,
            np.array([phase_logit0], dtype=float),
        )
    )
    initial = evaluate(x0)
    r0 = initial.residual_vector
    jacobian = np.empty((r0.size, x0.size), dtype=float)
    for column in range(x0.size):
        perturbed = x0.copy()
        perturbed[column] += fd_activity if column == 0 else fd_state
        shifted = evaluate(perturbed)
        step_size = fd_activity if column == 0 else fd_state
        jacobian[:, column] = (shifted.residual_vector - r0) / step_size

    step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
    accepted = initial
    accepted_unknown = x0.copy()
    accepted_damping = 0.0
    step_accepted = False
    for damping in (
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
        0.001953125,
        0.0009765625,
        0.00048828125,
        0.000244140625,
        0.0001220703125,
        0.00006103515625,
        0.000030517578125,
        0.0000152587890625,
    ):
        candidate_unknown = x0 + float(damping) * step
        candidate_log_activity = float(candidate_unknown[0])
        if not log_activity_lower <= candidate_log_activity <= log_activity_upper:
            continue
        try:
            candidate = evaluate(candidate_unknown)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        if candidate.max_abs_residual <= accepted.max_abs_residual:
            accepted = candidate
            accepted_unknown = candidate_unknown.copy()
            accepted_damping = float(damping)
            step_accepted = True
            break

    return Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep(
        source=tangent,
        step_kind="combined_activity_phase_state_gauss_newton_step",
        parent_number_fractions=parent.copy(),
        interval_index=interval,
        initial=initial,
        accepted=accepted,
        unknown_vector_size=int(x0.size),
        residual_size=int(r0.size),
        jacobian_shape=(int(r0.size), int(x0.size)),
        initial_unknown_vector=x0.copy(),
        accepted_unknown_vector=accepted_unknown.copy(),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        step_accepted=step_accepted,
        initial_target_activity=activity0,
        accepted_target_activity=float(np.exp(float(accepted_unknown[0]))),
        initial_phase_fraction=initial.phase_fraction,
        accepted_phase_fraction=accepted.phase_fraction,
        initial_max_abs_residual=initial.max_abs_residual,
        accepted_max_abs_residual=accepted.max_abs_residual,
        initial_lever_rule_residual=initial.max_abs_lever_rule_residual,
        accepted_lever_rule_residual=accepted.max_abs_lever_rule_residual,
        initial_coupled_residual=initial.max_abs_coupled_residual,
        accepted_coupled_residual=accepted.max_abs_coupled_residual,
        activity_jacobian_column_norm=float(np.linalg.norm(jacobian[:, 0])),
        next_problem="iterate_combined_parent_activity_phase_state_root",
        interpretation=(
            "This diagnostic promotes log activity into the same least-squares "
            "unknown vector as the cloud/shadow modal state and parent phase "
            "fraction. The first Jacobian column rebuilds the activity-dependent "
            "Chapter 5 update, while the remaining columns perturb the phase "
            "state at fixed activity."
        ),
    )


def diagnose_chapter5_landau_seeded_phase_anchored_combined_activity_phase_state_gauss_newton_step(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    interval_index: int,
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    phase_fraction_anchor: float,
    phase_anchor_weight: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    activity_finite_difference_step: float = 1e-3,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep:
    """Combined step with an explicit interior phase-fraction logit anchor."""

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    activity0 = float(initial_target_activity)
    if not np.isfinite(activity0) or activity0 <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    state0 = np.asarray(initial_state_vector, dtype=float)
    if state0.ndim != 1 or not np.all(np.isfinite(state0)):
        raise ValueError("initial_state_vector must be a finite one-dimensional array")
    phase_logit0 = float(initial_phase_fraction_logit)
    if not np.isfinite(phase_logit0):
        raise ValueError("initial_phase_fraction_logit must be finite")
    anchor = float(phase_fraction_anchor)
    if not np.isfinite(anchor) or not 0.0 < anchor < 1.0:
        raise ValueError("phase_fraction_anchor must be finite and between 0 and 1")
    anchor_logit = _logit(anchor)
    weight = float(phase_anchor_weight)
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError("phase_anchor_weight must be finite and positive")
    fd_state = float(finite_difference_step)
    fd_activity = float(activity_finite_difference_step)
    if not np.isfinite(fd_state) or fd_state <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    if not np.isfinite(fd_activity) or fd_activity <= 0.0:
        raise ValueError("activity_finite_difference_step must be finite and positive")
    interval = int(interval_index)
    if interval < 0 or interval >= len(tangent.intervals):
        raise ValueError("interval index is out of range")
    tangent_interval = tangent.intervals[interval]
    log_activity_lower = min(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity_upper = max(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity0 = float(np.log(activity0))
    if not log_activity_lower <= log_activity0 <= log_activity_upper:
        raise ValueError("initial_target_activity must lie inside the selected interval")
    update_cache = {}

    def update_for_log_activity(
        log_activity: float,
    ) -> Tuple[
        Chapter5LandauSeededActivityCloudShadowModalUpdate,
        Chapter5SinglePhaseFreeEnergyDiagnostic,
    ]:
        key = float(log_activity)
        if key not in update_cache:
            update_cache[key] = _chapter5_target_activity_update_and_isotropic_diagnostic(
                tangent,
                target_activity=float(np.exp(key)),
                interval_index=interval,
                grid=grid,
                beta=beta,
                stacking_energy=stacking_energy,
                lmax=lmax,
                degrees=degrees,
                azimuth_points=azimuth_points,
                correction_tolerance=correction_tolerance,
                correction_max_iterations=correction_max_iterations,
            )
        return update_cache[key]

    def evaluate_base(
        unknown_vector: np.ndarray,
    ) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
        unknown = np.asarray(unknown_vector, dtype=float)
        if unknown.shape != (state0.size + 2,):
            raise ValueError("unknown_vector has the wrong size")
        update, isotropic_diagnostic = update_for_log_activity(float(unknown[0]))
        return diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=unknown[1:-1],
            phase_fraction_logit=float(unknown[-1]),
            parent_number_fractions=parent,
            azimuth_points=azimuth_points,
        )

    def augmented_residual(
        unknown_vector: np.ndarray,
    ) -> Tuple[Chapter5LandauSeededActivityAugmentedBinodalResidualVector, np.ndarray]:
        base = evaluate_base(unknown_vector)
        phase_logit = float(np.asarray(unknown_vector, dtype=float)[-1])
        phase_anchor_residual = np.asarray(
            [weight * (phase_logit - anchor_logit)],
            dtype=float,
        )
        return base, np.concatenate((base.residual_vector, phase_anchor_residual))

    x0 = np.concatenate(
        (
            np.array([log_activity0], dtype=float),
            state0,
            np.array([phase_logit0], dtype=float),
        )
    )
    initial, r0 = augmented_residual(x0)
    jacobian = np.empty((r0.size, x0.size), dtype=float)
    for column in range(x0.size):
        perturbed = x0.copy()
        perturbed[column] += fd_activity if column == 0 else fd_state
        _, shifted_residual = augmented_residual(perturbed)
        step_size = fd_activity if column == 0 else fd_state
        jacobian[:, column] = (shifted_residual - r0) / step_size

    step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
    accepted = initial
    accepted_unknown = x0.copy()
    accepted_augmented_residual = r0.copy()
    initial_max = float(np.max(np.abs(r0)))
    accepted_max = initial_max
    accepted_damping = 0.0
    step_accepted = False
    anchor_candidate_unknown = x0.copy()
    anchor_candidate_unknown[-1] = anchor_logit
    try:
        anchor_candidate, anchor_candidate_residual = augmented_residual(
            anchor_candidate_unknown
        )
    except (FloatingPointError, OverflowError, ValueError):
        anchor_candidate = None
        anchor_candidate_residual = None
    if anchor_candidate is not None and anchor_candidate_residual is not None:
        anchor_candidate_max = float(np.max(np.abs(anchor_candidate_residual)))
        if anchor_candidate_max <= accepted_max:
            accepted = anchor_candidate
            accepted_unknown = anchor_candidate_unknown.copy()
            accepted_augmented_residual = anchor_candidate_residual.copy()
            accepted_max = anchor_candidate_max
            step_accepted = True
    for damping in (
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
        0.001953125,
        0.0009765625,
        0.00048828125,
        0.000244140625,
        0.0001220703125,
        0.00006103515625,
        0.000030517578125,
        0.0000152587890625,
    ):
        candidate_unknown = x0 + float(damping) * step
        candidate_log_activity = float(candidate_unknown[0])
        if not log_activity_lower <= candidate_log_activity <= log_activity_upper:
            continue
        try:
            candidate, candidate_residual = augmented_residual(candidate_unknown)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        candidate_max = float(np.max(np.abs(candidate_residual)))
        if candidate_max <= accepted_max:
            accepted = candidate
            accepted_unknown = candidate_unknown.copy()
            accepted_augmented_residual = candidate_residual.copy()
            accepted_max = candidate_max
            accepted_damping = float(damping)
            step_accepted = True
            break

    del accepted_augmented_residual

    return Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep(
        source=tangent,
        step_kind="phase_anchored_combined_activity_phase_state_gauss_newton_step",
        parent_number_fractions=parent.copy(),
        interval_index=interval,
        initial=initial,
        accepted=accepted,
        unknown_vector_size=int(x0.size),
        residual_size=int(r0.size),
        jacobian_shape=(int(r0.size), int(x0.size)),
        initial_unknown_vector=x0.copy(),
        accepted_unknown_vector=accepted_unknown.copy(),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        step_accepted=step_accepted,
        initial_target_activity=activity0,
        accepted_target_activity=float(np.exp(float(accepted_unknown[0]))),
        initial_phase_fraction=initial.phase_fraction,
        accepted_phase_fraction=accepted.phase_fraction,
        initial_max_abs_residual=initial_max,
        accepted_max_abs_residual=accepted_max,
        initial_lever_rule_residual=initial.max_abs_lever_rule_residual,
        accepted_lever_rule_residual=accepted.max_abs_lever_rule_residual,
        initial_coupled_residual=initial.max_abs_coupled_residual,
        accepted_coupled_residual=accepted.max_abs_coupled_residual,
        activity_jacobian_column_norm=float(np.linalg.norm(jacobian[:, 0])),
        next_problem="iterate_phase_anchored_combined_parent_activity_phase_state_root",
        interpretation=(
            "This combined diagnostic appends a logit-space phase-fraction "
            "anchor to the activity/phase-state residual. It is an interior "
            "phase-fraction equation for pulling boundary parent-fraction "
            "states back into the physical coexistence interval."
        ),
    )


def diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    interval_index: int,
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    phase_fraction_anchor: float,
    phase_anchor_weight: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    activity_finite_difference_step: float = 1e-3,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
    residual_scale_floor: float = 1e-12,
) -> Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep:
    """Phase-anchored combined step with a block-scaled merit function."""

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    activity0 = float(initial_target_activity)
    if not np.isfinite(activity0) or activity0 <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    state0 = np.asarray(initial_state_vector, dtype=float)
    if state0.ndim != 1 or not np.all(np.isfinite(state0)):
        raise ValueError("initial_state_vector must be a finite one-dimensional array")
    phase_logit0 = float(initial_phase_fraction_logit)
    if not np.isfinite(phase_logit0):
        raise ValueError("initial_phase_fraction_logit must be finite")
    anchor = float(phase_fraction_anchor)
    if not np.isfinite(anchor) or not 0.0 < anchor < 1.0:
        raise ValueError("phase_fraction_anchor must be finite and between 0 and 1")
    anchor_logit = _logit(anchor)
    weight = float(phase_anchor_weight)
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError("phase_anchor_weight must be finite and positive")
    scale_floor = float(residual_scale_floor)
    if not np.isfinite(scale_floor) or scale_floor <= 0.0:
        raise ValueError("residual_scale_floor must be finite and positive")
    fd_state = float(finite_difference_step)
    fd_activity = float(activity_finite_difference_step)
    if not np.isfinite(fd_state) or fd_state <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    if not np.isfinite(fd_activity) or fd_activity <= 0.0:
        raise ValueError("activity_finite_difference_step must be finite and positive")
    interval = int(interval_index)
    if interval < 0 or interval >= len(tangent.intervals):
        raise ValueError("interval index is out of range")
    tangent_interval = tangent.intervals[interval]
    log_activity_lower = min(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity_upper = max(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity0 = float(np.log(activity0))
    if not log_activity_lower <= log_activity0 <= log_activity_upper:
        raise ValueError("initial_target_activity must lie inside the selected interval")
    update_cache = {}

    def update_for_log_activity(
        log_activity: float,
    ) -> Tuple[
        Chapter5LandauSeededActivityCloudShadowModalUpdate,
        Chapter5SinglePhaseFreeEnergyDiagnostic,
    ]:
        key = float(log_activity)
        if key not in update_cache:
            update_cache[key] = _chapter5_target_activity_update_and_isotropic_diagnostic(
                tangent,
                target_activity=float(np.exp(key)),
                interval_index=interval,
                grid=grid,
                beta=beta,
                stacking_energy=stacking_energy,
                lmax=lmax,
                degrees=degrees,
                azimuth_points=azimuth_points,
                correction_tolerance=correction_tolerance,
                correction_max_iterations=correction_max_iterations,
            )
        return update_cache[key]

    def evaluate_base(
        unknown_vector: np.ndarray,
    ) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
        unknown = np.asarray(unknown_vector, dtype=float)
        if unknown.shape != (state0.size + 2,):
            raise ValueError("unknown_vector has the wrong size")
        update, isotropic_diagnostic = update_for_log_activity(float(unknown[0]))
        return diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=unknown[1:-1],
            phase_fraction_logit=float(unknown[-1]),
            parent_number_fractions=parent,
            azimuth_points=azimuth_points,
        )

    def unscaled_residual(
        unknown_vector: np.ndarray,
    ) -> Tuple[Chapter5LandauSeededActivityAugmentedBinodalResidualVector, np.ndarray]:
        base = evaluate_base(unknown_vector)
        phase_logit = float(np.asarray(unknown_vector, dtype=float)[-1])
        phase_anchor_residual = np.asarray(
            [weight * (phase_logit - anchor_logit)],
            dtype=float,
        )
        return base, np.concatenate((base.residual_vector, phase_anchor_residual))

    x0 = np.concatenate(
        (
            np.array([log_activity0], dtype=float),
            state0,
            np.array([phase_logit0], dtype=float),
        )
    )
    initial, r0 = unscaled_residual(x0)
    coupled_size = initial.coupled_residual_vector.size
    lever_size = initial.lever_rule_residuals.size
    coupled_scale = max(initial.max_abs_coupled_residual, scale_floor)
    lever_scale = max(initial.max_abs_lever_rule_residual, scale_floor)
    phase_anchor_scale = 1.0
    scale = np.concatenate(
        (
            np.full(coupled_size, coupled_scale, dtype=float),
            np.full(lever_size, lever_scale, dtype=float),
            np.asarray([phase_anchor_scale], dtype=float),
        )
    )

    scaled_r0 = r0 / scale
    jacobian = np.empty((r0.size, x0.size), dtype=float)
    for column in range(x0.size):
        perturbed = x0.copy()
        perturbed[column] += fd_activity if column == 0 else fd_state
        _, shifted = unscaled_residual(perturbed)
        step_size = fd_activity if column == 0 else fd_state
        jacobian[:, column] = (shifted - r0) / step_size
    scaled_jacobian = jacobian / scale[:, np.newaxis]
    step, *_ = np.linalg.lstsq(scaled_jacobian, -scaled_r0, rcond=None)

    initial_raw_max = float(np.max(np.abs(r0)))
    initial_scaled = float(np.max(np.abs(scaled_r0)))
    accepted = initial
    accepted_unknown = x0.copy()
    accepted_raw_max = initial_raw_max
    accepted_scaled = initial_scaled
    accepted_damping = 0.0
    step_accepted = False

    anchor_candidate_unknown = x0.copy()
    anchor_candidate_unknown[-1] = anchor_logit
    candidates = [(0.0, anchor_candidate_unknown)]
    candidates.extend(
        (
            damping,
            x0 + float(damping) * step,
        )
        for damping in (
            1.0,
            0.5,
            0.25,
            0.125,
            0.0625,
            0.03125,
            0.015625,
            0.0078125,
            0.00390625,
            0.001953125,
            0.0009765625,
            0.00048828125,
            0.000244140625,
            0.0001220703125,
            0.00006103515625,
            0.000030517578125,
            0.0000152587890625,
        )
    )
    for damping, candidate_unknown in candidates:
        candidate_log_activity = float(candidate_unknown[0])
        if not log_activity_lower <= candidate_log_activity <= log_activity_upper:
            continue
        try:
            candidate, candidate_residual = unscaled_residual(candidate_unknown)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        candidate_scaled = float(np.max(np.abs(candidate_residual / scale)))
        if candidate_scaled <= accepted_scaled:
            accepted = candidate
            accepted_unknown = candidate_unknown.copy()
            accepted_raw_max = float(np.max(np.abs(candidate_residual)))
            accepted_scaled = candidate_scaled
            accepted_damping = float(damping)
            step_accepted = True
            break

    return Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep(
        source=tangent,
        step_kind="scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step",
        parent_number_fractions=parent.copy(),
        interval_index=interval,
        initial=initial,
        accepted=accepted,
        unknown_vector_size=int(x0.size),
        residual_size=int(r0.size),
        jacobian_shape=(int(r0.size), int(x0.size)),
        initial_unknown_vector=x0.copy(),
        accepted_unknown_vector=accepted_unknown.copy(),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        step_accepted=step_accepted,
        initial_target_activity=activity0,
        accepted_target_activity=float(np.exp(float(accepted_unknown[0]))),
        initial_phase_fraction=initial.phase_fraction,
        accepted_phase_fraction=accepted.phase_fraction,
        initial_max_abs_residual=initial_raw_max,
        accepted_max_abs_residual=accepted_raw_max,
        initial_lever_rule_residual=initial.max_abs_lever_rule_residual,
        accepted_lever_rule_residual=accepted.max_abs_lever_rule_residual,
        initial_coupled_residual=initial.max_abs_coupled_residual,
        accepted_coupled_residual=accepted.max_abs_coupled_residual,
        activity_jacobian_column_norm=float(np.linalg.norm(jacobian[:, 0])),
        next_problem="iterate_scaled_phase_anchored_combined_parent_activity_phase_state_root",
        interpretation=(
            "This diagnostic uses the same phase-anchored combined residual "
            "but evaluates line-search candidates with coupled, lever-rule, "
            "and phase-anchor blocks scaled separately. It is the next merit "
            "function needed before iterating the full parent-controlled root."
        ),
        coupled_scale=coupled_scale,
        lever_rule_scale=lever_scale,
        phase_anchor_scale=phase_anchor_scale,
        initial_scaled_max_abs_residual=initial_scaled,
        accepted_scaled_max_abs_residual=accepted_scaled,
    )


def diagnose_chapter5_landau_seeded_iterated_scaled_phase_anchored_combined_activity_phase_state_root(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    interval_index: int,
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    phase_fraction_anchor: float,
    phase_anchor_weight: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    activity_finite_difference_step: float = 1e-3,
    max_iterations: int = 4,
    root_tolerance: float = 1e-6,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
    residual_scale_floor: float = 1e-12,
) -> Chapter5LandauSeededIteratedCombinedActivityPhaseStateRoot:
    """Iterate the scaled phase-anchored combined Gauss-Newton diagnostic."""

    iteration_limit = int(max_iterations)
    if iteration_limit < 1:
        raise ValueError("max_iterations must be at least 1")
    root_tol = float(root_tolerance)
    if not np.isfinite(root_tol) or root_tol <= 0.0:
        raise ValueError("root_tolerance must be finite and positive")

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))

    current_activity = float(initial_target_activity)
    current_state = np.asarray(initial_state_vector, dtype=float).copy()
    current_phase_logit = float(initial_phase_fraction_logit)
    if not np.isfinite(current_activity) or current_activity <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    if current_state.ndim != 1 or not np.all(np.isfinite(current_state)):
        raise ValueError("initial_state_vector must be a finite one-dimensional array")
    if not np.isfinite(current_phase_logit):
        raise ValueError("initial_phase_fraction_logit must be finite")

    steps = []
    for _ in range(iteration_limit):
        step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
            tangent,
            parent_number_fractions=parent,
            initial_target_activity=current_activity,
            interval_index=interval_index,
            initial_state_vector=current_state,
            initial_phase_fraction_logit=current_phase_logit,
            phase_fraction_anchor=phase_fraction_anchor,
            phase_anchor_weight=phase_anchor_weight,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            activity_finite_difference_step=activity_finite_difference_step,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
            residual_scale_floor=residual_scale_floor,
        )
        steps.append(step)
        current_activity = step.accepted_target_activity
        current_state = step.accepted.state_vector.copy()
        current_phase_logit = float(step.accepted.phase_fraction_logit)
        if step.accepted_scaled_max_abs_residual <= root_tol:
            break
        if not step.step_accepted:
            break
        unknown_change = float(
            np.max(np.abs(step.accepted_unknown_vector - step.initial_unknown_vector))
        )
        if unknown_change <= 1e-12:
            break

    if not steps:
        raise RuntimeError("iterated scaled combined root produced no steps")

    step_tuple = tuple(steps)
    first = step_tuple[0]
    last = step_tuple[-1]
    scaled_history = np.asarray(
        [first.initial_scaled_max_abs_residual]
        + [step.accepted_scaled_max_abs_residual for step in step_tuple],
        dtype=float,
    )
    raw_history = np.asarray(
        [first.initial_max_abs_residual]
        + [step.accepted_max_abs_residual for step in step_tuple],
        dtype=float,
    )
    lever_history = np.asarray(
        [first.initial_lever_rule_residual]
        + [step.accepted_lever_rule_residual for step in step_tuple],
        dtype=float,
    )
    coupled_history = np.asarray(
        [first.initial_coupled_residual]
        + [step.accepted_coupled_residual for step in step_tuple],
        dtype=float,
    )
    phase_history = np.asarray(
        [first.initial_phase_fraction]
        + [step.accepted_phase_fraction for step in step_tuple],
        dtype=float,
    )
    activity_history = np.asarray(
        [first.initial_target_activity]
        + [step.accepted_target_activity for step in step_tuple],
        dtype=float,
    )
    damping_history = np.asarray(
        [step.accepted_damping for step in step_tuple],
        dtype=float,
    )
    accepted_history = np.asarray(
        [step.step_accepted for step in step_tuple],
        dtype=bool,
    )

    return Chapter5LandauSeededIteratedCombinedActivityPhaseStateRoot(
        source=tangent,
        root_kind="iterated_scaled_phase_anchored_combined_activity_phase_state_root",
        parent_number_fractions=parent.copy(),
        interval_index=int(interval_index),
        steps=step_tuple,
        iteration_count=len(step_tuple),
        converged=last.accepted_scaled_max_abs_residual <= root_tol,
        initial_target_activity=first.initial_target_activity,
        final_target_activity=last.accepted_target_activity,
        initial_phase_fraction=first.initial_phase_fraction,
        final_phase_fraction=last.accepted_phase_fraction,
        initial_scaled_max_abs_residual=first.initial_scaled_max_abs_residual,
        final_scaled_max_abs_residual=last.accepted_scaled_max_abs_residual,
        initial_max_abs_residual=first.initial_max_abs_residual,
        final_max_abs_residual=last.accepted_max_abs_residual,
        initial_lever_rule_residual=first.initial_lever_rule_residual,
        final_lever_rule_residual=last.accepted_lever_rule_residual,
        initial_coupled_residual=first.initial_coupled_residual,
        final_coupled_residual=last.accepted_coupled_residual,
        scaled_residual_history=scaled_history,
        raw_residual_history=raw_history,
        lever_rule_residual_history=lever_history,
        coupled_residual_history=coupled_history,
        phase_fraction_history=phase_history,
        activity_history=activity_history,
        accepted_damping_history=damping_history,
        step_accepted_history=accepted_history,
        next_problem="continue_parent_controlled_scaled_combined_root",
        interpretation=(
            "This root diagnostic iterates the block-scaled, phase-anchored "
            "combined residual over target activity, cloud/shadow phase state, "
            "and parent phase fraction. It records whether the scaled merit "
            "can move all promoted variables beyond the single-step anchor "
            "correction before claiming a parent-controlled Chapter 5 binodal "
            "closure."
        ),
    )


def diagnose_chapter5_landau_seeded_fixed_scale_phase_anchored_combined_activity_phase_state_root(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    interval_index: int,
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    phase_fraction_anchor: float,
    phase_anchor_weight: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    activity_finite_difference_step: float = 1e-3,
    max_iterations: int = 4,
    root_tolerance: float = 1e-6,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
    residual_scale_floor: float = 1e-12,
) -> Chapter5LandauSeededIteratedCombinedActivityPhaseStateRoot:
    """Iterate with the first block scales held fixed at the root level."""

    iteration_limit = int(max_iterations)
    if iteration_limit < 1:
        raise ValueError("max_iterations must be at least 1")
    root_tol = float(root_tolerance)
    if not np.isfinite(root_tol) or root_tol <= 0.0:
        raise ValueError("root_tolerance must be finite and positive")
    anchor = float(phase_fraction_anchor)
    if not np.isfinite(anchor) or not 0.0 < anchor < 1.0:
        raise ValueError("phase_fraction_anchor must be finite and between 0 and 1")
    weight = float(phase_anchor_weight)
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError("phase_anchor_weight must be finite and positive")
    anchor_logit = _logit(anchor)

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))

    current_activity = float(initial_target_activity)
    current_state = np.asarray(initial_state_vector, dtype=float).copy()
    current_phase_logit = float(initial_phase_fraction_logit)
    if not np.isfinite(current_activity) or current_activity <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    if current_state.ndim != 1 or not np.all(np.isfinite(current_state)):
        raise ValueError("initial_state_vector must be a finite one-dimensional array")
    if not np.isfinite(current_phase_logit):
        raise ValueError("initial_phase_fraction_logit must be finite")
    interval = int(interval_index)
    if interval < 0 or interval >= len(tangent.intervals):
        raise ValueError("interval index is out of range")
    tangent_interval = tangent.intervals[interval]
    log_activity_lower = min(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity_upper = max(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    update_cache = {}

    def evaluate_unknown(
        unknown_vector: np.ndarray,
    ) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
        unknown = np.asarray(unknown_vector, dtype=float)
        if unknown.shape != (current_state.size + 2,):
            raise ValueError("unknown_vector has the wrong size")
        log_activity = float(unknown[0])
        key = log_activity
        if key not in update_cache:
            update_cache[key] = _chapter5_target_activity_update_and_isotropic_diagnostic(
                tangent,
                target_activity=float(np.exp(log_activity)),
                interval_index=interval,
                grid=grid,
                beta=beta,
                stacking_energy=stacking_energy,
                lmax=lmax,
                degrees=degrees,
                azimuth_points=azimuth_points,
                correction_tolerance=correction_tolerance,
                correction_max_iterations=correction_max_iterations,
            )
        update, isotropic_diagnostic = update_cache[key]
        return diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=unknown[1:-1],
            phase_fraction_logit=float(unknown[-1]),
            parent_number_fractions=parent,
            azimuth_points=azimuth_points,
        )

    steps = []
    fixed_history = []
    reference_coupled_scale = np.nan
    reference_lever_scale = np.nan
    reference_phase_scale = np.nan
    current_fixed_merit = np.inf
    line_search_outcome = ""
    damped_candidate_count = 0
    best_damped_candidate_damping = np.nan
    best_damped_candidate_fixed_scale_residual = np.inf
    best_damped_candidate_lever_rule_residual = np.nan
    best_damped_candidate_coupled_residual = np.nan

    def fixed_merit(
        residual: Chapter5LandauSeededActivityAugmentedBinodalResidualVector,
    ) -> float:
        phase_anchor_residual = weight * (
            float(residual.phase_fraction_logit) - anchor_logit
        )
        return float(
            max(
                residual.max_abs_coupled_residual / reference_coupled_scale,
                residual.max_abs_lever_rule_residual / reference_lever_scale,
                abs(phase_anchor_residual) / reference_phase_scale,
            )
        )

    for _ in range(iteration_limit):
        step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
            tangent,
            parent_number_fractions=parent,
            initial_target_activity=current_activity,
            interval_index=interval_index,
            initial_state_vector=current_state,
            initial_phase_fraction_logit=current_phase_logit,
            phase_fraction_anchor=phase_fraction_anchor,
            phase_anchor_weight=phase_anchor_weight,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            activity_finite_difference_step=activity_finite_difference_step,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
            residual_scale_floor=residual_scale_floor,
        )
        if not steps:
            reference_coupled_scale = step.coupled_scale
            reference_lever_scale = step.lever_rule_scale
            reference_phase_scale = step.phase_anchor_scale
            current_fixed_merit = fixed_merit(step.initial)
            fixed_history.append(current_fixed_merit)

        accepted_fixed_merit = fixed_merit(step.accepted)
        first_step_best_damped_merit = np.inf
        first_step_best_damped_damping = np.nan
        first_step_best_damped_residual = None
        if not steps:
            for damping in (
                1.0,
                0.5,
                0.25,
                0.125,
                0.0625,
                0.03125,
                0.015625,
                0.0078125,
                0.00390625,
                0.001953125,
                0.0009765625,
                0.00048828125,
                0.000244140625,
                0.0001220703125,
                0.00006103515625,
                0.000030517578125,
                0.0000152587890625,
            ):
                candidate_unknown = (
                    step.initial_unknown_vector + float(damping) * step.step_vector
                )
                candidate_log_activity = float(candidate_unknown[0])
                if not log_activity_lower <= candidate_log_activity <= log_activity_upper:
                    continue
                try:
                    candidate = evaluate_unknown(candidate_unknown)
                except (FloatingPointError, OverflowError, ValueError):
                    continue
                candidate_merit = fixed_merit(candidate)
                damped_candidate_count += 1
                if candidate_merit < first_step_best_damped_merit:
                    first_step_best_damped_merit = candidate_merit
                    first_step_best_damped_damping = float(damping)
                    first_step_best_damped_residual = candidate
            best_damped_candidate_damping = first_step_best_damped_damping
            best_damped_candidate_fixed_scale_residual = first_step_best_damped_merit
            if first_step_best_damped_residual is not None:
                best_damped_candidate_lever_rule_residual = (
                    first_step_best_damped_residual.max_abs_lever_rule_residual
                )
                best_damped_candidate_coupled_residual = (
                    first_step_best_damped_residual.max_abs_coupled_residual
                )
            if first_step_best_damped_merit < accepted_fixed_merit:
                line_search_outcome = "damped_candidate_beats_zero_damping_anchor"
            else:
                line_search_outcome = (
                    "zero_damping_anchor_preferred_to_damped_candidates"
                )
        if accepted_fixed_merit > current_fixed_merit:
            break

        steps.append(step)
        fixed_history.append(accepted_fixed_merit)
        current_activity = step.accepted_target_activity
        current_state = step.accepted.state_vector.copy()
        current_phase_logit = float(step.accepted.phase_fraction_logit)
        current_fixed_merit = accepted_fixed_merit
        if accepted_fixed_merit <= root_tol:
            break
        if not step.step_accepted:
            break
        if step.accepted_damping == 0.0:
            break
        unknown_change = float(
            np.max(np.abs(step.accepted_unknown_vector - step.initial_unknown_vector))
        )
        if unknown_change <= 1e-12:
            break

    if not steps:
        raise RuntimeError("fixed-scale combined root produced no accepted steps")

    step_tuple = tuple(steps)
    first = step_tuple[0]
    last = step_tuple[-1]
    fixed_scale_history = np.asarray(fixed_history, dtype=float)
    raw_history = np.asarray(
        [first.initial_max_abs_residual]
        + [step.accepted_max_abs_residual for step in step_tuple],
        dtype=float,
    )
    lever_history = np.asarray(
        [first.initial_lever_rule_residual]
        + [step.accepted_lever_rule_residual for step in step_tuple],
        dtype=float,
    )
    coupled_history = np.asarray(
        [first.initial_coupled_residual]
        + [step.accepted_coupled_residual for step in step_tuple],
        dtype=float,
    )
    phase_history = np.asarray(
        [first.initial_phase_fraction]
        + [step.accepted_phase_fraction for step in step_tuple],
        dtype=float,
    )
    activity_history = np.asarray(
        [first.initial_target_activity]
        + [step.accepted_target_activity for step in step_tuple],
        dtype=float,
    )
    damping_history = np.asarray(
        [step.accepted_damping for step in step_tuple],
        dtype=float,
    )
    accepted_history = np.asarray(
        [step.step_accepted for step in step_tuple],
        dtype=bool,
    )

    return Chapter5LandauSeededIteratedCombinedActivityPhaseStateRoot(
        source=tangent,
        root_kind="fixed_scale_phase_anchored_combined_activity_phase_state_root",
        parent_number_fractions=parent.copy(),
        interval_index=int(interval_index),
        steps=step_tuple,
        iteration_count=len(step_tuple),
        converged=float(fixed_scale_history[-1]) <= root_tol,
        initial_target_activity=first.initial_target_activity,
        final_target_activity=last.accepted_target_activity,
        initial_phase_fraction=first.initial_phase_fraction,
        final_phase_fraction=last.accepted_phase_fraction,
        initial_scaled_max_abs_residual=float(fixed_scale_history[0]),
        final_scaled_max_abs_residual=float(fixed_scale_history[-1]),
        initial_max_abs_residual=first.initial_max_abs_residual,
        final_max_abs_residual=last.accepted_max_abs_residual,
        initial_lever_rule_residual=first.initial_lever_rule_residual,
        final_lever_rule_residual=last.accepted_lever_rule_residual,
        initial_coupled_residual=first.initial_coupled_residual,
        final_coupled_residual=last.accepted_coupled_residual,
        scaled_residual_history=fixed_scale_history.copy(),
        raw_residual_history=raw_history,
        lever_rule_residual_history=lever_history,
        coupled_residual_history=coupled_history,
        phase_fraction_history=phase_history,
        activity_history=activity_history,
        accepted_damping_history=damping_history,
        step_accepted_history=accepted_history,
        next_problem="add_fixed_scale_multiblock_line_search",
        interpretation=(
            "This diagnostic fixes the coupled, lever-rule, and phase-anchor "
            "scales from the first combined residual and stops after a "
            "zero-damping anchor step. It prevents a second iteration from "
            "appearing to improve solely because the block scales were reset "
            "around the already anchored state."
        ),
        reference_coupled_scale=float(reference_coupled_scale),
        reference_lever_rule_scale=float(reference_lever_scale),
        reference_phase_anchor_scale=float(reference_phase_scale),
        fixed_scale_residual_history=fixed_scale_history.copy(),
        line_search_outcome=line_search_outcome,
        damped_candidate_count=int(damped_candidate_count),
        best_damped_candidate_damping=float(best_damped_candidate_damping),
        best_damped_candidate_fixed_scale_residual=float(
            best_damped_candidate_fixed_scale_residual
        ),
        best_damped_candidate_lever_rule_residual=float(
            best_damped_candidate_lever_rule_residual
        ),
        best_damped_candidate_coupled_residual=float(
            best_damped_candidate_coupled_residual
        ),
    )


def diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    interval_index: int,
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    phase_fraction_anchor: float,
    phase_anchor_weight: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    activity_finite_difference_step: float = 1e-3,
    root_tolerance: float = 1e-6,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
    residual_scale_floor: float = 1e-12,
    restart_max_iterations: int = 1,
    activity_interval_relaxation: float = 0.0,
    activity_interval_relaxation_policy: str = "fixed",
    max_activity_interval_relaxation: float = 0.0,
) -> Chapter5LandauSeededIteratedCombinedActivityPhaseStateRoot:
    """Anchor the phase fraction, then restart the combined step from interior."""

    restart_max_iterations = int(restart_max_iterations)
    if restart_max_iterations < 1:
        raise ValueError("restart_max_iterations must be at least 1")
    activity_interval_relaxation = float(activity_interval_relaxation)
    if not np.isfinite(activity_interval_relaxation) or activity_interval_relaxation < 0.0:
        raise ValueError("activity_interval_relaxation must be finite and nonnegative")
    activity_interval_relaxation_policy = str(activity_interval_relaxation_policy)
    if activity_interval_relaxation_policy not in {"fixed", "nearest_boundary_gap"}:
        raise ValueError(
            "activity_interval_relaxation_policy must be 'fixed' or "
            "'nearest_boundary_gap'"
        )
    max_activity_interval_relaxation = float(max_activity_interval_relaxation)
    if (
        not np.isfinite(max_activity_interval_relaxation)
        or max_activity_interval_relaxation < 0.0
    ):
        raise ValueError("max_activity_interval_relaxation must be finite and nonnegative")

    anchor_root = diagnose_chapter5_landau_seeded_fixed_scale_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent_number_fractions,
        initial_target_activity=initial_target_activity,
        interval_index=interval_index,
        initial_state_vector=initial_state_vector,
        initial_phase_fraction_logit=initial_phase_fraction_logit,
        phase_fraction_anchor=phase_fraction_anchor,
        phase_anchor_weight=phase_anchor_weight,
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        degrees=degrees,
        azimuth_points=azimuth_points,
        finite_difference_step=finite_difference_step,
        activity_finite_difference_step=activity_finite_difference_step,
        max_iterations=1,
        root_tolerance=root_tolerance,
        correction_tolerance=correction_tolerance,
        correction_max_iterations=correction_max_iterations,
        residual_scale_floor=residual_scale_floor,
    )
    anchor_step = anchor_root.steps[-1]
    anchor = float(phase_fraction_anchor)
    anchor_logit = _logit(anchor)
    weight = float(phase_anchor_weight)
    interval = int(interval_index)
    tangent_interval = tangent.intervals[interval]
    log_activity_lower = min(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    log_activity_upper = max(
        float(tangent_interval.log_activity_start),
        float(tangent_interval.log_activity_end),
    )
    update_cache = {}

    def evaluate_restart_unknown(
        restart_step: Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep,
        unknown_vector: np.ndarray,
    ) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
        unknown = np.asarray(unknown_vector, dtype=float)
        if unknown.shape != restart_step.initial_unknown_vector.shape:
            raise ValueError("unknown_vector has the wrong size")
        log_activity = float(unknown[0])
        key = log_activity
        if key not in update_cache:
            update_cache[key] = _chapter5_target_activity_update_and_isotropic_diagnostic(
                tangent,
                target_activity=float(np.exp(log_activity)),
                interval_index=interval,
                grid=grid,
                beta=beta,
                stacking_energy=stacking_energy,
                lmax=lmax,
                degrees=degrees,
                azimuth_points=azimuth_points,
                correction_tolerance=correction_tolerance,
                correction_max_iterations=correction_max_iterations,
            )
        update, isotropic_diagnostic = update_cache[key]
        return diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=unknown[1:-1],
            phase_fraction_logit=float(unknown[-1]),
            parent_number_fractions=anchor_root.parent_number_fractions,
            azimuth_points=azimuth_points,
        )

    def restart_scaled_merit(
        restart_step: Chapter5LandauSeededCombinedActivityPhaseStateGaussNewtonStep,
        residual: Chapter5LandauSeededActivityAugmentedBinodalResidualVector,
    ) -> float:
        phase_anchor_residual = weight * (
            float(residual.phase_fraction_logit) - anchor_logit
        )
        return float(
            max(
                residual.max_abs_coupled_residual / restart_step.coupled_scale,
                residual.max_abs_lever_rule_residual / restart_step.lever_rule_scale,
                abs(phase_anchor_residual) / restart_step.phase_anchor_scale,
            )
        )

    restart_steps = []
    restart_zero_rejected_values = []
    restart_outcomes = []
    restart_positive_counts = []
    restart_best_dampings = []
    restart_best_scaled_values = []
    restart_best_lever_values = []
    restart_best_coupled_values = []
    restart_stall_sides = []
    restart_out_of_interval_counts = []
    restart_below_interval_counts = []
    restart_above_interval_counts = []
    restart_nearest_out_dampings = []
    restart_nearest_out_log_activities = []
    restart_nearest_out_boundary_gaps = []
    restart_relaxation_used_values = []
    restart_adjacent_interval_indices = []
    restart_candidate_in_adjacent_values = []
    restart_adjacent_reevaluated_values = []
    restart_adjacent_lever_values = []
    restart_adjacent_coupled_values = []
    restart_adjacent_delta_values = []
    restart_adjacent_corrected_values = []
    restart_adjacent_corrected_lever_values = []
    restart_adjacent_corrected_coupled_values = []
    restart_adjacent_corrected_damping_values = []
    restart_adjacent_seeded_values = []
    restart_adjacent_seeded_lever_values = []
    restart_adjacent_seeded_coupled_values = []
    restart_adjacent_seeded_damping_values = []
    restart_adjacent_seeded_promoted_values = []
    restart_adjacent_phase_optimized_values = []
    restart_adjacent_phase_optimized_fraction_values = []
    restart_adjacent_phase_optimized_lever_values = []
    restart_adjacent_phase_optimized_coupled_values = []
    restart_adjacent_activity_probe_values = []
    restart_adjacent_activity_probe_count_values = []
    restart_adjacent_activity_probe_best_activity_values = []
    restart_adjacent_activity_probe_best_lever_values = []
    restart_adjacent_activity_probe_best_coupled_values = []
    restart_adjacent_activity_probe_best_phase_fraction_values = []
    restart_adjacent_activity_scan_values = []
    restart_adjacent_activity_scan_count_values = []
    restart_adjacent_activity_scan_best_activity_values = []
    restart_adjacent_activity_scan_best_lever_values = []
    restart_adjacent_activity_scan_best_coupled_values = []
    restart_adjacent_activity_scan_best_phase_fraction_values = []
    restart_adjacent_parent_retarget_values = []
    restart_adjacent_parent_retarget_best_activity_values = []
    restart_adjacent_parent_retarget_phase_fraction_values = []
    restart_adjacent_parent_retarget_required_shift_values = []
    restart_adjacent_parent_retargeted_lever_values = []
    restart_adjacent_parent_retarget_coupled_values = []
    restart_adjacent_parent_homotopy_values = []
    restart_adjacent_parent_homotopy_count_values = []
    restart_adjacent_parent_homotopy_retarget_lever_values = []
    restart_adjacent_parent_homotopy_original_lever_values = []
    restart_adjacent_parent_homotopy_max_coupled_values = []
    restart_adjacent_parent_homotopy_continuation_values = []
    restart_adjacent_parent_homotopy_continuation_count_values = []
    restart_adjacent_parent_homotopy_continuation_max_parameter_values = []
    restart_adjacent_parent_homotopy_continuation_original_lever_values = []
    restart_adjacent_parent_homotopy_continuation_original_coupled_values = []
    restart_adjacent_parent_homotopy_reuse_values = []
    restart_adjacent_parent_homotopy_reuse_count_values = []
    restart_adjacent_parent_homotopy_reuse_max_parameter_values = []
    restart_adjacent_parent_homotopy_reuse_original_lever_values = []
    restart_adjacent_parent_homotopy_reuse_original_coupled_values = []
    restart_adjacent_parent_homotopy_sensitivity_values = []
    restart_adjacent_parent_homotopy_parent_derivative_norm_values = []
    restart_adjacent_parent_homotopy_lever_jacobian_rank_values = []
    restart_adjacent_parent_homotopy_lever_jacobian_column_norm_values = []
    restart_adjacent_parent_homotopy_projected_residual_values = []
    staged_values = [
        anchor_root.initial_scaled_max_abs_residual,
        anchor_root.final_scaled_max_abs_residual,
    ]
    raw_values = [
        anchor_root.initial_max_abs_residual,
        anchor_root.final_max_abs_residual,
    ]
    lever_values = [
        anchor_root.initial_lever_rule_residual,
        anchor_root.final_lever_rule_residual,
    ]
    coupled_values = [
        anchor_root.initial_coupled_residual,
        anchor_root.final_coupled_residual,
    ]
    phase_values = [
        anchor_root.initial_phase_fraction,
        anchor_root.final_phase_fraction,
    ]
    activity_values = [
        anchor_root.initial_target_activity,
        anchor_root.final_target_activity,
    ]
    damping_values = [anchor_step.accepted_damping]
    accepted_values = [anchor_step.step_accepted]
    first_restart_step = None
    current_target_activity = anchor_root.final_target_activity
    current_state_vector = anchor_step.accepted.state_vector.copy()
    current_phase_fraction_logit = float(anchor_step.accepted.phase_fraction_logit)
    last_accepted_restart_step = None

    for _restart_index in range(restart_max_iterations):
        restart_step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
            tangent,
            parent_number_fractions=anchor_root.parent_number_fractions,
            initial_target_activity=current_target_activity,
            interval_index=interval_index,
            initial_state_vector=current_state_vector,
            initial_phase_fraction_logit=current_phase_fraction_logit,
            phase_fraction_anchor=phase_fraction_anchor,
            phase_anchor_weight=phase_anchor_weight,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            activity_finite_difference_step=activity_finite_difference_step,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
            residual_scale_floor=residual_scale_floor,
        )
        if first_restart_step is None:
            first_restart_step = restart_step

        restart_positive_count = 0
        restart_best_damping = np.nan
        restart_best_scaled = np.inf
        restart_best_lever = np.nan
        restart_best_coupled = np.nan
        restart_best_residual = None
        restart_best_unknown = None
        restart_best_relaxation_used = 0.0
        restart_out_of_interval_count = 0
        restart_below_interval_count = 0
        restart_above_interval_count = 0
        restart_nearest_out_damping = np.nan
        restart_nearest_out_log_activity = np.nan
        restart_nearest_out_boundary_gap = np.inf
        restart_relaxation_used = 0.0
        for damping in (
            1.0,
            0.5,
            0.25,
            0.125,
            0.0625,
            0.03125,
            0.015625,
            0.0078125,
            0.00390625,
            0.001953125,
            0.0009765625,
            0.00048828125,
            0.000244140625,
            0.0001220703125,
            0.00006103515625,
            0.000030517578125,
            0.0000152587890625,
        ):
            candidate_unknown = (
                restart_step.initial_unknown_vector
                + float(damping) * restart_step.step_vector
            )
            candidate_log_activity = float(candidate_unknown[0])
            candidate_below_gap = 0.0
            candidate_above_gap = 0.0
            if candidate_log_activity < log_activity_lower:
                restart_out_of_interval_count += 1
                restart_below_interval_count += 1
                boundary_gap = log_activity_lower - candidate_log_activity
                candidate_below_gap = float(boundary_gap)
                if boundary_gap < restart_nearest_out_boundary_gap:
                    restart_nearest_out_damping = float(damping)
                    restart_nearest_out_log_activity = candidate_log_activity
                    restart_nearest_out_boundary_gap = float(boundary_gap)
                relaxation_limit = (
                    activity_interval_relaxation
                    if activity_interval_relaxation_policy == "fixed"
                    else max_activity_interval_relaxation
                )
                if boundary_gap > relaxation_limit:
                    continue
            if candidate_log_activity > log_activity_upper:
                restart_out_of_interval_count += 1
                restart_above_interval_count += 1
                boundary_gap = candidate_log_activity - log_activity_upper
                candidate_above_gap = float(boundary_gap)
                if boundary_gap < restart_nearest_out_boundary_gap:
                    restart_nearest_out_damping = float(damping)
                    restart_nearest_out_log_activity = candidate_log_activity
                    restart_nearest_out_boundary_gap = float(boundary_gap)
                relaxation_limit = (
                    activity_interval_relaxation
                    if activity_interval_relaxation_policy == "fixed"
                    else max_activity_interval_relaxation
                )
                if boundary_gap > relaxation_limit:
                    continue
            relaxation_limit = (
                activity_interval_relaxation
                if activity_interval_relaxation_policy == "fixed"
                else max_activity_interval_relaxation
            )
            if (
                candidate_below_gap > relaxation_limit
                or candidate_above_gap > relaxation_limit
            ):
                continue
            restart_relaxation_used = max(
                restart_relaxation_used,
                candidate_below_gap,
                candidate_above_gap,
            )
            try:
                candidate = evaluate_restart_unknown(restart_step, candidate_unknown)
            except (FloatingPointError, OverflowError, ValueError):
                continue
            candidate_scaled = restart_scaled_merit(restart_step, candidate)
            restart_positive_count += 1
            if candidate_scaled < restart_best_scaled:
                restart_best_damping = float(damping)
                restart_best_scaled = candidate_scaled
                restart_best_lever = candidate.max_abs_lever_rule_residual
                restart_best_coupled = candidate.max_abs_coupled_residual
                restart_best_residual = candidate
                restart_best_unknown = candidate_unknown.copy()
                restart_best_relaxation_used = float(
                    max(candidate_below_gap, candidate_above_gap)
                )
        restart_zero_damping_rejected = True
        if restart_positive_count == 0:
            restart_outcome = "no_positive_restart_candidate_in_interval"
        elif (
            restart_best_lever <= restart_step.initial_lever_rule_residual
            and restart_best_coupled <= restart_step.initial_coupled_residual
        ):
            restart_outcome = "positive_candidate_satisfies_physical_nonworsening"
        else:
            restart_outcome = "positive_candidate_rejected_by_physical_nonworsening"
        if restart_below_interval_count > 0 and restart_above_interval_count > 0:
            restart_stall_side = "straddles_activity_interval"
        elif restart_below_interval_count > 0:
            restart_stall_side = "below_activity_interval"
        elif restart_above_interval_count > 0:
            restart_stall_side = "above_activity_interval"
        else:
            restart_stall_side = "inside_activity_interval"
        accepted_restart_step = restart_step
        if (
            restart_outcome == "positive_candidate_satisfies_physical_nonworsening"
            and restart_best_residual is not None
            and restart_best_unknown is not None
        ):
            accepted_restart_step = replace(
                restart_step,
                accepted=restart_best_residual,
                accepted_unknown_vector=restart_best_unknown.copy(),
                accepted_damping=float(restart_best_damping),
                step_accepted=True,
                accepted_target_activity=float(np.exp(float(restart_best_unknown[0]))),
                accepted_phase_fraction=restart_best_residual.phase_fraction,
                accepted_max_abs_residual=restart_best_residual.max_abs_residual,
                accepted_lever_rule_residual=(
                    restart_best_residual.max_abs_lever_rule_residual
                ),
                accepted_coupled_residual=restart_best_residual.max_abs_coupled_residual,
                accepted_scaled_max_abs_residual=float(restart_best_scaled),
            )
        else:
            accepted_restart_step = replace(
                restart_step,
                accepted=restart_step.initial,
                accepted_unknown_vector=restart_step.initial_unknown_vector.copy(),
                accepted_damping=0.0,
                step_accepted=False,
                accepted_target_activity=restart_step.initial_target_activity,
                accepted_phase_fraction=restart_step.initial_phase_fraction,
                accepted_max_abs_residual=restart_step.initial_max_abs_residual,
                accepted_lever_rule_residual=restart_step.initial_lever_rule_residual,
                accepted_coupled_residual=restart_step.initial_coupled_residual,
                accepted_scaled_max_abs_residual=restart_step.initial_scaled_max_abs_residual,
            )

        restart_zero_rejected_values.append(restart_zero_damping_rejected)
        restart_outcomes.append(restart_outcome)
        restart_positive_counts.append(int(restart_positive_count))
        restart_best_dampings.append(float(restart_best_damping))
        restart_best_scaled_values.append(float(restart_best_scaled))
        restart_best_lever_values.append(float(restart_best_lever))
        restart_best_coupled_values.append(float(restart_best_coupled))
        restart_stall_sides.append(restart_stall_side)
        restart_out_of_interval_counts.append(int(restart_out_of_interval_count))
        restart_below_interval_counts.append(int(restart_below_interval_count))
        restart_above_interval_counts.append(int(restart_above_interval_count))
        restart_nearest_out_dampings.append(float(restart_nearest_out_damping))
        restart_nearest_out_log_activities.append(float(restart_nearest_out_log_activity))
        restart_nearest_out_boundary_gaps.append(
            float(restart_nearest_out_boundary_gap)
        )
        restart_relaxation_used_values.append(float(restart_best_relaxation_used))
        adjacent_interval_index = -1
        candidate_in_adjacent_interval = False
        adjacent_interval_reevaluated = False
        adjacent_interval_lever = np.nan
        adjacent_interval_coupled = np.nan
        adjacent_interval_delta = np.nan
        adjacent_interval_corrected = False
        adjacent_interval_corrected_lever = np.nan
        adjacent_interval_corrected_coupled = np.nan
        adjacent_interval_corrected_damping = np.nan
        adjacent_interval_seeded = False
        adjacent_interval_seeded_lever = np.nan
        adjacent_interval_seeded_coupled = np.nan
        adjacent_interval_seeded_damping = np.nan
        adjacent_interval_seeded_promoted = False
        adjacent_interval_phase_optimized = False
        adjacent_interval_phase_optimized_fraction = np.nan
        adjacent_interval_phase_optimized_lever = np.nan
        adjacent_interval_phase_optimized_coupled = np.nan
        adjacent_interval_activity_probe = False
        adjacent_interval_activity_probe_count = 0
        adjacent_interval_activity_probe_best_activity = np.nan
        adjacent_interval_activity_probe_best_lever = np.nan
        adjacent_interval_activity_probe_best_coupled = np.nan
        adjacent_interval_activity_probe_best_phase_fraction = np.nan
        adjacent_interval_activity_scan = False
        adjacent_interval_activity_scan_count = 0
        adjacent_interval_activity_scan_best_activity = np.nan
        adjacent_interval_activity_scan_best_lever = np.nan
        adjacent_interval_activity_scan_best_coupled = np.nan
        adjacent_interval_activity_scan_best_phase_fraction = np.nan
        adjacent_interval_parent_retarget = False
        adjacent_interval_parent_retarget_best_activity = np.nan
        adjacent_interval_parent_retarget_phase_fraction = np.nan
        adjacent_interval_parent_retarget_required_shift = np.nan
        adjacent_interval_parent_retargeted_lever = np.nan
        adjacent_interval_parent_retarget_coupled = np.nan
        adjacent_interval_parent_homotopy = False
        adjacent_interval_parent_homotopy_count = 0
        adjacent_interval_parent_homotopy_retarget_lever = np.nan
        adjacent_interval_parent_homotopy_original_lever = np.nan
        adjacent_interval_parent_homotopy_max_coupled = np.nan
        adjacent_interval_parent_homotopy_continuation = False
        adjacent_interval_parent_homotopy_continuation_count = 0
        adjacent_interval_parent_homotopy_continuation_max_parameter = np.nan
        adjacent_interval_parent_homotopy_continuation_original_lever = np.nan
        adjacent_interval_parent_homotopy_continuation_original_coupled = np.nan
        adjacent_interval_parent_homotopy_reuse = False
        adjacent_interval_parent_homotopy_reuse_count = 0
        adjacent_interval_parent_homotopy_reuse_max_parameter = np.nan
        adjacent_interval_parent_homotopy_reuse_original_lever = np.nan
        adjacent_interval_parent_homotopy_reuse_original_coupled = np.nan
        adjacent_interval_parent_homotopy_sensitivity = False
        adjacent_interval_parent_homotopy_parent_derivative_norm = np.nan
        adjacent_interval_parent_homotopy_lever_jacobian_rank = 0
        adjacent_interval_parent_homotopy_lever_jacobian_column_norm = np.nan
        adjacent_interval_parent_homotopy_projected_residual = np.nan
        if (
            restart_outcome == "positive_candidate_satisfies_physical_nonworsening"
            and restart_best_unknown is not None
            and restart_best_relaxation_used > 0.0
        ):
            accepted_log_activity = float(restart_best_unknown[0])
            for candidate_interval_index, candidate_interval in enumerate(
                tangent.intervals
            ):
                if candidate_interval_index == interval:
                    continue
                candidate_lower = min(
                    float(candidate_interval.log_activity_start),
                    float(candidate_interval.log_activity_end),
                )
                candidate_upper = max(
                    float(candidate_interval.log_activity_start),
                    float(candidate_interval.log_activity_end),
                )
                if candidate_lower <= accepted_log_activity <= candidate_upper:
                    adjacent_interval_index = int(candidate_interval_index)
                    candidate_in_adjacent_interval = bool(
                        abs(candidate_interval_index - interval) == 1
                    )
                    break
            if candidate_in_adjacent_interval:
                adjacent_key = (adjacent_interval_index, accepted_log_activity)
                if adjacent_key not in update_cache:
                    update_cache[adjacent_key] = (
                        _chapter5_target_activity_update_and_isotropic_diagnostic(
                            tangent,
                            target_activity=float(np.exp(accepted_log_activity)),
                            interval_index=adjacent_interval_index,
                            grid=grid,
                            beta=beta,
                            stacking_energy=stacking_energy,
                            lmax=lmax,
                            degrees=degrees,
                            azimuth_points=azimuth_points,
                            correction_tolerance=correction_tolerance,
                            correction_max_iterations=correction_max_iterations,
                        )
                    )
                adjacent_update, adjacent_isotropic = update_cache[adjacent_key]
                adjacent_residual = diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
                    adjacent_update,
                    isotropic_diagnostic=adjacent_isotropic,
                    grid=grid,
                    beta=beta,
                    lmax=lmax,
                    degrees=degrees,
                    state_vector=restart_best_unknown[1:-1],
                    phase_fraction_logit=float(restart_best_unknown[-1]),
                    parent_number_fractions=anchor_root.parent_number_fractions,
                    azimuth_points=azimuth_points,
                )
                adjacent_interval_reevaluated = True
                adjacent_interval_lever = (
                    adjacent_residual.max_abs_lever_rule_residual
                )
                adjacent_interval_coupled = adjacent_residual.max_abs_coupled_residual
                adjacent_interval_delta = float(
                    max(
                        abs(adjacent_interval_lever - restart_best_lever),
                        abs(adjacent_interval_coupled - restart_best_coupled),
                    )
                )
                try:
                    adjacent_step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
                        tangent,
                        parent_number_fractions=anchor_root.parent_number_fractions,
                        initial_target_activity=float(np.exp(accepted_log_activity)),
                        interval_index=adjacent_interval_index,
                        initial_state_vector=restart_best_unknown[1:-1],
                        initial_phase_fraction_logit=float(restart_best_unknown[-1]),
                        phase_fraction_anchor=phase_fraction_anchor,
                        phase_anchor_weight=phase_anchor_weight,
                        grid=grid,
                        beta=beta,
                        stacking_energy=stacking_energy,
                        lmax=lmax,
                        degrees=degrees,
                        azimuth_points=azimuth_points,
                        finite_difference_step=finite_difference_step,
                        activity_finite_difference_step=activity_finite_difference_step,
                        correction_tolerance=correction_tolerance,
                        correction_max_iterations=correction_max_iterations,
                        residual_scale_floor=residual_scale_floor,
                    )
                    adjacent_interval_corrected = True
                    adjacent_interval_corrected_lever = (
                        adjacent_step.accepted_lever_rule_residual
                    )
                    adjacent_interval_corrected_coupled = (
                        adjacent_step.accepted_coupled_residual
                    )
                    adjacent_interval_corrected_damping = adjacent_step.accepted_damping
                except (FloatingPointError, OverflowError, ValueError):
                    adjacent_interval_corrected = False
                try:
                    adjacent_seed = diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation(
                        tangent,
                        grid=grid,
                        beta=beta,
                        stacking_energy=stacking_energy,
                        lmax=lmax,
                        degrees=degrees,
                        target_activities=(float(np.exp(accepted_log_activity)),),
                        interval_indices=(adjacent_interval_index,),
                        azimuth_points=azimuth_points,
                        finite_difference_step=finite_difference_step,
                        max_iterations=restart_max_iterations,
                        correction_tolerance=correction_tolerance,
                        correction_max_iterations=correction_max_iterations,
                    )
                    adjacent_seed_point = adjacent_seed.points[0]
                    adjacent_seed_step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
                        tangent,
                        parent_number_fractions=anchor_root.parent_number_fractions,
                        initial_target_activity=float(np.exp(accepted_log_activity)),
                        interval_index=adjacent_interval_index,
                        initial_state_vector=adjacent_seed_point.iteration.final_state_vector,
                        initial_phase_fraction_logit=anchor_logit,
                        phase_fraction_anchor=phase_fraction_anchor,
                        phase_anchor_weight=phase_anchor_weight,
                        grid=grid,
                        beta=beta,
                        stacking_energy=stacking_energy,
                        lmax=lmax,
                        degrees=degrees,
                        azimuth_points=azimuth_points,
                        finite_difference_step=finite_difference_step,
                        activity_finite_difference_step=activity_finite_difference_step,
                        correction_tolerance=correction_tolerance,
                        correction_max_iterations=correction_max_iterations,
                        residual_scale_floor=residual_scale_floor,
                    )
                    adjacent_interval_seeded = True
                    adjacent_interval_seeded_lever = (
                        adjacent_seed_step.accepted_lever_rule_residual
                    )
                    adjacent_interval_seeded_coupled = (
                        adjacent_seed_step.accepted_coupled_residual
                    )
                    adjacent_interval_seeded_damping = adjacent_seed_step.accepted_damping
                    adjacent_promoted_step = adjacent_seed_step
                    adjacent_promoted_lever = adjacent_interval_seeded_lever
                    adjacent_promoted_coupled = adjacent_interval_seeded_coupled
                    activity_probe_records = []
                    try:
                        seed_residual = adjacent_seed_step.accepted
                        seed_state = seed_residual.state_vector
                        length_count = seed_residual.update.updated_cloud.lengths.size
                        seed_cloud = np.exp(seed_state[:length_count])
                        seed_shadow = np.exp(seed_state[length_count : 2 * length_count])
                        (
                            phase_optimized_fraction,
                            _phase_optimized_parent,
                            _phase_optimized_lever,
                            _phase_optimized_max_lever,
                            phase_optimized_identifiability,
                        ) = _chapter5_normalized_lever_rule_diagnostic(
                            anchor_root.parent_number_fractions,
                            seed_cloud,
                            seed_shadow,
                        )
                        if np.isfinite(phase_optimized_fraction):
                            phase_fraction_floor = 1e-12
                            phase_optimized_fraction = min(
                                1.0 - phase_fraction_floor,
                                max(
                                    phase_fraction_floor,
                                    float(phase_optimized_fraction),
                                ),
                            )
                            parent_fraction = (
                                anchor_root.parent_number_fractions
                                / float(np.sum(anchor_root.parent_number_fractions))
                            )
                            seed_cloud_fraction = seed_cloud / float(np.sum(seed_cloud))
                            seed_shadow_fraction = seed_shadow / float(
                                np.sum(seed_shadow)
                            )
                            phase_optimized_parent = (
                                (1.0 - phase_optimized_fraction)
                                * seed_cloud_fraction
                                + phase_optimized_fraction * seed_shadow_fraction
                            )
                            phase_optimized_lever = (
                                phase_optimized_parent - parent_fraction
                            )
                            phase_optimized_max_lever = float(
                                np.max(np.abs(phase_optimized_lever))
                            )
                            phase_optimized_logit = _logit(
                                phase_optimized_fraction
                            )
                            phase_optimized_vector = np.concatenate(
                                (
                                    seed_residual.coupled_residual_vector,
                                    phase_optimized_lever,
                                )
                            )
                            phase_optimized_residual = replace(
                                seed_residual,
                                phase_fraction_logit=phase_optimized_logit,
                                phase_fraction=float(phase_optimized_fraction),
                                lever_rule_residuals=phase_optimized_lever.copy(),
                                residual_vector=phase_optimized_vector.copy(),
                                reconstructed_parent_fractions=(
                                    phase_optimized_parent.copy()
                                ),
                                phase_fraction_identifiability=float(
                                    phase_optimized_identifiability
                                ),
                                max_abs_lever_rule_residual=float(
                                    phase_optimized_max_lever
                                ),
                                max_abs_residual=float(
                                    np.max(np.abs(phase_optimized_vector))
                                ),
                            )
                            phase_optimized_unknown = (
                                adjacent_seed_step.accepted_unknown_vector.copy()
                            )
                            phase_optimized_unknown[-1] = phase_optimized_logit
                            phase_anchor_residual = weight * (
                                phase_optimized_logit - anchor_logit
                            )
                            phase_optimized_scaled = float(
                                max(
                                    phase_optimized_residual.max_abs_coupled_residual
                                    / adjacent_seed_step.coupled_scale,
                                    phase_optimized_residual.max_abs_lever_rule_residual
                                    / adjacent_seed_step.lever_rule_scale,
                                    abs(phase_anchor_residual)
                                    / adjacent_seed_step.phase_anchor_scale,
                                )
                            )
                            adjacent_interval_phase_optimized = True
                            adjacent_interval_phase_optimized_fraction = float(
                                phase_optimized_fraction
                            )
                            adjacent_interval_phase_optimized_lever = float(
                                phase_optimized_residual.max_abs_lever_rule_residual
                            )
                            adjacent_interval_phase_optimized_coupled = float(
                                phase_optimized_residual.max_abs_coupled_residual
                            )
                            activity_probe_records.append(
                                (
                                    float(np.exp(accepted_log_activity)),
                                    adjacent_interval_phase_optimized_fraction,
                                    adjacent_interval_phase_optimized_lever,
                                    adjacent_interval_phase_optimized_coupled,
                                )
                            )
                            if (
                                adjacent_interval_phase_optimized_lever
                                <= adjacent_promoted_lever
                                and adjacent_interval_phase_optimized_coupled
                                <= adjacent_promoted_coupled
                            ):
                                adjacent_promoted_step = replace(
                                    adjacent_seed_step,
                                    accepted=phase_optimized_residual,
                                    accepted_unknown_vector=phase_optimized_unknown,
                                    accepted_phase_fraction=(
                                        phase_optimized_residual.phase_fraction
                                    ),
                                    accepted_max_abs_residual=(
                                        phase_optimized_residual.max_abs_residual
                                    ),
                                    accepted_lever_rule_residual=(
                                        phase_optimized_residual
                                        .max_abs_lever_rule_residual
                                    ),
                                    accepted_coupled_residual=(
                                        phase_optimized_residual
                                        .max_abs_coupled_residual
                                    ),
                                    accepted_scaled_max_abs_residual=(
                                        phase_optimized_scaled
                                    ),
                                    step_accepted=True,
                                )
                                adjacent_promoted_lever = (
                                    adjacent_interval_phase_optimized_lever
                                )
                                adjacent_promoted_coupled = (
                                    adjacent_interval_phase_optimized_coupled
                                )
                    except (FloatingPointError, OverflowError, ValueError):
                        adjacent_interval_phase_optimized = False
                    try:
                        adjacent_interval = tangent.intervals[adjacent_interval_index]
                        probe_lower = min(
                            float(adjacent_interval.log_activity_start),
                            float(adjacent_interval.log_activity_end),
                        )
                        probe_upper = max(
                            float(adjacent_interval.log_activity_start),
                            float(adjacent_interval.log_activity_end),
                        )
                        probe_span = probe_upper - probe_lower
                        probe_step = min(0.002, 0.25 * probe_span)
                        probe_logs = [
                            max(probe_lower, accepted_log_activity - probe_step),
                            accepted_log_activity,
                            min(probe_upper, accepted_log_activity + probe_step),
                        ]
                        unique_probe_logs = []
                        for probe_log in probe_logs:
                            if not any(
                                abs(probe_log - existing) <= 1e-12
                                for existing in unique_probe_logs
                            ):
                                unique_probe_logs.append(float(probe_log))
                        adjacent_interval_activity_probe_count = len(
                            unique_probe_logs
                        )
                        for probe_log in unique_probe_logs:
                            if abs(probe_log - accepted_log_activity) <= 1e-12:
                                continue
                            try:
                                probe_seed = diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation(
                                    tangent,
                                    grid=grid,
                                    beta=beta,
                                    stacking_energy=stacking_energy,
                                    lmax=lmax,
                                    degrees=degrees,
                                    target_activities=(float(np.exp(probe_log)),),
                                    interval_indices=(adjacent_interval_index,),
                                    azimuth_points=azimuth_points,
                                    finite_difference_step=finite_difference_step,
                                    max_iterations=restart_max_iterations,
                                    correction_tolerance=correction_tolerance,
                                    correction_max_iterations=correction_max_iterations,
                                )
                                probe_point = probe_seed.points[0]
                                probe_step_result = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
                                    tangent,
                                    parent_number_fractions=anchor_root.parent_number_fractions,
                                    initial_target_activity=float(np.exp(probe_log)),
                                    interval_index=adjacent_interval_index,
                                    initial_state_vector=probe_point.iteration.final_state_vector,
                                    initial_phase_fraction_logit=anchor_logit,
                                    phase_fraction_anchor=phase_fraction_anchor,
                                    phase_anchor_weight=phase_anchor_weight,
                                    grid=grid,
                                    beta=beta,
                                    stacking_energy=stacking_energy,
                                    lmax=lmax,
                                    degrees=degrees,
                                    azimuth_points=azimuth_points,
                                    finite_difference_step=finite_difference_step,
                                    activity_finite_difference_step=activity_finite_difference_step,
                                    correction_tolerance=correction_tolerance,
                                    correction_max_iterations=correction_max_iterations,
                                    residual_scale_floor=residual_scale_floor,
                                )
                                probe_residual = probe_step_result.accepted
                                probe_state = probe_residual.state_vector
                                probe_length_count = (
                                    probe_residual.update.updated_cloud.lengths.size
                                )
                                probe_cloud = np.exp(probe_state[:probe_length_count])
                                probe_shadow = np.exp(
                                    probe_state[
                                        probe_length_count : 2 * probe_length_count
                                    ]
                                )
                                (
                                    probe_fraction,
                                    _probe_parent,
                                    _probe_lever,
                                    _probe_max_lever,
                                    _probe_identifiability,
                                ) = _chapter5_normalized_lever_rule_diagnostic(
                                    anchor_root.parent_number_fractions,
                                    probe_cloud,
                                    probe_shadow,
                                )
                                if not np.isfinite(probe_fraction):
                                    continue
                                probe_fraction = min(
                                    1.0 - 1e-12,
                                    max(1e-12, float(probe_fraction)),
                                )
                                parent_fraction = (
                                    anchor_root.parent_number_fractions
                                    / float(
                                        np.sum(anchor_root.parent_number_fractions)
                                    )
                                )
                                probe_cloud_fraction = probe_cloud / float(
                                    np.sum(probe_cloud)
                                )
                                probe_shadow_fraction = probe_shadow / float(
                                    np.sum(probe_shadow)
                                )
                                probe_reconstructed = (
                                    (1.0 - probe_fraction) * probe_cloud_fraction
                                    + probe_fraction * probe_shadow_fraction
                                )
                                probe_lever = probe_reconstructed - parent_fraction
                                activity_probe_records.append(
                                    (
                                        float(np.exp(probe_log)),
                                        float(probe_fraction),
                                        float(np.max(np.abs(probe_lever))),
                                        float(
                                            probe_residual.max_abs_coupled_residual
                                        ),
                                    )
                                )
                            except (FloatingPointError, OverflowError, ValueError):
                                continue
                        if activity_probe_records:
                            best_probe = min(
                                activity_probe_records,
                                key=lambda item: (item[2], item[3]),
                            )
                            adjacent_interval_activity_probe = True
                            adjacent_interval_activity_probe_best_activity = (
                                best_probe[0]
                            )
                            adjacent_interval_activity_probe_best_phase_fraction = (
                                best_probe[1]
                            )
                            adjacent_interval_activity_probe_best_lever = best_probe[2]
                            adjacent_interval_activity_probe_best_coupled = (
                                best_probe[3]
                            )
                    except (FloatingPointError, OverflowError, ValueError):
                        adjacent_interval_activity_probe = False
                    try:
                        scan_interval = tangent.intervals[adjacent_interval_index]
                        scan_lower = min(
                            float(scan_interval.log_activity_start),
                            float(scan_interval.log_activity_end),
                        )
                        scan_upper = max(
                            float(scan_interval.log_activity_start),
                            float(scan_interval.log_activity_end),
                        )
                        scan_logs = [
                            float(value)
                            for value in np.linspace(scan_lower, scan_upper, 5)
                        ]
                        adjacent_interval_activity_scan_count = len(scan_logs)
                        scan_records = list(activity_probe_records)
                        for scan_log in scan_logs:
                            if any(
                                abs(float(np.exp(scan_log)) - record[0]) <= 1e-12
                                for record in scan_records
                            ):
                                continue
                            try:
                                scan_seed = diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation(
                                    tangent,
                                    grid=grid,
                                    beta=beta,
                                    stacking_energy=stacking_energy,
                                    lmax=lmax,
                                    degrees=degrees,
                                    target_activities=(float(np.exp(scan_log)),),
                                    interval_indices=(adjacent_interval_index,),
                                    azimuth_points=azimuth_points,
                                    finite_difference_step=finite_difference_step,
                                    max_iterations=restart_max_iterations,
                                    correction_tolerance=correction_tolerance,
                                    correction_max_iterations=correction_max_iterations,
                                )
                                scan_point = scan_seed.points[0]
                                scan_step_result = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
                                    tangent,
                                    parent_number_fractions=anchor_root.parent_number_fractions,
                                    initial_target_activity=float(np.exp(scan_log)),
                                    interval_index=adjacent_interval_index,
                                    initial_state_vector=scan_point.iteration.final_state_vector,
                                    initial_phase_fraction_logit=anchor_logit,
                                    phase_fraction_anchor=phase_fraction_anchor,
                                    phase_anchor_weight=phase_anchor_weight,
                                    grid=grid,
                                    beta=beta,
                                    stacking_energy=stacking_energy,
                                    lmax=lmax,
                                    degrees=degrees,
                                    azimuth_points=azimuth_points,
                                    finite_difference_step=finite_difference_step,
                                    activity_finite_difference_step=activity_finite_difference_step,
                                    correction_tolerance=correction_tolerance,
                                    correction_max_iterations=correction_max_iterations,
                                    residual_scale_floor=residual_scale_floor,
                                )
                                scan_residual = scan_step_result.accepted
                                scan_state = scan_residual.state_vector
                                scan_length_count = (
                                    scan_residual.update.updated_cloud.lengths.size
                                )
                                scan_cloud = np.exp(scan_state[:scan_length_count])
                                scan_shadow = np.exp(
                                    scan_state[
                                        scan_length_count : 2 * scan_length_count
                                    ]
                                )
                                (
                                    scan_fraction,
                                    _scan_parent,
                                    _scan_lever,
                                    _scan_max_lever,
                                    _scan_identifiability,
                                ) = _chapter5_normalized_lever_rule_diagnostic(
                                    anchor_root.parent_number_fractions,
                                    scan_cloud,
                                    scan_shadow,
                                )
                                if not np.isfinite(scan_fraction):
                                    continue
                                scan_fraction = min(
                                    1.0 - 1e-12,
                                    max(1e-12, float(scan_fraction)),
                                )
                                parent_fraction = (
                                    anchor_root.parent_number_fractions
                                    / float(
                                        np.sum(anchor_root.parent_number_fractions)
                                    )
                                )
                                scan_cloud_fraction = scan_cloud / float(
                                    np.sum(scan_cloud)
                                )
                                scan_shadow_fraction = scan_shadow / float(
                                    np.sum(scan_shadow)
                                )
                                scan_reconstructed = (
                                    (1.0 - scan_fraction) * scan_cloud_fraction
                                    + scan_fraction * scan_shadow_fraction
                                )
                                scan_lever = scan_reconstructed - parent_fraction
                                scan_records.append(
                                    (
                                        float(np.exp(scan_log)),
                                        float(scan_fraction),
                                        float(np.max(np.abs(scan_lever))),
                                        float(scan_residual.max_abs_coupled_residual),
                                        scan_reconstructed.copy(),
                                        scan_state.copy(),
                                        float(_logit(scan_fraction)),
                                        float(scan_log),
                                    )
                                )
                            except (FloatingPointError, OverflowError, ValueError):
                                continue
                        if scan_records:
                            best_scan = min(
                                scan_records,
                                key=lambda item: (item[2], item[3]),
                            )
                            adjacent_interval_activity_scan = True
                            adjacent_interval_activity_scan_best_activity = (
                                best_scan[0]
                            )
                            adjacent_interval_activity_scan_best_phase_fraction = (
                                best_scan[1]
                            )
                            adjacent_interval_activity_scan_best_lever = best_scan[2]
                            adjacent_interval_activity_scan_best_coupled = (
                                best_scan[3]
                            )
                            adjacent_interval_parent_retarget = True
                            adjacent_interval_parent_retarget_best_activity = (
                                best_scan[0]
                            )
                            adjacent_interval_parent_retarget_phase_fraction = (
                                best_scan[1]
                            )
                            adjacent_interval_parent_retarget_required_shift = (
                                best_scan[2]
                            )
                            adjacent_interval_parent_retargeted_lever = 0.0
                            adjacent_interval_parent_retarget_coupled = best_scan[3]
                            adjacent_interval_parent_homotopy = True
                            adjacent_interval_parent_homotopy_count = 5
                            adjacent_interval_parent_homotopy_retarget_lever = 0.0
                            adjacent_interval_parent_homotopy_original_lever = (
                                best_scan[2]
                            )
                            adjacent_interval_parent_homotopy_max_coupled = (
                                best_scan[3]
                            )
                            if len(best_scan) >= 8:
                                original_parent = (
                                    anchor_root.parent_number_fractions
                                    / float(
                                        np.sum(anchor_root.parent_number_fractions)
                                    )
                                )
                                retarget_parent = np.asarray(
                                    best_scan[4], dtype=float
                                )
                                continuation_state = np.asarray(
                                    best_scan[5], dtype=float
                                )
                                continuation_logit = float(best_scan[6])
                                homotopy_parameters = np.linspace(0.0, 1.0, 5)
                                continuation_results = []
                                for homotopy_parameter in homotopy_parameters:
                                    parent_parameter = float(homotopy_parameter)
                                    homotopy_parent = (
                                        (1.0 - parent_parameter)
                                        * retarget_parent
                                        + parent_parameter * original_parent
                                    )
                                    homotopy_parent = homotopy_parent / float(
                                        np.sum(homotopy_parent)
                                    )
                                    try:
                                        continuation_step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
                                            tangent,
                                            parent_number_fractions=homotopy_parent,
                                            initial_target_activity=float(
                                                best_scan[0]
                                            ),
                                            interval_index=adjacent_interval_index,
                                            initial_state_vector=(
                                                continuation_state
                                            ),
                                            initial_phase_fraction_logit=(
                                                continuation_logit
                                            ),
                                            phase_fraction_anchor=float(best_scan[1]),
                                            phase_anchor_weight=phase_anchor_weight,
                                            grid=grid,
                                            beta=beta,
                                            stacking_energy=stacking_energy,
                                            lmax=lmax,
                                            degrees=degrees,
                                            azimuth_points=azimuth_points,
                                            finite_difference_step=(
                                                finite_difference_step
                                            ),
                                            activity_finite_difference_step=(
                                                activity_finite_difference_step
                                            ),
                                            correction_tolerance=(
                                                correction_tolerance
                                            ),
                                            correction_max_iterations=(
                                                correction_max_iterations
                                            ),
                                            residual_scale_floor=(
                                                residual_scale_floor
                                            ),
                                        )
                                    except (
                                        FloatingPointError,
                                        OverflowError,
                                        ValueError,
                                    ):
                                        continue
                                    continuation_results.append(
                                        (
                                            parent_parameter,
                                            continuation_step.accepted_lever_rule_residual,
                                            continuation_step.accepted_coupled_residual,
                                        )
                                    )
                                if continuation_results:
                                    adjacent_interval_parent_homotopy_continuation = (
                                        True
                                    )
                                    adjacent_interval_parent_homotopy_continuation_count = len(
                                        homotopy_parameters
                                    )
                                    adjacent_interval_parent_homotopy_continuation_max_parameter = max(
                                        result[0]
                                        for result in continuation_results
                                    )
                                    original_results = [
                                        result
                                        for result in continuation_results
                                        if abs(result[0] - 1.0) <= 1e-12
                                    ]
                                    if original_results:
                                        original_result = original_results[-1]
                                    else:
                                        original_result = max(
                                            continuation_results,
                                            key=lambda item: item[0],
                                        )
                                    adjacent_interval_parent_homotopy_continuation_original_lever = (
                                        original_result[1]
                                    )
                                    adjacent_interval_parent_homotopy_continuation_original_coupled = (
                                        original_result[2]
                                    )
                                reuse_activity = float(best_scan[0])
                                reuse_state = continuation_state.copy()
                                reuse_logit = float(continuation_logit)
                                reuse_results = []
                                for homotopy_parameter in homotopy_parameters:
                                    parent_parameter = float(homotopy_parameter)
                                    homotopy_parent = (
                                        (1.0 - parent_parameter)
                                        * retarget_parent
                                        + parent_parameter * original_parent
                                    )
                                    homotopy_parent = homotopy_parent / float(
                                        np.sum(homotopy_parent)
                                    )
                                    try:
                                        reuse_step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
                                            tangent,
                                            parent_number_fractions=homotopy_parent,
                                            initial_target_activity=reuse_activity,
                                            interval_index=adjacent_interval_index,
                                            initial_state_vector=reuse_state,
                                            initial_phase_fraction_logit=reuse_logit,
                                            phase_fraction_anchor=float(best_scan[1]),
                                            phase_anchor_weight=phase_anchor_weight,
                                            grid=grid,
                                            beta=beta,
                                            stacking_energy=stacking_energy,
                                            lmax=lmax,
                                            degrees=degrees,
                                            azimuth_points=azimuth_points,
                                            finite_difference_step=(
                                                finite_difference_step
                                            ),
                                            activity_finite_difference_step=(
                                                activity_finite_difference_step
                                            ),
                                            correction_tolerance=(
                                                correction_tolerance
                                            ),
                                            correction_max_iterations=(
                                                correction_max_iterations
                                            ),
                                            residual_scale_floor=(
                                                residual_scale_floor
                                            ),
                                        )
                                    except (
                                        FloatingPointError,
                                        OverflowError,
                                        ValueError,
                                    ):
                                        continue
                                    reuse_results.append(
                                        (
                                            parent_parameter,
                                            reuse_step.accepted_lever_rule_residual,
                                            reuse_step.accepted_coupled_residual,
                                        )
                                    )
                                    reuse_activity = reuse_step.accepted_target_activity
                                    reuse_state = reuse_step.accepted.state_vector.copy()
                                    reuse_logit = float(
                                        reuse_step.accepted.phase_fraction_logit
                                    )
                                if reuse_results:
                                    adjacent_interval_parent_homotopy_reuse = True
                                    adjacent_interval_parent_homotopy_reuse_count = len(
                                        homotopy_parameters
                                    )
                                    adjacent_interval_parent_homotopy_reuse_max_parameter = max(
                                        result[0] for result in reuse_results
                                    )
                                    reuse_original_results = [
                                        result
                                        for result in reuse_results
                                        if abs(result[0] - 1.0) <= 1e-12
                                    ]
                                    if reuse_original_results:
                                        reuse_original_result = reuse_original_results[
                                            -1
                                        ]
                                    else:
                                        reuse_original_result = max(
                                            reuse_results,
                                            key=lambda item: item[0],
                                        )
                                    adjacent_interval_parent_homotopy_reuse_original_lever = (
                                        reuse_original_result[1]
                                    )
                                    adjacent_interval_parent_homotopy_reuse_original_coupled = (
                                        reuse_original_result[2]
                                    )
                                try:
                                    sensitivity_cache = {}
                                    reference_unknown = np.concatenate(
                                        (
                                            np.asarray(
                                                [float(best_scan[7])], dtype=float
                                            ),
                                            continuation_state.copy(),
                                            np.asarray(
                                                [continuation_logit], dtype=float
                                            ),
                                        )
                                    )

                                    def sensitivity_lever_residual(
                                        parent_vector: np.ndarray,
                                        unknown_vector: np.ndarray,
                                    ) -> np.ndarray:
                                        unknown = np.asarray(
                                            unknown_vector, dtype=float
                                        )
                                        cache_key = float(unknown[0])
                                        if cache_key not in sensitivity_cache:
                                            sensitivity_cache[cache_key] = (
                                                _chapter5_target_activity_update_and_isotropic_diagnostic(
                                                    tangent,
                                                    target_activity=float(
                                                        np.exp(cache_key)
                                                    ),
                                                    interval_index=(
                                                        adjacent_interval_index
                                                    ),
                                                    grid=grid,
                                                    beta=beta,
                                                    stacking_energy=(
                                                        stacking_energy
                                                    ),
                                                    lmax=lmax,
                                                    degrees=degrees,
                                                    azimuth_points=azimuth_points,
                                                    correction_tolerance=(
                                                        correction_tolerance
                                                    ),
                                                    correction_max_iterations=(
                                                        correction_max_iterations
                                                    ),
                                                )
                                            )
                                        update, isotropic_diagnostic = (
                                            sensitivity_cache[cache_key]
                                        )
                                        residual = diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
                                            update,
                                            isotropic_diagnostic=(
                                                isotropic_diagnostic
                                            ),
                                            grid=grid,
                                            beta=beta,
                                            lmax=lmax,
                                            degrees=degrees,
                                            state_vector=unknown[1:-1],
                                            phase_fraction_logit=float(
                                                unknown[-1]
                                            ),
                                            parent_number_fractions=(
                                                parent_vector
                                            ),
                                            azimuth_points=azimuth_points,
                                        )
                                        return residual.lever_rule_residuals.copy()

                                    retarget_lever = sensitivity_lever_residual(
                                        retarget_parent,
                                        reference_unknown,
                                    )
                                    original_lever = sensitivity_lever_residual(
                                        original_parent,
                                        reference_unknown,
                                    )
                                    parent_derivative = (
                                        original_lever - retarget_lever
                                    )
                                    lever_jacobian = np.empty(
                                        (
                                            original_lever.size,
                                            reference_unknown.size,
                                        ),
                                        dtype=float,
                                    )
                                    for column in range(reference_unknown.size):
                                        perturbed = reference_unknown.copy()
                                        step_size = (
                                            activity_finite_difference_step
                                            if column == 0
                                            else finite_difference_step
                                        )
                                        perturbed[column] += float(step_size)
                                        shifted_lever = (
                                            sensitivity_lever_residual(
                                                original_parent,
                                                perturbed,
                                            )
                                        )
                                        lever_jacobian[:, column] = (
                                            shifted_lever - original_lever
                                        ) / float(step_size)
                                    if lever_jacobian.size:
                                        column_norms = np.linalg.norm(
                                            lever_jacobian, axis=0
                                        )
                                        max_column_norm = float(
                                            np.max(column_norms)
                                        )
                                    else:
                                        max_column_norm = 0.0
                                    rank = int(
                                        np.linalg.matrix_rank(
                                            lever_jacobian,
                                            tol=1e-10,
                                        )
                                    )
                                    state_step, *_ = np.linalg.lstsq(
                                        lever_jacobian,
                                        -original_lever,
                                        rcond=None,
                                    )
                                    projected = (
                                        original_lever
                                        + lever_jacobian @ state_step
                                    )
                                    adjacent_interval_parent_homotopy_sensitivity = (
                                        True
                                    )
                                    adjacent_interval_parent_homotopy_parent_derivative_norm = float(
                                        np.max(np.abs(parent_derivative))
                                    )
                                    adjacent_interval_parent_homotopy_lever_jacobian_rank = (
                                        rank
                                    )
                                    adjacent_interval_parent_homotopy_lever_jacobian_column_norm = (
                                        max_column_norm
                                    )
                                    adjacent_interval_parent_homotopy_projected_residual = float(
                                        np.max(np.abs(projected))
                                    )
                                except (
                                    FloatingPointError,
                                    OverflowError,
                                    ValueError,
                                    np.linalg.LinAlgError,
                                ):
                                    adjacent_interval_parent_homotopy_sensitivity = (
                                        False
                                    )
                    except (FloatingPointError, OverflowError, ValueError):
                        adjacent_interval_activity_scan = False
                    if (
                        adjacent_promoted_lever
                        <= accepted_restart_step.accepted_lever_rule_residual
                        and adjacent_promoted_coupled
                        <= accepted_restart_step.accepted_coupled_residual
                    ):
                        adjacent_interval_seeded_promoted = True
                        accepted_restart_step = replace(
                            adjacent_promoted_step,
                            step_accepted=True,
                        )
                except (FloatingPointError, OverflowError, ValueError):
                    adjacent_interval_seeded = False
        restart_adjacent_interval_indices.append(int(adjacent_interval_index))
        restart_candidate_in_adjacent_values.append(candidate_in_adjacent_interval)
        restart_adjacent_reevaluated_values.append(adjacent_interval_reevaluated)
        restart_adjacent_lever_values.append(float(adjacent_interval_lever))
        restart_adjacent_coupled_values.append(float(adjacent_interval_coupled))
        restart_adjacent_delta_values.append(float(adjacent_interval_delta))
        restart_adjacent_corrected_values.append(adjacent_interval_corrected)
        restart_adjacent_corrected_lever_values.append(
            float(adjacent_interval_corrected_lever)
        )
        restart_adjacent_corrected_coupled_values.append(
            float(adjacent_interval_corrected_coupled)
        )
        restart_adjacent_corrected_damping_values.append(
            float(adjacent_interval_corrected_damping)
        )
        restart_adjacent_seeded_values.append(adjacent_interval_seeded)
        restart_adjacent_seeded_lever_values.append(float(adjacent_interval_seeded_lever))
        restart_adjacent_seeded_coupled_values.append(float(adjacent_interval_seeded_coupled))
        restart_adjacent_seeded_damping_values.append(
            float(adjacent_interval_seeded_damping)
        )
        restart_adjacent_seeded_promoted_values.append(
            adjacent_interval_seeded_promoted
        )
        restart_adjacent_phase_optimized_values.append(
            adjacent_interval_phase_optimized
        )
        restart_adjacent_phase_optimized_fraction_values.append(
            float(adjacent_interval_phase_optimized_fraction)
        )
        restart_adjacent_phase_optimized_lever_values.append(
            float(adjacent_interval_phase_optimized_lever)
        )
        restart_adjacent_phase_optimized_coupled_values.append(
            float(adjacent_interval_phase_optimized_coupled)
        )
        restart_adjacent_activity_probe_values.append(
            adjacent_interval_activity_probe
        )
        restart_adjacent_activity_probe_count_values.append(
            int(adjacent_interval_activity_probe_count)
        )
        restart_adjacent_activity_probe_best_activity_values.append(
            float(adjacent_interval_activity_probe_best_activity)
        )
        restart_adjacent_activity_probe_best_lever_values.append(
            float(adjacent_interval_activity_probe_best_lever)
        )
        restart_adjacent_activity_probe_best_coupled_values.append(
            float(adjacent_interval_activity_probe_best_coupled)
        )
        restart_adjacent_activity_probe_best_phase_fraction_values.append(
            float(adjacent_interval_activity_probe_best_phase_fraction)
        )
        restart_adjacent_activity_scan_values.append(
            adjacent_interval_activity_scan
        )
        restart_adjacent_activity_scan_count_values.append(
            int(adjacent_interval_activity_scan_count)
        )
        restart_adjacent_activity_scan_best_activity_values.append(
            float(adjacent_interval_activity_scan_best_activity)
        )
        restart_adjacent_activity_scan_best_lever_values.append(
            float(adjacent_interval_activity_scan_best_lever)
        )
        restart_adjacent_activity_scan_best_coupled_values.append(
            float(adjacent_interval_activity_scan_best_coupled)
        )
        restart_adjacent_activity_scan_best_phase_fraction_values.append(
            float(adjacent_interval_activity_scan_best_phase_fraction)
        )
        restart_adjacent_parent_retarget_values.append(
            adjacent_interval_parent_retarget
        )
        restart_adjacent_parent_retarget_best_activity_values.append(
            float(adjacent_interval_parent_retarget_best_activity)
        )
        restart_adjacent_parent_retarget_phase_fraction_values.append(
            float(adjacent_interval_parent_retarget_phase_fraction)
        )
        restart_adjacent_parent_retarget_required_shift_values.append(
            float(adjacent_interval_parent_retarget_required_shift)
        )
        restart_adjacent_parent_retargeted_lever_values.append(
            float(adjacent_interval_parent_retargeted_lever)
        )
        restart_adjacent_parent_retarget_coupled_values.append(
            float(adjacent_interval_parent_retarget_coupled)
        )
        restart_adjacent_parent_homotopy_values.append(
            adjacent_interval_parent_homotopy
        )
        restart_adjacent_parent_homotopy_count_values.append(
            int(adjacent_interval_parent_homotopy_count)
        )
        restart_adjacent_parent_homotopy_retarget_lever_values.append(
            float(adjacent_interval_parent_homotopy_retarget_lever)
        )
        restart_adjacent_parent_homotopy_original_lever_values.append(
            float(adjacent_interval_parent_homotopy_original_lever)
        )
        restart_adjacent_parent_homotopy_max_coupled_values.append(
            float(adjacent_interval_parent_homotopy_max_coupled)
        )
        restart_adjacent_parent_homotopy_continuation_values.append(
            adjacent_interval_parent_homotopy_continuation
        )
        restart_adjacent_parent_homotopy_continuation_count_values.append(
            int(adjacent_interval_parent_homotopy_continuation_count)
        )
        restart_adjacent_parent_homotopy_continuation_max_parameter_values.append(
            float(adjacent_interval_parent_homotopy_continuation_max_parameter)
        )
        restart_adjacent_parent_homotopy_continuation_original_lever_values.append(
            float(adjacent_interval_parent_homotopy_continuation_original_lever)
        )
        restart_adjacent_parent_homotopy_continuation_original_coupled_values.append(
            float(adjacent_interval_parent_homotopy_continuation_original_coupled)
        )
        restart_adjacent_parent_homotopy_reuse_values.append(
            adjacent_interval_parent_homotopy_reuse
        )
        restart_adjacent_parent_homotopy_reuse_count_values.append(
            int(adjacent_interval_parent_homotopy_reuse_count)
        )
        restart_adjacent_parent_homotopy_reuse_max_parameter_values.append(
            float(adjacent_interval_parent_homotopy_reuse_max_parameter)
        )
        restart_adjacent_parent_homotopy_reuse_original_lever_values.append(
            float(adjacent_interval_parent_homotopy_reuse_original_lever)
        )
        restart_adjacent_parent_homotopy_reuse_original_coupled_values.append(
            float(adjacent_interval_parent_homotopy_reuse_original_coupled)
        )
        restart_adjacent_parent_homotopy_sensitivity_values.append(
            adjacent_interval_parent_homotopy_sensitivity
        )
        restart_adjacent_parent_homotopy_parent_derivative_norm_values.append(
            float(adjacent_interval_parent_homotopy_parent_derivative_norm)
        )
        restart_adjacent_parent_homotopy_lever_jacobian_rank_values.append(
            int(adjacent_interval_parent_homotopy_lever_jacobian_rank)
        )
        restart_adjacent_parent_homotopy_lever_jacobian_column_norm_values.append(
            float(adjacent_interval_parent_homotopy_lever_jacobian_column_norm)
        )
        restart_adjacent_parent_homotopy_projected_residual_values.append(
            float(adjacent_interval_parent_homotopy_projected_residual)
        )

        if restart_outcome != "positive_candidate_satisfies_physical_nonworsening":
            break

        restart_steps.append(accepted_restart_step)
        staged_values.append(accepted_restart_step.accepted_scaled_max_abs_residual)
        raw_values.append(accepted_restart_step.accepted_max_abs_residual)
        lever_values.append(accepted_restart_step.accepted_lever_rule_residual)
        coupled_values.append(accepted_restart_step.accepted_coupled_residual)
        phase_values.append(accepted_restart_step.accepted_phase_fraction)
        activity_values.append(accepted_restart_step.accepted_target_activity)
        damping_values.append(accepted_restart_step.accepted_damping)
        accepted_values.append(accepted_restart_step.step_accepted)
        last_accepted_restart_step = accepted_restart_step

        if accepted_restart_step.accepted_scaled_max_abs_residual <= root_tolerance:
            break
        current_target_activity = accepted_restart_step.accepted_target_activity
        current_state_vector = accepted_restart_step.accepted.state_vector.copy()
        current_phase_fraction_logit = float(
            accepted_restart_step.accepted.phase_fraction_logit
        )

    if first_restart_step is None:
        raise RuntimeError("staged restart must execute at least one restart step")

    accepted_restart_step = (
        last_accepted_restart_step
        if last_accepted_restart_step is not None
        else anchor_step
    )
    steps = tuple(anchor_root.steps + tuple(restart_steps))
    staged_history = np.asarray(staged_values, dtype=float)
    raw_history = np.asarray(raw_values, dtype=float)
    lever_history = np.asarray(lever_values, dtype=float)
    coupled_history = np.asarray(coupled_values, dtype=float)
    phase_history = np.asarray(phase_values, dtype=float)
    activity_history = np.asarray(activity_values, dtype=float)
    damping_history = np.asarray(damping_values, dtype=float)
    accepted_history = np.asarray(accepted_values, dtype=bool)
    restart_zero_rejected_history = np.asarray(restart_zero_rejected_values, dtype=bool)
    restart_positive_count_history = np.asarray(restart_positive_counts, dtype=int)
    restart_best_damping_history = np.asarray(restart_best_dampings, dtype=float)
    restart_best_scaled_history = np.asarray(restart_best_scaled_values, dtype=float)
    restart_best_lever_history = np.asarray(restart_best_lever_values, dtype=float)
    restart_best_coupled_history = np.asarray(restart_best_coupled_values, dtype=float)
    restart_out_of_interval_count_history = np.asarray(
        restart_out_of_interval_counts, dtype=int
    )
    restart_below_interval_count_history = np.asarray(
        restart_below_interval_counts, dtype=int
    )
    restart_above_interval_count_history = np.asarray(
        restart_above_interval_counts, dtype=int
    )
    restart_nearest_out_damping_history = np.asarray(
        restart_nearest_out_dampings, dtype=float
    )
    restart_nearest_out_log_activity_history = np.asarray(
        restart_nearest_out_log_activities, dtype=float
    )
    restart_nearest_out_boundary_gap_history = np.asarray(
        restart_nearest_out_boundary_gaps, dtype=float
    )
    restart_relaxation_used_history = np.asarray(
        restart_relaxation_used_values, dtype=float
    )
    restart_adjacent_interval_index_history = np.asarray(
        restart_adjacent_interval_indices, dtype=int
    )
    restart_candidate_in_adjacent_history = np.asarray(
        restart_candidate_in_adjacent_values, dtype=bool
    )
    restart_adjacent_reevaluated_history = np.asarray(
        restart_adjacent_reevaluated_values, dtype=bool
    )
    restart_adjacent_lever_history = np.asarray(
        restart_adjacent_lever_values, dtype=float
    )
    restart_adjacent_coupled_history = np.asarray(
        restart_adjacent_coupled_values, dtype=float
    )
    restart_adjacent_delta_history = np.asarray(
        restart_adjacent_delta_values, dtype=float
    )
    restart_adjacent_corrected_history = np.asarray(
        restart_adjacent_corrected_values, dtype=bool
    )
    restart_adjacent_corrected_lever_history = np.asarray(
        restart_adjacent_corrected_lever_values, dtype=float
    )
    restart_adjacent_corrected_coupled_history = np.asarray(
        restart_adjacent_corrected_coupled_values, dtype=float
    )
    restart_adjacent_corrected_damping_history = np.asarray(
        restart_adjacent_corrected_damping_values, dtype=float
    )
    restart_adjacent_seeded_history = np.asarray(
        restart_adjacent_seeded_values, dtype=bool
    )
    restart_adjacent_seeded_lever_history = np.asarray(
        restart_adjacent_seeded_lever_values, dtype=float
    )
    restart_adjacent_seeded_coupled_history = np.asarray(
        restart_adjacent_seeded_coupled_values, dtype=float
    )
    restart_adjacent_seeded_damping_history = np.asarray(
        restart_adjacent_seeded_damping_values, dtype=float
    )
    restart_adjacent_seeded_promoted_history = np.asarray(
        restart_adjacent_seeded_promoted_values, dtype=bool
    )
    restart_adjacent_phase_optimized_history = np.asarray(
        restart_adjacent_phase_optimized_values, dtype=bool
    )
    restart_adjacent_phase_optimized_fraction_history = np.asarray(
        restart_adjacent_phase_optimized_fraction_values, dtype=float
    )
    restart_adjacent_phase_optimized_lever_history = np.asarray(
        restart_adjacent_phase_optimized_lever_values, dtype=float
    )
    restart_adjacent_phase_optimized_coupled_history = np.asarray(
        restart_adjacent_phase_optimized_coupled_values, dtype=float
    )
    restart_adjacent_activity_probe_history = np.asarray(
        restart_adjacent_activity_probe_values, dtype=bool
    )
    restart_adjacent_activity_probe_count_history = np.asarray(
        restart_adjacent_activity_probe_count_values, dtype=int
    )
    restart_adjacent_activity_probe_best_activity_history = np.asarray(
        restart_adjacent_activity_probe_best_activity_values, dtype=float
    )
    restart_adjacent_activity_probe_best_lever_history = np.asarray(
        restart_adjacent_activity_probe_best_lever_values, dtype=float
    )
    restart_adjacent_activity_probe_best_coupled_history = np.asarray(
        restart_adjacent_activity_probe_best_coupled_values, dtype=float
    )
    restart_adjacent_activity_probe_best_phase_fraction_history = np.asarray(
        restart_adjacent_activity_probe_best_phase_fraction_values, dtype=float
    )
    restart_adjacent_activity_scan_history = np.asarray(
        restart_adjacent_activity_scan_values, dtype=bool
    )
    restart_adjacent_activity_scan_count_history = np.asarray(
        restart_adjacent_activity_scan_count_values, dtype=int
    )
    restart_adjacent_activity_scan_best_activity_history = np.asarray(
        restart_adjacent_activity_scan_best_activity_values, dtype=float
    )
    restart_adjacent_activity_scan_best_lever_history = np.asarray(
        restart_adjacent_activity_scan_best_lever_values, dtype=float
    )
    restart_adjacent_activity_scan_best_coupled_history = np.asarray(
        restart_adjacent_activity_scan_best_coupled_values, dtype=float
    )
    restart_adjacent_activity_scan_best_phase_fraction_history = np.asarray(
        restart_adjacent_activity_scan_best_phase_fraction_values, dtype=float
    )
    restart_adjacent_parent_retarget_history = np.asarray(
        restart_adjacent_parent_retarget_values, dtype=bool
    )
    restart_adjacent_parent_retarget_best_activity_history = np.asarray(
        restart_adjacent_parent_retarget_best_activity_values, dtype=float
    )
    restart_adjacent_parent_retarget_phase_fraction_history = np.asarray(
        restart_adjacent_parent_retarget_phase_fraction_values, dtype=float
    )
    restart_adjacent_parent_retarget_required_shift_history = np.asarray(
        restart_adjacent_parent_retarget_required_shift_values, dtype=float
    )
    restart_adjacent_parent_retargeted_lever_history = np.asarray(
        restart_adjacent_parent_retargeted_lever_values, dtype=float
    )
    restart_adjacent_parent_retarget_coupled_history = np.asarray(
        restart_adjacent_parent_retarget_coupled_values, dtype=float
    )
    restart_adjacent_parent_homotopy_history = np.asarray(
        restart_adjacent_parent_homotopy_values, dtype=bool
    )
    restart_adjacent_parent_homotopy_count_history = np.asarray(
        restart_adjacent_parent_homotopy_count_values, dtype=int
    )
    restart_adjacent_parent_homotopy_retarget_lever_history = np.asarray(
        restart_adjacent_parent_homotopy_retarget_lever_values, dtype=float
    )
    restart_adjacent_parent_homotopy_original_lever_history = np.asarray(
        restart_adjacent_parent_homotopy_original_lever_values, dtype=float
    )
    restart_adjacent_parent_homotopy_max_coupled_history = np.asarray(
        restart_adjacent_parent_homotopy_max_coupled_values, dtype=float
    )
    restart_adjacent_parent_homotopy_continuation_history = np.asarray(
        restart_adjacent_parent_homotopy_continuation_values, dtype=bool
    )
    restart_adjacent_parent_homotopy_continuation_count_history = np.asarray(
        restart_adjacent_parent_homotopy_continuation_count_values, dtype=int
    )
    restart_adjacent_parent_homotopy_continuation_max_parameter_history = np.asarray(
        restart_adjacent_parent_homotopy_continuation_max_parameter_values,
        dtype=float,
    )
    restart_adjacent_parent_homotopy_continuation_original_lever_history = (
        np.asarray(
            restart_adjacent_parent_homotopy_continuation_original_lever_values,
            dtype=float,
        )
    )
    restart_adjacent_parent_homotopy_continuation_original_coupled_history = (
        np.asarray(
            restart_adjacent_parent_homotopy_continuation_original_coupled_values,
            dtype=float,
        )
    )
    restart_adjacent_parent_homotopy_reuse_history = np.asarray(
        restart_adjacent_parent_homotopy_reuse_values, dtype=bool
    )
    restart_adjacent_parent_homotopy_reuse_count_history = np.asarray(
        restart_adjacent_parent_homotopy_reuse_count_values, dtype=int
    )
    restart_adjacent_parent_homotopy_reuse_max_parameter_history = np.asarray(
        restart_adjacent_parent_homotopy_reuse_max_parameter_values,
        dtype=float,
    )
    restart_adjacent_parent_homotopy_reuse_original_lever_history = np.asarray(
        restart_adjacent_parent_homotopy_reuse_original_lever_values,
        dtype=float,
    )
    restart_adjacent_parent_homotopy_reuse_original_coupled_history = np.asarray(
        restart_adjacent_parent_homotopy_reuse_original_coupled_values,
        dtype=float,
    )
    restart_adjacent_parent_homotopy_sensitivity_history = np.asarray(
        restart_adjacent_parent_homotopy_sensitivity_values, dtype=bool
    )
    restart_adjacent_parent_homotopy_parent_derivative_norm_history = np.asarray(
        restart_adjacent_parent_homotopy_parent_derivative_norm_values,
        dtype=float,
    )
    restart_adjacent_parent_homotopy_lever_jacobian_rank_history = np.asarray(
        restart_adjacent_parent_homotopy_lever_jacobian_rank_values,
        dtype=int,
    )
    restart_adjacent_parent_homotopy_lever_jacobian_column_norm_history = (
        np.asarray(
            restart_adjacent_parent_homotopy_lever_jacobian_column_norm_values,
            dtype=float,
        )
    )
    restart_adjacent_parent_homotopy_projected_residual_history = np.asarray(
        restart_adjacent_parent_homotopy_projected_residual_values,
        dtype=float,
    )

    return Chapter5LandauSeededIteratedCombinedActivityPhaseStateRoot(
        source=tangent,
        root_kind="staged_phase_anchored_combined_activity_phase_state_root",
        parent_number_fractions=anchor_root.parent_number_fractions.copy(),
        interval_index=int(interval_index),
        steps=steps,
        iteration_count=len(steps),
        converged=accepted_restart_step.accepted_scaled_max_abs_residual <= root_tolerance,
        initial_target_activity=anchor_root.initial_target_activity,
        final_target_activity=accepted_restart_step.accepted_target_activity,
        initial_phase_fraction=anchor_root.initial_phase_fraction,
        final_phase_fraction=accepted_restart_step.accepted_phase_fraction,
        initial_scaled_max_abs_residual=anchor_root.initial_scaled_max_abs_residual,
        final_scaled_max_abs_residual=accepted_restart_step.accepted_scaled_max_abs_residual,
        initial_max_abs_residual=anchor_root.initial_max_abs_residual,
        final_max_abs_residual=accepted_restart_step.accepted_max_abs_residual,
        initial_lever_rule_residual=anchor_root.initial_lever_rule_residual,
        final_lever_rule_residual=accepted_restart_step.accepted_lever_rule_residual,
        initial_coupled_residual=anchor_root.initial_coupled_residual,
        final_coupled_residual=accepted_restart_step.accepted_coupled_residual,
        scaled_residual_history=staged_history.copy(),
        raw_residual_history=raw_history,
        lever_rule_residual_history=lever_history,
        coupled_residual_history=coupled_history,
        phase_fraction_history=phase_history,
        activity_history=activity_history,
        accepted_damping_history=damping_history,
        step_accepted_history=accepted_history,
        next_problem="iterate_positive_damping_interior_restart",
        interpretation=(
            "This diagnostic separates the zero-damping phase-anchor repair "
            "from subsequent combined Gauss-Newton restarts at the interior "
            "phase fraction. It records whether positive-damping candidates "
            "keep improving the physical lever-rule and coupled blocks after "
            "the boundary phase-fraction singularity has been removed."
        ),
        reference_coupled_scale=anchor_root.reference_coupled_scale,
        reference_lever_rule_scale=anchor_root.reference_lever_rule_scale,
        reference_phase_anchor_scale=anchor_root.reference_phase_anchor_scale,
        fixed_scale_residual_history=anchor_root.fixed_scale_residual_history.copy(),
        line_search_outcome=anchor_root.line_search_outcome,
        damped_candidate_count=anchor_root.damped_candidate_count,
        best_damped_candidate_damping=anchor_root.best_damped_candidate_damping,
        best_damped_candidate_fixed_scale_residual=(
            anchor_root.best_damped_candidate_fixed_scale_residual
        ),
        best_damped_candidate_lever_rule_residual=(
            anchor_root.best_damped_candidate_lever_rule_residual
        ),
        best_damped_candidate_coupled_residual=(
            anchor_root.best_damped_candidate_coupled_residual
        ),
        stage_count=len(steps),
        anchor_stage_final_scaled_residual=anchor_root.final_scaled_max_abs_residual,
        interior_restart_initial_phase_fraction=first_restart_step.initial_phase_fraction,
        interior_restart_initial_coupled_residual=first_restart_step.initial_coupled_residual,
        interior_restart_accepted_damping=(
            accepted_restart_step.accepted_damping
            if last_accepted_restart_step is not None
            else 0.0
        ),
        staged_scaled_residual_history=staged_history.copy(),
        restart_zero_damping_rejected=bool(restart_zero_rejected_history[-1]),
        restart_line_search_outcome=restart_outcomes[-1],
        restart_positive_candidate_count=int(restart_positive_count_history[-1]),
        restart_best_positive_damping=float(restart_best_damping_history[-1]),
        restart_best_positive_scaled_residual=float(restart_best_scaled_history[-1]),
        restart_best_positive_lever_rule_residual=float(restart_best_lever_history[-1]),
        restart_best_positive_coupled_residual=float(restart_best_coupled_history[-1]),
        interior_restart_iteration_count=len(restart_outcomes),
        restart_zero_damping_rejected_history=restart_zero_rejected_history,
        restart_line_search_outcome_history=tuple(restart_outcomes),
        restart_positive_candidate_count_history=restart_positive_count_history,
        restart_best_positive_damping_history=restart_best_damping_history,
        restart_best_positive_scaled_residual_history=restart_best_scaled_history,
        restart_best_positive_lever_rule_residual_history=restart_best_lever_history,
        restart_best_positive_coupled_residual_history=restart_best_coupled_history,
        restart_interval_stall_side=restart_stall_sides[-1],
        restart_interval_stall_side_history=tuple(restart_stall_sides),
        restart_out_of_interval_candidate_count=int(
            restart_out_of_interval_count_history[-1]
        ),
        restart_out_of_interval_candidate_count_history=(
            restart_out_of_interval_count_history
        ),
        restart_below_interval_candidate_count_history=(
            restart_below_interval_count_history
        ),
        restart_above_interval_candidate_count_history=(
            restart_above_interval_count_history
        ),
        restart_nearest_out_of_interval_damping_history=(
            restart_nearest_out_damping_history
        ),
        restart_nearest_out_of_interval_log_activity_history=(
            restart_nearest_out_log_activity_history
        ),
        restart_nearest_out_of_interval_boundary_gap_history=(
            restart_nearest_out_boundary_gap_history
        ),
        activity_interval_relaxation=activity_interval_relaxation,
        activity_interval_relaxation_policy=activity_interval_relaxation_policy,
        max_activity_interval_relaxation=max_activity_interval_relaxation,
        activity_interval_relaxation_used=float(restart_relaxation_used_history[-1]),
        activity_interval_relaxation_used_history=restart_relaxation_used_history,
        restart_adjacent_interval_index=int(restart_adjacent_interval_index_history[-1]),
        restart_adjacent_interval_index_history=(
            restart_adjacent_interval_index_history
        ),
        restart_candidate_in_adjacent_interval_history=(
            restart_candidate_in_adjacent_history
        ),
        restart_adjacent_interval_reevaluated_history=(
            restart_adjacent_reevaluated_history
        ),
        restart_adjacent_interval_lever_rule_residual_history=(
            restart_adjacent_lever_history
        ),
        restart_adjacent_interval_coupled_residual_history=(
            restart_adjacent_coupled_history
        ),
        restart_adjacent_interval_residual_delta_history=(
            restart_adjacent_delta_history
        ),
        restart_adjacent_interval_corrected_history=(
            restart_adjacent_corrected_history
        ),
        restart_adjacent_interval_corrected_lever_rule_residual_history=(
            restart_adjacent_corrected_lever_history
        ),
        restart_adjacent_interval_corrected_coupled_residual_history=(
            restart_adjacent_corrected_coupled_history
        ),
        restart_adjacent_interval_corrected_damping_history=(
            restart_adjacent_corrected_damping_history
        ),
        restart_adjacent_interval_seeded_history=restart_adjacent_seeded_history,
        restart_adjacent_interval_seeded_lever_rule_residual_history=(
            restart_adjacent_seeded_lever_history
        ),
        restart_adjacent_interval_seeded_coupled_residual_history=(
            restart_adjacent_seeded_coupled_history
        ),
        restart_adjacent_interval_seeded_damping_history=(
            restart_adjacent_seeded_damping_history
        ),
        restart_adjacent_interval_seeded_promoted_history=(
            restart_adjacent_seeded_promoted_history
        ),
        restart_adjacent_interval_phase_optimized_history=(
            restart_adjacent_phase_optimized_history
        ),
        restart_adjacent_interval_phase_optimized_fraction_history=(
            restart_adjacent_phase_optimized_fraction_history
        ),
        restart_adjacent_interval_phase_optimized_lever_rule_residual_history=(
            restart_adjacent_phase_optimized_lever_history
        ),
        restart_adjacent_interval_phase_optimized_coupled_residual_history=(
            restart_adjacent_phase_optimized_coupled_history
        ),
        restart_adjacent_interval_activity_probe_history=(
            restart_adjacent_activity_probe_history
        ),
        restart_adjacent_interval_activity_probe_count_history=(
            restart_adjacent_activity_probe_count_history
        ),
        restart_adjacent_interval_activity_probe_best_activity_history=(
            restart_adjacent_activity_probe_best_activity_history
        ),
        restart_adjacent_interval_activity_probe_best_lever_rule_residual_history=(
            restart_adjacent_activity_probe_best_lever_history
        ),
        restart_adjacent_interval_activity_probe_best_coupled_residual_history=(
            restart_adjacent_activity_probe_best_coupled_history
        ),
        restart_adjacent_interval_activity_probe_best_phase_fraction_history=(
            restart_adjacent_activity_probe_best_phase_fraction_history
        ),
        restart_adjacent_interval_activity_scan_history=(
            restart_adjacent_activity_scan_history
        ),
        restart_adjacent_interval_activity_scan_count_history=(
            restart_adjacent_activity_scan_count_history
        ),
        restart_adjacent_interval_activity_scan_best_activity_history=(
            restart_adjacent_activity_scan_best_activity_history
        ),
        restart_adjacent_interval_activity_scan_best_lever_rule_residual_history=(
            restart_adjacent_activity_scan_best_lever_history
        ),
        restart_adjacent_interval_activity_scan_best_coupled_residual_history=(
            restart_adjacent_activity_scan_best_coupled_history
        ),
        restart_adjacent_interval_activity_scan_best_phase_fraction_history=(
            restart_adjacent_activity_scan_best_phase_fraction_history
        ),
        restart_adjacent_interval_parent_retarget_history=(
            restart_adjacent_parent_retarget_history
        ),
        restart_adjacent_interval_parent_retarget_best_activity_history=(
            restart_adjacent_parent_retarget_best_activity_history
        ),
        restart_adjacent_interval_parent_retarget_phase_fraction_history=(
            restart_adjacent_parent_retarget_phase_fraction_history
        ),
        restart_adjacent_interval_parent_retarget_required_shift_history=(
            restart_adjacent_parent_retarget_required_shift_history
        ),
        restart_adjacent_interval_parent_retargeted_lever_rule_residual_history=(
            restart_adjacent_parent_retargeted_lever_history
        ),
        restart_adjacent_interval_parent_retarget_coupled_residual_history=(
            restart_adjacent_parent_retarget_coupled_history
        ),
        restart_adjacent_interval_parent_homotopy_history=(
            restart_adjacent_parent_homotopy_history
        ),
        restart_adjacent_interval_parent_homotopy_count_history=(
            restart_adjacent_parent_homotopy_count_history
        ),
        restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history=(
            restart_adjacent_parent_homotopy_retarget_lever_history
        ),
        restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history=(
            restart_adjacent_parent_homotopy_original_lever_history
        ),
        restart_adjacent_interval_parent_homotopy_max_coupled_residual_history=(
            restart_adjacent_parent_homotopy_max_coupled_history
        ),
        restart_adjacent_interval_parent_homotopy_continuation_history=(
            restart_adjacent_parent_homotopy_continuation_history
        ),
        restart_adjacent_interval_parent_homotopy_continuation_count_history=(
            restart_adjacent_parent_homotopy_continuation_count_history
        ),
        restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history=(
            restart_adjacent_parent_homotopy_continuation_max_parameter_history
        ),
        restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history=(
            restart_adjacent_parent_homotopy_continuation_original_lever_history
        ),
        restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history=(
            restart_adjacent_parent_homotopy_continuation_original_coupled_history
        ),
        restart_adjacent_interval_parent_homotopy_reuse_history=(
            restart_adjacent_parent_homotopy_reuse_history
        ),
        restart_adjacent_interval_parent_homotopy_reuse_count_history=(
            restart_adjacent_parent_homotopy_reuse_count_history
        ),
        restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history=(
            restart_adjacent_parent_homotopy_reuse_max_parameter_history
        ),
        restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history=(
            restart_adjacent_parent_homotopy_reuse_original_lever_history
        ),
        restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history=(
            restart_adjacent_parent_homotopy_reuse_original_coupled_history
        ),
        restart_adjacent_interval_parent_homotopy_sensitivity_history=(
            restart_adjacent_parent_homotopy_sensitivity_history
        ),
        restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history=(
            restart_adjacent_parent_homotopy_parent_derivative_norm_history
        ),
        restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history=(
            restart_adjacent_parent_homotopy_lever_jacobian_rank_history
        ),
        restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history=(
            restart_adjacent_parent_homotopy_lever_jacobian_column_norm_history
        ),
        restart_adjacent_interval_parent_homotopy_projected_residual_history=(
            restart_adjacent_parent_homotopy_projected_residual_history
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector(
    update: Chapter5LandauSeededActivityCloudShadowModalUpdate,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    lmax: int,
    degrees: Tuple[int, ...],
    initial_state_vector: np.ndarray,
    initial_phase_fraction_logit: float,
    parent_number_fractions: np.ndarray,
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    tolerance: float = 1e-9,
) -> Chapter5LandauSeededActivityAugmentedBinodalNewtonCorrector:
    """Iterate damped least-squares steps on the augmented binodal residual."""

    fd_step = float(finite_difference_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")
    max_iter = int(max_iterations)
    if max_iter < 0:
        raise ValueError("max_iterations must be nonnegative")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    state0 = np.asarray(initial_state_vector, dtype=float)
    if state0.ndim != 1 or not np.all(np.isfinite(state0)):
        raise ValueError("initial_state_vector must be a finite one-dimensional array")
    phase_logit0 = float(initial_phase_fraction_logit)
    if not np.isfinite(phase_logit0):
        raise ValueError("initial_phase_fraction_logit must be finite")

    def evaluate(
        unknown_vector: np.ndarray,
    ) -> Chapter5LandauSeededActivityAugmentedBinodalResidualVector:
        unknown = np.asarray(unknown_vector, dtype=float)
        return diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            state_vector=unknown[:-1],
            phase_fraction_logit=float(unknown[-1]),
            parent_number_fractions=parent_number_fractions,
            azimuth_points=azimuth_points,
        )

    unknown = np.concatenate((state0, np.array([phase_logit0], dtype=float)))
    current = evaluate(unknown)
    initial = current
    initial_unknown = unknown.copy()
    residual_history = [current.max_abs_residual]
    damping_history = []
    accepted_steps = 0

    for _ in range(max_iter):
        if current.max_abs_residual < tol:
            break

        r0 = current.residual_vector
        jacobian = np.empty((r0.size, unknown.size), dtype=float)
        for column in range(unknown.size):
            perturbed = unknown.copy()
            perturbed[column] += fd_step
            shifted = evaluate(perturbed)
            jacobian[:, column] = (shifted.residual_vector - r0) / fd_step

        step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
        accepted_candidate = None
        accepted_unknown = None
        accepted_damping = 0.0
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate_unknown = unknown + damping * step
            try:
                candidate = evaluate(candidate_unknown)
            except (FloatingPointError, OverflowError, ValueError):
                continue
            if candidate.max_abs_residual < current.max_abs_residual:
                accepted_candidate = candidate
                accepted_unknown = candidate_unknown
                accepted_damping = float(damping)
                break

        if accepted_candidate is None or accepted_unknown is None:
            break

        current = accepted_candidate
        unknown = accepted_unknown
        accepted_steps += 1
        damping_history.append(accepted_damping)
        residual_history.append(current.max_abs_residual)

    return Chapter5LandauSeededActivityAugmentedBinodalNewtonCorrector(
        update=update,
        corrector_kind="activity_augmented_binodal_newton_corrector",
        initial=initial,
        final=current,
        unknown_vector_size=int(initial_unknown.size),
        residual_size=int(initial.residual_vector.size),
        jacobian_shape=(int(initial.residual_vector.size), int(initial_unknown.size)),
        initial_unknown_vector=initial_unknown.copy(),
        final_unknown_vector=unknown.copy(),
        residual_history=np.asarray(residual_history, dtype=float),
        damping_history=tuple(damping_history),
        iterations=int(len(residual_history) - 1),
        accepted_steps=accepted_steps,
        converged=bool(current.max_abs_residual < tol),
        initial_max_abs_residual=initial.max_abs_residual,
        final_max_abs_residual=current.max_abs_residual,
        next_problem="continue_activity_augmented_binodal_branch",
        interpretation=(
            "This corrector repeatedly applies damped finite-difference "
            "Gauss-Newton steps to the augmented Chapter 5 activity binodal "
            "residual, including the phase-fraction logit. It records monotone "
            "max-residual descent and is the local corrector needed before "
            "physical parent-density or activity continuation."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
    continuation: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    parent_phase_fraction: float = 0.5,
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    tolerance: float = 1e-6,
) -> Chapter5LandauSeededActivityAugmentedBinodalBranchCorrector:
    """Run the augmented binodal corrector along an activity continuation."""

    if not continuation.points:
        raise ValueError("continuation must contain at least one point")
    parent_fraction = float(parent_phase_fraction)
    if not np.isfinite(parent_fraction) or not 0.0 < parent_fraction < 1.0:
        raise ValueError("parent_phase_fraction must be finite and between 0 and 1")

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    point_ledgers = []
    for point in continuation.points:
        update = point.iteration.source
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=update.base_d_rho,
            lmax=lmax,
        )
        isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=update.base_d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        cloud_fraction = point.cloud_aggregate_densities / float(
            np.sum(point.cloud_aggregate_densities)
        )
        shadow_fraction = point.shadow_aggregate_densities / float(
            np.sum(point.shadow_aggregate_densities)
        )
        parent = (
            (1.0 - parent_fraction) * cloud_fraction
            + parent_fraction * shadow_fraction
        )
        corrector = (
            diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector(
                update,
                isotropic_diagnostic=isotropic_diagnostic,
                grid=grid,
                beta=beta,
                lmax=lmax,
                degrees=degrees,
                initial_state_vector=point.iteration.final_state_vector,
                initial_phase_fraction_logit=_logit(parent_fraction),
                parent_number_fractions=parent,
                azimuth_points=azimuth_points,
                finite_difference_step=finite_difference_step,
                max_iterations=max_iterations,
                tolerance=tolerance,
            )
        )
        point_ledgers.append(
            Chapter5LandauSeededActivityAugmentedBinodalBranchCorrectorPoint(
                source=point,
                activity=point.target_activity,
                parent_phase_fraction=parent_fraction,
                parent_number_fractions=parent.copy(),
                corrector=corrector,
                phase_fraction=corrector.final.phase_fraction,
                fractionation_ratio=point.fractionation_ratio,
                initial_max_abs_residual=corrector.initial_max_abs_residual,
                final_max_abs_residual=corrector.final_max_abs_residual,
                converged=corrector.converged,
            )
        )

    point_tuple = tuple(point_ledgers)
    activities = np.asarray([point.activity for point in point_tuple], dtype=float)
    phase_fractions = np.asarray(
        [point.phase_fraction for point in point_tuple],
        dtype=float,
    )
    fractionation = np.asarray(
        [point.fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    initial_residuals = np.asarray(
        [point.initial_max_abs_residual for point in point_tuple],
        dtype=float,
    )
    final_residuals = np.asarray(
        [point.final_max_abs_residual for point in point_tuple],
        dtype=float,
    )
    converged = np.asarray([point.converged for point in point_tuple], dtype=bool)
    return Chapter5LandauSeededActivityAugmentedBinodalBranchCorrector(
        source=continuation,
        ledger_kind="activity_augmented_binodal_branch_corrector",
        points=point_tuple,
        activity_values=activities,
        phase_fractions=phase_fractions,
        fractionation_ratios=fractionation,
        initial_max_abs_residuals=initial_residuals,
        final_max_abs_residuals=final_residuals,
        converged_flags=converged,
        max_final_abs_residual=float(np.max(final_residuals)),
        next_problem="continue_parent_density_activity_augmented_binodal",
        interpretation=(
            "This branch ledger applies the augmented state/phase-fraction "
            "Newton corrector at each resolved activity point. It keeps the "
            "activity and length-fractionation branch intact while recording "
            "the parent phase fraction and final augmented binodal residual "
            "needed for a physical parent-density/activity continuation."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan(
    point: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    parent_phase_fractions: Tuple[float, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    tolerance: float = 1e-6,
) -> Chapter5LandauSeededActivityAugmentedBinodalParentPhaseScan:
    """Scan parent phase fractions for one augmented activity binodal point."""

    if not parent_phase_fractions:
        raise ValueError("parent_phase_fractions must be nonempty")
    fractions = np.asarray(parent_phase_fractions, dtype=float)
    if (
        fractions.ndim != 1
        or np.any(~np.isfinite(fractions))
        or np.any(fractions <= 0.0)
        or np.any(fractions >= 1.0)
    ):
        raise ValueError("parent_phase_fractions must be finite and inside (0, 1)")

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    update = point.iteration.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=update.base_d_rho,
        lmax=lmax,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=update.base_d_rho,
        lmax=lmax,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    cloud_fraction = point.cloud_aggregate_densities / float(
        np.sum(point.cloud_aggregate_densities)
    )
    shadow_fraction = point.shadow_aggregate_densities / float(
        np.sum(point.shadow_aggregate_densities)
    )

    scan_points = []
    for fraction in fractions:
        parent = (1.0 - fraction) * cloud_fraction + fraction * shadow_fraction
        corrector = (
            diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector(
                update,
                isotropic_diagnostic=isotropic_diagnostic,
                grid=grid,
                beta=beta,
                lmax=lmax,
                degrees=degrees,
                initial_state_vector=point.iteration.final_state_vector,
                initial_phase_fraction_logit=_logit(float(fraction)),
                parent_number_fractions=parent,
                azimuth_points=azimuth_points,
                finite_difference_step=finite_difference_step,
                max_iterations=max_iterations,
                tolerance=tolerance,
            )
        )
        final_fraction = corrector.final.phase_fraction
        scan_points.append(
            Chapter5LandauSeededActivityAugmentedBinodalParentPhaseScanPoint(
                source=point,
                parent_phase_fraction=float(fraction),
                parent_number_fractions=parent.copy(),
                corrector=corrector,
                final_phase_fraction=final_fraction,
                phase_fraction_error=float(final_fraction - fraction),
                initial_max_abs_residual=corrector.initial_max_abs_residual,
                final_max_abs_residual=corrector.final_max_abs_residual,
                converged=corrector.converged,
            )
        )

    point_tuple = tuple(scan_points)
    final_fractions = np.asarray(
        [entry.final_phase_fraction for entry in point_tuple],
        dtype=float,
    )
    phase_errors = np.asarray(
        [entry.phase_fraction_error for entry in point_tuple],
        dtype=float,
    )
    initial_residuals = np.asarray(
        [entry.initial_max_abs_residual for entry in point_tuple],
        dtype=float,
    )
    final_residuals = np.asarray(
        [entry.final_max_abs_residual for entry in point_tuple],
        dtype=float,
    )
    converged = np.asarray([entry.converged for entry in point_tuple], dtype=bool)
    return Chapter5LandauSeededActivityAugmentedBinodalParentPhaseScan(
        source=point,
        scan_kind="activity_augmented_binodal_parent_phase_scan",
        points=point_tuple,
        parent_phase_fractions=fractions.copy(),
        final_phase_fractions=final_fractions,
        phase_fraction_errors=phase_errors,
        initial_max_abs_residuals=initial_residuals,
        final_max_abs_residuals=final_residuals,
        converged_flags=converged,
        max_final_abs_residual=float(np.max(final_residuals)),
        max_abs_phase_fraction_error=float(np.max(np.abs(phase_errors))),
        next_problem="continue_parent_phase_fraction_or_density",
        interpretation=(
            "This scan varies the parent phase-fraction target while holding "
            "the corrected activity cloud-shadow/modal point fixed. It checks "
            "that the augmented binodal residual can recover phase-fraction "
            "lever-rule targets across the interior parent-composition range."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
    ledger: Chapter5LandauSeededActivityAugmentedBinodalBranchCorrector,
) -> Chapter5LandauSeededActivityAugmentedBinodalPhaseTable:
    """Render final augmented corrector states as an activity phase table."""

    if not ledger.points:
        raise ValueError("ledger must contain at least one point")

    rows = []
    for entry in ledger.points:
        point = entry.source
        lengths = np.asarray(point.lengths, dtype=float)
        length_count = lengths.size
        state = np.asarray(entry.corrector.final_unknown_vector, dtype=float)
        if state.size < 2 * length_count:
            raise ValueError("corrector final state is too short for length grid")
        cloud_counts = np.exp(state[:length_count])
        shadow_counts = np.exp(state[length_count : 2 * length_count])
        cloud_fractions = cloud_counts / float(np.sum(cloud_counts))
        shadow_fractions = shadow_counts / float(np.sum(shadow_counts))
        cloud_mean = float(np.dot(lengths, cloud_fractions))
        shadow_mean = float(np.dot(lengths, shadow_fractions))
        if point.cloud_phase == "nematic":
            nematic_counts = cloud_counts
            nematic_fractions = cloud_fractions
            nematic_mean = cloud_mean
            isotropic_counts = shadow_counts
            isotropic_fractions = shadow_fractions
            isotropic_mean = shadow_mean
        elif point.shadow_phase == "nematic":
            nematic_counts = shadow_counts
            nematic_fractions = shadow_fractions
            nematic_mean = shadow_mean
            isotropic_counts = cloud_counts
            isotropic_fractions = cloud_fractions
            isotropic_mean = cloud_mean
        else:
            raise ValueError("each point must contain a nematic phase")
        rows.append(
            Chapter5LandauSeededActivityAugmentedBinodalPhaseTableRow(
                interval_index=point.interval_index,
                activity=entry.activity,
                phase_fraction=entry.phase_fraction,
                cloud_phase=point.cloud_phase,
                shadow_phase=point.shadow_phase,
                lengths=lengths.copy(),
                isotropic_aggregate_densities=isotropic_counts.copy(),
                nematic_aggregate_densities=nematic_counts.copy(),
                isotropic_number_fractions=isotropic_fractions.copy(),
                nematic_number_fractions=nematic_fractions.copy(),
                isotropic_mean_length=isotropic_mean,
                nematic_mean_length=nematic_mean,
                fractionation_ratio=float(nematic_mean / isotropic_mean),
                final_max_abs_residual=entry.final_max_abs_residual,
                converged=entry.converged,
            )
        )

    row_tuple = tuple(rows)
    activities = np.asarray([row.activity for row in row_tuple], dtype=float)
    phase_fractions = np.asarray([row.phase_fraction for row in row_tuple], dtype=float)
    fractionation = np.asarray(
        [row.fractionation_ratio for row in row_tuple],
        dtype=float,
    )
    isotropic_means = np.asarray(
        [row.isotropic_mean_length for row in row_tuple],
        dtype=float,
    )
    nematic_means = np.asarray(
        [row.nematic_mean_length for row in row_tuple],
        dtype=float,
    )
    residuals = np.asarray(
        [row.final_max_abs_residual for row in row_tuple],
        dtype=float,
    )
    converged = np.asarray([row.converged for row in row_tuple], dtype=bool)
    return Chapter5LandauSeededActivityAugmentedBinodalPhaseTable(
        source=ledger,
        table_kind="activity_augmented_binodal_phase_table",
        rows=row_tuple,
        activity_values=activities,
        phase_fractions=phase_fractions,
        fractionation_ratios=fractionation,
        isotropic_mean_lengths=isotropic_means,
        nematic_mean_lengths=nematic_means,
        final_max_abs_residuals=residuals,
        converged_flags=converged,
        max_final_abs_residual=float(np.max(residuals)),
        next_problem="render_activity_parent_phase_fraction_diagram",
        interpretation=(
            "This table reconstructs isotropic and nematic length "
            "distributions from the final augmented corrector state, so the "
            "activity branch carries phase fraction, length fractionation, "
            "and residual closure in one solver-facing artifact."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit(
    row: Chapter5LandauSeededActivityAugmentedBinodalPhaseTableRow,
    parent_number_fractions: np.ndarray,
    tolerance: float = 1e-8,
) -> Chapter5LandauSeededActivityAugmentedParentTieLineFit:
    """Fit an external normalized parent distribution to one I-N tie-line."""

    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    isotropic = np.asarray(row.isotropic_number_fractions, dtype=float)
    nematic = np.asarray(row.nematic_number_fractions, dtype=float)
    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.shape != isotropic.shape:
        raise ValueError("parent_number_fractions must match the row length grid")
    if np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be finite and positive")
    parent = parent / float(np.sum(parent))
    direction = nematic - isotropic
    denominator = float(np.dot(direction, direction))
    if denominator <= np.finfo(float).tiny:
        phase_fraction = 0.5
    else:
        phase_fraction = float(np.dot(parent - isotropic, direction) / denominator)
        phase_fraction = min(1.0, max(0.0, phase_fraction))
    reconstructed = (1.0 - phase_fraction) * isotropic + phase_fraction * nematic
    residual = reconstructed - parent
    max_abs = float(np.max(np.abs(residual)))
    l2 = float(np.linalg.norm(residual))
    identifiability = float(np.max(np.abs(direction)))
    return Chapter5LandauSeededActivityAugmentedParentTieLineFit(
        source=row,
        fit_kind="activity_augmented_parent_tie_line_fit",
        parent_number_fractions=parent.copy(),
        reconstructed_parent_fractions=reconstructed.copy(),
        lever_rule_residuals=residual.copy(),
        best_phase_fraction=phase_fraction,
        phase_fraction_identifiability=identifiability,
        max_abs_lever_rule_residual=max_abs,
        l2_lever_rule_residual=l2,
        on_tie_line=bool(max_abs < tol),
        tolerance=tol,
        next_problem="solve_parent_controlled_augmented_binodal",
        interpretation=(
            "This diagnostic projects an external normalized parent length "
            "distribution onto the current augmented isotropic-nematic "
            "tie-line. A nonzero residual means the parent cannot be explained "
            "by only changing the phase fraction on this fixed tie-line, so a "
            "parent-controlled binodal continuation must move the phase states."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_scan(
    table: Chapter5LandauSeededActivityAugmentedBinodalPhaseTable,
    parent_number_fractions: np.ndarray,
    tolerance: float = 1e-8,
) -> Chapter5LandauSeededActivityAugmentedParentTieLineScan:
    """Fit an external parent distribution to every activity tie-line row."""

    if not table.rows:
        raise ValueError("table must contain at least one row")
    fits = tuple(
        diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit(
            row,
            parent_number_fractions=parent_number_fractions,
            tolerance=tolerance,
        )
        for row in table.rows
    )
    distances = np.asarray([fit.l2_lever_rule_residual for fit in fits], dtype=float)
    max_abs = np.asarray([fit.max_abs_lever_rule_residual for fit in fits], dtype=float)
    best_index = int(np.argmin(distances))
    best = fits[best_index]
    activities = np.asarray([row.activity for row in table.rows], dtype=float)
    return Chapter5LandauSeededActivityAugmentedParentTieLineScan(
        source=table,
        scan_kind="activity_augmented_parent_tie_line_scan",
        parent_number_fractions=best.parent_number_fractions.copy(),
        fits=fits,
        activity_values=activities,
        tie_line_distances=distances,
        max_abs_lever_rule_residuals=max_abs,
        best_fit=best,
        best_row_index=best_index,
        best_activity=float(activities[best_index]),
        best_phase_fraction=best.best_phase_fraction,
        best_l2_lever_rule_residual=best.l2_lever_rule_residual,
        best_max_abs_lever_rule_residual=best.max_abs_lever_rule_residual,
        on_any_tie_line=bool(any(fit.on_tie_line for fit in fits)),
        tolerance=best.tolerance,
        next_problem="continue_parent_activity_to_reduce_tie_line_distance",
        interpretation=(
            "This scan projects one external parent length distribution onto "
            "each resolved activity tie-line and selects the nearest row. It "
            "is a parent-controlled diagnostic: if no row is on-tie, the "
            "activity and phase states must move rather than only adjusting "
            "phase fraction."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_family_scan(
    table: Chapter5LandauSeededActivityAugmentedBinodalPhaseTable,
    target_row_index: int,
    parent_phase_fractions: Sequence[float],
    tolerance: float = 1e-8,
) -> Chapter5LandauSeededActivityAugmentedParentTieLineFamilyScan:
    """Scan a controlled family of parents lying on one resolved tie-line."""

    if not table.rows:
        raise ValueError("table must contain at least one row")
    row_index = int(target_row_index)
    if row_index < 0 or row_index >= len(table.rows):
        raise ValueError("target_row_index must select one table row")
    phase_fractions = np.asarray(parent_phase_fractions, dtype=float)
    if phase_fractions.ndim != 1 or phase_fractions.size == 0:
        raise ValueError("parent_phase_fractions must be a nonempty one-dimensional sequence")
    if np.any(~np.isfinite(phase_fractions)):
        raise ValueError("parent_phase_fractions must be finite")
    if np.any((phase_fractions < 0.0) | (phase_fractions > 1.0)):
        raise ValueError("parent_phase_fractions must lie between 0 and 1")

    target_row = table.rows[row_index]
    isotropic = np.asarray(target_row.isotropic_number_fractions, dtype=float)
    nematic = np.asarray(target_row.nematic_number_fractions, dtype=float)
    scans = tuple(
        diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_scan(
            table,
            parent_number_fractions=(1.0 - phase_fraction) * isotropic
            + phase_fraction * nematic,
            tolerance=tolerance,
        )
        for phase_fraction in phase_fractions
    )
    best_row_indices = np.asarray([scan.best_row_index for scan in scans], dtype=int)
    best_activities = np.asarray([scan.best_activity for scan in scans], dtype=float)
    best_phase_fractions = np.asarray(
        [scan.best_phase_fraction for scan in scans], dtype=float
    )
    best_l2 = np.asarray(
        [scan.best_l2_lever_rule_residual for scan in scans], dtype=float
    )
    best_max_abs = np.asarray(
        [scan.best_max_abs_lever_rule_residual for scan in scans], dtype=float
    )
    on_tie = np.asarray([scan.on_any_tie_line for scan in scans], dtype=bool)
    monotone = bool(
        phase_fractions.size < 2
        or np.all(np.diff(best_phase_fractions) >= -float(tolerance))
    )
    return Chapter5LandauSeededActivityAugmentedParentTieLineFamilyScan(
        source=table,
        family_kind="activity_augmented_parent_tie_line_family_scan",
        target_row_index=row_index,
        target_activity=float(target_row.activity),
        parent_phase_fractions=phase_fractions.copy(),
        scans=scans,
        best_row_indices=best_row_indices,
        best_activities=best_activities,
        best_phase_fractions=best_phase_fractions,
        best_l2_lever_rule_residuals=best_l2,
        best_max_abs_lever_rule_residuals=best_max_abs,
        on_tie_line_flags=on_tie,
        max_best_l2_lever_rule_residual=float(np.max(best_l2)),
        max_best_abs_lever_rule_residual=float(np.max(best_max_abs)),
        monotone_phase_fraction_recovered=monotone,
        tolerance=float(tolerance),
        next_problem="continue_external_parent_composition_or_activity",
        interpretation=(
            "This family scan turns a single activity tie-line into a "
            "controlled parent path and checks whether the table recovers the "
            "same activity row and phase fraction for each parent. It is a "
            "finite-dimensional lever-rule closure test before moving to "
            "external parent composition or activity continuation."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
    table: Chapter5LandauSeededActivityAugmentedBinodalPhaseTable,
    parent_number_fractions: np.ndarray,
    tolerance: float = 1e-8,
    interpolation_grid_size: int = 1001,
) -> Chapter5LandauSeededActivityAugmentedParentActivityInterpolationScan:
    """Fit a parent by interpolating adjacent activity tie-lines."""

    if len(table.rows) < 2:
        raise ValueError("table must contain at least two rows")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    grid_size = int(interpolation_grid_size)
    if grid_size < 2:
        raise ValueError("interpolation_grid_size must be at least 2")

    parent = np.asarray(parent_number_fractions, dtype=float)
    reference_shape = np.asarray(table.rows[0].isotropic_number_fractions).shape
    if parent.shape != reference_shape:
        raise ValueError("parent_number_fractions must match the row length grid")
    if np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be finite and positive")
    parent = parent / float(np.sum(parent))

    best_interval = -1
    best_t = 0.0
    best_phi = 0.0
    best_l2 = np.inf
    best_max_abs = np.inf
    best_reconstructed = None
    best_residual = None
    interval_l2 = []
    interval_max_abs = []
    t_grid = np.linspace(0.0, 1.0, grid_size)

    for interval_index, (left, right) in enumerate(zip(table.rows[:-1], table.rows[1:])):
        if left.activity <= 0.0 or right.activity <= 0.0:
            raise ValueError("activity values must be positive for log interpolation")
        left_iso = np.asarray(left.isotropic_number_fractions, dtype=float)
        left_nem = np.asarray(left.nematic_number_fractions, dtype=float)
        right_iso = np.asarray(right.isotropic_number_fractions, dtype=float)
        right_nem = np.asarray(right.nematic_number_fractions, dtype=float)
        if (
            left_iso.shape != reference_shape
            or left_nem.shape != reference_shape
            or right_iso.shape != reference_shape
            or right_nem.shape != reference_shape
        ):
            raise ValueError("all table rows must share the same length grid")

        interval_best_l2 = np.inf
        interval_best_max_abs = np.inf
        for t_value in t_grid:
            t = float(t_value)
            isotropic = (1.0 - t) * left_iso + t * right_iso
            nematic = (1.0 - t) * left_nem + t * right_nem
            direction = nematic - isotropic
            denominator = float(np.dot(direction, direction))
            if denominator <= np.finfo(float).tiny:
                phase_fraction = 0.5
            else:
                phase_fraction = float(np.dot(parent - isotropic, direction) / denominator)
                phase_fraction = min(1.0, max(0.0, phase_fraction))
            reconstructed = (1.0 - phase_fraction) * isotropic + phase_fraction * nematic
            residual = reconstructed - parent
            l2 = float(np.linalg.norm(residual))
            max_abs = float(np.max(np.abs(residual)))
            if l2 < interval_best_l2:
                interval_best_l2 = l2
                interval_best_max_abs = max_abs
            if l2 < best_l2:
                best_interval = interval_index
                best_t = t
                best_phi = phase_fraction
                best_l2 = l2
                best_max_abs = max_abs
                best_reconstructed = reconstructed.copy()
                best_residual = residual.copy()
        interval_l2.append(interval_best_l2)
        interval_max_abs.append(interval_best_max_abs)

    if best_reconstructed is None or best_residual is None:
        raise RuntimeError("no activity interpolation candidate was evaluated")
    lower = table.rows[best_interval]
    upper = table.rows[best_interval + 1]
    log_activity = (1.0 - best_t) * np.log(lower.activity) + best_t * np.log(upper.activity)
    return Chapter5LandauSeededActivityAugmentedParentActivityInterpolationScan(
        source=table,
        scan_kind="activity_augmented_parent_activity_interpolation_scan",
        parent_number_fractions=parent.copy(),
        best_interval_index=best_interval,
        lower_activity=float(lower.activity),
        upper_activity=float(upper.activity),
        best_interpolation_fraction=best_t,
        best_activity=float(np.exp(log_activity)),
        best_phase_fraction=best_phi,
        reconstructed_parent_fractions=best_reconstructed,
        lever_rule_residuals=best_residual,
        interval_l2_lever_rule_residuals=np.asarray(interval_l2, dtype=float),
        interval_max_abs_lever_rule_residuals=np.asarray(interval_max_abs, dtype=float),
        best_l2_lever_rule_residual=best_l2,
        best_max_abs_lever_rule_residual=best_max_abs,
        on_interpolated_tie_line=bool(best_max_abs < tol),
        tolerance=tol,
        interpolation_grid_size=grid_size,
        next_problem="use_interpolated_activity_as_parent_binodal_continuation_seed",
        interpretation=(
            "This diagnostic fits an external parent to a continuous, "
            "log-activity interpolation between adjacent resolved activity "
            "tie-lines. A small residual gives an activity and phase-fraction "
            "seed for the next parent-controlled binodal continuation; a large "
            "residual indicates the phase states must be recomputed rather "
            "than interpolated."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    interval_indices: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation:
    """Run activity continuation seeded by the previous corrected state."""

    if not interval_indices:
        raise ValueError("interval_indices must be nonempty")
    points = []
    previous_corrected_state: Optional[np.ndarray] = None
    previous_local_state: Optional[np.ndarray] = None
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    for interval_index in interval_indices:
        index = int(interval_index)
        if index < 0 or index >= len(tangent.intervals):
            raise ValueError("interval index is out of range")
        interval = tangent.intervals[index]
        target_activity = float(np.sqrt(interval.start.activity * interval.end.activity))
        prediction = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
            tangent,
            target_activity=target_activity,
            interval_index=index,
        )
        low_order = _source_chain_with_attribute(interval.end.source, "modal_root")
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
        )
        isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
            field=low_order.modal_root.residual.field,
            beta_lambda_1=low_order.modal_root.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        residual_replay = (
            diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
                prediction,
                isotropic_diagnostic=isotropic_diagnostic,
                nematic_diagnostic=nematic_diagnostic,
            )
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in log",
                category=RuntimeWarning,
            )
            correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
                residual_replay,
                isotropic_diagnostic=isotropic_diagnostic,
                nematic_diagnostic=nematic_diagnostic,
                tolerance=correction_tolerance,
                max_iterations=correction_max_iterations,
            )
        boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
            correction
        )
        gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
            boundary
        )
        update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
            gap,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
        )
        local_state = _chapter5_activity_coupled_modal_state_vector(update)
        if previous_corrected_state is None or previous_local_state is None:
            initial_state = None
            source_name = "local_update_state"
        else:
            initial_state = local_state + previous_corrected_state - previous_local_state
            source_name = "previous_corrected_delta_state"
        iteration = diagnose_chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            initial_state_vector=initial_state,
            initial_state_source=source_name,
        )
        previous_corrected_state = iteration.final_state_vector.copy()
        previous_local_state = local_state.copy()

        lengths = np.asarray(update.updated_cloud.lengths, dtype=float)
        length_count = lengths.size
        final_state = iteration.final_state_vector
        cloud_counts = np.exp(final_state[:length_count])
        shadow_counts = np.exp(final_state[length_count : 2 * length_count])
        cloud_mean = float(np.dot(lengths, cloud_counts) / np.sum(cloud_counts))
        shadow_mean = float(np.dot(lengths, shadow_counts) / np.sum(shadow_counts))
        if update.source.source.cloud_shadow.cloud_phase == "nematic":
            nematic_mean = cloud_mean
            isotropic_mean = shadow_mean
        else:
            nematic_mean = shadow_mean
            isotropic_mean = cloud_mean
        fractionation_ratio = float(nematic_mean / isotropic_mean)
        points.append(
            Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint(
                interval_index=index,
                target_activity=target_activity,
                cloud_phase=update.source.source.cloud_shadow.cloud_phase,
                shadow_phase=update.source.source.cloud_shadow.shadow_phase,
                iteration=iteration,
                lengths=lengths.copy(),
                cloud_aggregate_densities=cloud_counts.copy(),
                shadow_aggregate_densities=shadow_counts.copy(),
                cloud_mean_length=cloud_mean,
                shadow_mean_length=shadow_mean,
                nematic_mean_length=nematic_mean,
                isotropic_mean_length=isotropic_mean,
                fractionation_ratio=fractionation_ratio,
                final_scaled_residual=float(iteration.scaled_residual_history[-1]),
                final_max_abs_residual=iteration.final.max_abs_residual,
                final_max_abs_cloud_shadow_residual=(
                    iteration.final.max_abs_cloud_shadow_residual
                ),
                final_max_abs_modal_residual=iteration.final.max_abs_modal_residual,
                final_max_abs_stationarity_residual=(
                    iteration.final.max_abs_stationarity_residual
                ),
            )
        )

    point_tuple = tuple(points)
    activities = np.asarray([point.target_activity for point in point_tuple], dtype=float)
    fractionation = np.asarray(
        [point.fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    cloud_means = np.asarray([point.cloud_mean_length for point in point_tuple], dtype=float)
    shadow_means = np.asarray([point.shadow_mean_length for point in point_tuple], dtype=float)

    return Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation(
        source=tangent,
        continuation_kind=(
            "predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
        ),
        points=point_tuple,
        activity_values=activities,
        fractionation_ratios=fractionation,
        cloud_mean_lengths=cloud_means,
        shadow_mean_lengths=shadow_means,
        max_final_scaled_residual=float(
            max(point.final_scaled_residual for point in point_tuple)
        ),
        max_final_cloud_shadow_residual=float(
            max(point.final_max_abs_cloud_shadow_residual for point in point_tuple)
        ),
        max_final_modal_residual=float(
            max(point.final_max_abs_modal_residual for point in point_tuple)
        ),
        max_final_stationarity_residual=float(
            max(point.final_max_abs_stationarity_residual for point in point_tuple)
        ),
        next_problem="extend_predictor_corrector_activity_branch",
        interpretation=(
            "This diagnostic applies the same iterated scaled corrector along "
            "activity midpoints, but seeds each point after the first from the "
            "previous corrected state's displacement from its local activity "
            "state. It is the predictor-corrector scaffold for a full activity "
            "cloud-shadow/modal branch."
        ),
    )


def diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    target_activities: Sequence[float],
    interval_indices: Sequence[int],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation:
    """Run the predictor-corrector at explicitly requested activities."""

    targets = np.asarray(target_activities, dtype=float)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("target_activities must be a nonempty one-dimensional sequence")
    if np.any(~np.isfinite(targets)) or np.any(targets <= 0.0):
        raise ValueError("target_activities must be finite and positive")
    indices = tuple(int(index) for index in interval_indices)
    if len(indices) != targets.size:
        raise ValueError("interval_indices must match target_activities")

    points = []
    previous_corrected_state: Optional[np.ndarray] = None
    previous_local_state: Optional[np.ndarray] = None
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    for target_activity, index in zip(targets, indices):
        if index < 0 or index >= len(tangent.intervals):
            raise ValueError("interval index is out of range")
        interval = tangent.intervals[index]
        prediction = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
            tangent,
            target_activity=float(target_activity),
            interval_index=index,
        )
        low_order = _source_chain_with_attribute(interval.end.source, "modal_root")
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
        )
        isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=low_order.d_rho,
            lmax=lmax,
            field=low_order.modal_root.residual.field,
            beta_lambda_1=low_order.modal_root.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        residual_replay = (
            diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
                prediction,
                isotropic_diagnostic=isotropic_diagnostic,
                nematic_diagnostic=nematic_diagnostic,
            )
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in log",
                category=RuntimeWarning,
            )
            correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
                residual_replay,
                isotropic_diagnostic=isotropic_diagnostic,
                nematic_diagnostic=nematic_diagnostic,
                tolerance=correction_tolerance,
                max_iterations=correction_max_iterations,
            )
        boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
            correction
        )
        gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
            boundary
        )
        update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
            gap,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
        )
        local_state = _chapter5_activity_coupled_modal_state_vector(update)
        if previous_corrected_state is None or previous_local_state is None:
            initial_state = None
            source_name = "local_update_state"
        else:
            initial_state = local_state + previous_corrected_state - previous_local_state
            source_name = "previous_corrected_delta_state"
        iteration = diagnose_chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            initial_state_vector=initial_state,
            initial_state_source=source_name,
        )
        previous_corrected_state = iteration.final_state_vector.copy()
        previous_local_state = local_state.copy()

        lengths = np.asarray(update.updated_cloud.lengths, dtype=float)
        length_count = lengths.size
        final_state = iteration.final_state_vector
        cloud_counts = np.exp(final_state[:length_count])
        shadow_counts = np.exp(final_state[length_count : 2 * length_count])
        cloud_mean = float(np.dot(lengths, cloud_counts) / np.sum(cloud_counts))
        shadow_mean = float(np.dot(lengths, shadow_counts) / np.sum(shadow_counts))
        if update.source.source.cloud_shadow.cloud_phase == "nematic":
            nematic_mean = cloud_mean
            isotropic_mean = shadow_mean
        else:
            nematic_mean = shadow_mean
            isotropic_mean = cloud_mean
        fractionation_ratio = float(nematic_mean / isotropic_mean)
        points.append(
            Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuationPoint(
                interval_index=index,
                target_activity=float(target_activity),
                cloud_phase=update.source.source.cloud_shadow.cloud_phase,
                shadow_phase=update.source.source.cloud_shadow.shadow_phase,
                iteration=iteration,
                lengths=lengths.copy(),
                cloud_aggregate_densities=cloud_counts.copy(),
                shadow_aggregate_densities=shadow_counts.copy(),
                cloud_mean_length=cloud_mean,
                shadow_mean_length=shadow_mean,
                nematic_mean_length=nematic_mean,
                isotropic_mean_length=isotropic_mean,
                fractionation_ratio=fractionation_ratio,
                final_scaled_residual=float(iteration.scaled_residual_history[-1]),
                final_max_abs_residual=iteration.final.max_abs_residual,
                final_max_abs_cloud_shadow_residual=(
                    iteration.final.max_abs_cloud_shadow_residual
                ),
                final_max_abs_modal_residual=iteration.final.max_abs_modal_residual,
                final_max_abs_stationarity_residual=(
                    iteration.final.max_abs_stationarity_residual
                ),
            )
        )

    point_tuple = tuple(points)
    activities = np.asarray([point.target_activity for point in point_tuple], dtype=float)
    fractionation = np.asarray(
        [point.fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    cloud_means = np.asarray([point.cloud_mean_length for point in point_tuple], dtype=float)
    shadow_means = np.asarray([point.shadow_mean_length for point in point_tuple], dtype=float)

    return Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation(
        source=tangent,
        continuation_kind=(
            "targeted_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
        ),
        points=point_tuple,
        activity_values=activities,
        fractionation_ratios=fractionation,
        cloud_mean_lengths=cloud_means,
        shadow_mean_lengths=shadow_means,
        max_final_scaled_residual=float(
            max(point.final_scaled_residual for point in point_tuple)
        ),
        max_final_cloud_shadow_residual=float(
            max(point.final_max_abs_cloud_shadow_residual for point in point_tuple)
        ),
        max_final_modal_residual=float(
            max(point.final_max_abs_modal_residual for point in point_tuple)
        ),
        max_final_stationarity_residual=float(
            max(point.final_max_abs_stationarity_residual for point in point_tuple)
        ),
        next_problem="evaluate_targeted_parent_activity_seed",
        interpretation=(
            "This continuation runs the existing predictor-corrector at "
            "explicit target activities instead of fixed interval midpoints. "
            "It is the nonlinear residual bridge needed after an external "
            "parent interpolation scan proposes a continuous activity seed."
        ),
    )


def diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    phase_fraction_seed: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    target_activities: Sequence[float],
    interval_indices: Sequence[int],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    augmented_max_iterations: int = 4,
    tolerance: float = 1e-7,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededTargetedParentActivityCorrectorScan:
    """Scan explicit activities with the external-parent augmented corrector."""

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    phase_seed = float(phase_fraction_seed)
    if not np.isfinite(phase_seed) or not 0.0 < phase_seed < 1.0:
        raise ValueError("phase_fraction_seed must be finite and between 0 and 1")
    targets = np.asarray(target_activities, dtype=float)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("target_activities must be a nonempty one-dimensional sequence")
    if np.any(~np.isfinite(targets)) or np.any(targets <= 0.0):
        raise ValueError("target_activities must be finite and positive")
    indices = np.asarray([int(index) for index in interval_indices], dtype=int)
    if indices.shape != targets.shape:
        raise ValueError("interval_indices must match target_activities")

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    points = []
    for target_activity, interval_index in zip(targets, indices):
        targeted = diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation(
            tangent,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            target_activities=(float(target_activity),),
            interval_indices=(int(interval_index),),
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
        )
        point = targeted.points[0]
        update = point.iteration.source
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=update.base_d_rho,
            lmax=lmax,
        )
        isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=update.base_d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        augmented = diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector(
            update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            lmax=lmax,
            degrees=degrees,
            initial_state_vector=point.iteration.final_state_vector,
            initial_phase_fraction_logit=_logit(phase_seed),
            parent_number_fractions=parent,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=augmented_max_iterations,
            tolerance=tolerance,
        )
        points.append(
            Chapter5LandauSeededTargetedParentActivityCorrectorScanPoint(
                target_activity=float(target_activity),
                interval_index=int(interval_index),
                targeted=targeted,
                augmented=augmented,
                targeted_final_scaled_residual=targeted.max_final_scaled_residual,
                targeted_cloud_shadow_residual=targeted.max_final_cloud_shadow_residual,
                targeted_modal_residual=targeted.max_final_modal_residual,
                targeted_stationarity_residual=targeted.max_final_stationarity_residual,
                augmented_initial_max_abs_residual=augmented.initial_max_abs_residual,
                augmented_final_max_abs_residual=augmented.final_max_abs_residual,
                augmented_final_lever_rule_residual=(
                    augmented.final.max_abs_lever_rule_residual
                ),
                augmented_final_coupled_residual=augmented.final.max_abs_coupled_residual,
                augmented_final_phase_fraction=augmented.final.phase_fraction,
                augmented_converged=augmented.converged,
            )
        )

    point_tuple = tuple(points)
    lever = np.asarray(
        [point.augmented_final_lever_rule_residual for point in point_tuple],
        dtype=float,
    )
    augmented_residuals = np.asarray(
        [point.augmented_final_max_abs_residual for point in point_tuple],
        dtype=float,
    )
    coupled = np.asarray(
        [point.augmented_final_coupled_residual for point in point_tuple],
        dtype=float,
    )
    best_index = int(np.argmin(lever))
    best = point_tuple[best_index]
    return Chapter5LandauSeededTargetedParentActivityCorrectorScan(
        source=tangent,
        scan_kind="targeted_parent_activity_corrector_scan",
        parent_number_fractions=parent.copy(),
        phase_fraction_seed=phase_seed,
        points=point_tuple,
        target_activities=targets.copy(),
        interval_indices=indices.copy(),
        lever_rule_residuals=lever,
        augmented_residuals=augmented_residuals,
        coupled_residuals=coupled,
        best_index=best_index,
        best_point=best,
        best_target_activity=best.target_activity,
        best_lever_rule_residual=float(lever[best_index]),
        best_augmented_residual=float(augmented_residuals[best_index]),
        best_coupled_residual=float(coupled[best_index]),
        next_problem="root_solve_activity_with_external_parent_lever_rule",
        interpretation=(
            "This scan treats activity as an outer variable for a fixed "
            "external parent. Each point runs the targeted nonlinear "
            "cloud-shadow/modal corrector and then the augmented parent "
            "corrector, so the selected activity is based on the remaining "
            "lever-rule residual after nonlinear phase-state correction."
        ),
    )


def diagnose_chapter5_landau_seeded_targeted_parent_activity_phase_corrector_grid(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    phase_fraction_seeds: Sequence[float],
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    target_activities: Sequence[float],
    interval_indices: Sequence[int],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 4,
    augmented_max_iterations: int = 4,
    tolerance: float = 1e-7,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededTargetedParentActivityPhaseCorrectorGrid:
    """Scan activity and phase-fraction seeds for the external-parent residual."""

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    phase_seeds = np.asarray(phase_fraction_seeds, dtype=float)
    if phase_seeds.ndim != 1 or phase_seeds.size == 0:
        raise ValueError("phase_fraction_seeds must be a nonempty one-dimensional sequence")
    if np.any(~np.isfinite(phase_seeds)) or np.any(
        (phase_seeds <= 0.0) | (phase_seeds >= 1.0)
    ):
        raise ValueError("phase_fraction_seeds must be finite and strictly between 0 and 1")
    targets = np.asarray(target_activities, dtype=float)
    indices = np.asarray([int(index) for index in interval_indices], dtype=int)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("target_activities must be a nonempty one-dimensional sequence")
    if indices.shape != targets.shape:
        raise ValueError("interval_indices must match target_activities")

    scans = tuple(
        diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan(
            tangent,
            parent_number_fractions=parent,
            phase_fraction_seed=float(phase_seed),
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            target_activities=targets,
            interval_indices=indices,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            augmented_max_iterations=augmented_max_iterations,
            tolerance=tolerance,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
        )
        for phase_seed in phase_seeds
    )
    lever = np.vstack([scan.lever_rule_residuals for scan in scans])
    coupled = np.vstack([scan.coupled_residuals for scan in scans])
    augmented = np.vstack([scan.augmented_residuals for scan in scans])
    balanced = np.maximum(lever, coupled)
    flat_best = int(np.argmin(balanced))
    best_phase_index, best_activity_index = np.unravel_index(flat_best, balanced.shape)
    best_scan = scans[int(best_phase_index)]
    best_point = best_scan.points[int(best_activity_index)]
    return Chapter5LandauSeededTargetedParentActivityPhaseCorrectorGrid(
        source=tangent,
        grid_kind="targeted_parent_activity_phase_corrector_grid",
        parent_number_fractions=parent.copy(),
        phase_fraction_seeds=phase_seeds.copy(),
        target_activities=targets.copy(),
        interval_indices=indices.copy(),
        scans=scans,
        lever_rule_residuals=lever,
        coupled_residuals=coupled,
        augmented_residuals=augmented,
        balanced_residuals=balanced,
        point_count=int(lever.size),
        best_phase_seed_index=int(best_phase_index),
        best_activity_index=int(best_activity_index),
        best_scan=best_scan,
        best_point=best_point,
        best_phase_fraction_seed=float(phase_seeds[best_phase_index]),
        best_target_activity=best_point.target_activity,
        best_lever_rule_residual=best_point.augmented_final_lever_rule_residual,
        best_coupled_residual=best_point.augmented_final_coupled_residual,
        best_augmented_residual=best_point.augmented_final_max_abs_residual,
        best_balanced_residual=float(balanced[best_phase_index, best_activity_index]),
        next_problem="solve_joint_activity_phase_parent_residual",
        interpretation=(
            "This grid treats activity and the parent phase-fraction seed as "
            "outer variables. It records the remaining external-parent lever "
            "residual and the coupled phase residual after each nonlinear "
            "corrector, selecting the point with the smallest max of those two "
            "blocks as a seed for a true joint root solve."
        ),
    )


def diagnose_chapter5_landau_seeded_outer_activity_phase_gauss_newton_step(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    initial_phase_fraction_seed: float,
    interval_index: int,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    outer_finite_difference_step: float = 1e-3,
    max_iterations: int = 4,
    augmented_max_iterations: int = 4,
    tolerance: float = 1e-7,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep:
    """Take one outer Gauss-Newton step over activity and phase seed."""

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    activity0 = float(initial_target_activity)
    if not np.isfinite(activity0) or activity0 <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    phase0 = float(initial_phase_fraction_seed)
    if not np.isfinite(phase0) or not 0.0 < phase0 < 1.0:
        raise ValueError("initial_phase_fraction_seed must be finite and between 0 and 1")
    fd = float(outer_finite_difference_step)
    if not np.isfinite(fd) or fd <= 0.0:
        raise ValueError("outer_finite_difference_step must be finite and positive")
    interval = int(interval_index)

    def evaluate_unknown(
        unknown: np.ndarray,
    ) -> Tuple[Chapter5LandauSeededTargetedParentActivityCorrectorScan, np.ndarray]:
        log_activity = float(unknown[0])
        phase_fraction = _stable_sigmoid(float(unknown[1]))
        scan = diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan(
            tangent,
            parent_number_fractions=parent,
            phase_fraction_seed=phase_fraction,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            target_activities=(float(np.exp(log_activity)),),
            interval_indices=(interval,),
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            augmented_max_iterations=augmented_max_iterations,
            tolerance=tolerance,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
        )
        residual = np.asarray(scan.best_point.augmented.final.residual_vector, dtype=float)
        return scan, residual

    x0 = np.asarray([np.log(activity0), _logit(phase0)], dtype=float)
    initial_scan, r0 = evaluate_unknown(x0)
    jacobian = np.empty((r0.size, 2), dtype=float)
    for column in range(2):
        shifted = x0.copy()
        shifted[column] += fd
        _, residual_shifted = evaluate_unknown(shifted)
        jacobian[:, column] = (residual_shifted - r0) / fd

    step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
    initial_balanced = float(
        max(initial_scan.best_lever_rule_residual, initial_scan.best_coupled_residual)
    )
    accepted_scan = initial_scan
    accepted_residual = r0.copy()
    accepted_unknown = x0.copy()
    accepted_damping = 0.0
    step_accepted = False
    accepted_balanced = initial_balanced
    for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
        candidate_unknown = x0 + float(damping) * step
        phase_candidate = _stable_sigmoid(float(candidate_unknown[1]))
        if not 0.0 < phase_candidate < 1.0:
            continue
        try:
            candidate_scan, candidate_residual = evaluate_unknown(candidate_unknown)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        candidate_balanced = float(
            max(candidate_scan.best_lever_rule_residual, candidate_scan.best_coupled_residual)
        )
        if candidate_balanced <= accepted_balanced:
            accepted_scan = candidate_scan
            accepted_residual = candidate_residual.copy()
            accepted_unknown = candidate_unknown.copy()
            accepted_damping = float(damping)
            accepted_balanced = candidate_balanced
            step_accepted = True
            break

    return Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep(
        source=tangent,
        step_kind="outer_activity_phase_gauss_newton_step",
        parent_number_fractions=parent.copy(),
        interval_index=interval,
        initial_unknown_vector=x0.copy(),
        accepted_unknown_vector=accepted_unknown.copy(),
        initial_target_activity=activity0,
        accepted_target_activity=float(np.exp(accepted_unknown[0])),
        initial_phase_fraction_seed=phase0,
        accepted_phase_fraction_seed=_stable_sigmoid(float(accepted_unknown[1])),
        initial_scan=initial_scan,
        accepted_scan=accepted_scan,
        initial_residual_vector=r0.copy(),
        accepted_residual_vector=accepted_residual.copy(),
        jacobian=jacobian.copy(),
        jacobian_shape=(int(jacobian.shape[0]), int(jacobian.shape[1])),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        step_accepted=step_accepted,
        initial_lever_rule_residual=initial_scan.best_lever_rule_residual,
        accepted_lever_rule_residual=accepted_scan.best_lever_rule_residual,
        initial_coupled_residual=initial_scan.best_coupled_residual,
        accepted_coupled_residual=accepted_scan.best_coupled_residual,
        initial_balanced_residual=initial_balanced,
        accepted_balanced_residual=accepted_balanced,
        next_problem="iterate_outer_activity_phase_parent_root",
        interpretation=(
            "This diagnostic lifts the external-parent problem from manual "
            "activity/phase scans to a finite-difference outer Gauss-Newton "
            "step. The inner evaluation still runs the nonlinear phase-state "
            "and augmented parent correctors; the outer step only proposes "
            "new activity and phase-fraction seed values."
        ),
    )


def diagnose_chapter5_landau_seeded_bounded_outer_activity_phase_gauss_newton_step(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    initial_phase_fraction_seed: float,
    interval_index: int,
    phase_fraction_bounds: Tuple[float, float],
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    outer_finite_difference_step: float = 1e-3,
    max_iterations: int = 4,
    augmented_max_iterations: int = 4,
    tolerance: float = 1e-7,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep:
    """Outer Gauss-Newton step with an interior phase-fraction line search."""

    lower_bound = float(phase_fraction_bounds[0])
    upper_bound = float(phase_fraction_bounds[1])
    if (
        not np.isfinite(lower_bound)
        or not np.isfinite(upper_bound)
        or not 0.0 < lower_bound < upper_bound < 1.0
    ):
        raise ValueError("phase_fraction_bounds must lie strictly inside (0, 1)")
    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    activity0 = float(initial_target_activity)
    if not np.isfinite(activity0) or activity0 <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    phase0 = float(initial_phase_fraction_seed)
    if not np.isfinite(phase0) or not lower_bound <= phase0 <= upper_bound:
        raise ValueError("initial_phase_fraction_seed must lie inside phase_fraction_bounds")
    fd = float(outer_finite_difference_step)
    if not np.isfinite(fd) or fd <= 0.0:
        raise ValueError("outer_finite_difference_step must be finite and positive")
    interval = int(interval_index)

    def evaluate_unknown(
        unknown: np.ndarray,
    ) -> Tuple[Chapter5LandauSeededTargetedParentActivityCorrectorScan, np.ndarray]:
        phase_fraction = _stable_sigmoid(float(unknown[1]))
        scan = diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan(
            tangent,
            parent_number_fractions=parent,
            phase_fraction_seed=phase_fraction,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            target_activities=(float(np.exp(float(unknown[0]))),),
            interval_indices=(interval,),
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            augmented_max_iterations=augmented_max_iterations,
            tolerance=tolerance,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
        )
        residual = np.asarray(scan.best_point.augmented.final.residual_vector, dtype=float)
        return scan, residual

    x0 = np.asarray([np.log(activity0), _logit(phase0)], dtype=float)
    initial_scan, r0 = evaluate_unknown(x0)
    jacobian = np.empty((r0.size, 2), dtype=float)
    for column in range(2):
        shifted = x0.copy()
        shifted[column] += fd
        _, residual_shifted = evaluate_unknown(shifted)
        jacobian[:, column] = (residual_shifted - r0) / fd

    step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
    initial_balanced = float(
        max(initial_scan.best_lever_rule_residual, initial_scan.best_coupled_residual)
    )
    accepted_scan = initial_scan
    accepted_residual = r0.copy()
    accepted_unknown = x0.copy()
    accepted_damping = 0.0
    step_accepted = False
    accepted_balanced = initial_balanced
    damping_values = (
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
        0.001953125,
        0.0009765625,
    )
    for damping in damping_values:
        candidate_unknown = x0 + float(damping) * step
        phase_candidate = _stable_sigmoid(float(candidate_unknown[1]))
        if not lower_bound <= phase_candidate <= upper_bound:
            continue
        try:
            candidate_scan, candidate_residual = evaluate_unknown(candidate_unknown)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        candidate_balanced = float(
            max(candidate_scan.best_lever_rule_residual, candidate_scan.best_coupled_residual)
        )
        if candidate_balanced <= accepted_balanced:
            accepted_scan = candidate_scan
            accepted_residual = candidate_residual.copy()
            accepted_unknown = candidate_unknown.copy()
            accepted_damping = float(damping)
            accepted_balanced = candidate_balanced
            step_accepted = True
            break

    return Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep(
        source=tangent,
        step_kind="bounded_outer_activity_phase_gauss_newton_step",
        parent_number_fractions=parent.copy(),
        interval_index=interval,
        initial_unknown_vector=x0.copy(),
        accepted_unknown_vector=accepted_unknown.copy(),
        initial_target_activity=activity0,
        accepted_target_activity=float(np.exp(accepted_unknown[0])),
        initial_phase_fraction_seed=phase0,
        accepted_phase_fraction_seed=_stable_sigmoid(float(accepted_unknown[1])),
        initial_scan=initial_scan,
        accepted_scan=accepted_scan,
        initial_residual_vector=r0.copy(),
        accepted_residual_vector=accepted_residual.copy(),
        jacobian=jacobian.copy(),
        jacobian_shape=(int(jacobian.shape[0]), int(jacobian.shape[1])),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        step_accepted=step_accepted,
        initial_lever_rule_residual=initial_scan.best_lever_rule_residual,
        accepted_lever_rule_residual=accepted_scan.best_lever_rule_residual,
        initial_coupled_residual=initial_scan.best_coupled_residual,
        accepted_coupled_residual=accepted_scan.best_coupled_residual,
        initial_balanced_residual=initial_balanced,
        accepted_balanced_residual=accepted_balanced,
        next_problem="iterate_bounded_outer_activity_phase_parent_root",
        interpretation=(
            "This bounded variant uses the same outer finite-difference "
            "Gauss-Newton direction as the unconstrained diagnostic, but its "
            "line search rejects candidates whose phase-fraction seed leaves "
            "the prescribed interior interval."
        ),
    )


def diagnose_chapter5_landau_seeded_phase_anchored_outer_activity_phase_gauss_newton_step(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    initial_phase_fraction_seed: float,
    interval_index: int,
    phase_fraction_anchor: float,
    phase_anchor_weight: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    outer_finite_difference_step: float = 1e-3,
    max_iterations: int = 4,
    augmented_max_iterations: int = 4,
    tolerance: float = 1e-7,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
) -> Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep:
    """Outer step with an explicit phase-fraction anchor residual."""

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))
    activity0 = float(initial_target_activity)
    if not np.isfinite(activity0) or activity0 <= 0.0:
        raise ValueError("initial_target_activity must be finite and positive")
    phase0 = float(initial_phase_fraction_seed)
    anchor = float(phase_fraction_anchor)
    if not np.isfinite(phase0) or not 0.0 < phase0 < 1.0:
        raise ValueError("initial_phase_fraction_seed must be finite and between 0 and 1")
    if not np.isfinite(anchor) or not 0.0 < anchor < 1.0:
        raise ValueError("phase_fraction_anchor must be finite and between 0 and 1")
    weight = float(phase_anchor_weight)
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError("phase_anchor_weight must be finite and positive")
    fd = float(outer_finite_difference_step)
    if not np.isfinite(fd) or fd <= 0.0:
        raise ValueError("outer_finite_difference_step must be finite and positive")
    interval = int(interval_index)

    def evaluate_unknown(
        unknown: np.ndarray,
    ) -> Tuple[Chapter5LandauSeededTargetedParentActivityCorrectorScan, np.ndarray]:
        phase_fraction = _stable_sigmoid(float(unknown[1]))
        scan = diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan(
            tangent,
            parent_number_fractions=parent,
            phase_fraction_seed=phase_fraction,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            target_activities=(float(np.exp(float(unknown[0]))),),
            interval_indices=(interval,),
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            augmented_max_iterations=augmented_max_iterations,
            tolerance=tolerance,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
        )
        base_residual = np.asarray(
            scan.best_point.augmented.final.residual_vector,
            dtype=float,
        )
        phase_residual = np.asarray([weight * (phase_fraction - anchor)], dtype=float)
        return scan, np.concatenate((base_residual, phase_residual))

    x0 = np.asarray([np.log(activity0), _logit(phase0)], dtype=float)
    initial_scan, r0 = evaluate_unknown(x0)
    jacobian = np.empty((r0.size, 2), dtype=float)
    for column in range(2):
        shifted = x0.copy()
        shifted[column] += fd
        _, residual_shifted = evaluate_unknown(shifted)
        jacobian[:, column] = (residual_shifted - r0) / fd

    step, *_ = np.linalg.lstsq(jacobian, -r0, rcond=None)
    initial_balanced = float(np.max(np.abs(r0)))
    accepted_scan = initial_scan
    accepted_residual = r0.copy()
    accepted_unknown = x0.copy()
    accepted_damping = 0.0
    step_accepted = False
    accepted_balanced = initial_balanced
    for damping in (
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
        0.001953125,
        0.0009765625,
    ):
        candidate_unknown = x0 + float(damping) * step
        phase_candidate = _stable_sigmoid(float(candidate_unknown[1]))
        if not 0.0 < phase_candidate < 1.0:
            continue
        try:
            candidate_scan, candidate_residual = evaluate_unknown(candidate_unknown)
        except (FloatingPointError, OverflowError, ValueError):
            continue
        candidate_balanced = float(np.max(np.abs(candidate_residual)))
        if candidate_balanced <= accepted_balanced:
            accepted_scan = candidate_scan
            accepted_residual = candidate_residual.copy()
            accepted_unknown = candidate_unknown.copy()
            accepted_damping = float(damping)
            accepted_balanced = candidate_balanced
            step_accepted = True
            break

    return Chapter5LandauSeededOuterActivityPhaseGaussNewtonStep(
        source=tangent,
        step_kind="phase_anchored_outer_activity_phase_gauss_newton_step",
        parent_number_fractions=parent.copy(),
        interval_index=interval,
        initial_unknown_vector=x0.copy(),
        accepted_unknown_vector=accepted_unknown.copy(),
        initial_target_activity=activity0,
        accepted_target_activity=float(np.exp(accepted_unknown[0])),
        initial_phase_fraction_seed=phase0,
        accepted_phase_fraction_seed=_stable_sigmoid(float(accepted_unknown[1])),
        initial_scan=initial_scan,
        accepted_scan=accepted_scan,
        initial_residual_vector=r0.copy(),
        accepted_residual_vector=accepted_residual.copy(),
        jacobian=jacobian.copy(),
        jacobian_shape=(int(jacobian.shape[0]), int(jacobian.shape[1])),
        step_vector=step.copy(),
        accepted_damping=accepted_damping,
        step_accepted=step_accepted,
        initial_lever_rule_residual=initial_scan.best_lever_rule_residual,
        accepted_lever_rule_residual=accepted_scan.best_lever_rule_residual,
        initial_coupled_residual=initial_scan.best_coupled_residual,
        accepted_coupled_residual=accepted_scan.best_coupled_residual,
        initial_balanced_residual=initial_balanced,
        accepted_balanced_residual=accepted_balanced,
        next_problem="iterate_phase_anchored_outer_activity_phase_parent_root",
        interpretation=(
            "This phase-anchored outer step appends an explicit residual for "
            "the parent phase-fraction seed, preventing the least-squares "
            "outer update from treating boundary collapse as a free way to "
            "reduce the external-parent lever-rule block."
        ),
    )


def diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    parent_number_fractions: np.ndarray,
    initial_target_activity: float,
    initial_phase_fraction_seed: float,
    interval_index: int,
    phase_fraction_anchor: float,
    phase_anchor_weight: float,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    outer_finite_difference_step: float = 1e-3,
    max_iterations: int = 4,
    augmented_max_iterations: int = 4,
    tolerance: float = 1e-7,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
    max_outer_iterations: int = 3,
    root_tolerance: float = 1e-6,
) -> Chapter5LandauSeededIteratedOuterActivityPhaseRoot:
    """Iterate the phase-anchored outer activity/phase Gauss-Newton step."""

    outer_limit = int(max_outer_iterations)
    if outer_limit < 1:
        raise ValueError("max_outer_iterations must be at least 1")
    root_tol = float(root_tolerance)
    if not np.isfinite(root_tol) or root_tol <= 0.0:
        raise ValueError("root_tolerance must be finite and positive")

    parent = np.asarray(parent_number_fractions, dtype=float)
    if parent.ndim != 1 or np.any(~np.isfinite(parent)) or np.any(parent <= 0.0):
        raise ValueError("parent_number_fractions must be a positive finite vector")
    parent = parent / float(np.sum(parent))

    current_activity = float(initial_target_activity)
    current_phase = float(initial_phase_fraction_seed)
    steps = []
    for _ in range(outer_limit):
        step = diagnose_chapter5_landau_seeded_phase_anchored_outer_activity_phase_gauss_newton_step(
            tangent,
            parent_number_fractions=parent,
            initial_target_activity=current_activity,
            initial_phase_fraction_seed=current_phase,
            interval_index=interval_index,
            phase_fraction_anchor=phase_fraction_anchor,
            phase_anchor_weight=phase_anchor_weight,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            outer_finite_difference_step=outer_finite_difference_step,
            max_iterations=max_iterations,
            augmented_max_iterations=augmented_max_iterations,
            tolerance=tolerance,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
        )
        steps.append(step)
        current_activity = step.accepted_target_activity
        current_phase = step.accepted_phase_fraction_seed
        if step.accepted_balanced_residual <= root_tol:
            break
        if not step.step_accepted:
            break

    if not steps:
        raise RuntimeError("iterated outer root produced no steps")

    step_tuple = tuple(steps)
    first = step_tuple[0]
    last = step_tuple[-1]
    residual_history = np.asarray(
        [first.initial_balanced_residual]
        + [step.accepted_balanced_residual for step in step_tuple],
        dtype=float,
    )
    activity_history = np.asarray(
        [first.initial_target_activity]
        + [step.accepted_target_activity for step in step_tuple],
        dtype=float,
    )
    phase_history = np.asarray(
        [first.initial_phase_fraction_seed]
        + [step.accepted_phase_fraction_seed for step in step_tuple],
        dtype=float,
    )
    damping_history = np.asarray(
        [step.accepted_damping for step in step_tuple],
        dtype=float,
    )
    accepted_history = np.asarray(
        [step.step_accepted for step in step_tuple],
        dtype=bool,
    )

    return Chapter5LandauSeededIteratedOuterActivityPhaseRoot(
        source=tangent,
        root_kind="iterated_phase_anchored_outer_activity_phase_root",
        parent_number_fractions=parent.copy(),
        interval_index=int(interval_index),
        steps=step_tuple,
        iteration_count=len(step_tuple),
        converged=last.accepted_balanced_residual <= root_tol,
        initial_target_activity=first.initial_target_activity,
        final_target_activity=last.accepted_target_activity,
        initial_phase_fraction_seed=first.initial_phase_fraction_seed,
        final_phase_fraction_seed=last.accepted_phase_fraction_seed,
        initial_lever_rule_residual=first.initial_lever_rule_residual,
        final_lever_rule_residual=last.accepted_lever_rule_residual,
        initial_coupled_residual=first.initial_coupled_residual,
        final_coupled_residual=last.accepted_coupled_residual,
        initial_balanced_residual=first.initial_balanced_residual,
        final_balanced_residual=last.accepted_balanced_residual,
        residual_history=residual_history,
        activity_history=activity_history,
        phase_fraction_seed_history=phase_history,
        accepted_damping_history=damping_history,
        step_accepted_history=accepted_history,
        next_problem="promote_to_combined_parent_activity_phase_state_root",
        interpretation=(
            "This diagnostic iterates the phase-anchored outer activity/phase "
            "step while keeping the nonlinear targeted phase-state and "
            "augmented external-parent correctors inside each residual "
            "evaluation. It is still a reduced outer solve; a completed "
            "Chapter 5 binodal root must promote activity, phase fraction, "
            "and phase-state variables into one combined residual."
        ),
    )


def diagnose_chapter5_landau_seeded_activity_dense_predictor_corrected_scaled_cloud_shadow_modal_continuation(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 5,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
    dense_scaled_tolerance: float = 1e-6,
) -> Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation:
    """Run predictor-corrected continuation on every activity interval."""

    dense_tol = float(dense_scaled_tolerance)
    if not np.isfinite(dense_tol) or dense_tol <= 0.0:
        raise ValueError("dense_scaled_tolerance must be finite and positive")
    attempted_interval_indices = tuple(range(len(tangent.intervals)))
    if not attempted_interval_indices:
        raise ValueError("tangent must contain at least one interval")

    first_resolved_index: Optional[int] = None
    for candidate_index in attempted_interval_indices:
        single = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
            tangent,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            degrees=degrees,
            interval_indices=(candidate_index,),
            azimuth_points=azimuth_points,
            finite_difference_step=finite_difference_step,
            max_iterations=max_iterations,
            correction_tolerance=correction_tolerance,
            correction_max_iterations=correction_max_iterations,
        )
        point = single.points[0]
        if point.iteration.converged and point.final_scaled_residual < dense_tol:
            first_resolved_index = candidate_index
            break
    if first_resolved_index is None:
        raise RuntimeError("no activity interval converged under dense_scaled_tolerance")

    interval_indices = tuple(range(first_resolved_index, len(tangent.intervals)))
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        degrees=degrees,
        interval_indices=interval_indices,
        azimuth_points=azimuth_points,
        finite_difference_step=finite_difference_step,
        max_iterations=max_iterations,
        correction_tolerance=correction_tolerance,
        correction_max_iterations=correction_max_iterations,
    )
    point_tuple = tuple(
        point
        for point in continuation.points
        if point.iteration.converged and point.final_scaled_residual < dense_tol
    )
    if not point_tuple:
        raise RuntimeError("predictor-corrected dense branch has no converged points")
    accepted_indices = {point.interval_index for point in point_tuple}
    rejected_interval_indices = tuple(
        index for index in attempted_interval_indices if index not in accepted_indices
    )
    activities = np.asarray([point.target_activity for point in point_tuple], dtype=float)
    fractionation = np.asarray(
        [point.fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    cloud_means = np.asarray([point.cloud_mean_length for point in point_tuple], dtype=float)
    shadow_means = np.asarray([point.shadow_mean_length for point in point_tuple], dtype=float)

    return Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation(
        source=continuation.source,
        continuation_kind=(
            "dense_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
        ),
        points=point_tuple,
        activity_values=activities,
        fractionation_ratios=fractionation,
        cloud_mean_lengths=cloud_means,
        shadow_mean_lengths=shadow_means,
        max_final_scaled_residual=float(
            max(point.final_scaled_residual for point in point_tuple)
        ),
        max_final_cloud_shadow_residual=float(
            max(point.final_max_abs_cloud_shadow_residual for point in point_tuple)
        ),
        max_final_modal_residual=float(
            max(point.final_max_abs_modal_residual for point in point_tuple)
        ),
        max_final_stationarity_residual=float(
            max(point.final_max_abs_stationarity_residual for point in point_tuple)
        ),
        next_problem="reconstruct_activity_binodal_phase_diagram",
        interpretation=(
            "This diagnostic runs the predictor-corrected scaled "
            "cloud-shadow/modal continuation on the resolved activity "
            "intervals and records unresolved intervals explicitly. It turns "
            "the local two-point scaffold into a dense activity branch "
            "suitable for reconstructing the I-N binodal and "
            "length-fractionation phase diagram."
        ),
        attempted_interval_indices=attempted_interval_indices,
        rejected_interval_indices=rejected_interval_indices,
    )


def diagnose_chapter5_landau_seeded_activity_bidirectional_predictor_corrected_scaled_cloud_shadow_modal_continuation(
    tangent: Chapter5LandauSeededActivityParentLogStateContinuationTangent,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    finite_difference_step: float = 1e-6,
    max_iterations: int = 6,
    correction_tolerance: float = 1e-7,
    correction_max_iterations: int = 15,
    dense_scaled_tolerance: float = 1e-6,
) -> Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation:
    """Recover low-activity intervals by continuing backward from the branch."""

    dense_tol = float(dense_scaled_tolerance)
    if not np.isfinite(dense_tol) or dense_tol <= 0.0:
        raise ValueError("dense_scaled_tolerance must be finite and positive")

    forward = diagnose_chapter5_landau_seeded_activity_dense_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        degrees=degrees,
        azimuth_points=azimuth_points,
        finite_difference_step=finite_difference_step,
        max_iterations=max_iterations,
        correction_tolerance=correction_tolerance,
        correction_max_iterations=correction_max_iterations,
        dense_scaled_tolerance=dense_tol,
    )
    attempted_interval_indices = tuple(range(len(tangent.intervals)))
    points_by_index = {point.interval_index: point for point in forward.points}

    if forward.points:
        first_index = min(point.interval_index for point in forward.points)
        if first_index > 0:
            reverse_indices = tuple(range(first_index, -1, -1))
            reverse = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
                tangent,
                grid=grid,
                beta=beta,
                stacking_energy=stacking_energy,
                lmax=lmax,
                degrees=degrees,
                interval_indices=reverse_indices,
                azimuth_points=azimuth_points,
                finite_difference_step=finite_difference_step,
                max_iterations=max_iterations,
                correction_tolerance=correction_tolerance,
                correction_max_iterations=correction_max_iterations,
            )
            for point in reverse.points:
                if point.iteration.converged and point.final_scaled_residual < dense_tol:
                    points_by_index[point.interval_index] = point

    point_tuple = tuple(
        points_by_index[index]
        for index in sorted(points_by_index)
        if index in points_by_index
    )
    if not point_tuple:
        raise RuntimeError("bidirectional continuation has no converged points")
    accepted_indices = {point.interval_index for point in point_tuple}
    rejected_interval_indices = tuple(
        index for index in attempted_interval_indices if index not in accepted_indices
    )
    activities = np.asarray([point.target_activity for point in point_tuple], dtype=float)
    fractionation = np.asarray(
        [point.fractionation_ratio for point in point_tuple],
        dtype=float,
    )
    cloud_means = np.asarray([point.cloud_mean_length for point in point_tuple], dtype=float)
    shadow_means = np.asarray([point.shadow_mean_length for point in point_tuple], dtype=float)

    return Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation(
        source=tangent,
        continuation_kind=(
            "bidirectional_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
        ),
        points=point_tuple,
        activity_values=activities,
        fractionation_ratios=fractionation,
        cloud_mean_lengths=cloud_means,
        shadow_mean_lengths=shadow_means,
        max_final_scaled_residual=float(
            max(point.final_scaled_residual for point in point_tuple)
        ),
        max_final_cloud_shadow_residual=float(
            max(point.final_max_abs_cloud_shadow_residual for point in point_tuple)
        ),
        max_final_modal_residual=float(
            max(point.final_max_abs_modal_residual for point in point_tuple)
        ),
        max_final_stationarity_residual=float(
            max(point.final_max_abs_stationarity_residual for point in point_tuple)
        ),
        next_problem="render_activity_binodal_fractionation_phase_diagram",
        interpretation=(
            "This diagnostic combines the resolved forward activity branch "
            "with a backward corrected-delta predictor from the first "
            "converged point. It distinguishes basin failure from true "
            "nonexistence by recovering low-activity intervals when the "
            "reverse continuation residual closes."
        ),
        attempted_interval_indices=attempted_interval_indices,
        rejected_interval_indices=rejected_interval_indices,
    )


def diagnose_chapter5_landau_seeded_activity_dense_binodal_fractionation_table(
    continuation: Chapter5LandauSeededActivityIteratedScaledCloudShadowModalContinuation,
) -> Chapter5LandauSeededActivityBinodalFractionationTable:
    """Render a resolved activity continuation as I/N binodal table rows."""

    if not continuation.points:
        raise ValueError("continuation must contain at least one resolved point")

    rows = []
    for point in continuation.points:
        if point.cloud_phase == "nematic":
            nematic_densities = point.cloud_aggregate_densities
            isotropic_densities = point.shadow_aggregate_densities
            nematic_mean = point.cloud_mean_length
            isotropic_mean = point.shadow_mean_length
        elif point.shadow_phase == "nematic":
            nematic_densities = point.shadow_aggregate_densities
            isotropic_densities = point.cloud_aggregate_densities
            nematic_mean = point.shadow_mean_length
            isotropic_mean = point.cloud_mean_length
        else:
            raise ValueError("each point must contain a nematic phase")
        rows.append(
            Chapter5LandauSeededActivityBinodalFractionationRow(
                interval_index=point.interval_index,
                activity=point.target_activity,
                cloud_phase=point.cloud_phase,
                shadow_phase=point.shadow_phase,
                lengths=point.lengths.copy(),
                isotropic_aggregate_densities=np.asarray(
                    isotropic_densities,
                    dtype=float,
                ).copy(),
                nematic_aggregate_densities=np.asarray(
                    nematic_densities,
                    dtype=float,
                ).copy(),
                isotropic_mean_length=float(isotropic_mean),
                nematic_mean_length=float(nematic_mean),
                fractionation_ratio=point.fractionation_ratio,
                final_scaled_residual=point.final_scaled_residual,
                final_max_abs_cloud_shadow_residual=(
                    point.final_max_abs_cloud_shadow_residual
                ),
                final_max_abs_modal_residual=point.final_max_abs_modal_residual,
                final_max_abs_stationarity_residual=(
                    point.final_max_abs_stationarity_residual
                ),
            )
        )

    row_tuple = tuple(rows)
    activities = np.asarray([row.activity for row in row_tuple], dtype=float)
    fractionation = np.asarray(
        [row.fractionation_ratio for row in row_tuple],
        dtype=float,
    )
    isotropic_means = np.asarray(
        [row.isotropic_mean_length for row in row_tuple],
        dtype=float,
    )
    nematic_means = np.asarray(
        [row.nematic_mean_length for row in row_tuple],
        dtype=float,
    )

    return Chapter5LandauSeededActivityBinodalFractionationTable(
        source=continuation,
        table_kind="activity_binodal_fractionation_table",
        rows=row_tuple,
        activity_values=activities,
        fractionation_ratios=fractionation,
        isotropic_mean_lengths=isotropic_means,
        nematic_mean_lengths=nematic_means,
        attempted_interval_indices=continuation.attempted_interval_indices,
        rejected_interval_indices=continuation.rejected_interval_indices,
        max_final_scaled_residual=continuation.max_final_scaled_residual,
        max_final_cloud_shadow_residual=continuation.max_final_cloud_shadow_residual,
        max_final_modal_residual=continuation.max_final_modal_residual,
        max_final_stationarity_residual=continuation.max_final_stationarity_residual,
        next_problem="render_activity_binodal_fractionation_phase_diagram",
        interpretation=(
            "This table converts the resolved activity continuation into "
            "explicit isotropic and nematic length-distribution rows. It is a "
            "branch-level binodal/fractionation ledger, while rejected "
            "activity intervals remain excluded from phase-diagram claims."
        ),
    )


def _solve_positive_landau_amplitude(
    eps: float,
    linear: float,
    quadratic: float,
    reference: float,
) -> float:
    """Solve `linear A + quadratic A^2 = eps` near a known positive branch."""

    if abs(quadratic) < 1e-14:
        return float(eps / linear)
    roots = np.roots([quadratic, linear, -eps])
    real_roots = [
        float(root.real)
        for root in roots
        if abs(float(root.imag)) < 1e-10 and float(root.real) > 0.0
    ]
    if not real_roots:
        return float("nan")
    return min(real_roots, key=lambda value: abs(value - reference))


def diagnose_chapter5_near_critical_coexistence_residuals(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    aggregate_density: float,
    nematic_fraction: float,
    max_degree: int = 6,
    initial_p2_amplitude: float = 0.005,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
) -> Chapter5NearCriticalCoexistenceResidualDiagnostic:
    """Map the near-critical modal branch into I-N residual diagnostics."""

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")
    fraction = float(nematic_fraction)
    if not np.isfinite(fraction):
        raise ValueError("nematic_fraction must be finite")

    branch = diagnose_chapter5_near_critical_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        max_degree=max_degree,
        initial_p2_amplitude=initial_p2_amplitude,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
    )
    points = []
    for reduced_distance, d_rho, root in zip(
        branch.reduced_distances,
        branch.d_rho_values,
        branch.roots,
    ):
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
        )
        isotropic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        nematic = diagnose_chapter5_modal_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            root=root,
            azimuth_points=azimuth_points,
        )
        isotropic_state = chapter5_coexistence_phase_state(
            isotropic,
            aggregate_density=density,
        )
        nematic_state = chapter5_coexistence_phase_state(
            nematic,
            aggregate_density=density,
        )
        total_molecule_density = (
            (1.0 - fraction) * isotropic_state.molecule_density
            + fraction * nematic_state.molecule_density
        )
        residual = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=nematic_state,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
        )
        points.append(
            Chapter5NearCriticalCoexistenceResidualPoint(
                reduced_distance=float(reduced_distance),
                d_rho=float(d_rho),
                isotropic=isotropic,
                nematic=nematic,
                residual=residual,
                free_energy_difference=float(
                    nematic.reduced_free_energy - isotropic.reduced_free_energy
                ),
                fractionation_ratio=float(nematic.mean_length / isotropic.mean_length),
                max_abs_modal_residual=root.residual.max_abs_residual,
            )
        )

    return Chapter5NearCriticalCoexistenceResidualDiagnostic(
        branch=branch,
        aggregate_density=density,
        nematic_fraction=fraction,
        points=tuple(points),
        fractionation_ratios=np.asarray(
            [point.fractionation_ratio for point in points], dtype=float
        ),
        free_energy_differences=np.asarray(
            [point.free_energy_difference for point in points], dtype=float
        ),
        max_chemical_potential_residual=float(
            max(point.residual.max_chemical_potential_residual for point in points)
        ),
        max_abs_pressure_residual=float(
            max(abs(point.residual.pressure_residual) for point in points)
        ),
        max_abs_global_molecule_residual=float(
            max(abs(point.residual.global_molecule_residual) for point in points)
        ),
        max_abs_modal_residual=float(
            max(point.max_abs_modal_residual for point in points)
        ),
    )


def diagnose_chapter5_near_critical_affine_coexistence_correction(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    aggregate_density: float,
    nematic_fraction: float,
    max_degree: int = 6,
    initial_p2_amplitude: float = 0.005,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
) -> Chapter5NearCriticalAffineCorrectionDiagnostic:
    """Project near-critical I-N `mu_l` residuals onto `a_N + k_N l`.

    The required coefficients are the nematic aggregate and molecular excess
    shifts that would cancel the affine part of `mu_l^N - mu_l^I`.
    """

    source = diagnose_chapter5_near_critical_coexistence_residuals(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        max_degree=max_degree,
        initial_p2_amplitude=initial_p2_amplitude,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
    )
    points = []
    for point in source.points:
        projection = affine_length_projection(
            point.residual.lengths,
            point.residual.chemical_potential_residuals,
        )
        aggregate_excess = float(-projection.coefficients[0])
        molecular_excess = float(-projection.coefficients[1])
        corrected = (
            point.residual.chemical_potential_residuals
            + aggregate_excess
            + molecular_excess * point.residual.lengths
        )
        points.append(
            Chapter5NearCriticalAffineCorrectionPoint(
                source=point,
                affine_projection=projection,
                required_aggregate_excess_coefficient=aggregate_excess,
                required_molecular_excess_coefficient=molecular_excess,
                corrected_chemical_potential_residuals=corrected,
                max_corrected_chemical_potential_residual=float(
                    np.max(np.abs(corrected))
                ),
            )
        )

    aggregate_coefficients = np.asarray(
        [point.required_aggregate_excess_coefficient for point in points],
        dtype=float,
    )
    molecular_coefficients = np.asarray(
        [point.required_molecular_excess_coefficient for point in points],
        dtype=float,
    )
    return Chapter5NearCriticalAffineCorrectionDiagnostic(
        source=source,
        points=tuple(points),
        required_aggregate_excess_coefficients=aggregate_coefficients,
        required_molecular_excess_coefficients=molecular_coefficients,
        max_required_aggregate_excess_magnitude=float(
            np.max(np.abs(aggregate_coefficients))
        ),
        max_corrected_chemical_potential_residual=float(
            max(point.max_corrected_chemical_potential_residual for point in points)
        ),
    )


def diagnose_chapter5_near_critical_kN_replay(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    aggregate_density: float,
    nematic_fraction: float,
    max_degree: int = 6,
    initial_p2_amplitude: float = 0.005,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
) -> Chapter5NearCriticalKNReplayDiagnostic:
    """Replay near-critical `k_N` targets through the phase-state ledger."""

    source = diagnose_chapter5_near_critical_affine_coexistence_correction(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        max_degree=max_degree,
        initial_p2_amplitude=initial_p2_amplitude,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
    )
    density = source.source.aggregate_density
    fraction = source.source.nematic_fraction
    points = []
    for point in source.points:
        isotropic_state = chapter5_coexistence_phase_state(
            point.source.isotropic,
            aggregate_density=density,
        )
        nematic_state = chapter5_coexistence_phase_state(
            point.source.nematic,
            aggregate_density=density,
            molecular_excess_coefficient=(
                point.required_molecular_excess_coefficient
            ),
        )
        total_molecule_density = (
            (1.0 - fraction) * isotropic_state.molecule_density
            + fraction * nematic_state.molecule_density
        )
        residual = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=nematic_state,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
        )
        points.append(
            Chapter5NearCriticalKNReplayPoint(
                source=point,
                residual=residual,
                replayed_molecular_excess_coefficient=(
                    point.required_molecular_excess_coefficient
                ),
                fractionation_ratio=point.source.fractionation_ratio,
            )
        )

    return Chapter5NearCriticalKNReplayDiagnostic(
        source=source,
        points=tuple(points),
        replayed_molecular_excess_coefficients=np.asarray(
            [point.replayed_molecular_excess_coefficient for point in points],
            dtype=float,
        ),
        replayed_fractionation_ratios=np.asarray(
            [point.fractionation_ratio for point in points],
            dtype=float,
        ),
        max_replayed_chemical_potential_residual=float(
            max(point.residual.max_chemical_potential_residual for point in points)
        ),
        max_replayed_pressure_residual=float(
            max(abs(point.residual.pressure_residual) for point in points)
        ),
        max_replayed_global_molecule_residual=float(
            max(abs(point.residual.global_molecule_residual) for point in points)
        ),
    )


def diagnose_chapter5_near_critical_kN_density_degeneracy(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    aggregate_density: float,
    density_ratios: Tuple[float, ...],
    max_degree: int = 6,
    initial_p2_amplitude: float = 0.005,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
) -> Chapter5NearCriticalKNDensityDegeneracyDiagnostic:
    """Scan density ratios after near-critical k_N replay.

    With only the pressure-neutral molecular excess, pressure equality should
    select the same aggregate density in both phases. This diagnostic makes
    that degeneracy explicit before adding finite-density or osmotic terms.
    """

    if len(density_ratios) < 3:
        raise ValueError("density_ratios must include lower, unit, and upper values")
    ratios = tuple(float(value) for value in density_ratios)
    if any(not np.isfinite(value) or value <= 0.0 for value in ratios):
        raise ValueError("density_ratios must be positive finite values")
    if 1.0 not in ratios:
        raise ValueError("density_ratios must include 1.0")
    if not (min(ratios) < 1.0 < max(ratios)):
        raise ValueError("density_ratios must bracket 1.0")

    replay = diagnose_chapter5_near_critical_kN_replay(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        aggregate_density=aggregate_density,
        nematic_fraction=0.0,
        max_degree=max_degree,
        initial_p2_amplitude=initial_p2_amplitude,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
    )
    density = replay.source.source.aggregate_density
    points = []
    unit_residuals = []
    lower_pressure = []
    upper_pressure = []
    pressure_roots = []
    pressure_linearity_errors = []
    global_residuals = []
    for replay_point in replay.points:
        source = replay_point.source.source
        isotropic = source.isotropic
        nematic = source.nematic
        total_molecule_density = density * isotropic.mean_length
        pressure_by_ratio = []
        for ratio in ratios:
            residual = evaluate_chapter5_low_order_density_fraction_residual(
                isotropic=isotropic,
                nematic=nematic,
                isotropic_aggregate_density=density,
                nematic_aggregate_density=density * ratio,
                nematic_fraction=0.0,
                total_molecule_density=total_molecule_density,
                nematic_linear_shift=0.0,
                nematic_molecular_excess_coefficient=(
                    replay_point.replayed_molecular_excess_coefficient
                ),
            )
            pressure_by_ratio.append((ratio, residual.pressure_residual))
            global_residuals.append(abs(residual.global_molecule_residual))
            points.append(
                Chapter5NearCriticalKNDensityDegeneracyScanPoint(
                    source=replay_point,
                    density_ratio=ratio,
                    isotropic_aggregate_density=density,
                    nematic_aggregate_density=density * ratio,
                    residual=residual,
                )
            )
            expected_pressure = density * (ratio - 1.0)
            pressure_linearity_errors.append(
                abs(residual.pressure_residual - expected_pressure)
            )
            if ratio == 1.0:
                unit_residuals.append(residual.max_abs_residual)
        for ratio, pressure in pressure_by_ratio:
            if ratio < 1.0:
                lower_pressure.append(pressure)
            elif ratio > 1.0:
                upper_pressure.append(pressure)
        pressure_roots.append(1.0)

    return Chapter5NearCriticalKNDensityDegeneracyDiagnostic(
        source=replay,
        density_ratios=ratios,
        points=tuple(points),
        pressure_root_density_ratios=np.asarray(pressure_roots, dtype=float),
        lower_pressure_residuals=np.asarray(lower_pressure, dtype=float),
        upper_pressure_residuals=np.asarray(upper_pressure, dtype=float),
        max_unit_density_residual=float(np.max(unit_residuals)),
        max_pressure_linearity_error=float(np.max(pressure_linearity_errors)),
        max_abs_global_molecule_residual=float(np.max(global_residuals)),
    )


def diagnose_chapter5_near_critical_pressure_active_cloud_target(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    reduced_distances: Tuple[float, ...],
    aggregate_density: float,
    target_density_ratio: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    max_degree: int = 6,
    initial_p2_amplitude: float = 0.005,
    azimuth_points: int = 192,
    tolerance: float = 1e-10,
    max_root_iterations: int = 30,
) -> Chapter5NearCriticalPressureActiveCloudTargetDiagnostic:
    """Close a nontrivial near-critical cloud target with pressure-active terms."""

    ratio = float(target_density_ratio)
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("target_density_ratio must be finite and positive")
    if np.isclose(ratio, 1.0):
        raise ValueError("target_density_ratio must be nontrivial")
    quadratic_coefficient = float(nematic_molecular_excess_quadratic_coefficient)
    if not np.isfinite(quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")

    replay = diagnose_chapter5_near_critical_kN_replay(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        reduced_distances=reduced_distances,
        aggregate_density=aggregate_density,
        nematic_fraction=0.0,
        max_degree=max_degree,
        initial_p2_amplitude=initial_p2_amplitude,
        azimuth_points=azimuth_points,
        tolerance=tolerance,
        max_root_iterations=max_root_iterations,
    )
    rho_i = replay.source.source.aggregate_density
    rho_n = rho_i * ratio
    points = []
    for replay_point in replay.points:
        source = replay_point.source.source
        isotropic = source.isotropic
        nematic = source.nematic
        total_molecule_density = rho_i * isotropic.mean_length
        isotropic_state = chapter5_coexistence_phase_state(
            isotropic,
            aggregate_density=rho_i,
        )
        baseline_nematic_state = chapter5_coexistence_phase_state(
            nematic,
            aggregate_density=rho_n,
        )
        baseline = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=baseline_nematic_state,
            nematic_fraction=0.0,
            total_molecule_density=total_molecule_density,
        )
        projection = affine_length_projection(
            baseline.lengths,
            baseline.chemical_potential_residuals,
        )
        nematic_molecule_density = rho_n * nematic.mean_length
        aggregate_excess = float(-projection.coefficients[0])
        molecular_excess = float(
            -projection.coefficients[1]
            - quadratic_coefficient * nematic_molecule_density
        )
        osmotic_offset = float(
            baseline.pressure_residual
            + 0.5 * quadratic_coefficient * nematic_molecule_density**2
        )
        closed_nematic_state = chapter5_coexistence_phase_state(
            nematic,
            aggregate_density=rho_n,
            aggregate_excess_coefficient=aggregate_excess,
            molecular_excess_coefficient=molecular_excess,
            molecular_excess_quadratic_coefficient=quadratic_coefficient,
            osmotic_offset_free_energy_density=osmotic_offset,
        )
        closed = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=closed_nematic_state,
            nematic_fraction=0.0,
            total_molecule_density=total_molecule_density,
        )
        points.append(
            Chapter5NearCriticalPressureActiveCloudTargetPoint(
                source=replay_point,
                density_ratio=ratio,
                isotropic_cloud_aggregate_density=rho_i,
                nematic_shadow_aggregate_density=rho_n,
                required_aggregate_excess_coefficient=aggregate_excess,
                required_molecular_excess_coefficient=molecular_excess,
                nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
                required_osmotic_offset=osmotic_offset,
                baseline_residual=baseline,
                closed_residual=closed,
            )
        )

    return Chapter5NearCriticalPressureActiveCloudTargetDiagnostic(
        source=replay,
        target_density_ratio=ratio,
        points=tuple(points),
        closed_density_ratios=np.asarray(
            [point.density_ratio for point in points],
            dtype=float,
        ),
        required_aggregate_excess_coefficients=np.asarray(
            [point.required_aggregate_excess_coefficient for point in points],
            dtype=float,
        ),
        required_molecular_excess_coefficients=np.asarray(
            [point.required_molecular_excess_coefficient for point in points],
            dtype=float,
        ),
        required_osmotic_offsets=np.asarray(
            [point.required_osmotic_offset for point in points],
            dtype=float,
        ),
        max_closed_residual=float(
            max(
                max(
                    point.closed_residual.max_chemical_potential_residual,
                    abs(point.closed_residual.pressure_residual),
                    abs(point.closed_residual.global_molecule_residual),
                    abs(point.closed_residual.phase_fraction_residual),
                )
                for point in points
            )
        ),
    )


def fit_chapter5_near_critical_one_latent_pressure_active_replay(
    target: Chapter5NearCriticalPressureActiveCloudTargetDiagnostic,
    latent_source: str = "required_molecular_excess_coefficient",
    tolerance: float = 1e-6,
) -> Chapter5NearCriticalOneLatentPressureActiveReplay:
    """Fit and replay near-critical pressure-active targets with one coordinate."""

    if len(target.points) < 2:
        raise ValueError("target must contain at least two points")
    if latent_source != "required_molecular_excess_coefficient":
        raise ValueError(
            "latent_source must be required_molecular_excess_coefficient"
        )
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    aggregate_targets = np.asarray(
        [point.required_aggregate_excess_coefficient for point in target.points],
        dtype=float,
    )
    molecular_targets = np.asarray(
        [point.required_molecular_excess_coefficient for point in target.points],
        dtype=float,
    )
    osmotic_targets = np.asarray(
        [point.required_osmotic_offset for point in target.points],
        dtype=float,
    )
    if (
        not np.all(np.isfinite(aggregate_targets))
        or not np.all(np.isfinite(molecular_targets))
        or not np.all(np.isfinite(osmotic_targets))
    ):
        raise ValueError("near-critical pressure-active targets must be finite")
    molecular_min = float(np.min(molecular_targets))
    molecular_span = float(np.max(molecular_targets) - molecular_min)
    if molecular_span <= 0.0:
        raise ValueError("molecular target must vary to define a latent coordinate")
    latent = (molecular_targets - molecular_min) / molecular_span
    basis = np.column_stack([np.ones_like(latent), latent])

    aggregate_intercept, aggregate_slope = np.linalg.lstsq(
        basis,
        aggregate_targets,
        rcond=None,
    )[0]
    molecular_intercept, molecular_slope = np.linalg.lstsq(
        basis,
        molecular_targets,
        rcond=None,
    )[0]
    osmotic_intercept, osmotic_slope = np.linalg.lstsq(
        basis,
        osmotic_targets,
        rcond=None,
    )[0]
    fitted_aggregate = aggregate_intercept + aggregate_slope * latent
    fitted_molecular = molecular_intercept + molecular_slope * latent
    fitted_osmotic = osmotic_intercept + osmotic_slope * latent
    aggregate_errors = np.abs(fitted_aggregate - aggregate_targets)
    molecular_errors = np.abs(fitted_molecular - molecular_targets)
    osmotic_errors = np.abs(fitted_osmotic - osmotic_targets)

    points = []
    for index, target_point in enumerate(target.points):
        source = target_point.source.source.source
        isotropic_state = chapter5_coexistence_phase_state(
            source.isotropic,
            aggregate_density=target_point.isotropic_cloud_aggregate_density,
        )
        nematic_state = chapter5_coexistence_phase_state(
            source.nematic,
            aggregate_density=target_point.nematic_shadow_aggregate_density,
            aggregate_excess_coefficient=float(fitted_aggregate[index]),
            molecular_excess_coefficient=float(fitted_molecular[index]),
            molecular_excess_quadratic_coefficient=(
                target_point.nematic_molecular_excess_quadratic_coefficient
            ),
            osmotic_offset_free_energy_density=float(fitted_osmotic[index]),
        )
        residual = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=nematic_state,
            nematic_fraction=0.0,
            total_molecule_density=(
                target_point.isotropic_cloud_aggregate_density
                * source.isotropic.mean_length
            ),
        )
        max_residual = float(
            max(
                residual.max_chemical_potential_residual,
                abs(residual.pressure_residual),
                abs(residual.global_molecule_residual),
                abs(residual.phase_fraction_residual),
            )
        )
        points.append(
            Chapter5NearCriticalOneLatentPressureActiveReplayPoint(
                source=target_point,
                latent_coordinate=float(latent[index]),
                fitted_aggregate_excess_coefficient=float(fitted_aggregate[index]),
                fitted_molecular_excess_coefficient=float(fitted_molecular[index]),
                fitted_osmotic_offset=float(fitted_osmotic[index]),
                aggregate_excess_error=float(aggregate_errors[index]),
                molecular_excess_error=float(molecular_errors[index]),
                osmotic_offset_error=float(osmotic_errors[index]),
                replayed_residual=residual,
                max_replayed_residual=max_residual,
            )
        )

    max_aggregate = float(np.max(aggregate_errors))
    max_molecular = float(np.max(molecular_errors))
    max_osmotic = float(np.max(osmotic_errors))
    max_parameter = float(max(max_aggregate, max_molecular, max_osmotic))
    max_replayed = float(max(point.max_replayed_residual for point in points))
    return Chapter5NearCriticalOneLatentPressureActiveReplay(
        target=target,
        points=tuple(points),
        latent_source=latent_source,
        aggregate_intercept=float(aggregate_intercept),
        aggregate_slope=float(aggregate_slope),
        molecular_intercept=float(molecular_intercept),
        molecular_slope=float(molecular_slope),
        osmotic_intercept=float(osmotic_intercept),
        osmotic_slope=float(osmotic_slope),
        max_aggregate_excess_error=max_aggregate,
        max_molecular_excess_error=max_molecular,
        max_osmotic_offset_error=max_osmotic,
        max_parameter_error=max_parameter,
        max_replayed_residual=max_replayed,
        latent_monotone_increasing=bool(np.all(np.diff(latent) > 0.0)),
        within_tolerance=bool(max_replayed < tol and max_parameter < tol),
    )


def _chapter5_near_critical_one_latent_control_value(
    point: Chapter5NearCriticalOneLatentPressureActiveReplayPoint,
    control_name: str,
) -> float:
    source = point.source.source.source.source
    if control_name == "reduced_distance":
        value = float(source.reduced_distance)
    elif control_name == "d_rho":
        value = float(source.d_rho)
    else:
        raise ValueError("control_name must be reduced_distance or d_rho")
    if not np.isfinite(value):
        raise ValueError("near-critical state-map control values must be finite")
    return value


def diagnose_chapter5_near_critical_one_latent_state_map_replay(
    source: Chapter5NearCriticalOneLatentPressureActiveReplay,
    control_name: str = "reduced_distance",
    tolerance: float = 1e-6,
) -> Chapter5NearCriticalOneLatentStateMapReplay:
    """Replay near-critical one-latent targets with z predicted from state."""

    if len(source.points) < 2:
        raise ValueError("source must contain at least two points")
    if control_name not in {"reduced_distance", "d_rho"}:
        raise ValueError("control_name must be reduced_distance or d_rho")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    control_values = np.asarray(
        [
            _chapter5_near_critical_one_latent_control_value(point, control_name)
            for point in source.points
        ],
        dtype=float,
    )
    latent_values = np.asarray(
        [point.latent_coordinate for point in source.points],
        dtype=float,
    )
    if np.allclose(control_values, control_values[0]):
        raise ValueError("control values must not all be equal")
    trend = _fit_chapter5_molecular_osmotic_trend(
        control_values=control_values,
        response_values=latent_values,
        control_name=control_name,
        response_name="latent_coordinate",
    )
    state_map = Chapter5NearCriticalOneLatentStateMap(
        control_name=control_name,
        latent_coordinate=trend,
        max_fit_residual=trend.max_fit_residual,
    )

    points = []
    for point, control_value in zip(source.points, control_values):
        predicted_latent = _evaluate_chapter5_molecular_osmotic_trend(
            trend,
            float(control_value),
        )
        predicted_aggregate = (
            source.aggregate_intercept + source.aggregate_slope * predicted_latent
        )
        predicted_molecular = (
            source.molecular_intercept + source.molecular_slope * predicted_latent
        )
        predicted_osmotic = (
            source.osmotic_intercept + source.osmotic_slope * predicted_latent
        )
        target_point = point.source
        branch_point = target_point.source.source.source
        isotropic_state = chapter5_coexistence_phase_state(
            branch_point.isotropic,
            aggregate_density=target_point.isotropic_cloud_aggregate_density,
        )
        nematic_state = chapter5_coexistence_phase_state(
            branch_point.nematic,
            aggregate_density=target_point.nematic_shadow_aggregate_density,
            aggregate_excess_coefficient=predicted_aggregate,
            molecular_excess_coefficient=predicted_molecular,
            molecular_excess_quadratic_coefficient=(
                target_point.nematic_molecular_excess_quadratic_coefficient
            ),
            osmotic_offset_free_energy_density=predicted_osmotic,
        )
        residual = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=nematic_state,
            nematic_fraction=0.0,
            total_molecule_density=(
                target_point.isotropic_cloud_aggregate_density
                * branch_point.isotropic.mean_length
            ),
        )
        max_residual = float(
            max(
                residual.max_chemical_potential_residual,
                abs(residual.pressure_residual),
                abs(residual.global_molecule_residual),
                abs(residual.phase_fraction_residual),
            )
        )
        points.append(
            Chapter5NearCriticalOneLatentStateMapReplayPoint(
                source=point,
                control_value=float(control_value),
                target_latent_coordinate=point.latent_coordinate,
                predicted_latent_coordinate=float(predicted_latent),
                latent_coordinate_error=abs(
                    float(predicted_latent) - point.latent_coordinate
                ),
                predicted_aggregate_excess_coefficient=float(predicted_aggregate),
                predicted_molecular_excess_coefficient=float(predicted_molecular),
                predicted_osmotic_offset=float(predicted_osmotic),
                replayed_residual=residual,
                max_replayed_residual=max_residual,
            )
        )

    max_latent_error = float(max(point.latent_coordinate_error for point in points))
    max_replayed = float(max(point.max_replayed_residual for point in points))
    return Chapter5NearCriticalOneLatentStateMapReplay(
        source=source,
        state_map=state_map,
        points=tuple(points),
        control_name=control_name,
        max_latent_coordinate_error=max_latent_error,
        max_replayed_residual=max_replayed,
        within_tolerance=bool(max_replayed < tol),
    )


def _chapter5_stationarity_latent_from_control(
    normalized_control: float,
    gamma: float,
) -> float:
    x = float(normalized_control)
    g = float(gamma)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        value = mid - g * mid * (1.0 - mid) - x
        if value < 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def diagnose_chapter5_near_critical_reservoir_stationarity_replay(
    source: Chapter5NearCriticalOneLatentPressureActiveReplay,
    tolerance: float = 1e-6,
) -> Chapter5NearCriticalReservoirStationarityReplay:
    """Replay near-critical targets from `x = z - gamma z(1-z)` stationarity."""

    if len(source.points) < 2:
        raise ValueError("source must contain at least two points")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    controls = np.asarray(
        [
            _chapter5_near_critical_one_latent_control_value(
                point,
                "reduced_distance",
            )
            for point in source.points
        ],
        dtype=float,
    )
    latent_targets = np.asarray(
        [point.latent_coordinate for point in source.points],
        dtype=float,
    )
    control_min = float(np.min(controls))
    control_max = float(np.max(controls))
    control_span = control_max - control_min
    if control_span <= 0.0:
        raise ValueError("source controls must not all be equal")
    normalized = (controls - control_min) / control_span

    def max_latent_error(gamma: float) -> float:
        predicted = np.asarray(
            [
                _chapter5_stationarity_latent_from_control(value, gamma)
                for value in normalized
            ],
            dtype=float,
        )
        return float(np.max(np.abs(predicted - latent_targets)))

    lo = 0.0
    hi = 0.25
    for _ in range(80):
        left = lo + (hi - lo) / 3.0
        right = hi - (hi - lo) / 3.0
        if max_latent_error(left) <= max_latent_error(right):
            hi = right
        else:
            lo = left
    gamma = float(0.5 * (lo + hi))

    points = []
    for source_point, x_value in zip(source.points, normalized):
        predicted_latent = _chapter5_stationarity_latent_from_control(
            float(x_value),
            gamma,
        )
        predicted_aggregate = (
            source.aggregate_intercept + source.aggregate_slope * predicted_latent
        )
        predicted_molecular = (
            source.molecular_intercept + source.molecular_slope * predicted_latent
        )
        predicted_osmotic = (
            source.osmotic_intercept + source.osmotic_slope * predicted_latent
        )
        target_point = source_point.source
        branch_point = target_point.source.source.source
        isotropic_state = chapter5_coexistence_phase_state(
            branch_point.isotropic,
            aggregate_density=target_point.isotropic_cloud_aggregate_density,
        )
        nematic_state = chapter5_coexistence_phase_state(
            branch_point.nematic,
            aggregate_density=target_point.nematic_shadow_aggregate_density,
            aggregate_excess_coefficient=predicted_aggregate,
            molecular_excess_coefficient=predicted_molecular,
            molecular_excess_quadratic_coefficient=(
                target_point.nematic_molecular_excess_quadratic_coefficient
            ),
            osmotic_offset_free_energy_density=predicted_osmotic,
        )
        residual = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=nematic_state,
            nematic_fraction=0.0,
            total_molecule_density=(
                target_point.isotropic_cloud_aggregate_density
                * branch_point.isotropic.mean_length
            ),
        )
        max_residual = float(
            max(
                residual.max_chemical_potential_residual,
                abs(residual.pressure_residual),
                abs(residual.global_molecule_residual),
                abs(residual.phase_fraction_residual),
            )
        )
        stationarity_residual = float(
            predicted_latent
            - gamma * predicted_latent * (1.0 - predicted_latent)
            - float(x_value)
        )
        points.append(
            Chapter5NearCriticalReservoirStationarityReplayPoint(
                source=source_point,
                normalized_control=float(x_value),
                target_latent_coordinate=source_point.latent_coordinate,
                predicted_latent_coordinate=float(predicted_latent),
                latent_coordinate_error=abs(
                    float(predicted_latent) - source_point.latent_coordinate
                ),
                stationarity_residual=stationarity_residual,
                replayed_residual=residual,
                max_replayed_residual=max_residual,
            )
        )

    max_latent = float(max(point.latent_coordinate_error for point in points))
    max_stationarity = float(max(abs(point.stationarity_residual) for point in points))
    max_replayed = float(max(point.max_replayed_residual for point in points))
    return Chapter5NearCriticalReservoirStationarityReplay(
        source=source,
        stationarity_model="x = z - gamma z(1-z)",
        gamma=gamma,
        control_min=control_min,
        control_max=control_max,
        points=tuple(points),
        max_latent_coordinate_error=max_latent,
        max_stationarity_residual=max_stationarity,
        max_replayed_residual=max_replayed,
        within_tolerance=bool(max_replayed < tol),
    )


def _chapter5_reservoir_potential_value(z: float, x: float, gamma: float) -> float:
    return float(
        0.5 * z**2
        - gamma * (0.5 * z**2 - (z**3 / 3.0))
        - x * z
    )


def diagnose_chapter5_near_critical_reservoir_potential(
    source: Chapter5NearCriticalReservoirStationarityReplay,
    gradient_tolerance: float = 1e-12,
) -> Chapter5NearCriticalReservoirPotentialDiagnostic:
    """Build the potential whose derivative is the reservoir stationarity law."""

    tol = float(gradient_tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("gradient_tolerance must be finite and positive")
    gamma = float(source.gamma)
    if not np.isfinite(gamma):
        raise ValueError("source gamma must be finite")

    points = []
    for point in source.points:
        z = point.predicted_latent_coordinate
        x = point.normalized_control
        potential = _chapter5_reservoir_potential_value(z, x, gamma)
        gradient = float(z - gamma * z * (1.0 - z) - x)
        curvature = float(1.0 - gamma + 2.0 * gamma * z)
        endpoint_energy = min(
            _chapter5_reservoir_potential_value(0.0, x, gamma),
            _chapter5_reservoir_potential_value(1.0, x, gamma),
        )
        points.append(
            Chapter5NearCriticalReservoirPotentialPoint(
                source=point,
                potential_value=potential,
                gradient=gradient,
                curvature=curvature,
                endpoint_energy_excess=float(endpoint_energy - potential),
            )
        )

    max_gradient = float(max(abs(point.gradient) for point in points))
    min_curvature = float(min(point.curvature for point in points))
    max_endpoint_excess = float(max(point.endpoint_energy_excess for point in points))
    stable = bool(
        max_gradient < tol
        and min_curvature > 0.0
        and all(point.endpoint_energy_excess >= -tol for point in points)
    )
    return Chapter5NearCriticalReservoirPotentialDiagnostic(
        source=source,
        potential_name="Phi(z;x)",
        points=tuple(points),
        max_gradient_magnitude=max_gradient,
        min_curvature=min_curvature,
        max_endpoint_energy_excess=max_endpoint_excess,
        stable=stable,
    )


def diagnose_chapter5_near_critical_salt_activity_map(
    source: Chapter5NearCriticalReservoirStationarityReplay,
    salt_activity_min: float,
    salt_activity_max: float,
    tolerance: float = 1e-6,
) -> Chapter5NearCriticalSaltActivityMap:
    """Replay a near-critical reservoir through a logarithmic salt activity."""

    salt_min = float(salt_activity_min)
    salt_max = float(salt_activity_max)
    tol = float(tolerance)
    if (
        not np.isfinite(salt_min)
        or not np.isfinite(salt_max)
        or salt_min <= 0.0
        or salt_max <= salt_min
    ):
        raise ValueError(
            "salt_activity_min and salt_activity_max must be finite with "
            "0 < min < max"
        )
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    log_span = float(np.log(salt_max / salt_min))
    points = []
    salt_activities = []
    reconstructed_latent = []
    for point in source.points:
        z = float(point.predicted_latent_coordinate)
        salt_activity = float(salt_min * np.exp(log_span * z))
        reconstructed_z = float(np.log(salt_activity / salt_min) / log_span)

        predicted_aggregate = (
            source.source.aggregate_intercept
            + source.source.aggregate_slope * reconstructed_z
        )
        predicted_molecular = (
            source.source.molecular_intercept
            + source.source.molecular_slope * reconstructed_z
        )
        predicted_osmotic = (
            source.source.osmotic_intercept
            + source.source.osmotic_slope * reconstructed_z
        )
        target_point = point.source.source
        branch_point = target_point.source.source.source
        isotropic_state = chapter5_coexistence_phase_state(
            branch_point.isotropic,
            aggregate_density=target_point.isotropic_cloud_aggregate_density,
        )
        nematic_state = chapter5_coexistence_phase_state(
            branch_point.nematic,
            aggregate_density=target_point.nematic_shadow_aggregate_density,
            aggregate_excess_coefficient=predicted_aggregate,
            molecular_excess_coefficient=predicted_molecular,
            molecular_excess_quadratic_coefficient=(
                target_point.nematic_molecular_excess_quadratic_coefficient
            ),
            osmotic_offset_free_energy_density=predicted_osmotic,
        )
        residual = chapter5_in_coexistence_residual(
            isotropic=isotropic_state,
            nematic=nematic_state,
            nematic_fraction=0.0,
            total_molecule_density=(
                target_point.isotropic_cloud_aggregate_density
                * branch_point.isotropic.mean_length
            ),
        )
        max_residual = float(
            max(
                residual.max_chemical_potential_residual,
                abs(residual.pressure_residual),
                abs(residual.global_molecule_residual),
                abs(residual.phase_fraction_residual),
            )
        )
        salt_activities.append(salt_activity)
        reconstructed_latent.append(reconstructed_z)
        points.append(
            Chapter5NearCriticalSaltActivityMapPoint(
                source=point,
                salt_activity=salt_activity,
                reconstructed_latent_coordinate=reconstructed_z,
                latent_coordinate_error=abs(reconstructed_z - z),
                replayed_residual=residual,
                max_replayed_residual=max_residual,
            )
        )

    max_latent = float(max(point.latent_coordinate_error for point in points))
    max_replayed = float(max(point.max_replayed_residual for point in points))
    return Chapter5NearCriticalSaltActivityMap(
        source=source,
        map_name="log_salt_activity",
        salt_activity_min=salt_min,
        salt_activity_max=salt_max,
        points=tuple(points),
        salt_activities=np.asarray(salt_activities, dtype=float),
        reconstructed_latent_coordinates=np.asarray(reconstructed_latent, dtype=float),
        max_reconstructed_latent_error=max_latent,
        max_replayed_residual=max_replayed,
        within_tolerance=bool(max_replayed < tol),
    )


def diagnose_chapter5_modal_cutoff_refinement(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    beta_lambda_1: float,
    max_degrees: Tuple[int, ...],
    azimuth_points: int = 192,
    tolerance: float = 1e-9,
    max_iterations: int = 20,
    excluded_volume_scale: float = 1.0,
) -> Chapter5ModalCutoffRefinement:
    """Compare finite-modal Chapter 5 roots across mode cutoffs."""

    field = _validate_field(grid, field)
    if len(max_degrees) < 2:
        raise ValueError("max_degrees must contain at least two cutoffs")
    cutoffs = tuple(int(degree) for degree in max_degrees)
    if any(degree < 0 or degree % 2 != 0 for degree in cutoffs):
        raise ValueError("max_degrees must be nonnegative even integers")
    if tuple(sorted(cutoffs)) != cutoffs:
        raise ValueError("max_degrees must be sorted")

    roots = []
    for max_degree in cutoffs:
        modal = diagnose_chapter5_field_legendre_modes(
            grid=grid,
            field=field,
            max_degree=max_degree,
        )
        root = solve_chapter5_modal_root(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            degrees=modal.degrees,
            initial_coefficients=modal.coefficients,
            initial_beta_lambda_1=beta_lambda_1,
            azimuth_points=azimuth_points,
            tolerance=tolerance,
            max_iterations=max_iterations,
            excluded_volume_scale=excluded_volume_scale,
        )
        roots.append(root)

    reference = roots[-1]
    points = []
    for max_degree, root in zip(cutoffs, roots):
        shared_length = min(len(root.coefficients), len(reference.coefficients))
        coefficient_error = float(
            np.max(
                np.abs(
                    root.coefficients[:shared_length]
                    - reference.coefficients[:shared_length]
                )
            )
        )
        beta_error = abs(root.beta_lambda_1 - reference.beta_lambda_1)
        points.append(
            Chapter5ModalCutoffRefinementPoint(
                max_degree=max_degree,
                root=root,
                max_low_mode_coefficient_error=coefficient_error,
                beta_lambda_error=float(beta_error),
                max_abs_residual=root.residual.max_abs_residual,
                converged=root.converged,
            )
        )

    return Chapter5ModalCutoffRefinement(
        points=tuple(points),
        reference_max_degree=cutoffs[-1],
        reference_coefficients=reference.coefficients.copy(),
        reference_beta_lambda_1=reference.beta_lambda_1,
        max_low_mode_coefficient_error=float(
            max(point.max_low_mode_coefficient_error for point in points)
        ),
        max_beta_lambda_error=float(max(point.beta_lambda_error for point in points)),
    )


def diagnose_chapter5_modal_grid_refinement(
    beta: float,
    stacking_energy: float,
    lmax: int,
    d_rho_factors: Tuple[float, ...],
    grid_points: Tuple[int, ...],
    max_degree: int,
    initial_p2: float = 0.04,
    azimuth_points: int = 192,
    branch_tolerance: float = 5e-9,
    modal_tolerance: float = 1e-9,
    max_branch_iterations: int = 16,
    max_modal_iterations: int = 20,
    excluded_volume_scale: float = 1.0,
) -> Chapter5ModalGridRefinement:
    """Compare a Chapter 5 modal root across angular quadrature grids."""

    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid

    if len(d_rho_factors) == 0:
        raise ValueError("d_rho_factors must not be empty")
    factors = tuple(float(factor) for factor in d_rho_factors)
    if any(not np.isfinite(factor) or factor <= 0.0 for factor in factors):
        raise ValueError("d_rho_factors must be finite and positive")

    if len(grid_points) < 2:
        raise ValueError("grid_points must contain at least two grids")
    grids = tuple(int(points) for points in grid_points)
    if any(points < 2 for points in grids):
        raise ValueError("grid_points entries must be at least 2")
    if tuple(sorted(grids)) != grids:
        raise ValueError("grid_points must be sorted")

    max_degree = int(max_degree)
    if max_degree < 0 or max_degree % 2 != 0:
        raise ValueError("max_degree must be a nonnegative even integer")

    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in factors)
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )

    roots = []
    branch_status = []
    for point_count in grids:
        grid = axisymmetric_grid(num_points=point_count)
        continuation = solve_chapter5_single_phase_branch(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho_values=d_rho_values,
            lmax=lmax,
            initial_field=first_branch.isotropic_field
            + float(initial_p2) * legendre_p2(grid.nodes),
            initial_beta_lambda_1=first_branch.beta_lambda_1,
            max_root_iterations=max_branch_iterations,
            tolerance=branch_tolerance,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        branch_point = continuation.points[-1]
        modal = diagnose_chapter5_field_legendre_modes(
            grid=grid,
            field=branch_point.field,
            max_degree=max_degree,
        )
        root = solve_chapter5_modal_root(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=branch_point.d_rho,
            lmax=lmax,
            degrees=modal.degrees,
            initial_coefficients=modal.coefficients,
            initial_beta_lambda_1=branch_point.beta_lambda_1,
            azimuth_points=azimuth_points,
            tolerance=modal_tolerance,
            max_iterations=max_modal_iterations,
            excluded_volume_scale=excluded_volume_scale,
        )
        roots.append(root)
        branch_status.append(continuation.converged)

    reference = roots[-1]
    points = []
    for point_count, branch_converged, root in zip(grids, branch_status, roots):
        coefficient_error = float(
            np.max(np.abs(root.coefficients - reference.coefficients))
        )
        beta_error = abs(root.beta_lambda_1 - reference.beta_lambda_1)
        points.append(
            Chapter5ModalGridRefinementPoint(
                grid_points=point_count,
                branch_converged=branch_converged,
                root=root,
                max_coefficient_error=coefficient_error,
                beta_lambda_error=float(beta_error),
            )
        )

    return Chapter5ModalGridRefinement(
        points=tuple(points),
        reference_grid_points=grids[-1],
        reference_coefficients=reference.coefficients.copy(),
        reference_beta_lambda_1=reference.beta_lambda_1,
        max_coefficient_error=float(max(point.max_coefficient_error for point in points)),
        max_beta_lambda_error=float(max(point.beta_lambda_error for point in points)),
    )


def diagnose_chapter5_modal_length_refinement(
    beta: float,
    stacking_energy: float,
    lmax_values: Tuple[int, ...],
    d_rho_factors: Tuple[float, ...],
    grid_points: int,
    max_degree: int,
    initial_p2: float = 0.04,
    azimuth_points: int = 192,
    branch_tolerance: float = 5e-9,
    modal_tolerance: float = 1e-9,
    max_branch_iterations: int = 16,
    max_modal_iterations: int = 20,
    excluded_volume_scale: float = 1.0,
) -> Chapter5ModalLengthRefinement:
    """Compare a Chapter 5 modal root across aggregate-length cutoffs."""

    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid

    if len(lmax_values) < 2:
        raise ValueError("lmax_values must contain at least two cutoffs")
    cutoffs = tuple(int(value) for value in lmax_values)
    if any(value < 1 for value in cutoffs):
        raise ValueError("lmax_values entries must be at least 1")
    if tuple(sorted(cutoffs)) != cutoffs:
        raise ValueError("lmax_values must be sorted")

    if len(d_rho_factors) == 0:
        raise ValueError("d_rho_factors must not be empty")
    factors = tuple(float(factor) for factor in d_rho_factors)
    if any(not np.isfinite(factor) or factor <= 0.0 for factor in factors):
        raise ValueError("d_rho_factors must be finite and positive")

    grid_count = int(grid_points)
    if grid_count < 2:
        raise ValueError("grid_points must be at least 2")

    max_degree = int(max_degree)
    if max_degree < 0 or max_degree % 2 != 0:
        raise ValueError("max_degree must be a nonnegative even integer")

    reference_lmax = cutoffs[-1]
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=reference_lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in factors)
    grid = axisymmetric_grid(num_points=grid_count)

    roots = []
    branch_status = []
    for lmax in cutoffs:
        first_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho_values[0],
            lmax=lmax,
        )
        continuation = solve_chapter5_single_phase_branch(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho_values=d_rho_values,
            lmax=lmax,
            initial_field=first_branch.isotropic_field
            + float(initial_p2) * legendre_p2(grid.nodes),
            initial_beta_lambda_1=first_branch.beta_lambda_1,
            max_root_iterations=max_branch_iterations,
            tolerance=branch_tolerance,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        branch_point = continuation.points[-1]
        modal = diagnose_chapter5_field_legendre_modes(
            grid=grid,
            field=branch_point.field,
            max_degree=max_degree,
        )
        root = solve_chapter5_modal_root(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=branch_point.d_rho,
            lmax=lmax,
            degrees=modal.degrees,
            initial_coefficients=modal.coefficients,
            initial_beta_lambda_1=branch_point.beta_lambda_1,
            azimuth_points=azimuth_points,
            tolerance=modal_tolerance,
            max_iterations=max_modal_iterations,
            excluded_volume_scale=excluded_volume_scale,
        )
        roots.append(root)
        branch_status.append(continuation.converged)

    reference = roots[-1]
    points = []
    for lmax, branch_converged, root in zip(cutoffs, branch_status, roots):
        coefficient_error = float(
            np.max(np.abs(root.coefficients - reference.coefficients))
        )
        beta_error = abs(root.beta_lambda_1 - reference.beta_lambda_1)
        points.append(
            Chapter5ModalLengthRefinementPoint(
                lmax=lmax,
                branch_converged=branch_converged,
                root=root,
                max_coefficient_error=coefficient_error,
                beta_lambda_error=float(beta_error),
            )
        )

    return Chapter5ModalLengthRefinement(
        points=tuple(points),
        reference_lmax=reference_lmax,
        reference_coefficients=reference.coefficients.copy(),
        reference_beta_lambda_1=reference.beta_lambda_1,
        d_rho_values=d_rho_values,
        max_coefficient_error=float(max(point.max_coefficient_error for point in points)),
        max_beta_lambda_error=float(max(point.beta_lambda_error for point in points)),
    )


def _anisotropy_norm(grid: AngularGrid, field: np.ndarray) -> float:
    mean_field = integrate(grid, field)
    return float(np.max(np.abs(field - mean_field)))


def _conditional_orientation_entropy(
    grid: AngularGrid,
    field: np.ndarray,
    d_rho: float,
    lmax: int,
) -> np.ndarray:
    lengths = np.arange(1, lmax + 1, dtype=float)
    potentials = 2.0 * d_rho * lengths[:, None] * field[None, :]
    shifted = potentials - np.min(potentials, axis=1)[:, None]
    boltzmann = np.exp(-shifted)
    z_l = boltzmann @ grid.weights
    distributions = boltzmann / z_l[:, None]
    positive = distributions > 0.0
    return (np.where(positive, distributions * np.log(distributions), 0.0)) @ grid.weights


def _molecular_weighted_chapter5_order_parameter(
    grid: AngularGrid,
    diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    field: np.ndarray,
) -> float:
    """Compute molecular-weighted S=<P2> from the length-resolved ODFs."""

    field = _validate_field(grid, field)
    lengths = np.asarray(diagnostic.lengths, dtype=float)
    probabilities = np.asarray(diagnostic.length_probabilities, dtype=float)
    if lengths.shape != probabilities.shape:
        raise ValueError("diagnostic lengths and probabilities must have the same shape")
    if lengths.size == 0:
        raise ValueError("diagnostic must contain at least one length")
    effective_d_rho = float(diagnostic.d_rho) * float(diagnostic.excluded_volume_scale)
    potentials = 2.0 * effective_d_rho * lengths[:, None] * field[None, :]
    shifted = potentials - np.min(potentials, axis=1)[:, None]
    boltzmann = np.exp(-shifted)
    z_l = boltzmann @ grid.weights
    if np.any(z_l <= 0.0) or not np.all(np.isfinite(z_l)):
        raise ValueError("orientation partition factors must be finite and positive")
    distributions = boltzmann / z_l[:, None]
    p2 = legendre_p2(grid.nodes)
    length_orders = (distributions * p2[None, :]) @ grid.weights
    molecular_weights = lengths * probabilities
    molecular_sum = float(np.sum(molecular_weights))
    if molecular_sum <= 0.0 or not np.isfinite(molecular_sum):
        raise ValueError("molecular length weight must be finite and positive")
    return float(np.dot(molecular_weights, length_orders) / molecular_sum)


def _orientation_log_partition_factors(
    grid: AngularGrid,
    field: np.ndarray,
    d_rho: float,
    lmax: int,
) -> np.ndarray:
    lengths = np.arange(1, lmax + 1, dtype=float)
    log_weights = np.log(grid.weights)
    values = -2.0 * d_rho * lengths[:, None] * field[None, :] + log_weights[None, :]
    offsets = np.max(values, axis=1)
    return offsets + np.log(np.sum(np.exp(values - offsets[:, None]), axis=1))


def _length_resolved_onsager_b_matrix(
    grid: AngularGrid,
    field: np.ndarray,
    d_rho: float,
    lmax: int,
    azimuth_points: int,
) -> np.ndarray:
    lengths = np.arange(1, lmax + 1, dtype=float)
    potentials = 2.0 * d_rho * lengths[:, None] * field[None, :]
    shifted = potentials - np.min(potentials, axis=1)[:, None]
    boltzmann = np.exp(-shifted)
    z_l = boltzmann @ grid.weights
    distributions = boltzmann / z_l[:, None]
    kernel = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)
    fields = np.sum(kernel[None, :, :] * distributions[:, None, :], axis=2)
    angular_pair_averages = np.sum(
        distributions[:, None, :] * grid.weights[None, None, :] * fields[None, :, :],
        axis=2,
    )
    return (lengths[:, None] * lengths[None, :]) * angular_pair_averages


def evaluate_chapter5_single_phase_residual(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    beta_lambda_1: float,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
    field_update_convention: str = "definition",
) -> Chapter5SinglePhaseResidual:
    """Evaluate the finite Chapter 5 residual for a trial field and lambda."""

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    d_rho = float(d_rho)
    excluded_volume_scale = float(excluded_volume_scale)
    field_update_convention = _validate_chapter5_field_update_convention(
        field_update_convention
    )
    beta_lambda = float(beta_lambda_1)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(stacking_energy):
        raise ValueError("stacking_energy must be finite")
    if not np.isfinite(d_rho) or d_rho < 0.0:
        raise ValueError("d_rho must be finite and nonnegative")
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0.0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")
    if not np.isfinite(beta_lambda):
        raise ValueError("beta_lambda_1 must be finite")
    if lmax < 1:
        raise ValueError("lmax must be at least 1")

    field = _validate_field(grid, field)
    lengths = np.arange(1, lmax + 1, dtype=float)
    effective_d_rho = d_rho * excluded_volume_scale
    a = 2.0 * effective_d_rho
    kernel = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)

    boltzmann = np.exp(-a * lengths[:, None] * field[None, :])
    z_l = boltzmann @ grid.weights
    length_partition_factors = np.exp(-beta_lambda * lengths) * z_l
    partition_sum = float(np.sum(length_partition_factors))
    if not np.isfinite(partition_sum) or partition_sum <= 0.0:
        raise ValueError("length partition sum must be finite and positive")

    field_numerator = np.zeros_like(field)
    for length, prefactor, row in zip(lengths, np.exp(-beta_lambda * lengths), boltzmann):
        if field_update_convention == "definition":
            field_weight = length * prefactor
        else:
            field_weight = prefactor
        field_numerator += field_weight * np.sum(kernel * row[None, :], axis=1)
    field_update = field_numerator / partition_sum
    field_residual = field - field_update

    length_probabilities = length_partition_factors / partition_sum
    conditional_field_average = (boltzmann * field[None, :]) @ grid.weights / z_l
    h_excl_squared = float(np.sum(length_probabilities * lengths * conditional_field_average))
    scalar_residual = float(
        -beta * stacking_energy
        + effective_d_rho * h_excl_squared
        + np.log(partition_sum),
    )

    return Chapter5SinglePhaseResidual(
        field_update=field_update,
        field_residual=field_residual,
        scalar_residual=scalar_residual,
        length_partition_factors=length_partition_factors,
        length_probabilities=length_probabilities,
        h_excl_squared=h_excl_squared,
    )


def diagnose_chapter5_single_phase_residual_variants(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    beta_lambda_1: float,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5SinglePhaseResidualVariantComparison:
    """Compare the definition-consistent and literal printed field equations.

    The thesis definition of `H` contains a length factor in the field source,
    while the final printed quotient appears to omit it. This diagnostic keeps
    both variants visible without changing the default physical residual.
    """

    definition = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=field,
        beta_lambda_1=beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
        field_update_convention="definition",
    )
    printed = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=field,
        beta_lambda_1=beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
        field_update_convention="printed",
    )

    return Chapter5SinglePhaseResidualVariantComparison(
        d_rho=float(d_rho),
        beta_lambda_1=float(beta_lambda_1),
        definition=definition,
        printed=printed,
        max_definition_field_residual=float(np.max(np.abs(definition.field_residual))),
        max_printed_field_residual=float(np.max(np.abs(printed.field_residual))),
        max_field_update_difference=float(
            np.max(np.abs(definition.field_update - printed.field_update))
        ),
        scalar_residual_difference=float(
            abs(definition.scalar_residual - printed.scalar_residual)
        ),
    )


def diagnose_chapter5_p2_residual_linearization(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    azimuth_points: int = 192,
    epsilon: float = 1e-6,
    excluded_volume_scale: float = 1.0,
) -> Chapter5P2ResidualLinearizationDiagnostic:
    """Link the P2 kernel eigenvalue to the finite residual Jacobian.

    Around the isotropic branch, the definition-consistent field update has

    `delta T_2 = -2 d_rho lambda_2 <l^2> delta H_2`,

    where `lambda_2 = -pi/32` is the half-range apolar Onsager kernel
    eigenvalue. The finite-difference residual check verifies that the actual
    discretized residual has P2 coefficient `1 - delta T_2 / delta H_2`.
    """

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    eps = float(epsilon)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    excluded_volume_scale = float(excluded_volume_scale)
    if not np.isfinite(excluded_volume_scale) or excluded_volume_scale < 0.0:
        raise ValueError("excluded_volume_scale must be finite and nonnegative")

    effective_d_rho = float(d_rho) * excluded_volume_scale
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=effective_d_rho,
        lmax=lmax,
    )
    p2 = legendre_p2(grid.nodes)
    base_field = np.full_like(grid.nodes, branch.isotropic_field)
    perturbed_field = base_field + eps * p2
    base = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=base_field,
        beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    perturbed = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=perturbed_field,
        beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    residual_direction = (perturbed.field_residual - base.field_residual) / eps
    update_direction = (perturbed.field_update - base.field_update) / eps
    p2_norm = integrate(grid, p2 * p2)
    finite_residual_coefficient = float(integrate(grid, residual_direction * p2) / p2_norm)
    finite_update_gain = float(integrate(grid, update_direction * p2) / p2_norm)
    kernel_eigenvalue = float(onsager_legendre_eigenvalue(2))
    analytic_gain = float(
        -2.0 * effective_d_rho * kernel_eigenvalue * branch.second_length_moment
    )
    residual_coefficient = float(1.0 - analytic_gain)
    return Chapter5P2ResidualLinearizationDiagnostic(
        beta=float(beta),
        stacking_energy=float(stacking_energy),
        d_rho=effective_d_rho,
        lmax=int(lmax),
        beta_lambda_1=branch.beta_lambda_1,
        isotropic_field=branch.isotropic_field,
        second_length_moment=branch.second_length_moment,
        kernel_p2_eigenvalue=kernel_eigenvalue,
        analytic_update_gain=analytic_gain,
        residual_jacobian_p2_coefficient=residual_coefficient,
        finite_difference_update_gain=finite_update_gain,
        finite_difference_residual_coefficient=finite_residual_coefficient,
        finite_difference_gain_error=float(abs(finite_update_gain - analytic_gain)),
        epsilon=eps,
    )


def diagnose_chapter5_single_phase_free_energy(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    beta_lambda_1: float,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5SinglePhaseFreeEnergyDiagnostic:
    """Compute reduced free-energy components for a finite Chapter 5 state.

    The diagnostic uses the same normalized length probabilities and
    orientation Boltzmann factors as the residual evaluator. The excluded-volume
    sign follows the common `exp(+ d rho H_excl^2)` factor in the thesis
    length law. This is a branch diagnostic, not yet a coexistence criterion.
    """

    residual = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=field,
        beta_lambda_1=beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    excluded_volume_scale = float(excluded_volume_scale)
    effective_d_rho = float(d_rho) * excluded_volume_scale
    lengths = np.arange(1, lmax + 1, dtype=float)
    probabilities = residual.length_probabilities
    field = _validate_field(grid, field)
    log_partition_factors = _orientation_log_partition_factors(
        grid=grid,
        field=field,
        d_rho=effective_d_rho,
        lmax=lmax,
    )
    onsager_b_matrix = _length_resolved_onsager_b_matrix(
        grid=grid,
        field=field,
        d_rho=effective_d_rho,
        lmax=lmax,
        azimuth_points=azimuth_points,
    )
    aggregate_entropy = float(np.sum(probabilities * np.log(probabilities)))
    orientation_entropies = _conditional_orientation_entropy(
        grid=grid,
        field=field,
        d_rho=effective_d_rho,
        lmax=lmax,
    )
    orientational_entropy = float(np.sum(probabilities * orientation_entropies))
    stacking_term = float(beta * stacking_energy)
    excluded_volume_term = float(-effective_d_rho * residual.h_excl_squared)
    reduced_free_energy = (
        stacking_term
        + aggregate_entropy
        + orientational_entropy
        + excluded_volume_term
    )

    return Chapter5SinglePhaseFreeEnergyDiagnostic(
        d_rho=float(d_rho),
        excluded_volume_scale=excluded_volume_scale,
        beta_lambda_1=float(beta_lambda_1),
        reduced_free_energy=float(reduced_free_energy),
        stacking_term=stacking_term,
        aggregate_entropy=aggregate_entropy,
        orientational_entropy=orientational_entropy,
        excluded_volume_term=excluded_volume_term,
        h_excl_squared=residual.h_excl_squared,
        mean_length=float(np.sum(probabilities * lengths)),
        p2_amplitude=_p2_amplitude(grid, field),
        anisotropy_norm=_anisotropy_norm(grid, field),
        field_residual_norm=float(np.max(np.abs(residual.field_residual))),
        scalar_residual=residual.scalar_residual,
        lengths=lengths,
        length_probabilities=probabilities.copy(),
        onsager_b_matrix=onsager_b_matrix.copy(),
        internal_log_factors=log_partition_factors + effective_d_rho * residual.h_excl_squared,
    )


def diagnose_chapter5_modal_single_phase_free_energy(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    root: Chapter5ModalRootResult,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5SinglePhaseFreeEnergyDiagnostic:
    """Compute Chapter 5 free-energy diagnostics from a modal root."""

    field = _reconstruct_chapter5_legendre_field(
        grid=grid,
        degrees=root.degrees,
        coefficients=root.coefficients,
    )
    return diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=field,
        beta_lambda_1=root.beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )


def _chapter5_root_vector(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    beta_lambda_1: float,
    azimuth_points: int,
    excluded_volume_scale: float,
) -> Tuple[np.ndarray, Chapter5SinglePhaseResidual]:
    residual = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=field,
        beta_lambda_1=beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    return np.concatenate([residual.field_residual, [residual.scalar_residual]]), residual


def solve_beta_lambda_for_chapter5_field(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    field: np.ndarray,
    azimuth_points: int = 192,
    tolerance: float = 1e-12,
    excluded_volume_scale: float = 1.0,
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
            excluded_volume_scale=excluded_volume_scale,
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


def solve_chapter5_single_phase_root(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    initial_field: np.ndarray,
    initial_beta_lambda_1: Optional[float] = None,
    max_iterations: int = 16,
    tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5SinglePhaseRootResult:
    """Solve the finite Chapter 5 single-phase residual with damped Newton steps."""

    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")

    field = _validate_field(grid, initial_field).copy()
    if initial_beta_lambda_1 is None:
        beta_lambda = solve_beta_lambda_for_chapter5_field(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            field=field,
            azimuth_points=azimuth_points,
            tolerance=min(tol, 1e-12),
            excluded_volume_scale=excluded_volume_scale,
        )
    else:
        beta_lambda = float(initial_beta_lambda_1)
        if not np.isfinite(beta_lambda):
            raise ValueError("initial_beta_lambda_1 must be finite")

    residual_norm_history = []
    scalar_residual_history = []
    step_norm_history = []
    converged = False

    for _ in range(max_iterations):
        root_vector, residual = _chapter5_root_vector(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            field=field,
            beta_lambda_1=beta_lambda,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        field_residual_norm = float(np.max(np.abs(residual.field_residual)))
        residual_norm = max(field_residual_norm, abs(residual.scalar_residual))
        residual_norm_history.append(field_residual_norm)
        scalar_residual_history.append(residual.scalar_residual)
        if residual_norm < tol:
            converged = True
            break

        x = np.concatenate([field, [beta_lambda]])
        jacobian = np.empty((len(x), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            perturbed_vector, _ = _chapter5_root_vector(
                grid=grid,
                beta=beta,
                stacking_energy=stacking_energy,
                d_rho=d_rho,
                lmax=lmax,
                field=perturbed[:-1],
                beta_lambda_1=perturbed[-1],
                azimuth_points=azimuth_points,
                excluded_volume_scale=excluded_volume_scale,
            )
            jacobian[:, column] = (perturbed_vector - root_vector) / step

        try:
            delta = np.linalg.solve(jacobian, -root_vector)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(jacobian, -root_vector, rcond=None)[0]

        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                _, candidate_residual = _chapter5_root_vector(
                    grid=grid,
                    beta=beta,
                    stacking_energy=stacking_energy,
                    d_rho=d_rho,
                    lmax=lmax,
                    field=candidate[:-1],
                    beta_lambda_1=candidate[-1],
                    azimuth_points=azimuth_points,
                    excluded_volume_scale=excluded_volume_scale,
                )
                candidate_norm = max(
                    float(np.max(np.abs(candidate_residual.field_residual))),
                    abs(candidate_residual.scalar_residual),
                )
                if candidate_norm < residual_norm:
                    field = candidate[:-1]
                    beta_lambda = candidate[-1]
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5

        if not accepted:
            break

    return Chapter5SinglePhaseRootResult(
        field=field,
        beta_lambda_1=beta_lambda,
        residual_norm_history=tuple(residual_norm_history),
        scalar_residual_history=tuple(scalar_residual_history),
        step_norm_history=tuple(step_norm_history),
        p2_amplitude=_p2_amplitude(grid, field),
        anisotropy_norm=_anisotropy_norm(grid, field),
        iterations=len(residual_norm_history),
        converged=converged,
    )


def solve_chapter5_single_phase_branch(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho_values: Tuple[float, ...],
    lmax: int,
    initial_field: np.ndarray,
    initial_beta_lambda_1: Optional[float] = None,
    max_root_iterations: int = 16,
    tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5BranchContinuationResult:
    """Continue single-phase Chapter 5 roots over prescribed d_rho values."""

    if len(d_rho_values) == 0:
        raise ValueError("d_rho_values must not be empty")
    field = _validate_field(grid, initial_field).copy()
    beta_lambda = initial_beta_lambda_1
    points = []

    for d_rho in d_rho_values:
        root = solve_chapter5_single_phase_root(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=float(d_rho),
            lmax=lmax,
            initial_field=field,
            initial_beta_lambda_1=beta_lambda,
            max_iterations=max_root_iterations,
            tolerance=tolerance,
            jacobian_step=jacobian_step,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        residual_norm = root.residual_norm_history[-1]
        scalar_residual = root.scalar_residual_history[-1]
        points.append(
            Chapter5BranchPoint(
                d_rho=float(d_rho),
                field=root.field,
                beta_lambda_1=root.beta_lambda_1,
                residual_norm=residual_norm,
                scalar_residual=scalar_residual,
                p2_amplitude=root.p2_amplitude,
                anisotropy_norm=root.anisotropy_norm,
                iterations=root.iterations,
                converged=root.converged,
            )
        )
        if not root.converged:
            break
        field = root.field
        beta_lambda = root.beta_lambda_1

    return Chapter5BranchContinuationResult(
        points=tuple(points),
        converged=len(points) == len(d_rho_values) and all(point.converged for point in points),
    )


def compare_chapter5_branch_free_energy(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    branch: Chapter5BranchContinuationResult,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5BranchFreeEnergyComparison:
    """Compare isotropic and continued nematic branch diagnostics."""

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    entries = []
    for point in branch.points:
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=point.d_rho * float(excluded_volume_scale),
            lmax=lmax,
        )
        isotropic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=point.d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        nematic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=point.d_rho,
            lmax=lmax,
            field=point.field,
            beta_lambda_1=point.beta_lambda_1,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        entries.append(
            Chapter5BranchFreeEnergyEntry(
                d_rho=point.d_rho,
                isotropic=isotropic,
                nematic=nematic,
                free_energy_difference=nematic.reduced_free_energy - isotropic.reduced_free_energy,
            )
        )
    return Chapter5BranchFreeEnergyComparison(entries=tuple(entries))


def compare_chapter5_modal_branch_free_energy(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    branch: Chapter5ModalBranchContinuationResult,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5BranchFreeEnergyComparison:
    """Compare isotropic and direct-modal nematic branch diagnostics."""

    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch

    entries = []
    for point in branch.points:
        isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=point.d_rho * float(excluded_volume_scale),
            lmax=lmax,
        )
        isotropic = diagnose_chapter5_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=point.d_rho,
            lmax=lmax,
            field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
            beta_lambda_1=isotropic_branch.beta_lambda_1,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        nematic = diagnose_chapter5_modal_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=point.d_rho,
            lmax=lmax,
            root=point.root,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
        )
        entries.append(
            Chapter5BranchFreeEnergyEntry(
                d_rho=point.d_rho,
                isotropic=isotropic,
                nematic=nematic,
                free_energy_difference=nematic.reduced_free_energy - isotropic.reduced_free_energy,
            )
        )
    return Chapter5BranchFreeEnergyComparison(entries=tuple(entries))


def chapter5_coexistence_phase_state(
    diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    aggregate_density: float,
    orientation_excess_quadratic_coefficient: float = 0.0,
    kernel_excess_quadratic_coefficient: float = 0.0,
    length_resolved_kernel_excess_coefficient: float = 0.0,
    parsons_lee_excluded_volume_coefficient: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    unified_excluded_volume_coefficient: float = 0.0,
    unified_maier_saupe_strength: float = 0.0,
    aggregate_excess_coefficient: float = 0.0,
    molecular_excess_coefficient: float = 0.0,
    molecular_excess_quadratic_coefficient: float = 0.0,
    osmotic_offset_free_energy_density: float = 0.0,
) -> Chapter5CoexistencePhaseState:
    """Convert a branch diagnostic into a density-aware coexistence phase state."""

    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")
    orientation_excess_quadratic_coefficient = float(orientation_excess_quadratic_coefficient)
    if not np.isfinite(orientation_excess_quadratic_coefficient):
        raise ValueError("orientation_excess_quadratic_coefficient must be finite")
    kernel_excess_quadratic_coefficient = float(kernel_excess_quadratic_coefficient)
    if not np.isfinite(kernel_excess_quadratic_coefficient):
        raise ValueError("kernel_excess_quadratic_coefficient must be finite")
    length_resolved_kernel_excess_coefficient = float(length_resolved_kernel_excess_coefficient)
    if not np.isfinite(length_resolved_kernel_excess_coefficient):
        raise ValueError("length_resolved_kernel_excess_coefficient must be finite")
    parsons_lee_excluded_volume_coefficient = float(parsons_lee_excluded_volume_coefficient)
    if not np.isfinite(parsons_lee_excluded_volume_coefficient):
        raise ValueError("parsons_lee_excluded_volume_coefficient must be finite")
    parsons_lee_packing_length_scale = float(parsons_lee_packing_length_scale)
    if not np.isfinite(parsons_lee_packing_length_scale) or parsons_lee_packing_length_scale < 0.0:
        raise ValueError("parsons_lee_packing_length_scale must be finite and nonnegative")
    unified_excluded_volume_coefficient = float(unified_excluded_volume_coefficient)
    if not np.isfinite(unified_excluded_volume_coefficient):
        raise ValueError("unified_excluded_volume_coefficient must be finite")
    unified_maier_saupe_strength = float(unified_maier_saupe_strength)
    if not np.isfinite(unified_maier_saupe_strength) or unified_maier_saupe_strength < 0.0:
        raise ValueError("unified_maier_saupe_strength must be finite and nonnegative")
    aggregate_excess_coefficient = float(aggregate_excess_coefficient)
    if not np.isfinite(aggregate_excess_coefficient):
        raise ValueError("aggregate_excess_coefficient must be finite")
    molecular_excess_coefficient = float(molecular_excess_coefficient)
    if not np.isfinite(molecular_excess_coefficient):
        raise ValueError("molecular_excess_coefficient must be finite")
    molecular_excess_quadratic_coefficient = float(molecular_excess_quadratic_coefficient)
    if not np.isfinite(molecular_excess_quadratic_coefficient):
        raise ValueError("molecular_excess_quadratic_coefficient must be finite")
    osmotic_offset_free_energy_density = float(osmotic_offset_free_energy_density)
    if not np.isfinite(osmotic_offset_free_energy_density):
        raise ValueError("osmotic_offset_free_energy_density must be finite")

    aggregate_counts = density * diagnostic.length_probabilities
    molecule_density = density * diagnostic.mean_length
    packing_volumes = parsons_lee_packing_length_scale * diagnostic.lengths
    parsons_lee_packing_fraction = float(np.dot(aggregate_counts, packing_volumes))
    parsons_lee_factor = parsons_lee_scale(parsons_lee_packing_fraction)
    parsons_lee_factor_derivative = parsons_lee_scale_derivative(parsons_lee_packing_fraction)
    b_contraction = float(aggregate_counts @ diagnostic.onsager_b_matrix @ aggregate_counts)
    orientation_excess_free_energy_density = (
        orientation_excess_quadratic_coefficient
        * diagnostic.p2_amplitude**2
        * density**2
    )
    kernel_excess_free_energy_density = (
        kernel_excess_quadratic_coefficient
        * diagnostic.h_excl_squared
        * density**2
    )
    length_resolved_kernel_excess_free_energy_density = float(
        length_resolved_kernel_excess_coefficient
        * aggregate_counts
        @ diagnostic.onsager_b_matrix
        @ aggregate_counts
    )
    parsons_lee_excluded_volume_free_energy_density = (
        0.5
        * parsons_lee_excluded_volume_coefficient
        * parsons_lee_factor
        * b_contraction
    )
    unified_excluded_volume_free_energy_density = (
        unified_excluded_volume_coefficient
        * diagnostic.h_excl_squared
        * molecule_density**2
    )
    unified_meanfield_free_energy_density = (
        -0.5
        * unified_maier_saupe_strength
        * molecule_density**2
        * diagnostic.p2_amplitude**2
    )
    aggregate_excess_free_energy_density = aggregate_excess_coefficient * density
    molecular_excess_free_energy_density = (
        molecular_excess_coefficient * molecule_density
        + 0.5 * molecular_excess_quadratic_coefficient * molecule_density**2
    )
    orientation_excess_chemical_potential_shift = (
        2.0
        * orientation_excess_quadratic_coefficient
        * diagnostic.p2_amplitude**2
        * density
    )
    kernel_excess_chemical_potential_shift = (
        2.0
        * kernel_excess_quadratic_coefficient
        * diagnostic.h_excl_squared
        * density
    )
    length_resolved_kernel_excess_chemical_potential_shifts = (
        2.0
        * length_resolved_kernel_excess_coefficient
        * (diagnostic.onsager_b_matrix @ aggregate_counts)
    )
    parsons_lee_excluded_volume_chemical_potential_shifts = (
        parsons_lee_excluded_volume_coefficient
        * parsons_lee_factor
        * (diagnostic.onsager_b_matrix @ aggregate_counts)
        + 0.5
        * parsons_lee_excluded_volume_coefficient
        * parsons_lee_factor_derivative
        * packing_volumes
        * b_contraction
    )
    unified_chemical_potential_shifts = (
        (
            2.0
            * unified_excluded_volume_coefficient
            * diagnostic.h_excl_squared
            * molecule_density
        )
        - (
            unified_maier_saupe_strength
            * molecule_density
            * diagnostic.p2_amplitude**2
        )
    ) * diagnostic.lengths
    molecular_excess_chemical_potential_shifts = (
        molecular_excess_coefficient
        + molecular_excess_quadratic_coefficient * molecule_density
    ) * diagnostic.lengths
    zero_shifts = np.zeros_like(diagnostic.lengths, dtype=float)

    def contribution(
        name: str,
        free_energy_density: float,
        chemical_potential_shifts: np.ndarray | float,
    ) -> Chapter5FreeEnergyDerivativeContribution:
        shifts = np.asarray(chemical_potential_shifts, dtype=float)
        if shifts.shape == ():
            shifts = np.full_like(diagnostic.lengths, float(shifts), dtype=float)
        if shifts.shape != diagnostic.lengths.shape:
            raise ValueError("contribution chemical-potential shifts must match lengths")
        free_energy = float(free_energy_density)
        pressure = float(np.dot(aggregate_counts, shifts) - free_energy)
        return Chapter5FreeEnergyDerivativeContribution(
            name=name,
            free_energy_density=free_energy,
            chemical_potential_shifts=shifts.copy(),
            pressure_shift=pressure,
        )

    derivative_contributions = (
        contribution(
            "orientation_excess",
            orientation_excess_free_energy_density,
            orientation_excess_chemical_potential_shift,
        ),
        contribution(
            "kernel_excess",
            kernel_excess_free_energy_density,
            kernel_excess_chemical_potential_shift,
        ),
        contribution(
            "length_resolved_kernel_excess",
            length_resolved_kernel_excess_free_energy_density,
            length_resolved_kernel_excess_chemical_potential_shifts,
        ),
        contribution(
            "parsons_lee_excluded_volume",
            parsons_lee_excluded_volume_free_energy_density,
            parsons_lee_excluded_volume_chemical_potential_shifts,
        ),
        contribution(
            "unified_excluded_volume_and_meanfield",
            unified_excluded_volume_free_energy_density
            + unified_meanfield_free_energy_density,
            unified_chemical_potential_shifts,
        ),
        contribution(
            "aggregate_excess",
            aggregate_excess_free_energy_density,
            aggregate_excess_coefficient,
        ),
        contribution(
            "molecular_excess",
            molecular_excess_free_energy_density,
            molecular_excess_chemical_potential_shifts,
        ),
        contribution(
            "osmotic_offset",
            osmotic_offset_free_energy_density,
            zero_shifts,
        ),
    )
    chemical_potentials = (
        np.log(aggregate_counts)
        + diagnostic.stacking_term
        - diagnostic.internal_log_factors
        + orientation_excess_chemical_potential_shift
        + kernel_excess_chemical_potential_shift
        + length_resolved_kernel_excess_chemical_potential_shifts
        + parsons_lee_excluded_volume_chemical_potential_shifts
        + unified_chemical_potential_shifts
        + aggregate_excess_coefficient
        + molecular_excess_chemical_potential_shifts
    )
    free_energy_density = float(
        np.dot(
            aggregate_counts,
            np.log(aggregate_counts)
            - 1.0
            + diagnostic.stacking_term
            - diagnostic.internal_log_factors,
        )
        + orientation_excess_free_energy_density
        + kernel_excess_free_energy_density
        + length_resolved_kernel_excess_free_energy_density
        + parsons_lee_excluded_volume_free_energy_density
        + unified_excluded_volume_free_energy_density
        + unified_meanfield_free_energy_density
        + aggregate_excess_free_energy_density
        + molecular_excess_free_energy_density
        + osmotic_offset_free_energy_density
    )
    pressure_from_free_energy = float(
        np.dot(aggregate_counts, chemical_potentials) - free_energy_density
    )
    stationarity_values = chemical_potentials + diagnostic.beta_lambda_1 * diagnostic.lengths
    stationarity_constant = float(np.mean(stationarity_values))
    stationarity_residual = float(np.max(np.abs(stationarity_values - stationarity_constant)))

    return Chapter5CoexistencePhaseState(
        aggregate_density=density,
        molecule_density=molecule_density,
        free_energy_density=free_energy_density,
        osmotic_pressure=pressure_from_free_energy,
        pressure_from_free_energy=pressure_from_free_energy,
        orientation_excess_quadratic_coefficient=orientation_excess_quadratic_coefficient,
        orientation_excess_free_energy_density=float(orientation_excess_free_energy_density),
        kernel_excess_quadratic_coefficient=kernel_excess_quadratic_coefficient,
        kernel_excess_free_energy_density=float(kernel_excess_free_energy_density),
        length_resolved_kernel_excess_coefficient=length_resolved_kernel_excess_coefficient,
        length_resolved_kernel_excess_free_energy_density=(
            length_resolved_kernel_excess_free_energy_density
        ),
        parsons_lee_excluded_volume_coefficient=parsons_lee_excluded_volume_coefficient,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        parsons_lee_packing_fraction=parsons_lee_packing_fraction,
        parsons_lee_excluded_volume_free_energy_density=(
            parsons_lee_excluded_volume_free_energy_density
        ),
        unified_excluded_volume_coefficient=unified_excluded_volume_coefficient,
        unified_maier_saupe_strength=unified_maier_saupe_strength,
        unified_excluded_volume_free_energy_density=(
            unified_excluded_volume_free_energy_density
        ),
        unified_meanfield_free_energy_density=unified_meanfield_free_energy_density,
        aggregate_excess_coefficient=aggregate_excess_coefficient,
        aggregate_excess_free_energy_density=aggregate_excess_free_energy_density,
        molecular_excess_coefficient=molecular_excess_coefficient,
        molecular_excess_quadratic_coefficient=molecular_excess_quadratic_coefficient,
        molecular_excess_free_energy_density=molecular_excess_free_energy_density,
        osmotic_offset_free_energy_density=osmotic_offset_free_energy_density,
        derivative_contributions=derivative_contributions,
        lengths=diagnostic.lengths.copy(),
        length_probabilities=diagnostic.length_probabilities.copy(),
        aggregate_count_densities=aggregate_counts.copy(),
        aggregate_chemical_potentials=chemical_potentials,
        stationarity_values=stationarity_values,
        stationarity_constant=stationarity_constant,
        stationarity_residual=stationarity_residual,
        mean_length=diagnostic.mean_length,
        beta_lambda_1=diagnostic.beta_lambda_1,
        p2_amplitude=diagnostic.p2_amplitude,
        anisotropy_norm=diagnostic.anisotropy_norm,
    )


def chapter5_coexistence_phase_state_from_densities(
    diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    aggregate_count_densities: np.ndarray,
    orientation_excess_quadratic_coefficient: float = 0.0,
    kernel_excess_quadratic_coefficient: float = 0.0,
    length_resolved_kernel_excess_coefficient: float = 0.0,
    parsons_lee_excluded_volume_coefficient: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    unified_excluded_volume_coefficient: float = 0.0,
    unified_maier_saupe_strength: float = 0.0,
    aggregate_excess_coefficient: float = 0.0,
    molecular_excess_coefficient: float = 0.0,
    molecular_excess_quadratic_coefficient: float = 0.0,
    osmotic_offset_free_energy_density: float = 0.0,
) -> Chapter5CoexistencePhaseState:
    """Build a Chapter 5 phase state from explicit length-resolved densities."""

    aggregate_counts = np.asarray(aggregate_count_densities, dtype=float)
    if aggregate_counts.shape != diagnostic.lengths.shape:
        raise ValueError("aggregate_count_densities must match the length grid")
    if not np.all(np.isfinite(aggregate_counts)) or np.any(aggregate_counts <= 0.0):
        raise ValueError("aggregate_count_densities must be finite and positive")

    aggregate_density = float(np.sum(aggregate_counts))
    molecule_density = float(np.dot(diagnostic.lengths, aggregate_counts))
    adjusted_diagnostic = Chapter5SinglePhaseFreeEnergyDiagnostic(
        d_rho=diagnostic.d_rho,
        excluded_volume_scale=diagnostic.excluded_volume_scale,
        beta_lambda_1=diagnostic.beta_lambda_1,
        reduced_free_energy=diagnostic.reduced_free_energy,
        stacking_term=diagnostic.stacking_term,
        aggregate_entropy=diagnostic.aggregate_entropy,
        orientational_entropy=diagnostic.orientational_entropy,
        excluded_volume_term=diagnostic.excluded_volume_term,
        h_excl_squared=diagnostic.h_excl_squared,
        mean_length=molecule_density / aggregate_density,
        p2_amplitude=diagnostic.p2_amplitude,
        anisotropy_norm=diagnostic.anisotropy_norm,
        field_residual_norm=diagnostic.field_residual_norm,
        scalar_residual=diagnostic.scalar_residual,
        lengths=diagnostic.lengths.copy(),
        length_probabilities=aggregate_counts / aggregate_density,
        onsager_b_matrix=diagnostic.onsager_b_matrix.copy(),
        internal_log_factors=diagnostic.internal_log_factors.copy(),
    )
    return chapter5_coexistence_phase_state(
        adjusted_diagnostic,
        aggregate_density=aggregate_density,
        orientation_excess_quadratic_coefficient=orientation_excess_quadratic_coefficient,
        kernel_excess_quadratic_coefficient=kernel_excess_quadratic_coefficient,
        length_resolved_kernel_excess_coefficient=length_resolved_kernel_excess_coefficient,
        parsons_lee_excluded_volume_coefficient=parsons_lee_excluded_volume_coefficient,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        unified_excluded_volume_coefficient=unified_excluded_volume_coefficient,
        unified_maier_saupe_strength=unified_maier_saupe_strength,
        aggregate_excess_coefficient=aggregate_excess_coefficient,
        molecular_excess_coefficient=molecular_excess_coefficient,
        molecular_excess_quadratic_coefficient=molecular_excess_quadratic_coefficient,
        osmotic_offset_free_energy_density=osmotic_offset_free_energy_density,
    )


def _stable_sigmoid(value: float) -> float:
    """Map a finite logit to an open interval phase fraction."""

    value = float(value)
    if not np.isfinite(value):
        raise ValueError("logit value must be finite")
    if value >= 0.0:
        return float(1.0 / (1.0 + np.exp(-value)))
    exp_value = np.exp(value)
    return float(exp_value / (1.0 + exp_value))


def chapter5_in_coexistence_residual(
    isotropic: Chapter5CoexistencePhaseState,
    nematic: Chapter5CoexistencePhaseState,
    nematic_fraction: float,
    total_molecule_density: float,
    nematic_linear_shift: float = 0.0,
    nematic_chemical_potential_shifts: Optional[np.ndarray] = None,
    projection_order: int = 2,
) -> Chapter5INCoexistenceResidual:
    """Build the first explicit residual vector for Chapter 5 I-N coexistence."""

    if isotropic.lengths.shape != nematic.lengths.shape or not np.allclose(
        isotropic.lengths,
        nematic.lengths,
    ):
        raise ValueError("phase states must use the same length grid")

    fraction = float(nematic_fraction)
    if not np.isfinite(fraction):
        raise ValueError("nematic_fraction must be finite")
    linear_shift = float(nematic_linear_shift)
    if not np.isfinite(linear_shift):
        raise ValueError("nematic_linear_shift must be finite")
    if nematic_chemical_potential_shifts is None:
        explicit_shifts = np.zeros_like(isotropic.lengths)
    else:
        explicit_shifts = np.asarray(nematic_chemical_potential_shifts, dtype=float)
        if explicit_shifts.shape != isotropic.lengths.shape:
            raise ValueError("nematic_chemical_potential_shifts must match lengths")
        if not np.all(np.isfinite(explicit_shifts)):
            raise ValueError("nematic_chemical_potential_shifts must be finite")
    target_density = float(total_molecule_density)
    if not np.isfinite(target_density) or target_density <= 0.0:
        raise ValueError("total_molecule_density must be finite and positive")

    phase_fraction_residual = max(0.0, -fraction, fraction - 1.0)
    chemical_potential_residuals = (
        nematic.aggregate_chemical_potentials
        - isotropic.aggregate_chemical_potentials
        + linear_shift * isotropic.lengths
        + explicit_shifts
    )
    pressure_residual = nematic.osmotic_pressure - isotropic.osmotic_pressure
    global_molecule_residual = (
        (1.0 - fraction) * isotropic.molecule_density
        + fraction * nematic.molecule_density
        - target_density
    )

    return Chapter5INCoexistenceResidual(
        lengths=isotropic.lengths.copy(),
        chemical_potential_residuals=chemical_potential_residuals,
        max_chemical_potential_residual=float(np.max(np.abs(chemical_potential_residuals))),
        pressure_residual=float(pressure_residual),
        global_molecule_residual=float(global_molecule_residual),
        phase_fraction_residual=float(phase_fraction_residual),
        nematic_fraction=fraction,
        nematic_linear_shift=linear_shift,
        total_molecule_density=target_density,
        chemical_potential_projection=project_length_residual(
            isotropic.lengths,
            chemical_potential_residuals,
            basis_order=projection_order,
        ),
    )


def chapter5_in_coexistence_derivative_contribution_table(
    isotropic: Chapter5CoexistencePhaseState,
    nematic: Chapter5CoexistencePhaseState,
) -> Tuple[Chapter5INCoexistenceDerivativeContribution, ...]:
    """Split I-N chemical-potential and pressure residuals by free-energy term."""

    if isotropic.lengths.shape != nematic.lengths.shape or not np.allclose(
        isotropic.lengths,
        nematic.lengths,
    ):
        raise ValueError("phase states must use the same length grid")

    isotropic_by_name = {
        contribution.name: contribution
        for contribution in isotropic.derivative_contributions
    }
    nematic_by_name = {
        contribution.name: contribution
        for contribution in nematic.derivative_contributions
    }
    if len(isotropic_by_name) != len(isotropic.derivative_contributions):
        raise ValueError("isotropic derivative contribution names must be unique")
    if len(nematic_by_name) != len(nematic.derivative_contributions):
        raise ValueError("nematic derivative contribution names must be unique")
    if isotropic_by_name.keys() != nematic_by_name.keys():
        raise ValueError("phase states must use matching derivative contributions")

    entries = []
    for nematic_contribution in nematic.derivative_contributions:
        isotropic_contribution = isotropic_by_name[nematic_contribution.name]
        chemical_residual = (
            nematic_contribution.chemical_potential_shifts
            - isotropic_contribution.chemical_potential_shifts
        )
        free_energy_difference = (
            nematic_contribution.free_energy_density
            - isotropic_contribution.free_energy_density
        )
        pressure_residual = (
            nematic_contribution.pressure_shift
            - isotropic_contribution.pressure_shift
        )
        entries.append(
            Chapter5INCoexistenceDerivativeContribution(
                name=nematic_contribution.name,
                isotropic_free_energy_density=(
                    isotropic_contribution.free_energy_density
                ),
                nematic_free_energy_density=nematic_contribution.free_energy_density,
                free_energy_density_difference=float(free_energy_difference),
                chemical_potential_residuals=chemical_residual.copy(),
                max_abs_chemical_potential_residual=float(
                    np.max(np.abs(chemical_residual))
                ),
                isotropic_pressure_shift=isotropic_contribution.pressure_shift,
                nematic_pressure_shift=nematic_contribution.pressure_shift,
                pressure_residual=float(pressure_residual),
            )
        )

    return tuple(entries)


def evaluate_chapter5_parent_binodal_residual(
    parent_aggregate_densities: np.ndarray,
    isotropic: Chapter5CoexistencePhaseState,
    nematic: Chapter5CoexistencePhaseState,
    nematic_fraction: float,
) -> Chapter5ParentBinodalResidual:
    """Evaluate the length-resolved parent-distribution I-N binodal residual.

    This is the full-residual counterpart to the older low-order coexistence
    projection. It does not solve for the two phases; it checks the binodal
    conditions for a proposed pair of phase states and a parent distribution:
    common length-resolved chemical potentials, common pressure, length-wise
    lever rule, and ODF stationarity diagnostics carried by each phase state.
    """

    if isotropic.lengths.shape != nematic.lengths.shape or not np.allclose(
        isotropic.lengths,
        nematic.lengths,
    ):
        raise ValueError("phase states must use the same length grid")

    parent = np.asarray(parent_aggregate_densities, dtype=float)
    if parent.shape != isotropic.lengths.shape:
        raise ValueError("parent_aggregate_densities must match the length grid")
    if not np.all(np.isfinite(parent)) or np.any(parent < 0.0):
        raise ValueError("parent_aggregate_densities must be finite and nonnegative")

    fraction = float(nematic_fraction)
    if not np.isfinite(fraction):
        raise ValueError("nematic_fraction must be finite")

    phase_fraction_residual = max(0.0, -fraction, fraction - 1.0)
    mixture = (
        (1.0 - fraction) * isotropic.aggregate_count_densities
        + fraction * nematic.aggregate_count_densities
    )
    lever_rule_residuals = parent - mixture
    parent_molecule_density = float(np.dot(isotropic.lengths, parent))
    mixture_molecule_density = float(np.dot(isotropic.lengths, mixture))
    chemical_potential_residuals = (
        isotropic.aggregate_chemical_potentials
        - nematic.aggregate_chemical_potentials
    )
    pressure_residual = isotropic.osmotic_pressure - nematic.osmotic_pressure
    max_stationarity_residual = max(
        isotropic.stationarity_residual,
        nematic.stationarity_residual,
    )

    return Chapter5ParentBinodalResidual(
        lengths=isotropic.lengths.copy(),
        parent_aggregate_densities=parent.copy(),
        mixture_aggregate_densities=mixture,
        lever_rule_residuals=lever_rule_residuals,
        max_lever_rule_residual=float(np.max(np.abs(lever_rule_residuals))),
        parent_molecule_density=parent_molecule_density,
        mixture_molecule_density=mixture_molecule_density,
        global_molecule_residual=parent_molecule_density - mixture_molecule_density,
        chemical_potential_residuals=chemical_potential_residuals,
        max_chemical_potential_residual=float(np.max(np.abs(chemical_potential_residuals))),
        pressure_residual=float(pressure_residual),
        nematic_fraction=fraction,
        phase_fraction_residual=float(phase_fraction_residual),
        isotropic_stationarity_residual=isotropic.stationarity_residual,
        nematic_stationarity_residual=nematic.stationarity_residual,
        max_stationarity_residual=float(max_stationarity_residual),
    )


def calibrate_chapter5_parent_binodal_affine_reservoir(
    residual: Chapter5ParentBinodalResidual,
) -> Chapter5ParentBinodalAffineReservoirCalibration:
    """Fit the affine nematic reservoir controls implied by a full binodal residual.

    The chemical residual convention is `mu_l^I - mu_l^N`. A nematic aggregate
    standard-potential term `a_N sum_l rho_l^N` and molecular term
    `k_N sum_l l rho_l^N` therefore shift the residual by `-(a_N + k_N l)`.
    The osmotic offset `omega_N` shifts the pressure residual `Pi_I - Pi_N` by
    `+omega_N`.
    """

    projection = project_length_residual(
        residual.lengths,
        residual.chemical_potential_residuals,
        basis_order=2,
    )
    aggregate_excess = float(projection.coefficients[0])
    molecular_excess = float(projection.coefficients[1])
    osmotic_offset = -float(residual.pressure_residual)
    corrected_chemical = (
        residual.chemical_potential_residuals - projection.reconstructed
    )
    corrected_pressure = float(residual.pressure_residual + osmotic_offset)
    max_corrected_chemical = float(np.max(np.abs(corrected_chemical)))
    max_corrected_binodal = float(
        max(
            max_corrected_chemical,
            abs(corrected_pressure),
            residual.max_lever_rule_residual,
            residual.phase_fraction_residual,
        )
    )

    return Chapter5ParentBinodalAffineReservoirCalibration(
        source_residual=residual,
        chemical_potential_projection=projection,
        nematic_aggregate_excess_coefficient=aggregate_excess,
        nematic_molecular_excess_coefficient=molecular_excess,
        nematic_osmotic_offset_free_energy_density=osmotic_offset,
        corrected_chemical_potential_residuals=corrected_chemical,
        max_corrected_chemical_potential_residual=max_corrected_chemical,
        corrected_pressure_residual=corrected_pressure,
        max_corrected_binodal_residual=max_corrected_binodal,
    )


def diagnose_chapter5_parent_binodal_affine_reservoir_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    isotropic_aggregate_density: float,
    nematic_aggregate_density: float,
    nematic_fraction: float,
) -> Chapter5ParentBinodalAffineReservoirBranch:
    """Scan full-length affine reservoir targets along a Chapter 5 branch."""

    if len(comparison.entries) == 0:
        raise ValueError("comparison must contain at least one branch entry")
    isotropic_density = float(isotropic_aggregate_density)
    if not np.isfinite(isotropic_density) or isotropic_density <= 0.0:
        raise ValueError("isotropic_aggregate_density must be finite and positive")
    nematic_density = float(nematic_aggregate_density)
    if not np.isfinite(nematic_density) or nematic_density <= 0.0:
        raise ValueError("nematic_aggregate_density must be finite and positive")
    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("nematic_fraction must be finite and in [0, 1]")

    points = []
    for entry in comparison.entries:
        isotropic = chapter5_coexistence_phase_state(
            entry.isotropic,
            aggregate_density=isotropic_density,
        )
        nematic = chapter5_coexistence_phase_state(
            entry.nematic,
            aggregate_density=nematic_density,
        )
        parent = (
            (1.0 - fraction) * isotropic.aggregate_count_densities
            + fraction * nematic.aggregate_count_densities
        )
        residual = evaluate_chapter5_parent_binodal_residual(
            parent_aggregate_densities=parent,
            isotropic=isotropic,
            nematic=nematic,
            nematic_fraction=fraction,
        )
        calibration = calibrate_chapter5_parent_binodal_affine_reservoir(residual)
        points.append(
            Chapter5ParentBinodalAffineReservoirBranchPoint(
                d_rho=float(entry.d_rho),
                isotropic=isotropic,
                nematic=nematic,
                parent_aggregate_densities=parent.copy(),
                calibration=calibration,
                fractionation_ratio=nematic.mean_length / isotropic.mean_length,
            )
        )

    return Chapter5ParentBinodalAffineReservoirBranch(
        points=tuple(points),
        isotropic_aggregate_density=isotropic_density,
        nematic_aggregate_density=nematic_density,
        nematic_fraction=fraction,
        max_corrected_chemical_potential_residual=float(
            max(
                point.calibration.max_corrected_chemical_potential_residual
                for point in points
            )
        ),
        max_corrected_binodal_residual=float(
            max(point.calibration.max_corrected_binodal_residual for point in points)
        ),
    )


def diagnose_chapter5_parent_binodal_fractionation_ledger(
    branch: Chapter5ParentBinodalAffineReservoirBranch,
) -> Chapter5ParentBinodalFractionationLedger:
    """Summarize length-distribution fractionation along a binodal scaffold."""

    if len(branch.points) == 0:
        raise ValueError("branch must contain at least one point")

    points = []
    for point in branch.points:
        isotropic_counts = np.asarray(
            point.isotropic.aggregate_count_densities,
            dtype=float,
        )
        nematic_counts = np.asarray(
            point.nematic.aggregate_count_densities,
            dtype=float,
        )
        if isotropic_counts.shape != nematic_counts.shape:
            raise ValueError("isotropic and nematic distributions must align")
        if np.any(isotropic_counts <= 0.0) or np.any(nematic_counts <= 0.0):
            raise ValueError("phase aggregate densities must be positive")

        isotropic_probs = isotropic_counts / float(np.sum(isotropic_counts))
        nematic_probs = nematic_counts / float(np.sum(nematic_counts))
        ratios = nematic_probs / isotropic_probs
        lengths = point.calibration.source_residual.lengths.copy()
        if lengths.shape != ratios.shape:
            lengths = np.arange(1, ratios.size + 1, dtype=float)
        design = np.column_stack([np.ones_like(lengths), lengths])
        _, log_slope = np.linalg.lstsq(design, np.log(ratios), rcond=None)[0]
        points.append(
            Chapter5ParentBinodalFractionationLedgerPoint(
                d_rho=point.d_rho,
                lengths=lengths.copy(),
                isotropic_length_probabilities=isotropic_probs.copy(),
                nematic_length_probabilities=nematic_probs.copy(),
                enrichment_ratios=ratios.copy(),
                log_enrichment_slope=float(log_slope),
                isotropic_mean_length=point.isotropic.mean_length,
                nematic_mean_length=point.nematic.mean_length,
                fractionation_ratio=point.fractionation_ratio,
                short_aggregate_depleted=bool(ratios[0] < 1.0),
                long_aggregate_enriched=bool(ratios[-1] > 1.0),
                long_aggregate_enrichment_monotone=bool(
                    np.all(np.diff(ratios) > 0.0)
                ),
                max_corrected_binodal_residual=(
                    point.calibration.max_corrected_binodal_residual
                ),
            )
        )

    fractionation = np.asarray(
        [point.fractionation_ratio for point in points],
        dtype=float,
    )
    return Chapter5ParentBinodalFractionationLedger(
        points=tuple(points),
        min_fractionation_ratio=float(np.min(fractionation)),
        max_fractionation_ratio=float(np.max(fractionation)),
        fractionation_monotone_increasing=bool(np.all(np.diff(fractionation) > 0.0)),
        all_long_aggregate_enrichment_monotone=bool(
            all(point.long_aggregate_enrichment_monotone for point in points)
        ),
        max_corrected_binodal_residual=branch.max_corrected_binodal_residual,
    )


def evaluate_chapter5_parent_binodal_residual_from_log_state(
    parent_aggregate_densities: np.ndarray,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    log_isotropic_aggregate_densities: np.ndarray,
    log_nematic_aggregate_densities: np.ndarray,
    nematic_fraction_logit: float,
    isotropic_aggregate_excess_coefficient: float = 0.0,
    nematic_aggregate_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_coefficient: float = 0.0,
    nematic_molecular_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_quadratic_coefficient: float = 0.0,
    nematic_molecular_excess_quadratic_coefficient: float = 0.0,
    isotropic_osmotic_offset_free_energy_density: float = 0.0,
    nematic_osmotic_offset_free_energy_density: float = 0.0,
) -> Chapter5ParentBinodalResidualVector:
    """Build a fixed-ODF parent-binodal residual vector from unconstrained variables."""

    log_isotropic = np.asarray(log_isotropic_aggregate_densities, dtype=float)
    log_nematic = np.asarray(log_nematic_aggregate_densities, dtype=float)
    if log_isotropic.shape != isotropic_diagnostic.lengths.shape:
        raise ValueError("log_isotropic_aggregate_densities must match isotropic lengths")
    if log_nematic.shape != nematic_diagnostic.lengths.shape:
        raise ValueError("log_nematic_aggregate_densities must match nematic lengths")
    if isotropic_diagnostic.lengths.shape != nematic_diagnostic.lengths.shape or not np.allclose(
        isotropic_diagnostic.lengths,
        nematic_diagnostic.lengths,
    ):
        raise ValueError("diagnostics must use the same length grid")
    if not np.all(np.isfinite(log_isotropic)) or not np.all(np.isfinite(log_nematic)):
        raise ValueError("log density variables must be finite")

    isotropic_counts = np.exp(log_isotropic)
    nematic_counts = np.exp(log_nematic)
    if not np.all(np.isfinite(isotropic_counts)) or not np.all(np.isfinite(nematic_counts)):
        raise ValueError("log density variables overflowed")

    nematic_fraction = _stable_sigmoid(nematic_fraction_logit)
    isotropic = chapter5_coexistence_phase_state_from_densities(
        isotropic_diagnostic,
        aggregate_count_densities=isotropic_counts,
        aggregate_excess_coefficient=isotropic_aggregate_excess_coefficient,
        molecular_excess_coefficient=isotropic_molecular_excess_coefficient,
        molecular_excess_quadratic_coefficient=(
            isotropic_molecular_excess_quadratic_coefficient
        ),
        osmotic_offset_free_energy_density=isotropic_osmotic_offset_free_energy_density,
    )
    nematic = chapter5_coexistence_phase_state_from_densities(
        nematic_diagnostic,
        aggregate_count_densities=nematic_counts,
        aggregate_excess_coefficient=nematic_aggregate_excess_coefficient,
        molecular_excess_coefficient=nematic_molecular_excess_coefficient,
        molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        osmotic_offset_free_energy_density=nematic_osmotic_offset_free_energy_density,
    )
    residual = evaluate_chapter5_parent_binodal_residual(
        parent_aggregate_densities=parent_aggregate_densities,
        isotropic=isotropic,
        nematic=nematic,
        nematic_fraction=nematic_fraction,
    )
    residual_vector = np.concatenate(
        (
            residual.chemical_potential_residuals,
            np.array([residual.pressure_residual], dtype=float),
            residual.lever_rule_residuals,
        )
    )

    return Chapter5ParentBinodalResidualVector(
        isotropic=isotropic,
        nematic=nematic,
        residual=residual,
        log_isotropic_aggregate_densities=log_isotropic.copy(),
        log_nematic_aggregate_densities=log_nematic.copy(),
        nematic_fraction_logit=float(nematic_fraction_logit),
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
    )


def solve_chapter5_parent_binodal_fixed_odf_root(
    parent_aggregate_densities: np.ndarray,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    initial_log_isotropic_aggregate_densities: np.ndarray,
    initial_log_nematic_aggregate_densities: np.ndarray,
    initial_nematic_fraction_logit: float,
    max_iterations: int = 12,
    tolerance: float = 1e-9,
    finite_difference_step: float = 1e-6,
    isotropic_aggregate_excess_coefficient: float = 0.0,
    nematic_aggregate_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_coefficient: float = 0.0,
    nematic_molecular_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_quadratic_coefficient: float = 0.0,
    nematic_molecular_excess_quadratic_coefficient: float = 0.0,
    isotropic_osmotic_offset_free_energy_density: float = 0.0,
    nematic_osmotic_offset_free_energy_density: float = 0.0,
) -> Chapter5ParentBinodalFixedODFRoot:
    """Solve the fixed-ODF parent-binodal residual with finite-difference Newton."""

    max_iterations = int(max_iterations)
    if max_iterations < 0:
        raise ValueError("max_iterations must be nonnegative")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    finite_difference_step = float(finite_difference_step)
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")

    log_isotropic = np.asarray(initial_log_isotropic_aggregate_densities, dtype=float)
    log_nematic = np.asarray(initial_log_nematic_aggregate_densities, dtype=float)
    if log_isotropic.shape != isotropic_diagnostic.lengths.shape:
        raise ValueError("initial_log_isotropic_aggregate_densities must match lengths")
    if log_nematic.shape != nematic_diagnostic.lengths.shape:
        raise ValueError("initial_log_nematic_aggregate_densities must match lengths")

    def unpack(vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        length_count = log_isotropic.size
        return (
            vector[:length_count],
            vector[length_count : 2 * length_count],
            float(vector[-1]),
        )

    def evaluate(vector: np.ndarray) -> Chapter5ParentBinodalResidualVector:
        log_i, log_n, logit = unpack(vector)
        return evaluate_chapter5_parent_binodal_residual_from_log_state(
            parent_aggregate_densities=parent_aggregate_densities,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
            log_isotropic_aggregate_densities=log_i,
            log_nematic_aggregate_densities=log_n,
            nematic_fraction_logit=logit,
            isotropic_aggregate_excess_coefficient=(
                isotropic_aggregate_excess_coefficient
            ),
            nematic_aggregate_excess_coefficient=(
                nematic_aggregate_excess_coefficient
            ),
            isotropic_molecular_excess_coefficient=(
                isotropic_molecular_excess_coefficient
            ),
            nematic_molecular_excess_coefficient=nematic_molecular_excess_coefficient,
            isotropic_molecular_excess_quadratic_coefficient=(
                isotropic_molecular_excess_quadratic_coefficient
            ),
            nematic_molecular_excess_quadratic_coefficient=(
                nematic_molecular_excess_quadratic_coefficient
            ),
            isotropic_osmotic_offset_free_energy_density=(
                isotropic_osmotic_offset_free_energy_density
            ),
            nematic_osmotic_offset_free_energy_density=(
                nematic_osmotic_offset_free_energy_density
            ),
        )

    x = np.concatenate(
        (
            log_isotropic,
            log_nematic,
            np.array([float(initial_nematic_fraction_logit)], dtype=float),
        )
    )
    current = evaluate(x)
    residual_norm_history = [current.max_abs_residual]
    step_norm_history = []

    for iteration in range(max_iterations):
        if current.max_abs_residual <= tolerance:
            return Chapter5ParentBinodalFixedODFRoot(
                result=current,
                residual_norm_history=tuple(residual_norm_history),
                step_norm_history=tuple(step_norm_history),
                iterations=iteration,
                converged=True,
            )

        base_residual = current.residual_vector
        jacobian = np.empty((base_residual.size, x.size), dtype=float)
        for column in range(x.size):
            dx = finite_difference_step * max(1.0, abs(x[column]))
            shifted = x.copy()
            shifted[column] += dx
            jacobian[:, column] = (evaluate(shifted).residual_vector - base_residual) / dx

        step, *_ = np.linalg.lstsq(jacobian, -base_residual, rcond=None)
        if not np.all(np.isfinite(step)):
            break

        accepted = False
        damping = 1.0
        best = current
        best_x = x
        best_step = np.zeros_like(step)
        while damping >= 1.0 / 1024.0:
            candidate_x = x + damping * step
            try:
                with np.errstate(over="raise", invalid="raise"):
                    candidate = evaluate(candidate_x)
            except (FloatingPointError, OverflowError, ValueError):
                damping *= 0.5
                continue
            if candidate.max_abs_residual < best.max_abs_residual:
                best = candidate
                best_x = candidate_x
                best_step = damping * step
                accepted = True
                break
            damping *= 0.5

        if not accepted:
            break

        x = best_x
        current = best
        residual_norm_history.append(current.max_abs_residual)
        step_norm_history.append(float(np.linalg.norm(best_step, ord=np.inf)))

    return Chapter5ParentBinodalFixedODFRoot(
        result=current,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(step_norm_history),
        converged=current.max_abs_residual <= tolerance,
    )


def evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
    parent_aggregate_densities: np.ndarray,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    degrees: Tuple[int, ...],
    nematic_coefficients: np.ndarray,
    nematic_beta_lambda_1: float,
    log_isotropic_aggregate_densities: np.ndarray,
    log_nematic_aggregate_densities: np.ndarray,
    nematic_fraction_logit: float,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
    isotropic_aggregate_excess_coefficient: float = 0.0,
    nematic_aggregate_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_coefficient: float = 0.0,
    nematic_molecular_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_quadratic_coefficient: float = 0.0,
    nematic_molecular_excess_quadratic_coefficient: float = 0.0,
    isotropic_osmotic_offset_free_energy_density: float = 0.0,
    nematic_osmotic_offset_free_energy_density: float = 0.0,
) -> Chapter5ParentBinodalModalResidualVector:
    """Evaluate parent-binodal residual plus nematic modal stationarity."""

    modal = evaluate_chapter5_modal_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        degrees=degrees,
        coefficients=nematic_coefficients,
        beta_lambda_1=nematic_beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    nematic_field = _reconstruct_chapter5_legendre_field(
        grid=grid,
        degrees=degrees,
        coefficients=nematic_coefficients,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=nematic_field,
        beta_lambda_1=nematic_beta_lambda_1,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    binodal = evaluate_chapter5_parent_binodal_residual_from_log_state(
        parent_aggregate_densities=parent_aggregate_densities,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        log_isotropic_aggregate_densities=log_isotropic_aggregate_densities,
        log_nematic_aggregate_densities=log_nematic_aggregate_densities,
        nematic_fraction_logit=nematic_fraction_logit,
        isotropic_aggregate_excess_coefficient=isotropic_aggregate_excess_coefficient,
        nematic_aggregate_excess_coefficient=nematic_aggregate_excess_coefficient,
        isotropic_molecular_excess_coefficient=isotropic_molecular_excess_coefficient,
        nematic_molecular_excess_coefficient=nematic_molecular_excess_coefficient,
        isotropic_molecular_excess_quadratic_coefficient=(
            isotropic_molecular_excess_quadratic_coefficient
        ),
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        isotropic_osmotic_offset_free_energy_density=(
            isotropic_osmotic_offset_free_energy_density
        ),
        nematic_osmotic_offset_free_energy_density=(
            nematic_osmotic_offset_free_energy_density
        ),
    )
    residual_vector = np.concatenate((binodal.residual_vector, modal.vector))

    return Chapter5ParentBinodalModalResidualVector(
        binodal=binodal,
        modal=modal,
        residual_vector=residual_vector,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
    )


def solve_chapter5_parent_binodal_modal_root(
    parent_aggregate_densities: np.ndarray,
    isotropic_diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    d_rho: float,
    lmax: int,
    degrees: Tuple[int, ...],
    initial_log_isotropic_aggregate_densities: np.ndarray,
    initial_log_nematic_aggregate_densities: np.ndarray,
    initial_nematic_fraction_logit: float,
    initial_nematic_coefficients: np.ndarray,
    initial_nematic_beta_lambda_1: float,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
    max_iterations: int = 12,
    tolerance: float = 1e-9,
    finite_difference_step: float = 1e-6,
    isotropic_aggregate_excess_coefficient: float = 0.0,
    nematic_aggregate_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_coefficient: float = 0.0,
    nematic_molecular_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_quadratic_coefficient: float = 0.0,
    nematic_molecular_excess_quadratic_coefficient: float = 0.0,
    isotropic_osmotic_offset_free_energy_density: float = 0.0,
    nematic_osmotic_offset_free_energy_density: float = 0.0,
) -> Chapter5ParentBinodalModalRoot:
    """Solve the parent-binodal residual with nematic modal stationarity included."""

    max_iterations = int(max_iterations)
    if max_iterations < 0:
        raise ValueError("max_iterations must be nonnegative")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    finite_difference_step = float(finite_difference_step)
    if not np.isfinite(finite_difference_step) or finite_difference_step <= 0.0:
        raise ValueError("finite_difference_step must be finite and positive")

    log_isotropic = np.asarray(initial_log_isotropic_aggregate_densities, dtype=float)
    log_nematic = np.asarray(initial_log_nematic_aggregate_densities, dtype=float)
    coefficients = np.asarray(initial_nematic_coefficients, dtype=float)
    if log_isotropic.shape != isotropic_diagnostic.lengths.shape:
        raise ValueError("initial_log_isotropic_aggregate_densities must match lengths")
    if log_nematic.shape != isotropic_diagnostic.lengths.shape:
        raise ValueError("initial_log_nematic_aggregate_densities must match lengths")
    if coefficients.shape != (len(degrees),):
        raise ValueError("initial_nematic_coefficients must match degrees")
    if not np.all(np.isfinite(log_isotropic)) or not np.all(np.isfinite(log_nematic)):
        raise ValueError("log density variables must be finite")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("initial_nematic_coefficients must be finite")

    length_count = log_isotropic.size
    coefficient_count = coefficients.size

    def unpack(vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
        return (
            vector[:length_count],
            vector[length_count : 2 * length_count],
            float(vector[2 * length_count]),
            vector[2 * length_count + 1 : 2 * length_count + 1 + coefficient_count],
            float(vector[-1]),
        )

    def evaluate(vector: np.ndarray) -> Chapter5ParentBinodalModalResidualVector:
        log_i, log_n, logit, coeffs, beta_lambda = unpack(vector)
        return evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
            parent_aggregate_densities=parent_aggregate_densities,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            degrees=degrees,
            nematic_coefficients=coeffs,
            nematic_beta_lambda_1=beta_lambda,
            log_isotropic_aggregate_densities=log_i,
            log_nematic_aggregate_densities=log_n,
            nematic_fraction_logit=logit,
            azimuth_points=azimuth_points,
            excluded_volume_scale=excluded_volume_scale,
            isotropic_aggregate_excess_coefficient=(
                isotropic_aggregate_excess_coefficient
            ),
            nematic_aggregate_excess_coefficient=(
                nematic_aggregate_excess_coefficient
            ),
            isotropic_molecular_excess_coefficient=(
                isotropic_molecular_excess_coefficient
            ),
            nematic_molecular_excess_coefficient=nematic_molecular_excess_coefficient,
            isotropic_molecular_excess_quadratic_coefficient=(
                isotropic_molecular_excess_quadratic_coefficient
            ),
            nematic_molecular_excess_quadratic_coefficient=(
                nematic_molecular_excess_quadratic_coefficient
            ),
            isotropic_osmotic_offset_free_energy_density=(
                isotropic_osmotic_offset_free_energy_density
            ),
            nematic_osmotic_offset_free_energy_density=(
                nematic_osmotic_offset_free_energy_density
            ),
        )

    x = np.concatenate(
        (
            log_isotropic,
            log_nematic,
            np.array([float(initial_nematic_fraction_logit)], dtype=float),
            coefficients,
            np.array([float(initial_nematic_beta_lambda_1)], dtype=float),
        )
    )
    current = evaluate(x)
    residual_norm_history = [current.max_abs_residual]
    step_norm_history = []

    for iteration in range(max_iterations):
        if current.max_abs_residual <= tolerance:
            return Chapter5ParentBinodalModalRoot(
                result=current,
                residual_norm_history=tuple(residual_norm_history),
                step_norm_history=tuple(step_norm_history),
                iterations=iteration,
                converged=True,
            )

        base_residual = current.residual_vector
        jacobian = np.empty((base_residual.size, x.size), dtype=float)
        for column in range(x.size):
            dx = finite_difference_step * max(1.0, abs(x[column]))
            shifted = x.copy()
            shifted[column] += dx
            jacobian[:, column] = (evaluate(shifted).residual_vector - base_residual) / dx

        step, *_ = np.linalg.lstsq(jacobian, -base_residual, rcond=None)
        if not np.all(np.isfinite(step)):
            break

        accepted = False
        damping = 1.0
        best = current
        best_x = x
        best_step = np.zeros_like(step)
        while damping >= 1.0 / 1024.0:
            candidate_x = x + damping * step
            candidate = evaluate(candidate_x)
            if candidate.max_abs_residual < best.max_abs_residual:
                best = candidate
                best_x = candidate_x
                best_step = damping * step
                accepted = True
                break
            damping *= 0.5

        if not accepted:
            break

        x = best_x
        current = best
        residual_norm_history.append(current.max_abs_residual)
        step_norm_history.append(float(np.linalg.norm(best_step, ord=np.inf)))

    return Chapter5ParentBinodalModalRoot(
        result=current,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(step_norm_history),
        converged=current.max_abs_residual <= tolerance,
    )


def diagnose_chapter5_parent_binodal_boundary_collapse(
    root: Chapter5ParentBinodalModalRoot | Chapter5ParentBinodalFixedODFRoot,
    boundary_tolerance: float = 1e-2,
    chemical_potential_tolerance: float = 1e-7,
    pressure_tolerance: float = 2e-3,
    lever_rule_tolerance: float = 1e-7,
    stationarity_tolerance: float = 1e-7,
) -> Chapter5ParentBinodalBoundaryCollapseDiagnostic:
    """Classify a parent-binodal solve that collapses to a phase boundary."""

    boundary_tol = float(boundary_tolerance)
    if not np.isfinite(boundary_tol) or not 0.0 < boundary_tol < 0.5:
        raise ValueError("boundary_tolerance must be finite and between 0 and 0.5")
    chemical_tol = float(chemical_potential_tolerance)
    pressure_tol = float(pressure_tolerance)
    lever_tol = float(lever_rule_tolerance)
    stationarity_tol = float(stationarity_tolerance)
    for value, name in (
        (chemical_tol, "chemical_potential_tolerance"),
        (pressure_tol, "pressure_tolerance"),
        (lever_tol, "lever_rule_tolerance"),
        (stationarity_tol, "stationarity_tolerance"),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")

    if isinstance(root.result, Chapter5ParentBinodalModalResidualVector):
        residual = root.result.binodal.residual
        max_abs = root.result.max_abs_residual
        stationarity = root.result.modal.max_abs_residual
    else:
        residual = root.result.residual
        max_abs = root.result.max_abs_residual
        stationarity = residual.max_stationarity_residual

    fraction = float(residual.nematic_fraction)
    distance_to_boundary = min(fraction, 1.0 - fraction)
    boundary_hit = bool(distance_to_boundary < boundary_tol)
    chemical_closed = bool(
        residual.max_chemical_potential_residual <= chemical_tol
    )
    pressure_closed = bool(abs(residual.pressure_residual) <= pressure_tol)
    lever_closed = bool(residual.max_lever_rule_residual <= lever_tol)
    stationarity_closed = bool(stationarity <= stationarity_tol)

    if fraction >= 1.0 - boundary_tol:
        majority = "nematic"
        minority = "isotropic"
        recommendation = "isotropic_shadow_from_nematic_cloud"
    elif fraction <= boundary_tol:
        majority = "isotropic"
        minority = "nematic"
        recommendation = "nematic_shadow_from_isotropic_cloud"
    else:
        majority = "interior"
        minority = "none"
        recommendation = "continue_parent_binodal_root"

    if (
        boundary_hit
        and chemical_closed
        and pressure_closed
        and stationarity_closed
        and not lever_closed
    ):
        classification = "cloud_limit_required"
    elif boundary_hit:
        classification = "boundary_incomplete"
    elif lever_closed:
        classification = "interior_parent_binodal_candidate"
    else:
        classification = "interior_incomplete"

    return Chapter5ParentBinodalBoundaryCollapseDiagnostic(
        classification=classification,
        recommended_next_problem=recommendation,
        majority_phase=majority,
        minority_phase=minority,
        nematic_fraction=fraction,
        distance_to_nearest_boundary=float(distance_to_boundary),
        boundary_hit=boundary_hit,
        chemical_potential_closed=chemical_closed,
        pressure_closed=pressure_closed,
        lever_rule_closed=lever_closed,
        modal_stationarity_closed=stationarity_closed,
        max_chemical_potential_residual=float(
            residual.max_chemical_potential_residual
        ),
        pressure_residual=float(residual.pressure_residual),
        max_lever_rule_residual=float(residual.max_lever_rule_residual),
        max_stationarity_residual=float(stationarity),
        max_abs_residual=float(max_abs),
    )


def evaluate_chapter5_cloud_shadow_residual_from_boundary_root(
    root: Chapter5ParentBinodalModalRoot | Chapter5ParentBinodalFixedODFRoot,
    boundary_tolerance: float = 1e-2,
) -> Chapter5CloudShadowBoundaryResidual:
    """Convert a boundary parent-binodal root into a cloud/shadow residual.

    The phase that occupies the parent-binodal boundary is the cloud phase; the
    vanishing phase is the shadow.  This residual intentionally drops the
    length-wise lever rule and keeps only the cloud/shadow coexistence
    conditions: common length-resolved chemical potentials and common pressure.
    """

    boundary_tol = float(boundary_tolerance)
    if not np.isfinite(boundary_tol) or not 0.0 < boundary_tol < 0.5:
        raise ValueError("boundary_tolerance must be finite and between 0 and 0.5")

    if isinstance(root.result, Chapter5ParentBinodalModalResidualVector):
        vector = root.result.binodal
        residual = vector.residual
    else:
        vector = root.result
        residual = vector.residual

    fraction = float(residual.nematic_fraction)
    if fraction >= 1.0 - boundary_tol:
        cloud = vector.nematic
        shadow = vector.isotropic
        cloud_phase = "nematic"
        shadow_phase = "isotropic"
        cloud_fraction = fraction
        mu_residuals = (
            cloud.aggregate_chemical_potentials
            - shadow.aggregate_chemical_potentials
        )
        pressure_residual = cloud.osmotic_pressure - shadow.osmotic_pressure
    elif fraction <= boundary_tol:
        cloud = vector.isotropic
        shadow = vector.nematic
        cloud_phase = "isotropic"
        shadow_phase = "nematic"
        cloud_fraction = 1.0 - fraction
        mu_residuals = (
            cloud.aggregate_chemical_potentials
            - shadow.aggregate_chemical_potentials
        )
        pressure_residual = cloud.osmotic_pressure - shadow.osmotic_pressure
    else:
        raise ValueError("root is not within boundary_tolerance of a cloud limit")

    if cloud.lengths.shape != shadow.lengths.shape or not np.allclose(
        cloud.lengths,
        shadow.lengths,
    ):
        raise ValueError("cloud and shadow length grids must match")

    if cloud_phase == "nematic":
        derivative_contributions = chapter5_in_coexistence_derivative_contribution_table(
            isotropic=shadow,
            nematic=cloud,
        )
    else:
        swapped = chapter5_in_coexistence_derivative_contribution_table(
            isotropic=cloud,
            nematic=shadow,
        )
        derivative_contributions = tuple(
            Chapter5INCoexistenceDerivativeContribution(
                name=entry.name,
                isotropic_free_energy_density=entry.nematic_free_energy_density,
                nematic_free_energy_density=entry.isotropic_free_energy_density,
                free_energy_density_difference=-entry.free_energy_density_difference,
                chemical_potential_residuals=-entry.chemical_potential_residuals,
                max_abs_chemical_potential_residual=entry.max_abs_chemical_potential_residual,
                isotropic_pressure_shift=entry.nematic_pressure_shift,
                nematic_pressure_shift=entry.isotropic_pressure_shift,
                pressure_residual=-entry.pressure_residual,
            )
            for entry in swapped
        )

    parent = np.asarray(residual.parent_aggregate_densities, dtype=float)
    parent_cloud_residuals = parent - cloud.aggregate_count_densities
    root_vector = np.concatenate(
        (
            np.asarray(mu_residuals, dtype=float),
            np.array([float(pressure_residual)], dtype=float),
        )
    )
    max_chemical = float(np.max(np.abs(mu_residuals)))
    max_parent_cloud = float(np.max(np.abs(parent_cloud_residuals)))
    max_abs = float(np.max(np.abs(root_vector)))
    problem = f"{shadow_phase}_shadow_from_{cloud_phase}_cloud"
    nonideal_mu = np.sum(
        [entry.chemical_potential_residuals for entry in derivative_contributions],
        axis=0,
    )
    nonideal_pressure = sum(
        entry.pressure_residual for entry in derivative_contributions
    )
    nonideal_free_energy = sum(
        entry.free_energy_density_difference for entry in derivative_contributions
    )
    base_mu = np.asarray(mu_residuals, dtype=float) - nonideal_mu
    base_pressure = float(pressure_residual - nonideal_pressure)
    base_free_energy = float(
        cloud.free_energy_density - shadow.free_energy_density - nonideal_free_energy
    )
    base_entry = Chapter5INCoexistenceDerivativeContribution(
        name="base_stack_mix_orient",
        isotropic_free_energy_density=float(
            shadow.free_energy_density
            - sum(
                entry.free_energy_density
                for entry in shadow.derivative_contributions
            )
        ),
        nematic_free_energy_density=float(
            cloud.free_energy_density
            - sum(
                entry.free_energy_density
                for entry in cloud.derivative_contributions
            )
        ),
        free_energy_density_difference=base_free_energy,
        chemical_potential_residuals=base_mu.copy(),
        max_abs_chemical_potential_residual=float(np.max(np.abs(base_mu))),
        isotropic_pressure_shift=float(
            shadow.osmotic_pressure
            - sum(entry.pressure_shift for entry in shadow.derivative_contributions)
        ),
        nematic_pressure_shift=float(
            cloud.osmotic_pressure
            - sum(entry.pressure_shift for entry in cloud.derivative_contributions)
        ),
        pressure_residual=base_pressure,
    )
    derivative_contributions = (base_entry,) + derivative_contributions

    return Chapter5CloudShadowBoundaryResidual(
        problem=problem,
        residual_kind="chemical_potential_pressure_no_lever_rule",
        cloud_phase=cloud_phase,
        shadow_phase=shadow_phase,
        cloud_fraction_at_parent_boundary=float(cloud_fraction),
        shadow_fraction_at_parent_boundary=float(1.0 - cloud_fraction),
        lengths=cloud.lengths.copy(),
        cloud_aggregate_densities=cloud.aggregate_count_densities.copy(),
        shadow_aggregate_densities=shadow.aggregate_count_densities.copy(),
        parent_aggregate_densities=parent.copy(),
        parent_cloud_distribution_residuals=parent_cloud_residuals.copy(),
        max_parent_cloud_distribution_residual=max_parent_cloud,
        cloud_mean_length=float(cloud.mean_length),
        shadow_mean_length=float(shadow.mean_length),
        fractionation_ratio=float(shadow.mean_length / cloud.mean_length),
        cloud_total_molecule_density=float(
            np.dot(cloud.lengths, cloud.aggregate_count_densities)
        ),
        shadow_total_molecule_density=float(
            np.dot(shadow.lengths, shadow.aggregate_count_densities)
        ),
        chemical_potential_residuals=np.asarray(mu_residuals, dtype=float).copy(),
        max_chemical_potential_residual=max_chemical,
        pressure_residual=float(pressure_residual),
        derivative_contributions=derivative_contributions,
        residual_vector=root_vector,
        max_abs_residual=max_abs,
        cloud_stationarity_residual=float(cloud.stationarity_residual),
        shadow_stationarity_residual=float(shadow.stationarity_residual),
        max_stationarity_residual=float(
            max(cloud.stationarity_residual, shadow.stationarity_residual)
        ),
    )


def diagnose_chapter5_cloud_shadow_physical_response_summary(
    residual: Chapter5CloudShadowBoundaryResidual,
    tolerance: float = 1e-10,
) -> Chapter5CloudShadowPhysicalResponseSummary:
    """Summarize which free-energy terms shape a cloud/shadow residual."""

    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")
    contributions = tuple(residual.derivative_contributions)
    if len(contributions) == 0:
        raise ValueError("residual must carry derivative contributions")

    pressure_by_name = {
        entry.name: float(entry.pressure_residual)
        for entry in contributions
    }
    mu_by_name = {
        entry.name: float(entry.max_abs_chemical_potential_residual)
        for entry in contributions
    }
    dominant_pressure = max(
        contributions,
        key=lambda entry: abs(entry.pressure_residual),
    )
    dominant_mu = max(
        contributions,
        key=lambda entry: entry.max_abs_chemical_potential_residual,
    )
    base_pressure = pressure_by_name.get("base_stack_mix_orient", 0.0)
    base_mu = mu_by_name.get("base_stack_mix_orient", 0.0)
    optional_pressure = float(
        sum(
            entry.pressure_residual
            for entry in contributions
            if entry.name != "base_stack_mix_orient"
        )
    )
    optional_mu = float(
        max(
            (
                entry.max_abs_chemical_potential_residual
                for entry in contributions
                if entry.name != "base_stack_mix_orient"
            ),
            default=0.0,
        )
    )
    total_pressure = float(sum(entry.pressure_residual for entry in contributions))
    total_mu = np.sum(
        [entry.chemical_potential_residuals for entry in contributions],
        axis=0,
    )
    pressure_accounted = bool(
        abs(total_pressure - residual.pressure_residual) <= tol
    )
    chemical_accounted = bool(
        np.max(np.abs(total_mu - residual.chemical_potential_residuals)) <= tol
    )
    required_cloud_offset = float(residual.pressure_residual)
    if required_cloud_offset > 0.0:
        strategy = "positive_cloud_osmotic_offset"
    elif required_cloud_offset < 0.0:
        strategy = "negative_cloud_osmotic_offset"
    else:
        strategy = "no_cloud_osmotic_offset_needed"

    return Chapter5CloudShadowPhysicalResponseSummary(
        problem=residual.problem,
        dominant_pressure_term=dominant_pressure.name,
        dominant_chemical_potential_term=dominant_mu.name,
        base_pressure_residual=float(base_pressure),
        optional_control_pressure_residual=optional_pressure,
        max_base_chemical_potential_residual=float(base_mu),
        max_optional_control_chemical_potential_residual=optional_mu,
        required_cloud_osmotic_offset=required_cloud_offset,
        pressure_closure_strategy=strategy,
        pressure_residual_accounted=pressure_accounted,
        chemical_potential_residual_accounted=chemical_accounted,
        next_physical_target=(
            "derive_positive_cloud_osmotic_offset_without_length_mu_distortion"
            if required_cloud_offset > 0.0
            else "derive_cloud_osmotic_offset_without_length_mu_distortion"
        ),
    )


def calibrate_chapter5_cloud_shadow_osmotic_pressure_closure(
    residual: Chapter5CloudShadowBoundaryResidual,
    offset_phase: str = "cloud",
) -> Chapter5CloudShadowOsmoticPressureClosure:
    """Report the pure osmotic free-energy offset needed to close pressure.

    The residual convention is `Pi_cloud - Pi_shadow`.  A positive osmotic
    offset added to a phase's free-energy density lowers that phase pressure by
    the same amount and leaves the chemical potentials unchanged.
    """

    phase = str(offset_phase)
    if phase not in {"cloud", "shadow"}:
        raise ValueError("offset_phase must be cloud or shadow")

    pressure = float(residual.pressure_residual)
    if not np.isfinite(pressure):
        raise ValueError("residual pressure must be finite")

    if phase == "cloud":
        required_offset = pressure
        corrected_pressure = pressure - required_offset
        offset_name = residual.cloud_phase
        untouched_name = residual.shadow_phase
        interpretation = (
            "positive_cloud_offset_lowers_cloud_pressure"
            if required_offset >= 0.0
            else "negative_cloud_offset_raises_cloud_pressure"
        )
    else:
        required_offset = -pressure
        corrected_pressure = pressure + required_offset
        offset_name = residual.shadow_phase
        untouched_name = residual.cloud_phase
        interpretation = (
            "positive_shadow_offset_lowers_shadow_pressure"
            if required_offset >= 0.0
            else "negative_shadow_offset_raises_shadow_pressure"
        )

    corrected_chemical = np.asarray(
        residual.chemical_potential_residuals,
        dtype=float,
    ).copy()
    max_chemical = float(np.max(np.abs(corrected_chemical)))
    max_corrected = float(max(max_chemical, abs(corrected_pressure)))

    return Chapter5CloudShadowOsmoticPressureClosure(
        source=residual,
        offset_phase=phase,
        offset_phase_name=offset_name,
        untouched_phase_name=untouched_name,
        pressure_sign_convention="cloud_pressure_minus_shadow_pressure",
        required_osmotic_offset_free_energy_density=float(required_offset),
        original_pressure_residual=pressure,
        corrected_pressure_residual=float(corrected_pressure),
        corrected_chemical_potential_residuals=corrected_chemical,
        max_corrected_chemical_potential_residual=max_chemical,
        max_corrected_cloud_shadow_residual=max_corrected,
        max_parent_cloud_distribution_residual=(
            residual.max_parent_cloud_distribution_residual
        ),
        interpretation=interpretation,
    )


def _unified_reservoir_high_activity_offset(reservoir: object) -> float:
    for name in ("reconstructed_high_activity_offset", "high_activity_offset"):
        if hasattr(reservoir, name):
            offset = float(getattr(reservoir, name))
            if not np.isfinite(offset):
                raise ValueError(f"reservoir {name} must be finite")
            return offset
    raise ValueError(
        "reservoir must expose reconstructed_high_activity_offset or high_activity_offset"
    )


def replay_chapter5_cloud_shadow_unified_reservoir(
    residual: Chapter5CloudShadowBoundaryResidual,
    reservoir: object,
    offset_phase: str = "cloud",
    tolerance: float = 1e-10,
) -> Chapter5CloudShadowUnifiedReservoirReplay:
    """Apply a unified reservoir offset to an actual Chapter 5 cloud residual.

    This is a sign-convention check, not a new solve.  The input reservoir is
    expected to have already solved its own activity/order-coupling parameters.
    """

    phase = str(offset_phase)
    if phase not in {"cloud", "shadow"}:
        raise ValueError("offset_phase must be cloud or shadow")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tolerance must be finite and nonnegative")

    pressure = float(residual.pressure_residual)
    if not np.isfinite(pressure):
        raise ValueError("residual pressure must be finite")
    applied_offset = _unified_reservoir_high_activity_offset(reservoir)

    if phase == "cloud":
        corrected_pressure = pressure - applied_offset
        offset_name = residual.cloud_phase
        untouched_name = residual.shadow_phase
        interpretation = (
            "unified_reservoir_cloud_offset_lowers_cloud_pressure"
        )
    else:
        corrected_pressure = pressure + applied_offset
        offset_name = residual.shadow_phase
        untouched_name = residual.cloud_phase
        interpretation = (
            "unified_reservoir_shadow_offset_lowers_shadow_pressure"
        )

    corrected_chemical = np.asarray(
        residual.chemical_potential_residuals,
        dtype=float,
    ).copy()
    original_chemical = np.asarray(
        residual.chemical_potential_residuals,
        dtype=float,
    )
    chemical_preserved = bool(
        np.array_equal(corrected_chemical, original_chemical)
    )
    max_chemical = float(np.max(np.abs(corrected_chemical)))
    max_corrected = float(max(max_chemical, abs(corrected_pressure)))
    compatible = bool(
        getattr(
            reservoir,
            "compatible_with_pressure_only_target",
            not bool(getattr(reservoir, "changes_length_chemical_potentials", True)),
        )
    )

    return Chapter5CloudShadowUnifiedReservoirReplay(
        source_residual=residual,
        reservoir=reservoir,
        offset_phase=phase,
        offset_phase_name=offset_name,
        untouched_phase_name=untouched_name,
        binding_law=str(
            getattr(
                reservoir,
                "binding_law",
                getattr(reservoir, "model_form", "unidentified_unified_reservoir"),
            )
        ),
        required_order_coupling=float(
            getattr(reservoir, "required_order_coupling", np.nan)
        ),
        applied_osmotic_offset_free_energy_density=float(applied_offset),
        original_pressure_residual=pressure,
        corrected_pressure_residual=float(corrected_pressure),
        corrected_chemical_potential_residuals=corrected_chemical,
        max_corrected_chemical_potential_residual=max_chemical,
        max_corrected_cloud_shadow_residual=max_corrected,
        pressure_target_closed=bool(abs(corrected_pressure) <= tol),
        chemical_potentials_preserved=chemical_preserved,
        compatible_with_pressure_only_target=bool(
            compatible and chemical_preserved
        ),
        interpretation=interpretation,
        next_derivation_target=str(
            getattr(reservoir, "next_derivation_target", "")
        ),
    )


def diagnose_chapter5_cloud_shadow_unified_reservoir_mechanism(
    residual: Chapter5CloudShadowBoundaryResidual,
    low_activity: float,
    high_activity: float,
    isotropic_binding_constant: float,
    reservoir_site_density: float,
    isotropic_order_parameter: float,
    nematic_order_parameter: float,
    activity_name: str = "activity",
    tolerance: float = 1e-10,
) -> Chapter5CloudShadowUnifiedReservoirMechanism:
    """Bridge a Chapter 5 cloud-shadow target to a unified reservoir mechanism."""

    from chromonic.unified_free_energy import (
        diagnose_unified_cloud_shadow_osmotic_mechanism_targets,
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
    )

    summary = diagnose_chapter5_cloud_shadow_physical_response_summary(
        residual,
        tolerance=tolerance,
    )
    target = float(summary.required_cloud_osmotic_offset)
    ledger = diagnose_unified_cloud_shadow_osmotic_mechanism_targets(
        target_osmotic_offset_free_energy_density=target,
        tolerance=tolerance,
    )
    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=target,
        low_activity=low_activity,
        high_activity=high_activity,
        isotropic_binding_constant=isotropic_binding_constant,
        reservoir_site_density=reservoir_site_density,
        isotropic_order_parameter=isotropic_order_parameter,
        nematic_order_parameter=nematic_order_parameter,
        activity_name=activity_name,
    )
    replay = replay_chapter5_cloud_shadow_unified_reservoir(
        residual,
        reservoir,
        offset_phase="cloud",
        tolerance=tolerance,
    )
    closes_without_mu_distortion = bool(
        replay.pressure_target_closed
        and replay.chemical_potentials_preserved
        and reservoir.compatible_with_pressure_only_target
    )

    return Chapter5CloudShadowUnifiedReservoirMechanism(
        source_residual=residual,
        summary=summary,
        ledger=ledger,
        reservoir=reservoir,
        replay=replay,
        closes_pressure_without_mu_distortion=closes_without_mu_distortion,
        next_derivation_target=str(reservoir.next_derivation_target),
    )


def solve_chapter5_low_order_coexistence_root(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    total_molecule_density: float,
    nematic_fraction: float = 0.5,
) -> Chapter5LowOrderCoexistenceRootResult:
    """Close the first low-order I-N residual with a linear length-shift control."""

    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("nematic_fraction must be finite and strictly between 0 and 1")
    target_density = float(total_molecule_density)
    if not np.isfinite(target_density) or target_density <= 0.0:
        raise ValueError("total_molecule_density must be finite and positive")

    mixture_mean_length = (
        (1.0 - fraction) * isotropic.mean_length
        + fraction * nematic.mean_length
    )
    aggregate_density = target_density / mixture_mean_length
    iso_state = chapter5_coexistence_phase_state(
        isotropic,
        aggregate_density=aggregate_density,
    )
    nem_state = chapter5_coexistence_phase_state(
        nematic,
        aggregate_density=aggregate_density,
    )
    unshifted = chapter5_in_coexistence_residual(
        isotropic=iso_state,
        nematic=nem_state,
        nematic_fraction=fraction,
        total_molecule_density=target_density,
        projection_order=2,
    )
    linear_shift = -float(unshifted.chemical_potential_projection.coefficients[1])
    residual = chapter5_in_coexistence_residual(
        isotropic=iso_state,
        nematic=nem_state,
        nematic_fraction=fraction,
        total_molecule_density=target_density,
        nematic_linear_shift=linear_shift,
        projection_order=2,
    )
    projection_norm = float(np.max(np.abs(residual.chemical_potential_projection.coefficients)))
    converged = (
        abs(residual.pressure_residual) < 1e-12
        and abs(residual.global_molecule_residual) < 1e-12
        and residual.phase_fraction_residual == 0.0
        and projection_norm < 1e-10
    )
    return Chapter5LowOrderCoexistenceRootResult(
        isotropic=iso_state,
        nematic=nem_state,
        residual=residual,
        aggregate_density=aggregate_density,
        nematic_linear_shift=linear_shift,
        converged=converged,
    )


def solve_chapter5_modal_low_order_coexistence_root(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    branch: Chapter5ModalBranchContinuationResult,
    total_molecule_density: float,
    nematic_fraction: float = 0.5,
    branch_index: int = -1,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5LowOrderCoexistenceRootResult:
    """Close the low-order I-N residual using a direct modal branch point."""

    comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=branch,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    if len(comparison.entries) == 0:
        raise ValueError("branch must contain at least one point")
    entry = comparison.entries[branch_index]
    return solve_chapter5_low_order_coexistence_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )


def evaluate_chapter5_low_order_density_fraction_residual(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    isotropic_aggregate_density: float,
    nematic_aggregate_density: float,
    nematic_fraction: float,
    total_molecule_density: float,
    nematic_linear_shift: float,
    pressure_quadratic_coefficient: float = 0.0,
    excess_free_energy_quadratic_coefficient: float = 0.0,
    orientation_excess_quadratic_coefficient: float = 0.0,
    kernel_excess_quadratic_coefficient: float = 0.0,
    length_resolved_kernel_excess_coefficient: float = 0.0,
    parsons_lee_excluded_volume_coefficient: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    unified_excluded_volume_coefficient: float = 0.0,
    unified_maier_saupe_strength: float = 0.0,
    isotropic_molecular_excess_coefficient: float = 0.0,
    nematic_molecular_excess_coefficient: float = 0.0,
    isotropic_molecular_excess_quadratic_coefficient: float = 0.0,
    nematic_molecular_excess_quadratic_coefficient: float = 0.0,
    isotropic_osmotic_offset_free_energy_density: float = 0.0,
    nematic_osmotic_offset_free_energy_density: float = 0.0,
) -> Chapter5LowOrderDensityFractionResidual:
    """Evaluate the explicit low-order density/fraction coexistence residual."""

    pressure_quadratic_coefficient = float(pressure_quadratic_coefficient)
    if not np.isfinite(pressure_quadratic_coefficient):
        raise ValueError("pressure_quadratic_coefficient must be finite")
    excess_free_energy_quadratic_coefficient = float(excess_free_energy_quadratic_coefficient)
    if not np.isfinite(excess_free_energy_quadratic_coefficient):
        raise ValueError("excess_free_energy_quadratic_coefficient must be finite")
    orientation_excess_quadratic_coefficient = float(orientation_excess_quadratic_coefficient)
    if not np.isfinite(orientation_excess_quadratic_coefficient):
        raise ValueError("orientation_excess_quadratic_coefficient must be finite")
    kernel_excess_quadratic_coefficient = float(kernel_excess_quadratic_coefficient)
    if not np.isfinite(kernel_excess_quadratic_coefficient):
        raise ValueError("kernel_excess_quadratic_coefficient must be finite")
    length_resolved_kernel_excess_coefficient = float(length_resolved_kernel_excess_coefficient)
    if not np.isfinite(length_resolved_kernel_excess_coefficient):
        raise ValueError("length_resolved_kernel_excess_coefficient must be finite")
    parsons_lee_excluded_volume_coefficient = float(parsons_lee_excluded_volume_coefficient)
    if not np.isfinite(parsons_lee_excluded_volume_coefficient):
        raise ValueError("parsons_lee_excluded_volume_coefficient must be finite")
    parsons_lee_packing_length_scale = float(parsons_lee_packing_length_scale)
    if not np.isfinite(parsons_lee_packing_length_scale) or parsons_lee_packing_length_scale < 0.0:
        raise ValueError("parsons_lee_packing_length_scale must be finite and nonnegative")
    unified_excluded_volume_coefficient = float(unified_excluded_volume_coefficient)
    if not np.isfinite(unified_excluded_volume_coefficient):
        raise ValueError("unified_excluded_volume_coefficient must be finite")
    unified_maier_saupe_strength = float(unified_maier_saupe_strength)
    if not np.isfinite(unified_maier_saupe_strength) or unified_maier_saupe_strength < 0.0:
        raise ValueError("unified_maier_saupe_strength must be finite and nonnegative")
    isotropic_molecular_excess_coefficient = float(isotropic_molecular_excess_coefficient)
    if not np.isfinite(isotropic_molecular_excess_coefficient):
        raise ValueError("isotropic_molecular_excess_coefficient must be finite")
    nematic_molecular_excess_coefficient = float(nematic_molecular_excess_coefficient)
    if not np.isfinite(nematic_molecular_excess_coefficient):
        raise ValueError("nematic_molecular_excess_coefficient must be finite")
    isotropic_molecular_excess_quadratic_coefficient = float(
        isotropic_molecular_excess_quadratic_coefficient
    )
    if not np.isfinite(isotropic_molecular_excess_quadratic_coefficient):
        raise ValueError("isotropic_molecular_excess_quadratic_coefficient must be finite")
    nematic_molecular_excess_quadratic_coefficient = float(
        nematic_molecular_excess_quadratic_coefficient
    )
    if not np.isfinite(nematic_molecular_excess_quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")
    isotropic_osmotic_offset_free_energy_density = float(
        isotropic_osmotic_offset_free_energy_density
    )
    if not np.isfinite(isotropic_osmotic_offset_free_energy_density):
        raise ValueError("isotropic_osmotic_offset_free_energy_density must be finite")
    nematic_osmotic_offset_free_energy_density = float(
        nematic_osmotic_offset_free_energy_density
    )
    if not np.isfinite(nematic_osmotic_offset_free_energy_density):
        raise ValueError("nematic_osmotic_offset_free_energy_density must be finite")
    iso_state = chapter5_coexistence_phase_state(
        isotropic,
        aggregate_density=isotropic_aggregate_density,
        orientation_excess_quadratic_coefficient=orientation_excess_quadratic_coefficient,
        kernel_excess_quadratic_coefficient=kernel_excess_quadratic_coefficient,
        length_resolved_kernel_excess_coefficient=length_resolved_kernel_excess_coefficient,
        parsons_lee_excluded_volume_coefficient=parsons_lee_excluded_volume_coefficient,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        unified_excluded_volume_coefficient=unified_excluded_volume_coefficient,
        unified_maier_saupe_strength=unified_maier_saupe_strength,
        molecular_excess_coefficient=isotropic_molecular_excess_coefficient,
        molecular_excess_quadratic_coefficient=(
            isotropic_molecular_excess_quadratic_coefficient
        ),
        osmotic_offset_free_energy_density=isotropic_osmotic_offset_free_energy_density,
    )
    nem_state = chapter5_coexistence_phase_state(
        nematic,
        aggregate_density=nematic_aggregate_density,
        orientation_excess_quadratic_coefficient=orientation_excess_quadratic_coefficient,
        kernel_excess_quadratic_coefficient=kernel_excess_quadratic_coefficient,
        length_resolved_kernel_excess_coefficient=length_resolved_kernel_excess_coefficient,
        parsons_lee_excluded_volume_coefficient=parsons_lee_excluded_volume_coefficient,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        unified_excluded_volume_coefficient=unified_excluded_volume_coefficient,
        unified_maier_saupe_strength=unified_maier_saupe_strength,
        molecular_excess_coefficient=nematic_molecular_excess_coefficient,
        molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        osmotic_offset_free_energy_density=nematic_osmotic_offset_free_energy_density,
    )
    residual = chapter5_in_coexistence_residual(
        isotropic=iso_state,
        nematic=nem_state,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        nematic_linear_shift=nematic_linear_shift,
        projection_order=2,
    )
    constant = float(residual.chemical_potential_projection.coefficients[0])
    linear = float(residual.chemical_potential_projection.coefficients[1])
    density_difference = float(nematic_aggregate_density) - float(isotropic_aggregate_density)
    squared_density_difference = (
        float(nematic_aggregate_density) ** 2
        - float(isotropic_aggregate_density) ** 2
    )
    pressure_residual = float(
        residual.pressure_residual
        + pressure_quadratic_coefficient
        * squared_density_difference
        + excess_free_energy_quadratic_coefficient
        * squared_density_difference
    )
    constant += 2.0 * excess_free_energy_quadratic_coefficient * density_difference
    vector = np.array(
        [
            pressure_residual,
            residual.global_molecule_residual,
            residual.phase_fraction_residual,
            constant,
            linear,
        ],
        dtype=float,
    )
    return Chapter5LowOrderDensityFractionResidual(
        isotropic_aggregate_density=float(isotropic_aggregate_density),
        nematic_aggregate_density=float(nematic_aggregate_density),
        nematic_fraction=residual.nematic_fraction,
        total_molecule_density=residual.total_molecule_density,
        nematic_linear_shift=float(nematic_linear_shift),
        pressure_quadratic_coefficient=pressure_quadratic_coefficient,
        excess_free_energy_quadratic_coefficient=excess_free_energy_quadratic_coefficient,
        orientation_excess_quadratic_coefficient=orientation_excess_quadratic_coefficient,
        kernel_excess_quadratic_coefficient=kernel_excess_quadratic_coefficient,
        length_resolved_kernel_excess_coefficient=length_resolved_kernel_excess_coefficient,
        parsons_lee_excluded_volume_coefficient=parsons_lee_excluded_volume_coefficient,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        parsons_lee_packing_fraction_isotropic=iso_state.parsons_lee_packing_fraction,
        parsons_lee_packing_fraction_nematic=nem_state.parsons_lee_packing_fraction,
        unified_excluded_volume_coefficient=unified_excluded_volume_coefficient,
        unified_maier_saupe_strength=unified_maier_saupe_strength,
        isotropic_molecular_excess_coefficient=isotropic_molecular_excess_coefficient,
        nematic_molecular_excess_coefficient=nematic_molecular_excess_coefficient,
        isotropic_molecular_excess_quadratic_coefficient=(
            isotropic_molecular_excess_quadratic_coefficient
        ),
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        isotropic_osmotic_offset_free_energy_density=(
            isotropic_osmotic_offset_free_energy_density
        ),
        nematic_osmotic_offset_free_energy_density=(
            nematic_osmotic_offset_free_energy_density
        ),
        pressure_residual=pressure_residual,
        global_molecule_residual=residual.global_molecule_residual,
        phase_fraction_residual=residual.phase_fraction_residual,
        chemical_potential_constant_residual=constant,
        chemical_potential_linear_residual=linear,
        max_abs_residual=float(np.max(np.abs(vector))),
        residual_vector=vector,
    )


def scan_chapter5_parsons_lee_density_fraction_residual(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    aggregate_density: float,
    nematic_fraction: float,
    total_molecule_density: float,
    coefficients: Tuple[float, ...],
    packing_length_scales: Tuple[float, ...],
    nematic_linear_shift: float = 0.0,
) -> Chapter5ParsonsLeeDensityFractionScan:
    """Scan Parsons-Lee parameters on the explicit density/fraction residual."""

    points = []
    for coefficient in coefficients:
        for packing_length_scale in packing_length_scales:
            points.append(
                evaluate_chapter5_low_order_density_fraction_residual(
                    isotropic=isotropic,
                    nematic=nematic,
                    isotropic_aggregate_density=aggregate_density,
                    nematic_aggregate_density=aggregate_density,
                    nematic_fraction=nematic_fraction,
                    total_molecule_density=total_molecule_density,
                    nematic_linear_shift=nematic_linear_shift,
                    parsons_lee_excluded_volume_coefficient=coefficient,
                    parsons_lee_packing_length_scale=packing_length_scale,
                )
            )
    if not points:
        raise ValueError("scan requires at least one parameter pair")
    best = min(points, key=lambda point: point.max_abs_residual)
    return Chapter5ParsonsLeeDensityFractionScan(points=tuple(points), best=best)


def solve_chapter5_nematic_length_penalty_coexistence_root(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    total_molecule_density: float,
    nematic_fraction: float = 0.5,
) -> Chapter5PhysicalCoexistenceRootResult:
    """Close low-order coexistence targets with a named nematic length penalty."""

    root = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic,
        nematic=nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    correction = Chapter5NematicLengthPenaltyCorrection(
        kind="nematic_length_penalty",
        strength=root.nematic_linear_shift,
        lengths=root.residual.lengths.copy(),
        chemical_potential_shifts=root.nematic_linear_shift * root.residual.lengths,
    )
    return Chapter5PhysicalCoexistenceRootResult(
        isotropic=root.isotropic,
        nematic=root.nematic,
        residual=root.residual,
        aggregate_density=root.aggregate_density,
        correction=correction,
        converged=root.converged,
    )


def diagnose_chapter5_parsons_lee_length_penalty_coexistence(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    total_molecule_density: float,
    nematic_fraction: float = 0.5,
    strength: float = 1.0,
    length_scale: float = 1.0,
) -> Chapter5ParsonsLeeLengthPenaltyDiagnostic:
    """Match a Parsons-Lee finite-density length penalty to Chapter 5 targets.

    The diagnostic fits the affine linear component of the quadratic
    Parsons-Lee proxy to the named nematic length-penalty target. Its remaining
    non-affine residual is intentionally preserved as a higher-moment test; this
    is not a full physical binodal solve.
    """

    strength = float(strength)
    length_scale = float(length_scale)
    if not np.isfinite(strength) or strength <= 0.0:
        raise ValueError("strength must be finite and positive")
    if not np.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be finite and positive")

    target_root = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic,
        nematic=nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    target_shift = float(target_root.nematic_linear_shift)
    if target_shift < 0.0:
        raise ValueError("Parsons-Lee length penalty requires a nonnegative target shift")

    lengths = target_root.residual.lengths
    unit_shape = (lengths / length_scale) ** 2
    unit_projection = affine_length_projection(lengths, unit_shape)
    linear_response = strength * unit_projection.coefficients[1]
    if linear_response <= 0.0:
        raise ValueError("Parsons-Lee length penalty has zero linear response")

    excess_scale = target_shift / linear_response
    packing_fraction = packing_fraction_for_parsons_lee_excess_scale(excess_scale)
    raw_shifts = parsons_lee_quadratic_log_factors(
        lengths,
        packing_fraction=packing_fraction,
        strength=strength,
        length_scale=length_scale,
    )
    raw_projection = affine_length_projection(lengths, raw_shifts)
    gauge_adjusted_shifts = raw_shifts - raw_projection.coefficients[0]
    gauge_adjusted_projection = affine_length_projection(lengths, gauge_adjusted_shifts)

    uncorrected = chapter5_in_coexistence_residual(
        isotropic=target_root.isotropic,
        nematic=target_root.nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        projection_order=2,
    )
    corrected_residuals = uncorrected.chemical_potential_residuals + gauge_adjusted_shifts
    corrected_projection = project_length_residual(
        lengths,
        corrected_residuals,
        basis_order=2,
    )
    low_order_converged = (
        abs(uncorrected.pressure_residual) < 1e-12
        and abs(uncorrected.global_molecule_residual) < 1e-12
        and uncorrected.phase_fraction_residual == 0.0
        and np.max(np.abs(corrected_projection.coefficients)) < 1e-10
    )

    correction = Chapter5ParsonsLeeLengthPenaltyCorrection(
        kind="parsons_lee_length_penalty",
        packing_fraction=packing_fraction,
        excess_scale=excess_scale,
        parsons_lee_scale=parsons_lee_scale(packing_fraction),
        strength=strength,
        length_scale=length_scale,
        lengths=lengths.copy(),
        raw_chemical_potential_shifts=raw_shifts,
        gauge_adjusted_chemical_potential_shifts=gauge_adjusted_shifts,
        raw_affine_projection=raw_projection,
        gauge_adjusted_affine_projection=gauge_adjusted_projection,
    )
    return Chapter5ParsonsLeeLengthPenaltyDiagnostic(
        isotropic=target_root.isotropic,
        nematic=target_root.nematic,
        uncorrected_residual=uncorrected,
        corrected_chemical_potential_residuals=corrected_residuals,
        corrected_projection=corrected_projection,
        max_corrected_chemical_potential_residual=float(
            np.max(np.abs(corrected_residuals)),
        ),
        aggregate_density=target_root.aggregate_density,
        target_linear_shift=target_shift,
        correction=correction,
        low_order_converged=low_order_converged,
    )


def diagnose_chapter5_screened_crowding_penalty_coexistence(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    total_molecule_density: float,
    nematic_fraction: float = 0.5,
    screening_length: float = 4.0,
) -> Chapter5ScreenedCrowdingPenaltyDiagnostic:
    """Match a positive screened crowding penalty to Chapter 5 targets."""

    target_root = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic,
        nematic=nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    target_shift = float(target_root.nematic_linear_shift)
    correction = fit_screened_nematic_penalty_to_linear_shift(
        lengths=target_root.residual.lengths,
        target_linear_shift=target_shift,
        screening_length=screening_length,
    )

    uncorrected = chapter5_in_coexistence_residual(
        isotropic=target_root.isotropic,
        nematic=target_root.nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        projection_order=2,
    )
    corrected_residuals = (
        uncorrected.chemical_potential_residuals
        + correction.gauge_adjusted_chemical_potential_shifts
    )
    corrected_projection = project_length_residual(
        target_root.residual.lengths,
        corrected_residuals,
        basis_order=2,
    )
    low_order_converged = (
        abs(uncorrected.pressure_residual) < 1e-12
        and abs(uncorrected.global_molecule_residual) < 1e-12
        and uncorrected.phase_fraction_residual == 0.0
        and np.max(np.abs(corrected_projection.coefficients)) < 1e-10
    )

    return Chapter5ScreenedCrowdingPenaltyDiagnostic(
        isotropic=target_root.isotropic,
        nematic=target_root.nematic,
        uncorrected_residual=uncorrected,
        corrected_chemical_potential_residuals=corrected_residuals,
        corrected_projection=corrected_projection,
        max_corrected_chemical_potential_residual=float(
            np.max(np.abs(corrected_residuals)),
        ),
        aggregate_density=target_root.aggregate_density,
        target_linear_shift=target_shift,
        correction=correction,
        low_order_converged=low_order_converged,
    )


def _positive_penalty_fit_for_kind(
    lengths: np.ndarray,
    target_linear_shift: float,
    penalty_kind: str,
    shape_parameter: Optional[float],
) -> PositiveNematicPenaltyFit:
    if penalty_kind == "linear":
        return fit_linear_nematic_penalty_to_linear_shift(
            lengths=lengths,
            target_linear_shift=target_linear_shift,
        )
    if penalty_kind == "screened":
        screening_length = 64.0 if shape_parameter is None else float(shape_parameter)
        screened = fit_screened_nematic_penalty_to_linear_shift(
            lengths=lengths,
            target_linear_shift=target_linear_shift,
            screening_length=screening_length,
        )
        return PositiveNematicPenaltyFit(
            kind=screened.kind,
            amplitude=screened.amplitude,
            shape_parameter_name="screening_length",
            shape_parameter=screened.screening_length,
            target_linear_shift=screened.target_linear_shift,
            lengths=screened.lengths.copy(),
            raw_chemical_potential_shifts=screened.raw_chemical_potential_shifts.copy(),
            gauge_adjusted_chemical_potential_shifts=screened.gauge_adjusted_chemical_potential_shifts.copy(),
            raw_affine_projection=screened.raw_affine_projection,
            gauge_adjusted_affine_projection=screened.gauge_adjusted_affine_projection,
        )
    if penalty_kind == "surface":
        exponent = 0.75 if shape_parameter is None else float(shape_parameter)
        return fit_surface_nematic_penalty_to_linear_shift(
            lengths=lengths,
            target_linear_shift=target_linear_shift,
            exponent=exponent,
        )
    raise ValueError("penalty_kind must be one of: linear, screened, surface")


def diagnose_chapter5_positive_penalty_coexistence(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    total_molecule_density: float,
    nematic_fraction: float = 0.5,
    penalty_kind: str = "linear",
    shape_parameter: Optional[float] = None,
    projection_tolerance: float = 1e-10,
) -> Chapter5PositivePenaltyCoexistenceDiagnostic:
    """Apply a switchable positive nematic penalty inside the I-N residual."""

    projection_tolerance = float(projection_tolerance)
    if not np.isfinite(projection_tolerance) or projection_tolerance <= 0.0:
        raise ValueError("projection_tolerance must be finite and positive")
    target_root = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic,
        nematic=nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    target_shift = float(target_root.nematic_linear_shift)
    correction = _positive_penalty_fit_for_kind(
        lengths=target_root.residual.lengths,
        target_linear_shift=target_shift,
        penalty_kind=penalty_kind,
        shape_parameter=shape_parameter,
    )
    uncorrected = chapter5_in_coexistence_residual(
        isotropic=target_root.isotropic,
        nematic=target_root.nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        projection_order=2,
    )
    corrected = chapter5_in_coexistence_residual(
        isotropic=target_root.isotropic,
        nematic=target_root.nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        nematic_chemical_potential_shifts=correction.gauge_adjusted_chemical_potential_shifts,
        projection_order=2,
    )
    corrected_projection = corrected.chemical_potential_projection
    low_order_converged = (
        abs(corrected.pressure_residual) < 1e-12
        and abs(corrected.global_molecule_residual) < 1e-12
        and corrected.phase_fraction_residual == 0.0
        and np.max(np.abs(corrected_projection.coefficients)) < projection_tolerance
    )
    return Chapter5PositivePenaltyCoexistenceDiagnostic(
        isotropic=target_root.isotropic,
        nematic=target_root.nematic,
        uncorrected_residual=uncorrected,
        corrected_residual=corrected,
        corrected_projection=corrected_projection,
        max_corrected_chemical_potential_residual=corrected.max_chemical_potential_residual,
        aggregate_density=target_root.aggregate_density,
        target_linear_shift=target_shift,
        correction=correction,
        low_order_converged=low_order_converged,
    )


def diagnose_chapter5_positive_penalty_branch_continuation(
    comparison: Chapter5BranchFreeEnergyComparison,
    total_molecule_density: float,
    nematic_fraction: float = 0.5,
    penalty_kind: str = "linear",
    shape_parameter: Optional[float] = None,
    projection_tolerance: float = 1e-9,
) -> Chapter5PositivePenaltyBranchContinuation:
    """Apply a positive-penalty coexistence diagnostic to every branch point."""

    if len(comparison.entries) == 0:
        raise ValueError("comparison must contain at least one branch entry")
    target_density = float(total_molecule_density)
    if not np.isfinite(target_density) or target_density <= 0.0:
        raise ValueError("total_molecule_density must be finite and positive")
    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("nematic_fraction must be finite and strictly between 0 and 1")
    projection_tolerance = float(projection_tolerance)
    if not np.isfinite(projection_tolerance) or projection_tolerance <= 0.0:
        raise ValueError("projection_tolerance must be finite and positive")

    points = []
    for entry in comparison.entries:
        diagnostic = diagnose_chapter5_positive_penalty_coexistence(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            total_molecule_density=target_density,
            nematic_fraction=fraction,
            penalty_kind=penalty_kind,
            shape_parameter=shape_parameter,
            projection_tolerance=projection_tolerance,
        )
        correction = diagnostic.correction
        projection = diagnostic.corrected_projection
        points.append(
            Chapter5PositivePenaltyBranchPoint(
                d_rho=entry.d_rho,
                correction_kind=correction.kind,
                shape_parameter_name=correction.shape_parameter_name,
                shape_parameter=correction.shape_parameter,
                low_order_converged=diagnostic.low_order_converged,
                target_linear_shift=diagnostic.target_linear_shift,
                isotropic_mean_length=diagnostic.isotropic.mean_length,
                nematic_mean_length=diagnostic.nematic.mean_length,
                fractionation_ratio=diagnostic.nematic.mean_length / diagnostic.isotropic.mean_length,
                aggregate_density=diagnostic.aggregate_density,
                max_corrected_chemical_potential_residual=(
                    diagnostic.max_corrected_chemical_potential_residual
                ),
                corrected_constant=float(projection.coefficients[0]),
                corrected_linear=float(projection.coefficients[1]),
            )
        )

    return Chapter5PositivePenaltyBranchContinuation(
        points=tuple(points),
        penalty_kind=penalty_kind,
        shape_parameter=shape_parameter,
        total_molecule_density=target_density,
        nematic_fraction=fraction,
        low_order_converged=all(point.low_order_converged for point in points),
    )


def diagnose_chapter5_density_fraction_coexistence_family(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    aggregate_density: float,
    nematic_fractions: Tuple[float, ...],
    penalty_kind: str = "linear",
    shape_parameter: Optional[float] = None,
    projection_tolerance: float = 1e-10,
) -> Chapter5DensityFractionCoexistenceFamily:
    """Trace the density/fraction family left by the current pressure model.

    With the current ideal aggregate-pressure scaffold, pressure equality fixes
    equal aggregate densities. The phase fraction then changes only the implied
    total molecular density, so it is a continuum until a density-dependent
    pressure/free-energy term is added.
    """

    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")
    if len(nematic_fractions) == 0:
        raise ValueError("nematic_fractions must not be empty")

    points = []
    for nematic_fraction in nematic_fractions:
        fraction = float(nematic_fraction)
        if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
            raise ValueError("nematic_fractions must be finite and strictly between 0 and 1")
        total_molecule_density = density * (
            (1.0 - fraction) * isotropic.mean_length
            + fraction * nematic.mean_length
        )
        diagnostic = diagnose_chapter5_positive_penalty_coexistence(
            isotropic=isotropic,
            nematic=nematic,
            total_molecule_density=total_molecule_density,
            nematic_fraction=fraction,
            penalty_kind=penalty_kind,
            shape_parameter=shape_parameter,
            projection_tolerance=projection_tolerance,
        )
        points.append(
            Chapter5DensityFractionFamilyPoint(
                nematic_fraction=fraction,
                aggregate_density=diagnostic.aggregate_density,
                total_molecule_density=total_molecule_density,
                pressure_residual=diagnostic.corrected_residual.pressure_residual,
                phase_fraction_residual=diagnostic.corrected_residual.phase_fraction_residual,
                low_order_converged=diagnostic.low_order_converged,
                target_linear_shift=diagnostic.target_linear_shift,
                isotropic_mean_length=diagnostic.isotropic.mean_length,
                nematic_mean_length=diagnostic.nematic.mean_length,
                fractionation_ratio=diagnostic.nematic.mean_length / diagnostic.isotropic.mean_length,
                max_corrected_chemical_potential_residual=(
                    diagnostic.max_corrected_chemical_potential_residual
                ),
            )
        )

    total_densities = np.array([point.total_molecule_density for point in points], dtype=float)
    return Chapter5DensityFractionCoexistenceFamily(
        points=tuple(points),
        aggregate_density=density,
        penalty_kind=penalty_kind,
        shape_parameter=shape_parameter,
        is_degenerate=bool(np.ptp(total_densities) > 0.0),
    )


def diagnose_chapter5_molecular_excess_density_fraction_family(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    aggregate_density: float,
    nematic_fractions: Tuple[float, ...],
    projection_tolerance: float = 1e-10,
) -> Chapter5DensityFractionCoexistenceFamily:
    """Trace the phase-dependent molecular-excess coexistence continuum."""

    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")
    if len(nematic_fractions) == 0:
        raise ValueError("nematic_fractions must not be empty")
    projection_tolerance = float(projection_tolerance)
    if not np.isfinite(projection_tolerance) or projection_tolerance <= 0.0:
        raise ValueError("projection_tolerance must be finite and positive")

    iso_base = chapter5_coexistence_phase_state(
        isotropic,
        aggregate_density=density,
    )
    nem_base = chapter5_coexistence_phase_state(
        nematic,
        aggregate_density=density,
    )
    unshifted = chapter5_in_coexistence_residual(
        isotropic=iso_base,
        nematic=nem_base,
        nematic_fraction=0.5,
        total_molecule_density=density
        * (0.5 * isotropic.mean_length + 0.5 * nematic.mean_length),
        projection_order=2,
    )
    molecular_excess_coefficient = -float(
        unshifted.chemical_potential_projection.coefficients[1]
    )

    points = []
    for nematic_fraction in nematic_fractions:
        fraction = float(nematic_fraction)
        if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
            raise ValueError("nematic_fractions must be finite and strictly between 0 and 1")
        total_molecule_density = density * (
            (1.0 - fraction) * isotropic.mean_length
            + fraction * nematic.mean_length
        )
        nem_state = chapter5_coexistence_phase_state(
            nematic,
            aggregate_density=density,
            molecular_excess_coefficient=molecular_excess_coefficient,
        )
        corrected = chapter5_in_coexistence_residual(
            isotropic=iso_base,
            nematic=nem_state,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            projection_order=2,
        )
        projection_norm = float(
            np.max(np.abs(corrected.chemical_potential_projection.coefficients))
        )
        low_order_converged = (
            abs(corrected.pressure_residual) < 1e-12
            and abs(corrected.global_molecule_residual) < 1e-12
            and corrected.phase_fraction_residual == 0.0
            and projection_norm < projection_tolerance
            and corrected.max_chemical_potential_residual < projection_tolerance
        )
        points.append(
            Chapter5DensityFractionFamilyPoint(
                nematic_fraction=fraction,
                aggregate_density=density,
                total_molecule_density=total_molecule_density,
                pressure_residual=corrected.pressure_residual,
                phase_fraction_residual=corrected.phase_fraction_residual,
                low_order_converged=low_order_converged,
                target_linear_shift=molecular_excess_coefficient,
                isotropic_mean_length=isotropic.mean_length,
                nematic_mean_length=nematic.mean_length,
                fractionation_ratio=nematic.mean_length / isotropic.mean_length,
                max_corrected_chemical_potential_residual=(
                    corrected.max_chemical_potential_residual
                ),
            )
        )

    total_densities = np.array([point.total_molecule_density for point in points], dtype=float)
    return Chapter5DensityFractionCoexistenceFamily(
        points=tuple(points),
        aggregate_density=density,
        penalty_kind="molecular_excess",
        shape_parameter=None,
        is_degenerate=bool(np.ptp(total_densities) > 0.0),
    )


def _logistic(value: float) -> float:
    if value >= 0.0:
        factor = np.exp(-value)
        return float(1.0 / (1.0 + factor))
    factor = np.exp(value)
    return float(factor / (1.0 + factor))


def _logit(value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("logit value must be finite and strictly between 0 and 1")
    return float(np.log(value / (1.0 - value)))


def solve_chapter5_molecular_quadratic_density_fraction_root(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    total_molecule_density: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    initial_nematic_fraction: float,
    initial_nematic_molecular_excess_coefficient: Optional[float] = None,
    max_iterations: int = 32,
    tolerance: float = 1e-10,
    jacobian_step: float = 1e-6,
    boundary_tolerance: float = 1e-3,
) -> Chapter5MolecularQuadraticDensityFractionRoot:
    """Attempt a density/fraction root with nematic quadratic molecular excess."""

    target_density = float(total_molecule_density)
    if not np.isfinite(target_density) or target_density <= 0.0:
        raise ValueError("total_molecule_density must be finite and positive")
    quadratic_coefficient = float(nematic_molecular_excess_quadratic_coefficient)
    if not np.isfinite(quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")
    rho_i0 = float(initial_isotropic_aggregate_density)
    rho_n0 = float(initial_nematic_aggregate_density)
    if not np.isfinite(rho_i0) or rho_i0 <= 0.0:
        raise ValueError("initial_isotropic_aggregate_density must be finite and positive")
    if not np.isfinite(rho_n0) or rho_n0 <= 0.0:
        raise ValueError("initial_nematic_aggregate_density must be finite and positive")
    fraction0 = float(initial_nematic_fraction)
    if not np.isfinite(fraction0) or not 0.0 < fraction0 < 1.0:
        raise ValueError("initial_nematic_fraction must be finite and strictly between 0 and 1")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")
    boundary_tol = float(boundary_tolerance)
    if not np.isfinite(boundary_tol) or not 0.0 < boundary_tol < 0.5:
        raise ValueError("boundary_tolerance must be finite and between 0 and 0.5")

    if initial_nematic_molecular_excess_coefficient is None:
        base = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=isotropic,
            nematic=nematic,
            isotropic_aggregate_density=rho_i0,
            nematic_aggregate_density=rho_n0,
            nematic_fraction=fraction0,
            total_molecule_density=target_density,
            nematic_linear_shift=0.0,
        )
        coefficient0 = (
            -base.chemical_potential_linear_residual
            - quadratic_coefficient * rho_n0 * nematic.mean_length
        )
    else:
        coefficient0 = float(initial_nematic_molecular_excess_coefficient)
        if not np.isfinite(coefficient0):
            raise ValueError("initial_nematic_molecular_excess_coefficient must be finite")

    def unpack(values: np.ndarray) -> Tuple[float, float, float, float]:
        return (
            float(np.exp(values[0])),
            float(np.exp(values[1])),
            _logistic(float(values[2])),
            float(values[3]),
        )

    def evaluate(values: np.ndarray) -> Chapter5LowOrderDensityFractionResidual:
        rho_i, rho_n, fraction, coefficient = unpack(values)
        return evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=isotropic,
            nematic=nematic,
            isotropic_aggregate_density=rho_i,
            nematic_aggregate_density=rho_n,
            nematic_fraction=fraction,
            total_molecule_density=target_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=coefficient,
            nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        )

    def vector(values: np.ndarray) -> np.ndarray:
        return evaluate(values).residual_vector

    x = np.array(
        [
            np.log(rho_i0),
            np.log(rho_n0),
            np.log(fraction0 / (1.0 - fraction0)),
            coefficient0,
        ],
        dtype=float,
    )
    residual_norm_history = []
    step_norm_history = []
    converged = False

    for _ in range(max_iterations):
        residual = evaluate(x)
        root_vector = residual.residual_vector
        residual_norm = residual.max_abs_residual
        residual_norm_history.append(residual_norm)
        if residual_norm < tol:
            converged = True
            break

        jacobian = np.empty((len(root_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            jacobian[:, column] = (vector(perturbed) - root_vector) / step

        try:
            delta = np.linalg.solve(jacobian, -root_vector)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(jacobian, -root_vector, rcond=None)[0]

        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                candidate_residual = evaluate(candidate)
                if candidate_residual.max_abs_residual < residual_norm:
                    x = candidate
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    final_residual = evaluate(x)
    rho_i, rho_n, fraction, coefficient = unpack(x)
    boundary_hit = bool(fraction < boundary_tol or fraction > 1.0 - boundary_tol)
    return Chapter5MolecularQuadraticDensityFractionRoot(
        isotropic_aggregate_density=rho_i,
        nematic_aggregate_density=rho_n,
        nematic_fraction=fraction,
        total_molecule_density=target_density,
        nematic_molecular_excess_coefficient=coefficient,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        residual=final_residual,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
        boundary_hit=boundary_hit,
    )


def solve_chapter5_modal_molecular_quadratic_density_fraction_root(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    branch: Chapter5ModalBranchContinuationResult,
    total_molecule_density: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    initial_nematic_fraction: float,
    branch_index: int = -1,
    initial_nematic_molecular_excess_coefficient: Optional[float] = None,
    max_iterations: int = 32,
    tolerance: float = 1e-10,
    jacobian_step: float = 1e-6,
    boundary_tolerance: float = 1e-3,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5MolecularQuadraticDensityFractionRoot:
    """Attempt the molecular-quadratic density/fraction root from a modal branch."""

    comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=branch,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    if len(comparison.entries) == 0:
        raise ValueError("branch must contain at least one point")
    entry = comparison.entries[branch_index]
    return solve_chapter5_molecular_quadratic_density_fraction_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        total_molecule_density=total_molecule_density,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        initial_isotropic_aggregate_density=initial_isotropic_aggregate_density,
        initial_nematic_aggregate_density=initial_nematic_aggregate_density,
        initial_nematic_fraction=initial_nematic_fraction,
        initial_nematic_molecular_excess_coefficient=(
            initial_nematic_molecular_excess_coefficient
        ),
        max_iterations=max_iterations,
        tolerance=tolerance,
        jacobian_step=jacobian_step,
        boundary_tolerance=boundary_tolerance,
    )


def solve_chapter5_one_latent_reservoir_density_fraction_root(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    total_molecule_density: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    beta: float,
    coupling: Chapter5OneLatentReservoirCoupling,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    initial_nematic_fraction: float,
    initial_latent_coordinate: float,
    max_iterations: int = 32,
    tolerance: float = 1e-10,
    jacobian_step: float = 1e-6,
    boundary_tolerance: float = 1e-3,
) -> Chapter5OneLatentReservoirDensityFractionRoot:
    """Solve a density/fraction root with one coupled reservoir coordinate."""

    target_density = float(total_molecule_density)
    if not np.isfinite(target_density) or target_density <= 0.0:
        raise ValueError("total_molecule_density must be finite and positive")
    quadratic_coefficient = float(nematic_molecular_excess_quadratic_coefficient)
    if not np.isfinite(quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")
    beta_value = float(beta)
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    if len(coupling.points) < 2:
        raise ValueError("coupling must contain at least two points")
    controls = np.asarray(
        [point.effective_stacking_energy_shift for point in coupling.points],
        dtype=float,
    )
    if not np.all(np.isfinite(controls)):
        raise ValueError("coupling controls must be finite")
    control_min = float(np.min(controls))
    control_span = float(np.max(controls) - control_min)
    if control_span <= 0.0:
        raise ValueError("coupling controls must not be constant")
    rho_i0 = float(initial_isotropic_aggregate_density)
    rho_n0 = float(initial_nematic_aggregate_density)
    if not np.isfinite(rho_i0) or rho_i0 <= 0.0:
        raise ValueError("initial_isotropic_aggregate_density must be finite and positive")
    if not np.isfinite(rho_n0) or rho_n0 <= 0.0:
        raise ValueError("initial_nematic_aggregate_density must be finite and positive")
    fraction0 = float(initial_nematic_fraction)
    if not np.isfinite(fraction0) or not 0.0 < fraction0 < 1.0:
        raise ValueError("initial_nematic_fraction must be finite and strictly between 0 and 1")
    latent0 = float(initial_latent_coordinate)
    if not np.isfinite(latent0) or not 0.0 < latent0 < 1.0:
        raise ValueError("initial_latent_coordinate must be finite and strictly between 0 and 1")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")
    boundary_tol = float(boundary_tolerance)
    if not np.isfinite(boundary_tol) or not 0.0 < boundary_tol < 0.5:
        raise ValueError("boundary_tolerance must be finite and between 0 and 0.5")

    def unpack(values: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        rho_i = float(np.exp(values[0]))
        rho_n = float(np.exp(values[1]))
        fraction = _logistic(float(values[2]))
        latent = _logistic(float(values[3]))
        stacking_shift = control_min + latent * control_span
        molecular_coefficient = beta_value * stacking_shift
        osmotic_offset = coupling.intercept + coupling.slope * stacking_shift
        return rho_i, rho_n, fraction, latent, molecular_coefficient, osmotic_offset

    def evaluate(values: np.ndarray) -> Chapter5LowOrderDensityFractionResidual:
        rho_i, rho_n, fraction, _latent, molecular_coefficient, osmotic_offset = (
            unpack(values)
        )
        return evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=isotropic,
            nematic=nematic,
            isotropic_aggregate_density=rho_i,
            nematic_aggregate_density=rho_n,
            nematic_fraction=fraction,
            total_molecule_density=target_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=molecular_coefficient,
            nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
            nematic_osmotic_offset_free_energy_density=osmotic_offset,
        )

    def vector(values: np.ndarray) -> np.ndarray:
        return evaluate(values).residual_vector

    x = np.array(
        [
            np.log(rho_i0),
            np.log(rho_n0),
            np.log(fraction0 / (1.0 - fraction0)),
            np.log(latent0 / (1.0 - latent0)),
        ],
        dtype=float,
    )
    residual_norm_history = []
    step_norm_history = []
    converged = False

    for _ in range(max_iterations):
        residual = evaluate(x)
        root_vector = residual.residual_vector
        residual_norm = residual.max_abs_residual
        residual_norm_history.append(residual_norm)
        if residual_norm < tol:
            converged = True
            break

        jacobian = np.empty((len(root_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            jacobian[:, column] = (vector(perturbed) - root_vector) / step

        try:
            delta = np.linalg.solve(jacobian, -root_vector)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(jacobian, -root_vector, rcond=None)[0]

        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                candidate_residual = evaluate(candidate)
                if candidate_residual.max_abs_residual < residual_norm:
                    x = candidate
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    final_residual = evaluate(x)
    rho_i, rho_n, fraction, latent, molecular_coefficient, osmotic_offset = unpack(x)
    stacking_shift = molecular_coefficient / beta_value
    boundary_hit = bool(fraction < boundary_tol or fraction > 1.0 - boundary_tol)
    latent_boundary_hit = bool(latent < boundary_tol or latent > 1.0 - boundary_tol)
    return Chapter5OneLatentReservoirDensityFractionRoot(
        isotropic_aggregate_density=rho_i,
        nematic_aggregate_density=rho_n,
        nematic_fraction=fraction,
        latent_coordinate=latent,
        total_molecule_density=target_density,
        effective_stacking_energy_shift=stacking_shift,
        nematic_molecular_excess_coefficient=molecular_coefficient,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        nematic_osmotic_offset_free_energy_density=osmotic_offset,
        coupling=coupling,
        residual=final_residual,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
        boundary_hit=boundary_hit,
        latent_boundary_hit=latent_boundary_hit,
    )


def solve_chapter5_one_latent_reservoir_cloud_point_root(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic_molecular_excess_quadratic_coefficient: float,
    beta: float,
    coupling: Chapter5OneLatentReservoirCoupling,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    initial_latent_coordinate: float,
    max_iterations: int = 32,
    tolerance: float = 1e-10,
    jacobian_step: float = 1e-6,
    boundary_tolerance: float = 1e-3,
) -> Chapter5OneLatentReservoirCloudPointRoot:
    """Solve isotropic-cloud / nematic-shadow conditions with one reservoir."""

    quadratic_coefficient = float(nematic_molecular_excess_quadratic_coefficient)
    if not np.isfinite(quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")
    beta_value = float(beta)
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    if len(coupling.points) < 2:
        raise ValueError("coupling must contain at least two points")
    controls = np.asarray(
        [point.effective_stacking_energy_shift for point in coupling.points],
        dtype=float,
    )
    if not np.all(np.isfinite(controls)):
        raise ValueError("coupling controls must be finite")
    control_min = float(np.min(controls))
    control_span = float(np.max(controls) - control_min)
    if control_span <= 0.0:
        raise ValueError("coupling controls must not be constant")
    rho_i0 = float(initial_isotropic_aggregate_density)
    rho_n0 = float(initial_nematic_aggregate_density)
    if not np.isfinite(rho_i0) or rho_i0 <= 0.0:
        raise ValueError("initial_isotropic_aggregate_density must be finite and positive")
    if not np.isfinite(rho_n0) or rho_n0 <= 0.0:
        raise ValueError("initial_nematic_aggregate_density must be finite and positive")
    latent0 = float(initial_latent_coordinate)
    if not np.isfinite(latent0) or not 0.0 < latent0 < 1.0:
        raise ValueError("initial_latent_coordinate must be finite and strictly between 0 and 1")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")
    boundary_tol = float(boundary_tolerance)
    if not np.isfinite(boundary_tol) or not 0.0 < boundary_tol < 0.5:
        raise ValueError("boundary_tolerance must be finite and between 0 and 0.5")

    def unpack(values: np.ndarray) -> Tuple[float, float, float, float, float]:
        rho_i = float(np.exp(values[0]))
        rho_n = float(np.exp(values[1]))
        latent = _logistic(float(values[2]))
        stacking_shift = control_min + latent * control_span
        molecular_coefficient = beta_value * stacking_shift
        osmotic_offset = coupling.intercept + coupling.slope * stacking_shift
        return rho_i, rho_n, latent, molecular_coefficient, osmotic_offset

    def evaluate(values: np.ndarray) -> Tuple[Chapter5LowOrderDensityFractionResidual, np.ndarray]:
        rho_i, rho_n, _latent, molecular_coefficient, osmotic_offset = unpack(values)
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=isotropic,
            nematic=nematic,
            isotropic_aggregate_density=rho_i,
            nematic_aggregate_density=rho_n,
            nematic_fraction=0.0,
            total_molecule_density=rho_i * isotropic.mean_length,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=molecular_coefficient,
            nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
            nematic_osmotic_offset_free_energy_density=osmotic_offset,
        )
        vector = np.array(
            [
                residual.pressure_residual,
                residual.chemical_potential_constant_residual,
                residual.chemical_potential_linear_residual,
            ],
            dtype=float,
        )
        return residual, vector

    def vector(values: np.ndarray) -> np.ndarray:
        return evaluate(values)[1]

    x = np.array(
        [
            np.log(rho_i0),
            np.log(rho_n0),
            np.log(latent0 / (1.0 - latent0)),
        ],
        dtype=float,
    )
    residual_norm_history = []
    step_norm_history = []
    converged = False

    for _ in range(max_iterations):
        residual, root_vector = evaluate(x)
        residual_norm = float(np.max(np.abs(root_vector)))
        residual_norm_history.append(residual_norm)
        if residual_norm < tol:
            converged = True
            break

        jacobian = np.empty((len(root_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            jacobian[:, column] = (vector(perturbed) - root_vector) / step

        try:
            delta = np.linalg.solve(jacobian, -root_vector)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(jacobian, -root_vector, rcond=None)[0]

        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                _candidate_residual, candidate_vector = evaluate(candidate)
                candidate_norm = float(np.max(np.abs(candidate_vector)))
                if candidate_norm < residual_norm:
                    x = candidate
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    final_residual, final_vector = evaluate(x)
    rho_i, rho_n, latent, molecular_coefficient, osmotic_offset = unpack(x)
    stacking_shift = molecular_coefficient / beta_value
    latent_boundary_hit = bool(latent < boundary_tol or latent > 1.0 - boundary_tol)
    max_abs_residual = float(np.max(np.abs(final_vector)))
    return Chapter5OneLatentReservoirCloudPointRoot(
        isotropic_cloud_aggregate_density=rho_i,
        nematic_shadow_aggregate_density=rho_n,
        latent_coordinate=latent,
        cloud_total_molecule_density=rho_i * isotropic.mean_length,
        effective_stacking_energy_shift=stacking_shift,
        nematic_molecular_excess_coefficient=molecular_coefficient,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        nematic_osmotic_offset_free_energy_density=osmotic_offset,
        isotropic_cloud_mean_length=isotropic.mean_length,
        nematic_shadow_mean_length=nematic.mean_length,
        fractionation_ratio=nematic.mean_length / isotropic.mean_length,
        pressure_residual=final_residual.pressure_residual,
        chemical_potential_constant_residual=(
            final_residual.chemical_potential_constant_residual
        ),
        chemical_potential_linear_residual=(
            final_residual.chemical_potential_linear_residual
        ),
        residual_vector=final_vector,
        max_abs_residual=max_abs_residual,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
        latent_boundary_hit=latent_boundary_hit,
    )


def solve_chapter5_one_latent_reservoir_cloud_point_root_unbounded(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic_molecular_excess_quadratic_coefficient: float,
    beta: float,
    coupling: Chapter5OneLatentReservoirCoupling,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    initial_latent_coordinate: float,
    max_iterations: int = 32,
    tolerance: float = 1e-10,
    jacobian_step: float = 1e-6,
    boundary_tolerance: float = 1e-3,
) -> Chapter5OneLatentReservoirCloudPointRoot:
    """Solve cloud/shadow conditions with reservoir coordinate not clipped to [0, 1]."""

    quadratic_coefficient = float(nematic_molecular_excess_quadratic_coefficient)
    if not np.isfinite(quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")
    beta_value = float(beta)
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    if len(coupling.points) < 2:
        raise ValueError("coupling must contain at least two points")
    controls = np.asarray(
        [point.effective_stacking_energy_shift for point in coupling.points],
        dtype=float,
    )
    if not np.all(np.isfinite(controls)):
        raise ValueError("coupling controls must be finite")
    control_min = float(np.min(controls))
    control_span = float(np.max(controls) - control_min)
    if control_span <= 0.0:
        raise ValueError("coupling controls must not be constant")
    rho_i0 = float(initial_isotropic_aggregate_density)
    rho_n0 = float(initial_nematic_aggregate_density)
    if not np.isfinite(rho_i0) or rho_i0 <= 0.0:
        raise ValueError("initial_isotropic_aggregate_density must be finite and positive")
    if not np.isfinite(rho_n0) or rho_n0 <= 0.0:
        raise ValueError("initial_nematic_aggregate_density must be finite and positive")
    latent0 = float(initial_latent_coordinate)
    if not np.isfinite(latent0):
        raise ValueError("initial_latent_coordinate must be finite")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")
    boundary_tol = float(boundary_tolerance)
    if not np.isfinite(boundary_tol) or not 0.0 < boundary_tol < 0.5:
        raise ValueError("boundary_tolerance must be finite and between 0 and 0.5")

    def unpack(values: np.ndarray) -> Tuple[float, float, float, float, float]:
        rho_i = float(np.exp(values[0]))
        rho_n = float(np.exp(values[1]))
        latent = float(values[2])
        stacking_shift = control_min + latent * control_span
        molecular_coefficient = beta_value * stacking_shift
        osmotic_offset = coupling.intercept + coupling.slope * stacking_shift
        return rho_i, rho_n, latent, molecular_coefficient, osmotic_offset

    def evaluate(values: np.ndarray) -> Tuple[Chapter5LowOrderDensityFractionResidual, np.ndarray]:
        rho_i, rho_n, _latent, molecular_coefficient, osmotic_offset = unpack(values)
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=isotropic,
            nematic=nematic,
            isotropic_aggregate_density=rho_i,
            nematic_aggregate_density=rho_n,
            nematic_fraction=0.0,
            total_molecule_density=rho_i * isotropic.mean_length,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=molecular_coefficient,
            nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
            nematic_osmotic_offset_free_energy_density=osmotic_offset,
        )
        vector = np.array(
            [
                residual.pressure_residual,
                residual.chemical_potential_constant_residual,
                residual.chemical_potential_linear_residual,
            ],
            dtype=float,
        )
        return residual, vector

    def vector(values: np.ndarray) -> np.ndarray:
        return evaluate(values)[1]

    x = np.array([np.log(rho_i0), np.log(rho_n0), latent0], dtype=float)
    residual_norm_history = []
    step_norm_history = []
    converged = False

    for _ in range(max_iterations):
        residual, root_vector = evaluate(x)
        residual_norm = float(np.max(np.abs(root_vector)))
        residual_norm_history.append(residual_norm)
        if residual_norm < tol:
            converged = True
            break

        jacobian = np.empty((len(root_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            jacobian[:, column] = (vector(perturbed) - root_vector) / step

        try:
            delta = np.linalg.solve(jacobian, -root_vector)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(jacobian, -root_vector, rcond=None)[0]

        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                _candidate_residual, candidate_vector = evaluate(candidate)
                candidate_norm = float(np.max(np.abs(candidate_vector)))
                if candidate_norm < residual_norm:
                    x = candidate
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    final_residual, final_vector = evaluate(x)
    rho_i, rho_n, latent, molecular_coefficient, osmotic_offset = unpack(x)
    stacking_shift = molecular_coefficient / beta_value
    latent_boundary_hit = bool(latent < boundary_tol or latent > 1.0 - boundary_tol)
    max_abs_residual = float(np.max(np.abs(final_vector)))
    return Chapter5OneLatentReservoirCloudPointRoot(
        isotropic_cloud_aggregate_density=rho_i,
        nematic_shadow_aggregate_density=rho_n,
        latent_coordinate=latent,
        cloud_total_molecule_density=rho_i * isotropic.mean_length,
        effective_stacking_energy_shift=stacking_shift,
        nematic_molecular_excess_coefficient=molecular_coefficient,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        nematic_osmotic_offset_free_energy_density=osmotic_offset,
        isotropic_cloud_mean_length=isotropic.mean_length,
        nematic_shadow_mean_length=nematic.mean_length,
        fractionation_ratio=nematic.mean_length / isotropic.mean_length,
        pressure_residual=final_residual.pressure_residual,
        chemical_potential_constant_residual=(
            final_residual.chemical_potential_constant_residual
        ),
        chemical_potential_linear_residual=(
            final_residual.chemical_potential_linear_residual
        ),
        residual_vector=final_vector,
        max_abs_residual=max_abs_residual,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
        latent_boundary_hit=latent_boundary_hit,
    )


def solve_chapter5_one_latent_reservoir_cloud_point_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    nematic_molecular_excess_quadratic_coefficient: float,
    beta: float,
    coupling: Chapter5OneLatentReservoirCoupling,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    initial_latent_coordinate: float,
    max_iterations: int = 32,
    tolerance: float = 1e-10,
    jacobian_step: float = 1e-6,
    boundary_tolerance: float = 1e-3,
) -> Chapter5OneLatentReservoirCloudPointBranch:
    """Continue one-latent cloud/shadow roots along a branch comparison."""

    if len(comparison.entries) == 0:
        raise ValueError("comparison must contain at least one branch entry")
    rho_i = float(initial_isotropic_aggregate_density)
    rho_n = float(initial_nematic_aggregate_density)
    latent = float(initial_latent_coordinate)
    points = []
    for entry in comparison.entries:
        root = solve_chapter5_one_latent_reservoir_cloud_point_root(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            nematic_molecular_excess_quadratic_coefficient=(
                nematic_molecular_excess_quadratic_coefficient
            ),
            beta=beta,
            coupling=coupling,
            initial_isotropic_aggregate_density=rho_i,
            initial_nematic_aggregate_density=rho_n,
            initial_latent_coordinate=latent,
            max_iterations=max_iterations,
            tolerance=tolerance,
            jacobian_step=jacobian_step,
            boundary_tolerance=boundary_tolerance,
        )
        points.append(
            Chapter5OneLatentReservoirCloudPointBranchPoint(
                d_rho=entry.d_rho,
                root=root,
            )
        )
        rho_i = root.isotropic_cloud_aggregate_density
        rho_n = root.nematic_shadow_aggregate_density
        latent = min(max(root.latent_coordinate, boundary_tolerance), 1.0 - boundary_tolerance)

    max_abs_residual = float(np.max([point.root.max_abs_residual for point in points]))
    return Chapter5OneLatentReservoirCloudPointBranch(
        points=tuple(points),
        coupling=coupling,
        nematic_molecular_excess_quadratic_coefficient=float(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=float(beta),
        max_abs_residual=max_abs_residual,
        converged=len(points) == len(comparison.entries)
        and all(point.root.converged for point in points),
    )


def solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
    comparison: Chapter5BranchFreeEnergyComparison,
    nematic_molecular_excess_quadratic_coefficient: float,
    beta: float,
    coupling: Chapter5OneLatentReservoirCoupling,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    initial_latent_coordinate: float,
    max_iterations: int = 32,
    tolerance: float = 1e-10,
    jacobian_step: float = 1e-6,
    boundary_tolerance: float = 1e-3,
) -> Chapter5OneLatentReservoirCloudPointBranch:
    """Continue cloud/shadow roots without clipping the reservoir coordinate."""

    if len(comparison.entries) == 0:
        raise ValueError("comparison must contain at least one branch entry")
    rho_i = float(initial_isotropic_aggregate_density)
    rho_n = float(initial_nematic_aggregate_density)
    latent = float(initial_latent_coordinate)
    points = []
    for entry in comparison.entries:
        root = solve_chapter5_one_latent_reservoir_cloud_point_root_unbounded(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            nematic_molecular_excess_quadratic_coefficient=(
                nematic_molecular_excess_quadratic_coefficient
            ),
            beta=beta,
            coupling=coupling,
            initial_isotropic_aggregate_density=rho_i,
            initial_nematic_aggregate_density=rho_n,
            initial_latent_coordinate=latent,
            max_iterations=max_iterations,
            tolerance=tolerance,
            jacobian_step=jacobian_step,
            boundary_tolerance=boundary_tolerance,
        )
        points.append(
            Chapter5OneLatentReservoirCloudPointBranchPoint(
                d_rho=entry.d_rho,
                root=root,
            )
        )
        rho_i = root.isotropic_cloud_aggregate_density
        rho_n = root.nematic_shadow_aggregate_density
        latent = root.latent_coordinate

    max_abs_residual = float(np.max([point.root.max_abs_residual for point in points]))
    return Chapter5OneLatentReservoirCloudPointBranch(
        points=tuple(points),
        coupling=coupling,
        nematic_molecular_excess_quadratic_coefficient=float(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=float(beta),
        max_abs_residual=max_abs_residual,
        converged=len(points) == len(comparison.entries)
        and all(point.root.converged for point in points),
    )


def fit_chapter5_screening_reservoir_map_from_cloud_branch(
    branch: Chapter5OneLatentReservoirCloudPointBranch,
    physical_coordinate_min: float = 0.05,
    physical_coordinate_max: float = 0.95,
) -> Chapter5ScreeningReservoirMap:
    """Embed required cloud-branch reservoir z values in a finite screening coordinate."""

    if len(branch.points) < 2:
        raise ValueError("branch must contain at least two points")
    physical_min = float(physical_coordinate_min)
    physical_max = float(physical_coordinate_max)
    if (
        not np.isfinite(physical_min)
        or not np.isfinite(physical_max)
        or not 0.0 < physical_min < physical_max < 1.0
    ):
        raise ValueError(
            "physical coordinates must be finite and satisfy 0 < min < max < 1"
        )
    z_values = np.asarray(
        [point.root.latent_coordinate for point in branch.points],
        dtype=float,
    )
    if not np.all(np.isfinite(z_values)):
        raise ValueError("branch latent coordinates must be finite")
    z_min = float(np.min(z_values))
    z_max = float(np.max(z_values))
    if not z_max > z_min:
        raise ValueError("branch latent coordinates must not be constant")
    logit_min = _logit(physical_min)
    logit_max = _logit(physical_max)
    susceptibility = (z_max - z_min) / (logit_max - logit_min)
    intercept = z_min - susceptibility * logit_min

    points = []
    for branch_point in branch.points:
        required = float(branch_point.root.latent_coordinate)
        physical = _logistic((required - intercept) / susceptibility)
        reconstructed = intercept + susceptibility * _logit(physical)
        points.append(
            Chapter5ScreeningReservoirMapPoint(
                d_rho=branch_point.d_rho,
                required_latent_coordinate=required,
                physical_coordinate=physical,
                reconstructed_latent_coordinate=reconstructed,
                reconstruction_error=abs(reconstructed - required),
            )
        )

    return Chapter5ScreeningReservoirMap(
        points=tuple(points),
        physical_coordinate_min=physical_min,
        physical_coordinate_max=physical_max,
        effective_latent_min=z_min,
        effective_latent_max=z_max,
        lower_latent_extension=max(0.0, -z_min),
        upper_latent_extension=max(0.0, z_max - 1.0),
        logit_intercept=float(intercept),
        logit_susceptibility=float(susceptibility),
        max_reconstruction_error=float(
            max(point.reconstruction_error for point in points)
        ),
    )


def fit_chapter5_salt_log_reservoir_map_from_cloud_branch(
    branch: Chapter5OneLatentReservoirCloudPointBranch,
    ionic_strength_min_mM: float = 1.0,
    ionic_strength_max_mM: float = 100.0,
) -> Chapter5SaltLogReservoirMap:
    """Fit the log ionic-strength response needed to reproduce required z values."""

    if len(branch.points) < 2:
        raise ValueError("branch must contain at least two points")
    strength_min = float(ionic_strength_min_mM)
    strength_max = float(ionic_strength_max_mM)
    if (
        not np.isfinite(strength_min)
        or not np.isfinite(strength_max)
        or not 0.0 < strength_min < strength_max
    ):
        raise ValueError(
            "ionic strengths must be finite and satisfy 0 < min < max"
        )
    z_values = np.asarray(
        [point.root.latent_coordinate for point in branch.points],
        dtype=float,
    )
    if not np.all(np.isfinite(z_values)):
        raise ValueError("branch latent coordinates must be finite")
    z_min = float(np.min(z_values))
    z_max = float(np.max(z_values))
    if not z_max > z_min:
        raise ValueError("branch latent coordinates must not be constant")

    log_min = float(np.log(strength_min))
    log_max = float(np.log(strength_max))
    susceptibility = (z_max - z_min) / (log_max - log_min)
    intercept = z_min - susceptibility * log_min

    points = []
    for branch_point in branch.points:
        required = float(branch_point.root.latent_coordinate)
        ionic_strength = float(np.exp((required - intercept) / susceptibility))
        reconstructed = intercept + susceptibility * np.log(ionic_strength)
        points.append(
            Chapter5SaltLogReservoirMapPoint(
                d_rho=branch_point.d_rho,
                required_latent_coordinate=required,
                ionic_strength_mM=ionic_strength,
                reconstructed_latent_coordinate=reconstructed,
                reconstruction_error=abs(reconstructed - required),
            )
        )

    return Chapter5SaltLogReservoirMap(
        points=tuple(points),
        ionic_strength_min_mM=strength_min,
        ionic_strength_max_mM=strength_max,
        ionic_strength_span_ratio=strength_max / strength_min,
        effective_latent_min=z_min,
        effective_latent_max=z_max,
        log_ionic_strength_intercept=float(intercept),
        log_ionic_strength_susceptibility=float(susceptibility),
        max_reconstruction_error=float(
            max(point.reconstruction_error for point in points)
        ),
    )


def fit_chapter5_debye_length_reservoir_map_from_cloud_branch(
    branch: Chapter5OneLatentReservoirCloudPointBranch,
    ionic_strength_min_mM: float = 1.0,
    ionic_strength_max_mM: float = 100.0,
    debye_prefactor_nm_sqrt_M: float = 0.304,
) -> Chapter5DebyeLengthReservoirMap:
    """Fit the log Debye-length response needed to reproduce required z values."""

    prefactor = float(debye_prefactor_nm_sqrt_M)
    if not np.isfinite(prefactor) or prefactor <= 0.0:
        raise ValueError("debye_prefactor_nm_sqrt_M must be finite and positive")
    salt = fit_chapter5_salt_log_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=ionic_strength_min_mM,
        ionic_strength_max_mM=ionic_strength_max_mM,
    )

    def debye_length_nm(ionic_strength_mM: float) -> float:
        ionic_strength_molar = float(ionic_strength_mM) / 1000.0
        return float(prefactor / np.sqrt(ionic_strength_molar))

    length_values = np.asarray(
        [debye_length_nm(point.ionic_strength_mM) for point in salt.points],
        dtype=float,
    )
    z_values = np.asarray(
        [point.required_latent_coordinate for point in salt.points],
        dtype=float,
    )
    log_lengths = np.log(length_values)
    slope, intercept = np.polyfit(log_lengths, z_values, deg=1)

    points = []
    for salt_point, debye_length in zip(salt.points, length_values):
        reconstructed = float(intercept + slope * np.log(debye_length))
        points.append(
            Chapter5DebyeLengthReservoirMapPoint(
                d_rho=salt_point.d_rho,
                required_latent_coordinate=salt_point.required_latent_coordinate,
                ionic_strength_mM=salt_point.ionic_strength_mM,
                debye_length_nm=float(debye_length),
                reconstructed_latent_coordinate=reconstructed,
                reconstruction_error=abs(
                    reconstructed - salt_point.required_latent_coordinate
                ),
            )
        )

    endpoint_lengths = (
        debye_length_nm(salt.ionic_strength_min_mM),
        debye_length_nm(salt.ionic_strength_max_mM),
    )
    return Chapter5DebyeLengthReservoirMap(
        points=tuple(points),
        ionic_strength_min_mM=salt.ionic_strength_min_mM,
        ionic_strength_max_mM=salt.ionic_strength_max_mM,
        debye_length_min_nm=float(min(endpoint_lengths)),
        debye_length_max_nm=float(max(endpoint_lengths)),
        debye_prefactor_nm_sqrt_M=prefactor,
        effective_latent_min=salt.effective_latent_min,
        effective_latent_max=salt.effective_latent_max,
        log_debye_length_intercept=float(intercept),
        log_debye_length_susceptibility=float(slope),
        max_reconstruction_error=float(
            max(point.reconstruction_error for point in points)
        ),
    )


def fit_chapter5_screened_exponential_reservoir_map_from_cloud_branch(
    branch: Chapter5OneLatentReservoirCloudPointBranch,
    ionic_strength_min_mM: float = 1.0,
    ionic_strength_max_mM: float = 100.0,
    debye_prefactor_nm_sqrt_M: float = 0.304,
    decay_length_min_nm: float = 0.05,
    decay_length_max_nm: float = 20.0,
    grid_points: int = 4000,
) -> Chapter5ScreenedExponentialReservoirMap:
    """Fit z = offset + amplitude exp(-a/lambda_D) to the cloud branch."""

    decay_min = float(decay_length_min_nm)
    decay_max = float(decay_length_max_nm)
    if (
        not np.isfinite(decay_min)
        or not np.isfinite(decay_max)
        or not 0.0 < decay_min < decay_max
    ):
        raise ValueError("decay lengths must be finite and satisfy 0 < min < max")
    if int(grid_points) < 3:
        raise ValueError("grid_points must be at least 3")
    debye = fit_chapter5_debye_length_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=ionic_strength_min_mM,
        ionic_strength_max_mM=ionic_strength_max_mM,
        debye_prefactor_nm_sqrt_M=debye_prefactor_nm_sqrt_M,
    )
    lengths = np.asarray([point.debye_length_nm for point in debye.points], dtype=float)
    targets = np.asarray(
        [point.required_latent_coordinate for point in debye.points],
        dtype=float,
    )

    best = None
    for decay_length in np.linspace(decay_min, decay_max, int(grid_points)):
        basis = np.exp(-decay_length / lengths)
        design = np.column_stack([np.ones_like(basis), basis])
        offset, amplitude = np.linalg.lstsq(design, targets, rcond=None)[0]
        reconstructed = design @ np.array([offset, amplitude])
        errors = reconstructed - targets
        max_error = float(np.max(np.abs(errors)))
        rmse_error = float(np.sqrt(np.mean(errors**2)))
        candidate = (
            max_error,
            rmse_error,
            float(decay_length),
            float(offset),
            float(amplitude),
            basis,
            reconstructed,
        )
        if best is None or candidate[:2] < best[:2]:
            best = candidate

    assert best is not None
    max_error, rmse_error, decay_length, offset, amplitude, basis, reconstructed = best
    points = []
    for debye_point, basis_value, reconstructed_value in zip(
        debye.points,
        basis,
        reconstructed,
    ):
        points.append(
            Chapter5ScreenedExponentialReservoirMapPoint(
                d_rho=debye_point.d_rho,
                required_latent_coordinate=debye_point.required_latent_coordinate,
                ionic_strength_mM=debye_point.ionic_strength_mM,
                debye_length_nm=debye_point.debye_length_nm,
                screened_basis=float(basis_value),
                reconstructed_latent_coordinate=float(reconstructed_value),
                reconstruction_error=abs(
                    float(reconstructed_value)
                    - debye_point.required_latent_coordinate
                ),
            )
        )

    return Chapter5ScreenedExponentialReservoirMap(
        points=tuple(points),
        ionic_strength_min_mM=debye.ionic_strength_min_mM,
        ionic_strength_max_mM=debye.ionic_strength_max_mM,
        screening_decay_length_nm=decay_length,
        offset=offset,
        amplitude=amplitude,
        max_reconstruction_error=max_error,
        rmse_reconstruction_error=rmse_error,
    )


def fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch(
    branch: Chapter5OneLatentReservoirCloudPointBranch,
    ionic_strength_min_mM: float = 1.0,
    ionic_strength_max_mM: float = 100.0,
    debye_prefactor_nm_sqrt_M: float = 0.304,
    decay_length_min_nm: float = 0.05,
    decay_length_max_nm: float = 20.0,
    grid_points: int = 220,
) -> Chapter5TwoScaleScreenedReservoirMap:
    """Fit z = c0 + c1 exp(-a1/lambda_D) + c2 exp(-a2/lambda_D)."""

    decay_min = float(decay_length_min_nm)
    decay_max = float(decay_length_max_nm)
    if (
        not np.isfinite(decay_min)
        or not np.isfinite(decay_max)
        or not 0.0 < decay_min < decay_max
    ):
        raise ValueError("decay lengths must be finite and satisfy 0 < min < max")
    grid_count = int(grid_points)
    if grid_count < 3:
        raise ValueError("grid_points must be at least 3")
    debye = fit_chapter5_debye_length_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=ionic_strength_min_mM,
        ionic_strength_max_mM=ionic_strength_max_mM,
        debye_prefactor_nm_sqrt_M=debye_prefactor_nm_sqrt_M,
    )
    lengths = np.asarray([point.debye_length_nm for point in debye.points], dtype=float)
    targets = np.asarray(
        [point.required_latent_coordinate for point in debye.points],
        dtype=float,
    )

    best = None
    decay_values = np.geomspace(decay_min, decay_max, grid_count)
    for short_index, short_decay in enumerate(decay_values[:-1]):
        short_basis = np.exp(-short_decay / lengths)
        for long_decay in decay_values[short_index + 1 :]:
            long_basis = np.exp(-long_decay / lengths)
            design = np.column_stack([np.ones_like(lengths), short_basis, long_basis])
            offset, short_amplitude, long_amplitude = np.linalg.lstsq(
                design,
                targets,
                rcond=None,
            )[0]
            reconstructed = design @ np.array(
                [offset, short_amplitude, long_amplitude]
            )
            errors = reconstructed - targets
            max_error = float(np.max(np.abs(errors)))
            rmse_error = float(np.sqrt(np.mean(errors**2)))
            candidate = (
                max_error,
                rmse_error,
                float(short_decay),
                float(long_decay),
                float(offset),
                float(short_amplitude),
                float(long_amplitude),
                short_basis,
                long_basis,
                reconstructed,
            )
            if best is None or candidate[:2] < best[:2]:
                best = candidate

    assert best is not None
    (
        max_error,
        rmse_error,
        short_decay,
        long_decay,
        offset,
        short_amplitude,
        long_amplitude,
        short_basis,
        long_basis,
        reconstructed,
    ) = best
    points = []
    for debye_point, short_value, long_value, reconstructed_value in zip(
        debye.points,
        short_basis,
        long_basis,
        reconstructed,
    ):
        points.append(
            Chapter5TwoScaleScreenedReservoirMapPoint(
                d_rho=debye_point.d_rho,
                required_latent_coordinate=debye_point.required_latent_coordinate,
                ionic_strength_mM=debye_point.ionic_strength_mM,
                debye_length_nm=debye_point.debye_length_nm,
                short_screened_basis=float(short_value),
                long_screened_basis=float(long_value),
                reconstructed_latent_coordinate=float(reconstructed_value),
                reconstruction_error=abs(
                    float(reconstructed_value)
                    - debye_point.required_latent_coordinate
                ),
            )
        )

    return Chapter5TwoScaleScreenedReservoirMap(
        points=tuple(points),
        ionic_strength_min_mM=debye.ionic_strength_min_mM,
        ionic_strength_max_mM=debye.ionic_strength_max_mM,
        short_decay_length_nm=short_decay,
        long_decay_length_nm=long_decay,
        offset=offset,
        short_amplitude=short_amplitude,
        long_amplitude=long_amplitude,
        max_reconstruction_error=max_error,
        rmse_reconstruction_error=rmse_error,
    )


def diagnose_chapter5_two_scale_screened_cloud_point_replay(
    comparison: Chapter5BranchFreeEnergyComparison,
    branch: Chapter5OneLatentReservoirCloudPointBranch,
    two_scale_map: Chapter5TwoScaleScreenedReservoirMap,
) -> Chapter5TwoScaleScreenedCloudPointReplay:
    """Replay cloud-point residuals using the two-scale screened z prediction."""

    if len(comparison.entries) != len(branch.points):
        raise ValueError("comparison and branch must contain the same number of points")
    if len(branch.points) != len(two_scale_map.points):
        raise ValueError("branch and two_scale_map must contain the same number of points")
    if len(branch.coupling.points) < 2:
        raise ValueError("branch coupling must contain at least two points")
    controls = np.asarray(
        [point.effective_stacking_energy_shift for point in branch.coupling.points],
        dtype=float,
    )
    if not np.all(np.isfinite(controls)):
        raise ValueError("branch coupling controls must be finite")
    control_min = float(np.min(controls))
    control_span = float(np.max(controls) - control_min)
    if control_span <= 0.0:
        raise ValueError("branch coupling controls must not be constant")

    points = []
    for entry, branch_point, map_point in zip(
        comparison.entries,
        branch.points,
        two_scale_map.points,
    ):
        if not (
            np.isclose(entry.d_rho, branch_point.d_rho)
            and np.isclose(entry.d_rho, map_point.d_rho)
        ):
            raise ValueError("comparison, branch, and map points must align")
        root = branch_point.root
        predicted_latent = float(map_point.reconstructed_latent_coordinate)
        stacking_shift = control_min + predicted_latent * control_span
        molecular_coefficient = branch.beta * stacking_shift
        osmotic_offset = branch.coupling.intercept + branch.coupling.slope * stacking_shift
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=root.isotropic_cloud_aggregate_density,
            nematic_aggregate_density=root.nematic_shadow_aggregate_density,
            nematic_fraction=0.0,
            total_molecule_density=root.cloud_total_molecule_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=molecular_coefficient,
            nematic_molecular_excess_quadratic_coefficient=(
                branch.nematic_molecular_excess_quadratic_coefficient
            ),
            nematic_osmotic_offset_free_energy_density=osmotic_offset,
        )
        latent_error = abs(predicted_latent - root.latent_coordinate)
        residual_increase = max(0.0, residual.max_abs_residual - root.max_abs_residual)
        points.append(
            Chapter5TwoScaleScreenedCloudPointReplayPoint(
                d_rho=entry.d_rho,
                target_latent_coordinate=root.latent_coordinate,
                predicted_latent_coordinate=predicted_latent,
                latent_coordinate_error=latent_error,
                predicted_nematic_molecular_excess_coefficient=molecular_coefficient,
                predicted_nematic_osmotic_offset_free_energy_density=osmotic_offset,
                residual=residual,
                cloud_root_max_abs_residual=root.max_abs_residual,
                predicted_root_residual_increase=residual_increase,
            )
        )

    return Chapter5TwoScaleScreenedCloudPointReplay(
        points=tuple(points),
        max_latent_coordinate_error=float(
            max(point.latent_coordinate_error for point in points)
        ),
        max_abs_residual=float(max(point.residual.max_abs_residual for point in points)),
        max_predicted_root_residual_increase=float(
            max(point.predicted_root_residual_increase for point in points)
        ),
    )


def diagnose_chapter5_two_scale_screened_free_energy_response(
    comparison: Chapter5BranchFreeEnergyComparison,
    branch: Chapter5OneLatentReservoirCloudPointBranch,
    two_scale_map: Chapter5TwoScaleScreenedReservoirMap,
) -> Chapter5TwoScaleScreenedFreeEnergyResponse:
    """Replay cloud points by fitting k_N and omega_N to the screened bases."""

    if len(comparison.entries) != len(branch.points):
        raise ValueError("comparison and branch must contain the same number of points")
    if len(branch.points) != len(two_scale_map.points):
        raise ValueError("branch and two_scale_map must contain the same number of points")

    design = np.asarray(
        [
            [1.0, point.short_screened_basis, point.long_screened_basis]
            for point in two_scale_map.points
        ],
        dtype=float,
    )
    if design.shape[0] < design.shape[1]:
        raise ValueError("at least three cloud points are required")
    molecular_targets = np.asarray(
        [
            point.root.nematic_molecular_excess_coefficient
            for point in branch.points
        ],
        dtype=float,
    )
    osmotic_targets = np.asarray(
        [
            point.root.nematic_osmotic_offset_free_energy_density
            for point in branch.points
        ],
        dtype=float,
    )
    if not (
        np.all(np.isfinite(design))
        and np.all(np.isfinite(molecular_targets))
        and np.all(np.isfinite(osmotic_targets))
    ):
        raise ValueError("screened response design and targets must be finite")

    molecular_coefficients = np.linalg.lstsq(design, molecular_targets, rcond=None)[0]
    osmotic_coefficients = np.linalg.lstsq(design, osmotic_targets, rcond=None)[0]
    predicted_molecular = design @ molecular_coefficients
    predicted_osmotic = design @ osmotic_coefficients

    points = []
    for (
        entry,
        branch_point,
        map_point,
        target_molecular,
        fit_molecular,
        target_osmotic,
        fit_osmotic,
    ) in zip(
        comparison.entries,
        branch.points,
        two_scale_map.points,
        molecular_targets,
        predicted_molecular,
        osmotic_targets,
        predicted_osmotic,
    ):
        if not (
            np.isclose(entry.d_rho, branch_point.d_rho)
            and np.isclose(entry.d_rho, map_point.d_rho)
        ):
            raise ValueError("comparison, branch, and map points must align")
        root = branch_point.root
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=root.isotropic_cloud_aggregate_density,
            nematic_aggregate_density=root.nematic_shadow_aggregate_density,
            nematic_fraction=0.0,
            total_molecule_density=root.cloud_total_molecule_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=float(fit_molecular),
            nematic_molecular_excess_quadratic_coefficient=(
                branch.nematic_molecular_excess_quadratic_coefficient
            ),
            nematic_osmotic_offset_free_energy_density=float(fit_osmotic),
        )
        residual_increase = max(0.0, residual.max_abs_residual - root.max_abs_residual)
        points.append(
            Chapter5TwoScaleScreenedFreeEnergyResponsePoint(
                d_rho=entry.d_rho,
                target_nematic_molecular_excess_coefficient=float(target_molecular),
                predicted_nematic_molecular_excess_coefficient=float(fit_molecular),
                molecular_excess_error=abs(
                    float(fit_molecular) - float(target_molecular)
                ),
                target_nematic_osmotic_offset_free_energy_density=float(
                    target_osmotic
                ),
                predicted_nematic_osmotic_offset_free_energy_density=float(
                    fit_osmotic
                ),
                osmotic_offset_error=abs(float(fit_osmotic) - float(target_osmotic)),
                ionic_strength_mM=map_point.ionic_strength_mM,
                debye_length_nm=map_point.debye_length_nm,
                short_screened_basis=map_point.short_screened_basis,
                long_screened_basis=map_point.long_screened_basis,
                residual=residual,
                cloud_root_max_abs_residual=root.max_abs_residual,
                predicted_root_residual_increase=residual_increase,
            )
        )

    return Chapter5TwoScaleScreenedFreeEnergyResponse(
        points=tuple(points),
        short_decay_length_nm=two_scale_map.short_decay_length_nm,
        long_decay_length_nm=two_scale_map.long_decay_length_nm,
        molecular_coefficients=tuple(float(value) for value in molecular_coefficients),
        osmotic_coefficients=tuple(float(value) for value in osmotic_coefficients),
        max_molecular_excess_error=float(
            max(point.molecular_excess_error for point in points)
        ),
        max_osmotic_offset_error=float(
            max(point.osmotic_offset_error for point in points)
        ),
        max_abs_residual=float(max(point.residual.max_abs_residual for point in points)),
        max_predicted_root_residual_increase=float(
            max(point.predicted_root_residual_increase for point in points)
        ),
    )


def calibrate_chapter5_screened_free_energy_model(
    response: Chapter5TwoScaleScreenedFreeEnergyResponse,
) -> Chapter5ScreenedFreeEnergyModel:
    """Turn the fitted response into an explicit free-energy model object."""

    if len(response.molecular_coefficients) != 3:
        raise ValueError("molecular_coefficients must have length three")
    if len(response.osmotic_coefficients) != 3:
        raise ValueError("osmotic_coefficients must have length three")
    molecular = tuple(float(value) for value in response.molecular_coefficients)
    osmotic = tuple(float(value) for value in response.osmotic_coefficients)
    if not (
        np.all(np.isfinite(molecular))
        and np.all(np.isfinite(osmotic))
        and np.isfinite(response.short_decay_length_nm)
        and np.isfinite(response.long_decay_length_nm)
        and 0.0 < response.short_decay_length_nm < response.long_decay_length_nm
    ):
        raise ValueError("response coefficients and decay lengths must be finite")

    return Chapter5ScreenedFreeEnergyModel(
        short_decay_length_nm=float(response.short_decay_length_nm),
        long_decay_length_nm=float(response.long_decay_length_nm),
        molecular_baseline=molecular[0],
        molecular_short_amplitude=molecular[1],
        molecular_long_amplitude=molecular[2],
        osmotic_baseline=osmotic[0],
        osmotic_short_amplitude=osmotic[1],
        osmotic_long_amplitude=osmotic[2],
    )


def predict_chapter5_screened_free_energy(
    model: Chapter5ScreenedFreeEnergyModel,
    debye_length_nm: float,
) -> Chapter5ScreenedFreeEnergyPrediction:
    """Evaluate the two-channel free-energy model at one Debye length."""

    debye_length = float(debye_length_nm)
    if not np.isfinite(debye_length) or debye_length <= 0.0:
        raise ValueError("debye_length_nm must be finite and positive")
    short_decay = float(model.short_decay_length_nm)
    long_decay = float(model.long_decay_length_nm)
    if (
        not np.isfinite(short_decay)
        or not np.isfinite(long_decay)
        or not 0.0 < short_decay < long_decay
    ):
        raise ValueError("model decay lengths must satisfy 0 < short < long")
    coefficients = (
        model.molecular_baseline,
        model.molecular_short_amplitude,
        model.molecular_long_amplitude,
        model.osmotic_baseline,
        model.osmotic_short_amplitude,
        model.osmotic_long_amplitude,
    )
    if not all(np.isfinite(float(value)) for value in coefficients):
        raise ValueError("model coefficients must be finite")

    short_basis = float(np.exp(-short_decay / debye_length))
    long_basis = float(np.exp(-long_decay / debye_length))
    molecular = (
        float(model.molecular_baseline)
        + float(model.molecular_short_amplitude) * short_basis
        + float(model.molecular_long_amplitude) * long_basis
    )
    osmotic = (
        float(model.osmotic_baseline)
        + float(model.osmotic_short_amplitude) * short_basis
        + float(model.osmotic_long_amplitude) * long_basis
    )
    return Chapter5ScreenedFreeEnergyPrediction(
        debye_length_nm=debye_length,
        short_screened_basis=short_basis,
        long_screened_basis=long_basis,
        nematic_molecular_excess_coefficient=float(molecular),
        nematic_osmotic_offset_free_energy_density=float(osmotic),
    )


def solve_chapter5_screened_free_energy_cloud_point_root(
    isotropic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    nematic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    model: Chapter5ScreenedFreeEnergyModel,
    debye_length_nm: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    max_iterations: int = 32,
    tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
) -> Chapter5ScreenedFreeEnergyCloudPointRoot:
    """Solve the overdetermined cloud root with screened-predicted k_N, omega_N."""

    quadratic_coefficient = float(nematic_molecular_excess_quadratic_coefficient)
    if not np.isfinite(quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")
    rho_i0 = float(initial_isotropic_aggregate_density)
    rho_n0 = float(initial_nematic_aggregate_density)
    if not np.isfinite(rho_i0) or rho_i0 <= 0.0:
        raise ValueError("initial_isotropic_aggregate_density must be finite and positive")
    if not np.isfinite(rho_n0) or rho_n0 <= 0.0:
        raise ValueError("initial_nematic_aggregate_density must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")

    prediction = predict_chapter5_screened_free_energy(model, debye_length_nm)

    def evaluate(values: np.ndarray) -> Tuple[Chapter5LowOrderDensityFractionResidual, np.ndarray]:
        rho_i = float(np.exp(values[0]))
        rho_n = float(np.exp(values[1]))
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=isotropic,
            nematic=nematic,
            isotropic_aggregate_density=rho_i,
            nematic_aggregate_density=rho_n,
            nematic_fraction=0.0,
            total_molecule_density=rho_i * isotropic.mean_length,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=(
                prediction.nematic_molecular_excess_coefficient
            ),
            nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
            nematic_osmotic_offset_free_energy_density=(
                prediction.nematic_osmotic_offset_free_energy_density
            ),
        )
        vector = np.array(
            [
                residual.pressure_residual,
                residual.chemical_potential_constant_residual,
                residual.chemical_potential_linear_residual,
            ],
            dtype=float,
        )
        return residual, vector

    def vector(values: np.ndarray) -> np.ndarray:
        return evaluate(values)[1]

    x = np.array([np.log(rho_i0), np.log(rho_n0)], dtype=float)
    residual_norm_history = []
    step_norm_history = []
    converged = False
    for _ in range(max_iterations):
        _residual, root_vector = evaluate(x)
        residual_norm = float(np.max(np.abs(root_vector)))
        residual_norm_history.append(residual_norm)
        if residual_norm < tol:
            converged = True
            break

        jacobian = np.empty((len(root_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            jacobian[:, column] = (vector(perturbed) - root_vector) / step

        delta = np.linalg.lstsq(jacobian, -root_vector, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                _candidate_residual, candidate_vector = evaluate(candidate)
                candidate_norm = float(np.max(np.abs(candidate_vector)))
                if candidate_norm < residual_norm:
                    x = candidate
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    final_residual, final_vector = evaluate(x)
    rho_i = float(np.exp(x[0]))
    rho_n = float(np.exp(x[1]))
    return Chapter5ScreenedFreeEnergyCloudPointRoot(
        isotropic_cloud_aggregate_density=rho_i,
        nematic_shadow_aggregate_density=rho_n,
        cloud_total_molecule_density=rho_i * isotropic.mean_length,
        prediction=prediction,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        isotropic_cloud_mean_length=isotropic.mean_length,
        nematic_shadow_mean_length=nematic.mean_length,
        fractionation_ratio=nematic.mean_length / isotropic.mean_length,
        residual=final_residual,
        residual_vector=final_vector,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
    )


def solve_chapter5_screened_free_energy_cloud_point_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    model: Chapter5ScreenedFreeEnergyModel,
    two_scale_map: Chapter5TwoScaleScreenedReservoirMap,
    nematic_molecular_excess_quadratic_coefficient: float,
    initial_isotropic_aggregate_density: float,
    initial_nematic_aggregate_density: float,
    max_iterations: int = 32,
    tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
) -> Chapter5ScreenedFreeEnergyCloudPointBranch:
    """Continue screened-model-predicted cloud roots along a branch."""

    if len(comparison.entries) != len(two_scale_map.points):
        raise ValueError("comparison and two_scale_map must contain the same number of points")
    rho_i = float(initial_isotropic_aggregate_density)
    rho_n = float(initial_nematic_aggregate_density)
    points = []
    for entry, map_point in zip(comparison.entries, two_scale_map.points):
        if not np.isclose(entry.d_rho, map_point.d_rho):
            raise ValueError("comparison and two_scale_map points must align")
        root = solve_chapter5_screened_free_energy_cloud_point_root(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            model=model,
            debye_length_nm=map_point.debye_length_nm,
            nematic_molecular_excess_quadratic_coefficient=(
                nematic_molecular_excess_quadratic_coefficient
            ),
            initial_isotropic_aggregate_density=rho_i,
            initial_nematic_aggregate_density=rho_n,
            max_iterations=max_iterations,
            tolerance=tolerance,
            jacobian_step=jacobian_step,
        )
        points.append(
            Chapter5ScreenedFreeEnergyCloudPointBranchPoint(
                d_rho=entry.d_rho,
                ionic_strength_mM=map_point.ionic_strength_mM,
                root=root,
            )
        )
        rho_i = root.isotropic_cloud_aggregate_density
        rho_n = root.nematic_shadow_aggregate_density

    return Chapter5ScreenedFreeEnergyCloudPointBranch(
        points=tuple(points),
        model=model,
        nematic_molecular_excess_quadratic_coefficient=float(
            nematic_molecular_excess_quadratic_coefficient
        ),
        max_abs_residual=float(max(point.root.residual.max_abs_residual for point in points)),
        converged=all(point.root.converged for point in points),
    )


def diagnose_chapter5_screened_free_energy_mechanism_ledger(
    model: Chapter5ScreenedFreeEnergyModel,
    ionic_strength_min_mM: float = 1.0,
    ionic_strength_max_mM: float = 100.0,
    debye_prefactor_nm_sqrt_M: float = 0.304,
) -> Chapter5ScreenedFreeEnergyMechanismLedger:
    """Report the physical sign targets implied by a screened free-energy model."""

    min_strength = float(ionic_strength_min_mM)
    max_strength = float(ionic_strength_max_mM)
    prefactor = float(debye_prefactor_nm_sqrt_M)
    if (
        not np.isfinite(min_strength)
        or not np.isfinite(max_strength)
        or not 0.0 < min_strength < max_strength
    ):
        raise ValueError("ionic strengths must satisfy 0 < min < max")
    if not np.isfinite(prefactor) or prefactor <= 0.0:
        raise ValueError("debye_prefactor_nm_sqrt_M must be finite and positive")

    low_salt_debye = prefactor / np.sqrt(min_strength / 1000.0)
    high_salt_debye = prefactor / np.sqrt(max_strength / 1000.0)
    low_salt = predict_chapter5_screened_free_energy(model, low_salt_debye)
    high_salt = predict_chapter5_screened_free_energy(model, high_salt_debye)
    molecular_delta = (
        high_salt.nematic_molecular_excess_coefficient
        - low_salt.nematic_molecular_excess_coefficient
    )
    osmotic_delta = (
        high_salt.nematic_osmotic_offset_free_energy_density
        - low_salt.nematic_osmotic_offset_free_energy_density
    )
    molecular_short_ok = model.molecular_short_amplitude < 0.0
    molecular_long_ok = model.molecular_long_amplitude < 0.0
    osmotic_short_ok = model.osmotic_short_amplitude > 0.0
    osmotic_long_ok = model.osmotic_long_amplitude > 0.0
    return Chapter5ScreenedFreeEnergyMechanismLedger(
        model=model,
        ionic_strength_min_mM=min_strength,
        ionic_strength_max_mM=max_strength,
        low_salt_prediction=low_salt,
        high_salt_prediction=high_salt,
        molecular_short_sign_consistent=bool(molecular_short_ok),
        molecular_long_sign_consistent=bool(molecular_long_ok),
        osmotic_short_sign_consistent=bool(osmotic_short_ok),
        osmotic_long_sign_consistent=bool(osmotic_long_ok),
        all_channel_signs_consistent=bool(
            molecular_short_ok
            and molecular_long_ok
            and osmotic_short_ok
            and osmotic_long_ok
        ),
        salt_increases_molecular_excess_coefficient=bool(molecular_delta > 0.0),
        salt_decreases_osmotic_offset=bool(osmotic_delta < 0.0),
        molecular_excess_salt_delta=float(molecular_delta),
        osmotic_offset_salt_delta=float(osmotic_delta),
        short_channel_assignment="stacking_or_effective_diameter_response",
        long_channel_assignment="counterion_solvent_or_crowding_osmotic_response",
    )


def diagnose_chapter5_screened_free_energy_mechanism_candidate(
    candidate_name: str,
    target_ledger: Chapter5ScreenedFreeEnergyMechanismLedger,
    candidate_model: Chapter5ScreenedFreeEnergyModel,
    debye_prefactor_nm_sqrt_M: float = 0.304,
) -> Chapter5ScreenedFreeEnergyMechanismCandidate:
    """Compare one candidate mechanism against the screened free-energy ledger."""

    name = str(candidate_name)
    if name == "":
        raise ValueError("candidate_name must be nonempty")
    candidate_ledger = diagnose_chapter5_screened_free_energy_mechanism_ledger(
        candidate_model,
        ionic_strength_min_mM=target_ledger.ionic_strength_min_mM,
        ionic_strength_max_mM=target_ledger.ionic_strength_max_mM,
        debye_prefactor_nm_sqrt_M=debye_prefactor_nm_sqrt_M,
    )
    molecular_short_matches = (
        candidate_model.molecular_short_amplitude < 0.0
        if target_ledger.molecular_short_sign_consistent
        else candidate_model.molecular_short_amplitude >= 0.0
    )
    molecular_long_matches = (
        candidate_model.molecular_long_amplitude < 0.0
        if target_ledger.molecular_long_sign_consistent
        else candidate_model.molecular_long_amplitude >= 0.0
    )
    osmotic_short_matches = (
        candidate_model.osmotic_short_amplitude > 0.0
        if target_ledger.osmotic_short_sign_consistent
        else candidate_model.osmotic_short_amplitude <= 0.0
    )
    osmotic_long_matches = (
        candidate_model.osmotic_long_amplitude > 0.0
        if target_ledger.osmotic_long_sign_consistent
        else candidate_model.osmotic_long_amplitude <= 0.0
    )
    target_amplitudes = np.asarray(
        [
            target_ledger.model.molecular_short_amplitude,
            target_ledger.model.molecular_long_amplitude,
            target_ledger.model.osmotic_short_amplitude,
            target_ledger.model.osmotic_long_amplitude,
        ],
        dtype=float,
    )
    candidate_amplitudes = np.asarray(
        [
            candidate_model.molecular_short_amplitude,
            candidate_model.molecular_long_amplitude,
            candidate_model.osmotic_short_amplitude,
            candidate_model.osmotic_long_amplitude,
        ],
        dtype=float,
    )
    denominator = np.maximum(np.abs(target_amplitudes), 1e-15)
    max_relative_error = float(
        np.max(np.abs(candidate_amplitudes - target_amplitudes) / denominator)
    )
    passes_signs = bool(
        molecular_short_matches
        and molecular_long_matches
        and osmotic_short_matches
        and osmotic_long_matches
    )
    passes_trends = bool(
        candidate_ledger.salt_increases_molecular_excess_coefficient
        == target_ledger.salt_increases_molecular_excess_coefficient
        and candidate_ledger.salt_decreases_osmotic_offset
        == target_ledger.salt_decreases_osmotic_offset
    )
    return Chapter5ScreenedFreeEnergyMechanismCandidate(
        candidate_name=name,
        candidate_model=candidate_model,
        candidate_ledger=candidate_ledger,
        molecular_short_sign_matches=bool(molecular_short_matches),
        molecular_long_sign_matches=bool(molecular_long_matches),
        osmotic_short_sign_matches=bool(osmotic_short_matches),
        osmotic_long_sign_matches=bool(osmotic_long_matches),
        passes_sign_ledger=passes_signs,
        passes_salt_trend_ledger=passes_trends,
        max_relative_amplitude_error=max_relative_error,
    )


def diagnose_chapter5_one_latent_cloud_point_modal_cutoff_refinement(
    reference_comparison: Chapter5BranchFreeEnergyComparison,
    candidate_comparison: Chapter5BranchFreeEnergyComparison,
    beta: float,
    base_stacking_energy: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    aggregate_density: float,
    nematic_fraction: float,
    candidate_max_degree: int = 8,
    reference_max_degree: int = 10,
    closure_tolerance: float = 1e-8,
    replay_tolerance: float = 6e-4,
    root_tolerance: float = 1e-10,
) -> Chapter5OneLatentCloudPointModalCutoffRefinement:
    """Compare interior one-latent cloud roots across two modal cutoffs."""

    if len(reference_comparison.entries) != len(candidate_comparison.entries):
        raise ValueError("comparisons must contain the same number of entries")
    if len(reference_comparison.entries) == 0:
        raise ValueError("comparisons must not be empty")
    for reference, candidate in zip(
        reference_comparison.entries,
        candidate_comparison.entries,
    ):
        if not np.isclose(reference.d_rho, candidate.d_rho):
            raise ValueError("comparison branch points must align")

    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=reference_comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=closure_tolerance,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=reference_comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
        tolerance=replay_tolerance,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    reference_branch = solve_chapter5_one_latent_reservoir_cloud_point_branch(
        comparison=reference_comparison,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.1,
        tolerance=root_tolerance,
    )
    candidate_branch = solve_chapter5_one_latent_reservoir_cloud_point_branch(
        comparison=candidate_comparison,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.1,
        tolerance=root_tolerance,
    )

    points = []
    for reference_point, candidate_point in zip(
        reference_branch.points,
        candidate_branch.points,
    ):
        reference_root = reference_point.root
        candidate_root = candidate_point.root
        if (
            reference_root.converged
            and candidate_root.converged
            and not reference_root.latent_boundary_hit
            and not candidate_root.latent_boundary_hit
        ):
            points.append(
                Chapter5OneLatentCloudPointModalCutoffRefinementPoint(
                    d_rho=reference_point.d_rho,
                    reference_root=reference_root,
                    candidate_root=candidate_root,
                    cloud_density_error=abs(
                        candidate_root.isotropic_cloud_aggregate_density
                        - reference_root.isotropic_cloud_aggregate_density
                    ),
                    shadow_density_error=abs(
                        candidate_root.nematic_shadow_aggregate_density
                        - reference_root.nematic_shadow_aggregate_density
                    ),
                    latent_coordinate_error=abs(
                        candidate_root.latent_coordinate
                        - reference_root.latent_coordinate
                    ),
                    fractionation_ratio_error=abs(
                        candidate_root.fractionation_ratio
                        - reference_root.fractionation_ratio
                    ),
                )
            )
    if not points:
        raise ValueError("no common interior converged cloud points")

    return Chapter5OneLatentCloudPointModalCutoffRefinement(
        points=tuple(points),
        reference_max_degree=int(reference_max_degree),
        candidate_max_degree=int(candidate_max_degree),
        max_cloud_density_error=float(
            max(point.cloud_density_error for point in points)
        ),
        max_shadow_density_error=float(
            max(point.shadow_density_error for point in points)
        ),
        max_latent_coordinate_error=float(
            max(point.latent_coordinate_error for point in points)
        ),
        max_fractionation_ratio_error=float(
            max(point.fractionation_ratio_error for point in points)
        ),
    )


def diagnose_chapter5_one_latent_cloud_point_grid_refinement(
    reference_comparison: Chapter5BranchFreeEnergyComparison,
    candidate_comparison: Chapter5BranchFreeEnergyComparison,
    beta: float,
    base_stacking_energy: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    aggregate_density: float,
    nematic_fraction: float,
    candidate_grid_points: int = 24,
    reference_grid_points: int = 32,
    closure_tolerance: float = 1e-8,
    replay_tolerance: float = 6e-4,
    root_tolerance: float = 1e-10,
) -> Chapter5OneLatentCloudPointGridRefinement:
    """Compare interior one-latent cloud roots across two angular grids."""

    if len(reference_comparison.entries) != len(candidate_comparison.entries):
        raise ValueError("comparisons must contain the same number of entries")
    if len(reference_comparison.entries) == 0:
        raise ValueError("comparisons must not be empty")
    for reference, candidate in zip(
        reference_comparison.entries,
        candidate_comparison.entries,
    ):
        if not np.isclose(reference.d_rho, candidate.d_rho):
            raise ValueError("comparison branch points must align")

    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=reference_comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=closure_tolerance,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=reference_comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
        tolerance=replay_tolerance,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    reference_branch = solve_chapter5_one_latent_reservoir_cloud_point_branch(
        comparison=reference_comparison,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.1,
        tolerance=root_tolerance,
    )
    candidate_branch = solve_chapter5_one_latent_reservoir_cloud_point_branch(
        comparison=candidate_comparison,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.1,
        tolerance=root_tolerance,
    )

    points = []
    for reference_point, candidate_point in zip(
        reference_branch.points,
        candidate_branch.points,
    ):
        reference_root = reference_point.root
        candidate_root = candidate_point.root
        if (
            reference_root.converged
            and candidate_root.converged
            and not reference_root.latent_boundary_hit
            and not candidate_root.latent_boundary_hit
        ):
            points.append(
                Chapter5OneLatentCloudPointGridRefinementPoint(
                    d_rho=reference_point.d_rho,
                    reference_root=reference_root,
                    candidate_root=candidate_root,
                    cloud_density_error=abs(
                        candidate_root.isotropic_cloud_aggregate_density
                        - reference_root.isotropic_cloud_aggregate_density
                    ),
                    shadow_density_error=abs(
                        candidate_root.nematic_shadow_aggregate_density
                        - reference_root.nematic_shadow_aggregate_density
                    ),
                    latent_coordinate_error=abs(
                        candidate_root.latent_coordinate
                        - reference_root.latent_coordinate
                    ),
                    fractionation_ratio_error=abs(
                        candidate_root.fractionation_ratio
                        - reference_root.fractionation_ratio
                    ),
                )
            )
    if not points:
        raise ValueError("no common interior converged cloud points")

    return Chapter5OneLatentCloudPointGridRefinement(
        points=tuple(points),
        reference_grid_points=int(reference_grid_points),
        candidate_grid_points=int(candidate_grid_points),
        max_cloud_density_error=float(
            max(point.cloud_density_error for point in points)
        ),
        max_shadow_density_error=float(
            max(point.shadow_density_error for point in points)
        ),
        max_latent_coordinate_error=float(
            max(point.latent_coordinate_error for point in points)
        ),
        max_fractionation_ratio_error=float(
            max(point.fractionation_ratio_error for point in points)
        ),
    )


def diagnose_chapter5_one_latent_cloud_point_length_refinement(
    reference_comparison: Chapter5BranchFreeEnergyComparison,
    candidate_comparison: Chapter5BranchFreeEnergyComparison,
    beta: float,
    base_stacking_energy: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    aggregate_density: float,
    nematic_fraction: float,
    candidate_lmax: int = 12,
    reference_lmax: int = 14,
    closure_tolerance: float = 1e-8,
    replay_tolerance: float = 6e-4,
    root_tolerance: float = 1e-10,
) -> Chapter5OneLatentCloudPointLengthRefinement:
    """Compare interior one-latent cloud roots across two length cutoffs."""

    if len(reference_comparison.entries) != len(candidate_comparison.entries):
        raise ValueError("comparisons must contain the same number of entries")
    if len(reference_comparison.entries) == 0:
        raise ValueError("comparisons must not be empty")
    for reference, candidate in zip(
        reference_comparison.entries,
        candidate_comparison.entries,
    ):
        if not np.isclose(reference.d_rho, candidate.d_rho):
            raise ValueError("comparison branch points must align")

    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=reference_comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=closure_tolerance,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=reference_comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
        tolerance=replay_tolerance,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    reference_branch = solve_chapter5_one_latent_reservoir_cloud_point_branch(
        comparison=reference_comparison,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.1,
        tolerance=root_tolerance,
    )
    candidate_branch = solve_chapter5_one_latent_reservoir_cloud_point_branch(
        comparison=candidate_comparison,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.1,
        tolerance=root_tolerance,
    )

    points = []
    for reference_point, candidate_point in zip(
        reference_branch.points,
        candidate_branch.points,
    ):
        reference_root = reference_point.root
        candidate_root = candidate_point.root
        if (
            reference_root.converged
            and candidate_root.converged
            and not reference_root.latent_boundary_hit
            and not candidate_root.latent_boundary_hit
        ):
            points.append(
                Chapter5OneLatentCloudPointLengthRefinementPoint(
                    d_rho=reference_point.d_rho,
                    reference_root=reference_root,
                    candidate_root=candidate_root,
                    cloud_density_error=abs(
                        candidate_root.isotropic_cloud_aggregate_density
                        - reference_root.isotropic_cloud_aggregate_density
                    ),
                    shadow_density_error=abs(
                        candidate_root.nematic_shadow_aggregate_density
                        - reference_root.nematic_shadow_aggregate_density
                    ),
                    latent_coordinate_error=abs(
                        candidate_root.latent_coordinate
                        - reference_root.latent_coordinate
                    ),
                    fractionation_ratio_error=abs(
                        candidate_root.fractionation_ratio
                        - reference_root.fractionation_ratio
                    ),
                )
            )
    if not points:
        raise ValueError("no common interior converged cloud points")

    return Chapter5OneLatentCloudPointLengthRefinement(
        points=tuple(points),
        reference_lmax=int(reference_lmax),
        candidate_lmax=int(candidate_lmax),
        max_cloud_density_error=float(
            max(point.cloud_density_error for point in points)
        ),
        max_shadow_density_error=float(
            max(point.shadow_density_error for point in points)
        ),
        max_latent_coordinate_error=float(
            max(point.latent_coordinate_error for point in points)
        ),
        max_fractionation_ratio_error=float(
            max(point.fractionation_ratio_error for point in points)
        ),
    )


def diagnose_chapter5_molecular_osmotic_closure_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    aggregate_density: float,
    nematic_fraction: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    tolerance: float = 1e-10,
) -> Chapter5MolecularOsmoticClosureBranch:
    """Compute required molecular/osmotic closure parameters along a branch."""

    if len(comparison.entries) == 0:
        raise ValueError("comparison must contain at least one branch entry")
    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")
    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("nematic_fraction must be finite and strictly between 0 and 1")
    quadratic_coefficient = float(nematic_molecular_excess_quadratic_coefficient)
    if not np.isfinite(quadratic_coefficient):
        raise ValueError("nematic_molecular_excess_quadratic_coefficient must be finite")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    points = []
    for entry in comparison.entries:
        total_molecule_density = density * (
            (1.0 - fraction) * entry.isotropic.mean_length
            + fraction * entry.nematic.mean_length
        )
        unshifted = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=density,
            nematic_aggregate_density=density,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            nematic_linear_shift=0.0,
        )
        target_shift = -float(unshifted.chemical_potential_linear_residual)
        nematic_molecule_density = density * entry.nematic.mean_length
        molecular_coefficient = (
            target_shift - quadratic_coefficient * nematic_molecule_density
        )
        osmotic_offset = 0.5 * quadratic_coefficient * nematic_molecule_density**2
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=density,
            nematic_aggregate_density=density,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=molecular_coefficient,
            nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
            nematic_osmotic_offset_free_energy_density=osmotic_offset,
        )
        closed = (
            abs(residual.pressure_residual) < tol
            and abs(residual.global_molecule_residual) < tol
            and abs(residual.chemical_potential_constant_residual) < tol
            and abs(residual.chemical_potential_linear_residual) < tol
            and residual.max_abs_residual < tol
        )
        points.append(
            Chapter5MolecularOsmoticClosureBranchPoint(
                d_rho=entry.d_rho,
                aggregate_density=density,
                nematic_fraction=fraction,
                total_molecule_density=total_molecule_density,
                target_linear_shift=target_shift,
                nematic_molecular_excess_coefficient=molecular_coefficient,
                nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
                nematic_osmotic_offset_free_energy_density=osmotic_offset,
                isotropic_mean_length=entry.isotropic.mean_length,
                nematic_mean_length=entry.nematic.mean_length,
                fractionation_ratio=entry.nematic.mean_length / entry.isotropic.mean_length,
                pressure_residual=residual.pressure_residual,
                global_molecule_residual=residual.global_molecule_residual,
                chemical_potential_constant_residual=(
                    residual.chemical_potential_constant_residual
                ),
                chemical_potential_linear_residual=(
                    residual.chemical_potential_linear_residual
                ),
                max_abs_residual=residual.max_abs_residual,
                closed=closed,
            )
        )

    return Chapter5MolecularOsmoticClosureBranch(
        points=tuple(points),
        aggregate_density=density,
        nematic_fraction=fraction,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        closed=all(point.closed for point in points),
    )


def _fit_chapter5_molecular_osmotic_trend(
    control_values: np.ndarray,
    response_values: np.ndarray,
    control_name: str,
    response_name: str,
) -> Chapter5MolecularOsmoticTrendFit:
    control_origin = float(np.mean(control_values))
    centered_control = control_values - control_origin
    basis = np.column_stack(
        [np.ones_like(centered_control), centered_control, centered_control**2]
    )
    intercept, slope, curvature = np.linalg.lstsq(
        basis,
        response_values,
        rcond=None,
    )[0]
    fitted_values = intercept + slope * centered_control + curvature * centered_control**2
    fit_residuals = response_values - fitted_values
    return Chapter5MolecularOsmoticTrendFit(
        control_name=control_name,
        response_name=response_name,
        control_origin=control_origin,
        intercept=float(intercept),
        slope=float(slope),
        curvature=float(curvature),
        fitted_values=fitted_values,
        fit_residuals=fit_residuals,
        max_fit_residual=float(np.max(np.abs(fit_residuals))),
    )


def fit_chapter5_molecular_osmotic_closure_trends(
    closure: Chapter5MolecularOsmoticClosureBranch,
    control_name: str = "fractionation_ratio",
) -> Chapter5MolecularOsmoticClosureTrendFits:
    """Fit linear targets for molecular/osmotic closure terms along a branch."""

    if len(closure.points) < 2:
        raise ValueError("closure must contain at least two points")
    allowed_controls = {
        "d_rho",
        "fractionation_ratio",
        "isotropic_mean_length",
        "nematic_mean_length",
        "total_molecule_density",
    }
    if control_name not in allowed_controls:
        raise ValueError(
            "control_name must be one of "
            + ", ".join(sorted(allowed_controls))
        )

    control_values = np.asarray(
        [getattr(point, control_name) for point in closure.points],
        dtype=float,
    )
    if not np.all(np.isfinite(control_values)):
        raise ValueError("control values must be finite")
    if np.allclose(control_values, control_values[0]):
        raise ValueError("control values must not all be equal")

    target_linear_shift = _fit_chapter5_molecular_osmotic_trend(
        control_values=control_values,
        response_values=np.asarray(
            [point.target_linear_shift for point in closure.points],
            dtype=float,
        ),
        control_name=control_name,
        response_name="target_linear_shift",
    )
    nematic_molecular_excess_coefficient = _fit_chapter5_molecular_osmotic_trend(
        control_values=control_values,
        response_values=np.asarray(
            [
                point.nematic_molecular_excess_coefficient
                for point in closure.points
            ],
            dtype=float,
        ),
        control_name=control_name,
        response_name="nematic_molecular_excess_coefficient",
    )
    nematic_osmotic_offset_free_energy_density = (
        _fit_chapter5_molecular_osmotic_trend(
            control_values=control_values,
            response_values=np.asarray(
                [
                    point.nematic_osmotic_offset_free_energy_density
                    for point in closure.points
                ],
                dtype=float,
            ),
            control_name=control_name,
            response_name="nematic_osmotic_offset_free_energy_density",
        )
    )
    max_fit_residual = max(
        target_linear_shift.max_fit_residual,
        nematic_molecular_excess_coefficient.max_fit_residual,
        nematic_osmotic_offset_free_energy_density.max_fit_residual,
    )
    return Chapter5MolecularOsmoticClosureTrendFits(
        control_name=control_name,
        target_linear_shift=target_linear_shift,
        nematic_molecular_excess_coefficient=(
            nematic_molecular_excess_coefficient
        ),
        nematic_osmotic_offset_free_energy_density=(
            nematic_osmotic_offset_free_energy_density
        ),
        max_fit_residual=float(max_fit_residual),
    )


def fit_chapter5_affine_reservoir_branch_trends(
    branch: Chapter5ParentBinodalAffineReservoirBranch,
    control_name: str = "fractionation_ratio",
) -> Chapter5AffineReservoirTrendFits:
    """Fit response functions for full-length affine reservoir targets."""

    if len(branch.points) < 2:
        raise ValueError("branch must contain at least two points")
    allowed_controls = {
        "d_rho",
        "fractionation_ratio",
    }
    if control_name not in allowed_controls:
        raise ValueError(
            "control_name must be one of "
            + ", ".join(sorted(allowed_controls))
        )

    control_values = np.asarray(
        [getattr(point, control_name) for point in branch.points],
        dtype=float,
    )
    if not np.all(np.isfinite(control_values)):
        raise ValueError("control values must be finite")
    if np.allclose(control_values, control_values[0]):
        raise ValueError("control values must not all be equal")

    nematic_aggregate_excess_coefficient = _fit_chapter5_molecular_osmotic_trend(
        control_values=control_values,
        response_values=np.asarray(
            [
                point.calibration.nematic_aggregate_excess_coefficient
                for point in branch.points
            ],
            dtype=float,
        ),
        control_name=control_name,
        response_name="nematic_aggregate_excess_coefficient",
    )
    nematic_molecular_excess_coefficient = _fit_chapter5_molecular_osmotic_trend(
        control_values=control_values,
        response_values=np.asarray(
            [
                point.calibration.nematic_molecular_excess_coefficient
                for point in branch.points
            ],
            dtype=float,
        ),
        control_name=control_name,
        response_name="nematic_molecular_excess_coefficient",
    )
    nematic_osmotic_offset_free_energy_density = (
        _fit_chapter5_molecular_osmotic_trend(
            control_values=control_values,
            response_values=np.asarray(
                [
                    point.calibration.nematic_osmotic_offset_free_energy_density
                    for point in branch.points
                ],
                dtype=float,
            ),
            control_name=control_name,
            response_name="nematic_osmotic_offset_free_energy_density",
        )
    )
    max_fit_residual = max(
        nematic_aggregate_excess_coefficient.max_fit_residual,
        nematic_molecular_excess_coefficient.max_fit_residual,
        nematic_osmotic_offset_free_energy_density.max_fit_residual,
    )
    return Chapter5AffineReservoirTrendFits(
        control_name=control_name,
        nematic_aggregate_excess_coefficient=(
            nematic_aggregate_excess_coefficient
        ),
        nematic_molecular_excess_coefficient=(
            nematic_molecular_excess_coefficient
        ),
        nematic_osmotic_offset_free_energy_density=(
            nematic_osmotic_offset_free_energy_density
        ),
        max_fit_residual=float(max_fit_residual),
    )


def _chapter5_closure_control_value(
    point: Chapter5MolecularOsmoticClosureBranchPoint,
    control_name: str,
) -> float:
    if not hasattr(point, control_name):
        raise ValueError(f"unsupported control_name: {control_name}")
    value = float(getattr(point, control_name))
    if not np.isfinite(value):
        raise ValueError("closure control values must be finite")
    return value


def _evaluate_chapter5_molecular_osmotic_trend(
    trend: Chapter5MolecularOsmoticTrendFit,
    control_value: float,
) -> float:
    centered = float(control_value) - trend.control_origin
    return float(trend.intercept + trend.slope * centered + trend.curvature * centered**2)


def _chapter5_affine_reservoir_control_value(
    d_rho: float,
    fractionation_ratio: float,
    control_name: str,
) -> float:
    if control_name == "d_rho":
        value = float(d_rho)
    elif control_name == "fractionation_ratio":
        value = float(fractionation_ratio)
    else:
        raise ValueError(f"unsupported control_name: {control_name}")
    if not np.isfinite(value):
        raise ValueError("affine reservoir control values must be finite")
    return value


def diagnose_chapter5_affine_reservoir_trend_replay_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    targets: Chapter5ParentBinodalAffineReservoirBranch,
    trends: Chapter5AffineReservoirTrendFits,
    tolerance: float = 1e-3,
) -> Chapter5AffineReservoirTrendReplayBranch:
    """Replay fitted affine-reservoir response functions through phase states."""

    if len(comparison.entries) != len(targets.points):
        raise ValueError("comparison and targets must contain the same number of points")
    if trends.control_name != trends.nematic_aggregate_excess_coefficient.control_name:
        raise ValueError("aggregate-excess trend control_name does not match trend bundle")
    if trends.control_name != trends.nematic_molecular_excess_coefficient.control_name:
        raise ValueError("molecular-excess trend control_name does not match trend bundle")
    if trends.control_name != trends.nematic_osmotic_offset_free_energy_density.control_name:
        raise ValueError("osmotic-offset trend control_name does not match trend bundle")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    points = []
    for entry, target in zip(comparison.entries, targets.points):
        if not np.isclose(entry.d_rho, target.d_rho):
            raise ValueError("comparison and target branch points must align")
        fractionation_ratio = entry.nematic.mean_length / entry.isotropic.mean_length
        control_value = _chapter5_affine_reservoir_control_value(
            d_rho=entry.d_rho,
            fractionation_ratio=fractionation_ratio,
            control_name=trends.control_name,
        )
        predicted_aggregate = _evaluate_chapter5_molecular_osmotic_trend(
            trends.nematic_aggregate_excess_coefficient,
            control_value,
        )
        predicted_molecular = _evaluate_chapter5_molecular_osmotic_trend(
            trends.nematic_molecular_excess_coefficient,
            control_value,
        )
        predicted_osmotic = _evaluate_chapter5_molecular_osmotic_trend(
            trends.nematic_osmotic_offset_free_energy_density,
            control_value,
        )
        isotropic = chapter5_coexistence_phase_state(
            entry.isotropic,
            aggregate_density=targets.isotropic_aggregate_density,
        )
        nematic = chapter5_coexistence_phase_state(
            entry.nematic,
            aggregate_density=targets.nematic_aggregate_density,
            aggregate_excess_coefficient=predicted_aggregate,
            molecular_excess_coefficient=predicted_molecular,
            osmotic_offset_free_energy_density=predicted_osmotic,
        )
        parent = (
            (1.0 - targets.nematic_fraction) * isotropic.aggregate_count_densities
            + targets.nematic_fraction * nematic.aggregate_count_densities
        )
        residual = evaluate_chapter5_parent_binodal_residual(
            parent_aggregate_densities=parent,
            isotropic=isotropic,
            nematic=nematic,
            nematic_fraction=targets.nematic_fraction,
        )
        target_calibration = target.calibration
        aggregate_error = abs(
            predicted_aggregate
            - target_calibration.nematic_aggregate_excess_coefficient
        )
        molecular_error = abs(
            predicted_molecular
            - target_calibration.nematic_molecular_excess_coefficient
        )
        osmotic_error = abs(
            predicted_osmotic
            - target_calibration.nematic_osmotic_offset_free_energy_density
        )
        points.append(
            Chapter5AffineReservoirTrendReplayPoint(
                d_rho=float(entry.d_rho),
                control_value=control_value,
                fractionation_ratio=float(fractionation_ratio),
                target_nematic_aggregate_excess_coefficient=(
                    target_calibration.nematic_aggregate_excess_coefficient
                ),
                predicted_nematic_aggregate_excess_coefficient=predicted_aggregate,
                aggregate_excess_error=float(aggregate_error),
                target_nematic_molecular_excess_coefficient=(
                    target_calibration.nematic_molecular_excess_coefficient
                ),
                predicted_nematic_molecular_excess_coefficient=predicted_molecular,
                molecular_excess_error=float(molecular_error),
                target_nematic_osmotic_offset_free_energy_density=(
                    target_calibration.nematic_osmotic_offset_free_energy_density
                ),
                predicted_nematic_osmotic_offset_free_energy_density=predicted_osmotic,
                osmotic_offset_error=float(osmotic_error),
                residual=residual,
                max_abs_residual=float(
                    max(
                        residual.max_chemical_potential_residual,
                        abs(residual.pressure_residual),
                        residual.max_lever_rule_residual,
                        residual.phase_fraction_residual,
                    )
                ),
            )
        )

    max_parameter_fit_residual = float(
        max(
            max(
                point.aggregate_excess_error,
                point.molecular_excess_error,
                point.osmotic_offset_error,
            )
            for point in points
        )
    )
    max_abs_residual = float(max(point.max_abs_residual for point in points))
    return Chapter5AffineReservoirTrendReplayBranch(
        points=tuple(points),
        control_name=trends.control_name,
        isotropic_aggregate_density=targets.isotropic_aggregate_density,
        nematic_aggregate_density=targets.nematic_aggregate_density,
        nematic_fraction=targets.nematic_fraction,
        max_parameter_fit_residual=max_parameter_fit_residual,
        max_abs_residual=max_abs_residual,
        within_tolerance=bool(max_abs_residual < tol),
    )


def fit_chapter5_one_latent_affine_reservoir(
    targets: Chapter5ParentBinodalAffineReservoirBranch,
    latent_source: str = "nematic_molecular_excess_coefficient",
) -> Chapter5OneLatentAffineReservoirFit:
    """Fit `a_N`, `k_N`, and `omega_N` as linear functions of one latent coordinate."""

    if len(targets.points) < 2:
        raise ValueError("targets must contain at least two points")
    if latent_source != "nematic_molecular_excess_coefficient":
        raise ValueError("latent_source must be nematic_molecular_excess_coefficient")

    aggregate_targets = np.asarray(
        [
            point.calibration.nematic_aggregate_excess_coefficient
            for point in targets.points
        ],
        dtype=float,
    )
    molecular_targets = np.asarray(
        [
            point.calibration.nematic_molecular_excess_coefficient
            for point in targets.points
        ],
        dtype=float,
    )
    osmotic_targets = np.asarray(
        [
            point.calibration.nematic_osmotic_offset_free_energy_density
            for point in targets.points
        ],
        dtype=float,
    )
    if (
        not np.all(np.isfinite(aggregate_targets))
        or not np.all(np.isfinite(molecular_targets))
        or not np.all(np.isfinite(osmotic_targets))
    ):
        raise ValueError("affine reservoir targets must be finite")
    molecular_min = float(np.min(molecular_targets))
    molecular_span = float(np.max(molecular_targets) - molecular_min)
    if molecular_span <= 0.0:
        raise ValueError("molecular target must vary to define a latent coordinate")
    latent = (molecular_targets - molecular_min) / molecular_span
    basis = np.column_stack([np.ones_like(latent), latent])

    aggregate_intercept, aggregate_slope = np.linalg.lstsq(
        basis,
        aggregate_targets,
        rcond=None,
    )[0]
    molecular_intercept, molecular_slope = np.linalg.lstsq(
        basis,
        molecular_targets,
        rcond=None,
    )[0]
    osmotic_intercept, osmotic_slope = np.linalg.lstsq(
        basis,
        osmotic_targets,
        rcond=None,
    )[0]
    fitted_aggregate = aggregate_intercept + aggregate_slope * latent
    fitted_molecular = molecular_intercept + molecular_slope * latent
    fitted_osmotic = osmotic_intercept + osmotic_slope * latent
    aggregate_errors = np.abs(fitted_aggregate - aggregate_targets)
    molecular_errors = np.abs(fitted_molecular - molecular_targets)
    osmotic_errors = np.abs(fitted_osmotic - osmotic_targets)

    points = []
    for index, target in enumerate(targets.points):
        points.append(
            Chapter5OneLatentAffineReservoirFitPoint(
                d_rho=target.d_rho,
                latent_coordinate=float(latent[index]),
                fractionation_ratio=target.fractionation_ratio,
                target_nematic_aggregate_excess_coefficient=float(
                    aggregate_targets[index]
                ),
                fitted_nematic_aggregate_excess_coefficient=float(
                    fitted_aggregate[index]
                ),
                aggregate_excess_error=float(aggregate_errors[index]),
                target_nematic_molecular_excess_coefficient=float(
                    molecular_targets[index]
                ),
                fitted_nematic_molecular_excess_coefficient=float(
                    fitted_molecular[index]
                ),
                molecular_excess_error=float(molecular_errors[index]),
                target_nematic_osmotic_offset_free_energy_density=float(
                    osmotic_targets[index]
                ),
                fitted_nematic_osmotic_offset_free_energy_density=float(
                    fitted_osmotic[index]
                ),
                osmotic_offset_error=float(osmotic_errors[index]),
            )
        )

    max_aggregate = float(np.max(aggregate_errors))
    max_molecular = float(np.max(molecular_errors))
    max_osmotic = float(np.max(osmotic_errors))
    return Chapter5OneLatentAffineReservoirFit(
        points=tuple(points),
        latent_source=latent_source,
        aggregate_intercept=float(aggregate_intercept),
        aggregate_slope=float(aggregate_slope),
        molecular_intercept=float(molecular_intercept),
        molecular_slope=float(molecular_slope),
        osmotic_intercept=float(osmotic_intercept),
        osmotic_slope=float(osmotic_slope),
        max_aggregate_excess_error=max_aggregate,
        max_molecular_excess_error=max_molecular,
        max_osmotic_offset_error=max_osmotic,
        max_parameter_error=float(max(max_aggregate, max_molecular, max_osmotic)),
        latent_monotone_increasing=bool(np.all(np.diff(latent) > 0.0)),
    )


def fit_chapter5_one_latent_affine_reservoir_state_map(
    fit: Chapter5OneLatentAffineReservoirFit,
    control_name: str = "d_rho",
) -> Chapter5OneLatentAffineReservoirStateMap:
    """Fit the reservoir latent coordinate as a function of a branch state control."""

    if len(fit.points) < 2:
        raise ValueError("fit must contain at least two points")
    allowed_controls = {"d_rho", "fractionation_ratio"}
    if control_name not in allowed_controls:
        raise ValueError(
            "control_name must be one of "
            + ", ".join(sorted(allowed_controls))
        )

    control_values = np.asarray(
        [getattr(point, control_name) for point in fit.points],
        dtype=float,
    )
    latent_values = np.asarray(
        [point.latent_coordinate for point in fit.points],
        dtype=float,
    )
    if not np.all(np.isfinite(control_values)) or not np.all(np.isfinite(latent_values)):
        raise ValueError("state-map values must be finite")
    if np.allclose(control_values, control_values[0]):
        raise ValueError("control values must not all be equal")
    trend = _fit_chapter5_molecular_osmotic_trend(
        control_values=control_values,
        response_values=latent_values,
        control_name=control_name,
        response_name="latent_coordinate",
    )
    return Chapter5OneLatentAffineReservoirStateMap(
        control_name=control_name,
        latent_coordinate=trend,
        max_fit_residual=trend.max_fit_residual,
    )


def diagnose_chapter5_one_latent_affine_reservoir_state_replay(
    comparison: Chapter5BranchFreeEnergyComparison,
    targets: Chapter5ParentBinodalAffineReservoirBranch,
    fit: Chapter5OneLatentAffineReservoirFit,
    state_map: Chapter5OneLatentAffineReservoirStateMap,
    tolerance: float = 1e-3,
) -> Chapter5OneLatentAffineReservoirStateReplay:
    """Replay a one-latent affine reservoir with latent coordinate predicted from state."""

    if len(comparison.entries) != len(targets.points) or len(fit.points) != len(targets.points):
        raise ValueError("comparison, targets, and fit must contain the same number of points")
    if state_map.control_name != state_map.latent_coordinate.control_name:
        raise ValueError("state map control_name does not match latent trend")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    points = []
    for entry, target, fit_point in zip(comparison.entries, targets.points, fit.points):
        if not np.isclose(entry.d_rho, target.d_rho) or not np.isclose(
            entry.d_rho,
            fit_point.d_rho,
        ):
            raise ValueError("comparison, targets, and fit branch points must align")
        fractionation_ratio = entry.nematic.mean_length / entry.isotropic.mean_length
        control_value = _chapter5_affine_reservoir_control_value(
            d_rho=entry.d_rho,
            fractionation_ratio=fractionation_ratio,
            control_name=state_map.control_name,
        )
        predicted_latent = _evaluate_chapter5_molecular_osmotic_trend(
            state_map.latent_coordinate,
            control_value,
        )
        predicted_aggregate = fit.aggregate_intercept + fit.aggregate_slope * predicted_latent
        predicted_molecular = fit.molecular_intercept + fit.molecular_slope * predicted_latent
        predicted_osmotic = fit.osmotic_intercept + fit.osmotic_slope * predicted_latent
        isotropic = chapter5_coexistence_phase_state(
            entry.isotropic,
            aggregate_density=targets.isotropic_aggregate_density,
        )
        nematic = chapter5_coexistence_phase_state(
            entry.nematic,
            aggregate_density=targets.nematic_aggregate_density,
            aggregate_excess_coefficient=predicted_aggregate,
            molecular_excess_coefficient=predicted_molecular,
            osmotic_offset_free_energy_density=predicted_osmotic,
        )
        parent = (
            (1.0 - targets.nematic_fraction) * isotropic.aggregate_count_densities
            + targets.nematic_fraction * nematic.aggregate_count_densities
        )
        residual = evaluate_chapter5_parent_binodal_residual(
            parent_aggregate_densities=parent,
            isotropic=isotropic,
            nematic=nematic,
            nematic_fraction=targets.nematic_fraction,
        )
        max_abs_residual = float(
            max(
                residual.max_chemical_potential_residual,
                abs(residual.pressure_residual),
                residual.max_lever_rule_residual,
                residual.phase_fraction_residual,
            )
        )
        points.append(
            Chapter5OneLatentAffineReservoirStateReplayPoint(
                d_rho=float(entry.d_rho),
                control_value=control_value,
                target_latent_coordinate=fit_point.latent_coordinate,
                predicted_latent_coordinate=float(predicted_latent),
                latent_coordinate_error=abs(
                    float(predicted_latent) - fit_point.latent_coordinate
                ),
                predicted_nematic_aggregate_excess_coefficient=float(
                    predicted_aggregate
                ),
                predicted_nematic_molecular_excess_coefficient=float(
                    predicted_molecular
                ),
                predicted_nematic_osmotic_offset_free_energy_density=float(
                    predicted_osmotic
                ),
                residual=residual,
                max_abs_residual=max_abs_residual,
            )
        )

    max_latent_error = float(max(point.latent_coordinate_error for point in points))
    max_abs_residual = float(max(point.max_abs_residual for point in points))
    return Chapter5OneLatentAffineReservoirStateReplay(
        points=tuple(points),
        control_name=state_map.control_name,
        fit=fit,
        state_map=state_map,
        max_latent_coordinate_error=max_latent_error,
        max_abs_residual=max_abs_residual,
        within_tolerance=bool(max_abs_residual < tol),
    )


def diagnose_chapter5_state_dependent_molecular_osmotic_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    closure: Chapter5MolecularOsmoticClosureBranch,
    trends: Chapter5MolecularOsmoticClosureTrendFits,
    tolerance: float = 1e-3,
) -> Chapter5StateDependentMolecularOsmoticBranch:
    """Replay a fitted state-dependent molecular/osmotic closure on a branch."""

    if len(comparison.entries) != len(closure.points):
        raise ValueError("comparison and closure must contain the same number of points")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if trends.control_name != trends.target_linear_shift.control_name:
        raise ValueError("target trend control_name does not match trend bundle")
    if trends.control_name != trends.nematic_molecular_excess_coefficient.control_name:
        raise ValueError("molecular-excess trend control_name does not match trend bundle")
    if trends.control_name != trends.nematic_osmotic_offset_free_energy_density.control_name:
        raise ValueError("osmotic-offset trend control_name does not match trend bundle")

    points = []
    for entry, closure_point in zip(comparison.entries, closure.points):
        if not np.isclose(entry.d_rho, closure_point.d_rho):
            raise ValueError("comparison and closure branch points must align")
        control_value = _chapter5_closure_control_value(
            closure_point,
            trends.control_name,
        )
        predicted_target = _evaluate_chapter5_molecular_osmotic_trend(
            trends.target_linear_shift,
            control_value,
        )
        predicted_molecular_excess = _evaluate_chapter5_molecular_osmotic_trend(
            trends.nematic_molecular_excess_coefficient,
            control_value,
        )
        predicted_osmotic_offset = _evaluate_chapter5_molecular_osmotic_trend(
            trends.nematic_osmotic_offset_free_energy_density,
            control_value,
        )
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=closure.aggregate_density,
            nematic_aggregate_density=closure.aggregate_density,
            nematic_fraction=closure.nematic_fraction,
            total_molecule_density=closure_point.total_molecule_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=predicted_molecular_excess,
            nematic_molecular_excess_quadratic_coefficient=(
                closure.nematic_molecular_excess_quadratic_coefficient
            ),
            nematic_osmotic_offset_free_energy_density=predicted_osmotic_offset,
        )
        points.append(
            Chapter5StateDependentMolecularOsmoticBranchPoint(
                d_rho=closure_point.d_rho,
                control_value=control_value,
                total_molecule_density=closure_point.total_molecule_density,
                target_linear_shift=closure_point.target_linear_shift,
                predicted_target_linear_shift=predicted_target,
                predicted_nematic_molecular_excess_coefficient=(
                    predicted_molecular_excess
                ),
                predicted_nematic_osmotic_offset_free_energy_density=(
                    predicted_osmotic_offset
                ),
                pressure_residual=residual.pressure_residual,
                global_molecule_residual=residual.global_molecule_residual,
                chemical_potential_constant_residual=(
                    residual.chemical_potential_constant_residual
                ),
                chemical_potential_linear_residual=(
                    residual.chemical_potential_linear_residual
                ),
                max_abs_residual=residual.max_abs_residual,
                within_tolerance=residual.max_abs_residual < tol,
            )
        )

    max_abs_residual = float(np.max([point.max_abs_residual for point in points]))
    return Chapter5StateDependentMolecularOsmoticBranch(
        points=tuple(points),
        control_name=trends.control_name,
        aggregate_density=closure.aggregate_density,
        nematic_fraction=closure.nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            closure.nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=tol,
        max_abs_residual=max_abs_residual,
        within_tolerance=all(point.within_tolerance for point in points),
    )


def diagnose_chapter5_modal_state_dependent_molecular_osmotic_branch(
    grid: AngularGrid,
    beta: float,
    stacking_energy: float,
    lmax: int,
    branch: Chapter5ModalBranchContinuationResult,
    aggregate_density: float,
    nematic_fraction: float,
    nematic_molecular_excess_quadratic_coefficient: float,
    control_name: str = "fractionation_ratio",
    closure_tolerance: float = 1e-10,
    replay_tolerance: float = 1e-3,
    azimuth_points: int = 192,
    excluded_volume_scale: float = 1.0,
) -> Chapter5StateDependentMolecularOsmoticBranch:
    """Replay the state-dependent molecular/osmotic closure from a modal branch."""

    comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=branch,
        azimuth_points=azimuth_points,
        excluded_volume_scale=excluded_volume_scale,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=closure_tolerance,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name=control_name,
    )
    return diagnose_chapter5_state_dependent_molecular_osmotic_branch(
        comparison=comparison,
        closure=closure,
        trends=trends,
        tolerance=replay_tolerance,
    )


def diagnose_chapter5_effective_stacking_solvent_mechanism(
    comparison: Chapter5BranchFreeEnergyComparison,
    closure: Chapter5MolecularOsmoticClosureBranch,
    trends: Chapter5MolecularOsmoticClosureTrendFits,
    beta: float,
    base_stacking_energy: float,
    tolerance: float = 1e-3,
) -> Chapter5EffectiveStackingSolventMechanism:
    """Map the state-dependent closure target to effective stacking and solvent terms."""

    beta_value = float(beta)
    if not np.isfinite(beta_value) or beta_value <= 0.0:
        raise ValueError("beta must be finite and positive")
    base_stacking = float(base_stacking_energy)
    if not np.isfinite(base_stacking):
        raise ValueError("base_stacking_energy must be finite")
    replay = diagnose_chapter5_state_dependent_molecular_osmotic_branch(
        comparison=comparison,
        closure=closure,
        trends=trends,
        tolerance=tolerance,
    )

    points = []
    for point in replay.points:
        beta_stacking_shift = point.predicted_nematic_molecular_excess_coefficient
        stacking_shift = beta_stacking_shift / beta_value
        solvent_offset = point.predicted_nematic_osmotic_offset_free_energy_density
        points.append(
            Chapter5EffectiveStackingSolventMechanismPoint(
                d_rho=point.d_rho,
                control_value=point.control_value,
                effective_stacking_energy_shift=float(stacking_shift),
                effective_stacking_energy=float(base_stacking + stacking_shift),
                beta_effective_stacking_shift=float(beta_stacking_shift),
                solvent_grand_potential_offset=float(solvent_offset),
                solvent_pressure_offset=float(-solvent_offset),
                pressure_residual=point.pressure_residual,
                chemical_potential_linear_residual=(
                    point.chemical_potential_linear_residual
                ),
                max_abs_residual=point.max_abs_residual,
                within_tolerance=point.within_tolerance,
            )
        )

    return Chapter5EffectiveStackingSolventMechanism(
        points=tuple(points),
        beta=beta_value,
        base_stacking_energy=base_stacking,
        control_name=replay.control_name,
        tolerance=replay.tolerance,
        max_abs_residual=replay.max_abs_residual,
        within_tolerance=replay.within_tolerance,
    )


def fit_chapter5_one_latent_reservoir_coupling(
    mechanism: Chapter5EffectiveStackingSolventMechanism,
) -> Chapter5OneLatentReservoirCoupling:
    """Fit one reservoir coordinate coupling stacking shift to solvent offset."""

    if len(mechanism.points) < 2:
        raise ValueError("mechanism must contain at least two points")
    controls = np.asarray(
        [point.effective_stacking_energy_shift for point in mechanism.points],
        dtype=float,
    )
    responses = np.asarray(
        [point.solvent_grand_potential_offset for point in mechanism.points],
        dtype=float,
    )
    if not np.all(np.isfinite(controls)) or not np.all(np.isfinite(responses)):
        raise ValueError("mechanism points must be finite")
    control_span = float(np.max(controls) - np.min(controls))
    if control_span <= 0.0:
        raise ValueError("effective stacking shifts must not be constant")
    basis = np.column_stack([np.ones_like(controls), controls])
    intercept, slope = np.linalg.lstsq(basis, responses, rcond=None)[0]
    fitted = intercept + slope * controls
    residuals = responses - fitted
    latent_coordinates = (controls - np.min(controls)) / control_span

    points = []
    for point, latent_coordinate, fit_value, residual in zip(
        mechanism.points,
        latent_coordinates,
        fitted,
        residuals,
    ):
        points.append(
            Chapter5OneLatentReservoirCouplingPoint(
                d_rho=point.d_rho,
                latent_coordinate=float(latent_coordinate),
                effective_stacking_energy_shift=(
                    point.effective_stacking_energy_shift
                ),
                solvent_grand_potential_offset=(
                    point.solvent_grand_potential_offset
                ),
                fitted_solvent_grand_potential_offset=float(fit_value),
                fit_residual=float(residual),
            )
        )

    return Chapter5OneLatentReservoirCoupling(
        points=tuple(points),
        control_name="effective_stacking_energy_shift",
        response_name="solvent_grand_potential_offset",
        intercept=float(intercept),
        slope=float(slope),
        max_abs_residual=float(np.max(np.abs(residuals))),
    )


def diagnose_chapter5_one_latent_reservoir_replay(
    comparison: Chapter5BranchFreeEnergyComparison,
    closure: Chapter5MolecularOsmoticClosureBranch,
    trends: Chapter5MolecularOsmoticClosureTrendFits,
    beta: float,
    base_stacking_energy: float,
    tolerance: float = 1e-3,
) -> Chapter5OneLatentReservoirReplay:
    """Replay the branch with one coupled stacking/solvent reservoir coordinate."""

    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
        tolerance=tolerance,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and positive")

    controls = np.asarray(
        [point.effective_stacking_energy_shift for point in coupling.points],
        dtype=float,
    )
    control_min = float(np.min(controls))
    control_span = float(np.max(controls) - control_min)
    if control_span <= 0.0:
        raise ValueError("reservoir control span must be positive")

    points = []
    for entry, closure_point in zip(comparison.entries, closure.points):
        if not np.isclose(entry.d_rho, closure_point.d_rho):
            raise ValueError("comparison and closure branch points must align")
        control_value = _chapter5_closure_control_value(
            closure_point,
            trends.control_name,
        )
        predicted_molecular_excess = _evaluate_chapter5_molecular_osmotic_trend(
            trends.nematic_molecular_excess_coefficient,
            control_value,
        )
        target_osmotic_offset = _evaluate_chapter5_molecular_osmotic_trend(
            trends.nematic_osmotic_offset_free_energy_density,
            control_value,
        )
        effective_stacking_shift = predicted_molecular_excess / mechanism.beta
        coupled_osmotic_offset = (
            coupling.intercept + coupling.slope * effective_stacking_shift
        )
        latent_coordinate = (effective_stacking_shift - control_min) / control_span
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=closure.aggregate_density,
            nematic_aggregate_density=closure.aggregate_density,
            nematic_fraction=closure.nematic_fraction,
            total_molecule_density=closure_point.total_molecule_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=predicted_molecular_excess,
            nematic_molecular_excess_quadratic_coefficient=(
                closure.nematic_molecular_excess_quadratic_coefficient
            ),
            nematic_osmotic_offset_free_energy_density=coupled_osmotic_offset,
        )
        points.append(
            Chapter5OneLatentReservoirReplayPoint(
                d_rho=entry.d_rho,
                control_value=control_value,
                latent_coordinate=float(latent_coordinate),
                predicted_nematic_molecular_excess_coefficient=(
                    predicted_molecular_excess
                ),
                target_nematic_osmotic_offset_free_energy_density=(
                    target_osmotic_offset
                ),
                coupled_nematic_osmotic_offset_free_energy_density=(
                    coupled_osmotic_offset
                ),
                pressure_residual=residual.pressure_residual,
                global_molecule_residual=residual.global_molecule_residual,
                chemical_potential_constant_residual=(
                    residual.chemical_potential_constant_residual
                ),
                chemical_potential_linear_residual=(
                    residual.chemical_potential_linear_residual
                ),
                max_abs_residual=residual.max_abs_residual,
                within_tolerance=residual.max_abs_residual < tol,
            )
        )

    max_abs_residual = float(np.max([point.max_abs_residual for point in points]))
    return Chapter5OneLatentReservoirReplay(
        points=tuple(points),
        coupling=coupling,
        control_name=trends.control_name,
        aggregate_density=closure.aggregate_density,
        nematic_fraction=closure.nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            closure.nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=tol,
        max_abs_residual=max_abs_residual,
        within_tolerance=all(point.within_tolerance for point in points),
    )


def diagnose_chapter5_unified_residual_shift_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    aggregate_density: float,
    nematic_fraction: float,
    unified_excluded_volume_coefficient: float,
    unified_maier_saupe_strength: float,
) -> Chapter5UnifiedResidualShiftBranch:
    """Scan fixed-ODF unified-term residual shifts along a Chapter 5 branch."""

    if len(comparison.entries) == 0:
        raise ValueError("comparison must contain at least one branch entry")
    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")
    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("nematic_fraction must be finite and strictly between 0 and 1")
    excluded_coefficient = float(unified_excluded_volume_coefficient)
    if not np.isfinite(excluded_coefficient):
        raise ValueError("unified_excluded_volume_coefficient must be finite")
    maier_saupe_strength = float(unified_maier_saupe_strength)
    if not np.isfinite(maier_saupe_strength) or maier_saupe_strength < 0.0:
        raise ValueError("unified_maier_saupe_strength must be finite and nonnegative")

    points = []
    for entry in comparison.entries:
        total_molecule_density = density * (
            (1.0 - fraction) * entry.isotropic.mean_length
            + fraction * entry.nematic.mean_length
        )
        reference = solve_chapter5_low_order_coexistence_root(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            total_molecule_density=total_molecule_density,
            nematic_fraction=fraction,
        )
        baseline = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=density,
            nematic_aggregate_density=density,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            nematic_linear_shift=reference.nematic_linear_shift,
        )
        excluded = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=density,
            nematic_aggregate_density=density,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            nematic_linear_shift=reference.nematic_linear_shift,
            unified_excluded_volume_coefficient=excluded_coefficient,
        )
        maier_saupe = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=density,
            nematic_aggregate_density=density,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            nematic_linear_shift=reference.nematic_linear_shift,
            unified_maier_saupe_strength=maier_saupe_strength,
        )
        points.append(
            Chapter5UnifiedResidualShiftBranchPoint(
                d_rho=entry.d_rho,
                aggregate_density=density,
                nematic_fraction=fraction,
                total_molecule_density=total_molecule_density,
                isotropic_mean_length=entry.isotropic.mean_length,
                nematic_mean_length=entry.nematic.mean_length,
                fractionation_ratio=entry.nematic.mean_length / entry.isotropic.mean_length,
                baseline_pressure_residual=baseline.pressure_residual,
                baseline_linear_residual=baseline.chemical_potential_linear_residual,
                excluded_volume_pressure_shift=(
                    excluded.pressure_residual - baseline.pressure_residual
                ),
                excluded_volume_linear_shift=(
                    excluded.chemical_potential_linear_residual
                    - baseline.chemical_potential_linear_residual
                ),
                maier_saupe_pressure_shift=(
                    maier_saupe.pressure_residual - baseline.pressure_residual
                ),
                maier_saupe_linear_shift=(
                    maier_saupe.chemical_potential_linear_residual
                    - baseline.chemical_potential_linear_residual
                ),
            )
        )

    return Chapter5UnifiedResidualShiftBranch(
        points=tuple(points),
        aggregate_density=density,
        nematic_fraction=fraction,
        excluded_volume_coefficient=excluded_coefficient,
        maier_saupe_strength=maier_saupe_strength,
    )


def diagnose_chapter5_unified_excluded_target_match_branch(
    comparison: Chapter5BranchFreeEnergyComparison,
    aggregate_density: float,
    nematic_fraction: float,
    response_coefficient: float = 1.0,
) -> Chapter5UnifiedExcludedTargetMatchBranch:
    """Infer the unified excluded-volume coefficient needed for target shifts."""

    if len(comparison.entries) == 0:
        raise ValueError("comparison must contain at least one branch entry")
    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")
    fraction = float(nematic_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("nematic_fraction must be finite and strictly between 0 and 1")
    coefficient = float(response_coefficient)
    if not np.isfinite(coefficient) or coefficient <= 0.0:
        raise ValueError("response_coefficient must be finite and positive")

    points = []
    for entry in comparison.entries:
        total_molecule_density = density * (
            (1.0 - fraction) * entry.isotropic.mean_length
            + fraction * entry.nematic.mean_length
        )
        unshifted = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=density,
            nematic_aggregate_density=density,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            nematic_linear_shift=0.0,
        )
        excluded = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=density,
            nematic_aggregate_density=density,
            nematic_fraction=fraction,
            total_molecule_density=total_molecule_density,
            nematic_linear_shift=0.0,
            unified_excluded_volume_coefficient=coefficient,
        )
        target_shift = -float(unshifted.chemical_potential_linear_residual)
        linear_response = (
            excluded.chemical_potential_linear_residual
            - unshifted.chemical_potential_linear_residual
        ) / coefficient
        pressure_response = (
            excluded.pressure_residual - unshifted.pressure_residual
        ) / coefficient
        if linear_response == 0.0:
            required_coefficient = np.inf
        else:
            required_coefficient = target_shift / linear_response
        admissible = bool(
            np.isfinite(required_coefficient) and required_coefficient >= 0.0
        )
        points.append(
            Chapter5UnifiedExcludedTargetMatchPoint(
                d_rho=entry.d_rho,
                aggregate_density=density,
                nematic_fraction=fraction,
                total_molecule_density=total_molecule_density,
                target_linear_shift=target_shift,
                excluded_linear_response_per_coefficient=float(linear_response),
                excluded_pressure_response_per_coefficient=float(pressure_response),
                required_excluded_volume_coefficient=float(required_coefficient),
                isotropic_mean_length=entry.isotropic.mean_length,
                nematic_mean_length=entry.nematic.mean_length,
                fractionation_ratio=entry.nematic.mean_length / entry.isotropic.mean_length,
                physically_admissible=admissible,
            )
        )

    return Chapter5UnifiedExcludedTargetMatchBranch(
        points=tuple(points),
        aggregate_density=density,
        nematic_fraction=fraction,
        response_coefficient=coefficient,
        physically_admissible=all(point.physically_admissible for point in points),
    )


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
    excluded_volume_scale: float = 1.0,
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
            excluded_volume_scale=excluded_volume_scale,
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
            excluded_volume_scale=excluded_volume_scale,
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
