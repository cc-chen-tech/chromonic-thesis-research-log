"""Chapter 6 rigid-cylinder entropy with arbitrary orientation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from chromonic.finite_density import parsons_lee_scale, parsons_lee_scale_derivative
from chromonic.odf import (
    AngularGrid,
    axisymmetric_grid,
    boltzmann_odf,
    integrate,
    legendre_p2,
    normalize_odf,
    onsager_field,
    onsager_kernel_matrix,
    orientational_entropy,
    uniform_odf,
)


@dataclass(frozen=True)
class Chapter6CylinderMixingEntropyState:
    """Separated free-energy terms for one oriented rigid-cylinder species."""

    number_density: float
    cylinder_length: float
    cylinder_diameter: float
    orientation_averaged_excluded_volume: float
    ideal_mixing_free_energy_density: float
    orientational_entropy_density: float
    excluded_volume_free_energy_density: float
    total_free_energy_density: float


@dataclass(frozen=True)
class Chapter6OrientationLimitLedgerPoint:
    """One point connecting isotropic and aligned cylinder limits."""

    kappa: float
    angular_excluded_volume_average: float
    orientation_averaged_excluded_volume: float
    excluded_volume_free_energy_density: float
    orientational_entropy_per_particle: float
    orientational_entropy_density: float
    order_parameter: float
    parallel_limit_excess_volume: float


@dataclass(frozen=True)
class Chapter6OrientationLimitLedger:
    """Audit of the arbitrary-orientation cylinder entropy between limits."""

    points: tuple[Chapter6OrientationLimitLedgerPoint, ...]
    limit_statement: str
    isotropic_pi_over_four_error: float
    aligned_excluded_volume_ratio: float
    excluded_volume_monotone_decreasing: bool
    orientational_entropy_monotone_increasing: bool


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellEntropyBridge:
    """Chapter 6 less-dilute entropy with an ODF-dependent excluded-cell count."""

    cylinder_count: float
    solvent_cell_count: float
    cylinder_length: float
    cylinder_diameter: float
    solvent_cell_volume: float
    total_lattice_cells: float
    orientation_averaged_excluded_volume: float
    parallel_lattice_excluded_cells: float
    angular_excluded_cell_contribution: float
    effective_excluded_cells: float
    ideal_dilute_mixing_entropy_over_kb: float
    aligned_chapter6_mixing_entropy_over_kb: float
    parallel_lattice_mixing_entropy_over_kb: float
    arbitrary_orientation_mixing_entropy_over_kb: float


@dataclass(frozen=True)
class Chapter6ArbitraryOrientationEffectiveEntropyFunctional:
    """Formula ledger for the Chapter 6 arbitrary-orientation entropy closure."""

    closure_kind: str
    entropy_formula: str
    free_energy_formula: str
    bridge: Chapter6EffectiveExcludedCellEntropyBridge
    cylinder_count: float
    orientational_entropy_per_particle: float
    orientational_entropy_over_kb: float
    orientational_free_energy_over_kbt: float
    positional_mixing_entropy_over_kb: float
    total_entropy_over_kb: float
    positional_free_energy_over_kbt: float
    total_free_energy_over_kbt: float
    parallel_lattice_excluded_cells: float
    angular_excluded_cell_contribution: float
    effective_excluded_cells: float
    aligned_positional_entropy_error: float
    limit_statement: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellThermodynamicBridge:
    """Fixed-solvent thermodynamic ledger for the effective-cell bridge."""

    bridge: Chapter6EffectiveExcludedCellEntropyBridge
    free_energy_over_kbt: float
    cylinder_chemical_potential_over_kbt: float
    osmotic_pressure_proxy_over_kbt: float

    @staticmethod
    def free_energy_over_kbt_from_bridge(
        bridge: Chapter6EffectiveExcludedCellEntropyBridge,
    ) -> float:
        return float(-bridge.arbitrary_orientation_mixing_entropy_over_kb)


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellMixtureThermodynamicState:
    """Length-resolved effective-cell entropy ledger for fixed common ODF."""

    cylinder_lengths: np.ndarray
    cylinder_counts: np.ndarray
    solvent_cell_count: float
    cylinder_diameter: float
    solvent_cell_volume: float
    angular_excluded_volume_average: float
    parallel_lattice_excluded_cells_by_length: np.ndarray
    angular_excluded_cell_contribution_by_length: np.ndarray
    effective_excluded_cells_by_length: np.ndarray
    total_cylinder_count: float
    total_lattice_cells: float
    total_excluded_cells: float
    average_excluded_cells: float
    arbitrary_orientation_mixing_entropy_over_kb: float
    free_energy_over_kbt: float
    cylinder_chemical_potentials_over_kbt: np.ndarray
    osmotic_pressure_proxy_over_kbt: float


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixThermodynamicState:
    """Pair-matrix effective-cell entropy ledger for length-dependent ODFs."""

    cylinder_lengths: np.ndarray
    cylinder_counts: np.ndarray
    distributions: np.ndarray
    solvent_cell_count: float
    cylinder_diameter: float
    solvent_cell_volume: float
    pair_angular_excluded_volume_average: np.ndarray
    pair_parallel_lattice_excluded_cells: np.ndarray
    pair_angular_excluded_cell_contribution: np.ndarray
    pair_excluded_cell_matrix: np.ndarray
    total_cylinder_count: float
    total_lattice_cells: float
    total_pair_excluded_cells: float
    average_excluded_cells: float
    arbitrary_orientation_mixing_entropy_over_kb: float
    free_energy_over_kbt: float
    cylinder_chemical_potentials_over_kbt: np.ndarray
    osmotic_pressure_proxy_over_kbt: float


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative:
    """ODF Euler fields for the Chapter 6 pair-matrix effective-cell entropy."""

    state: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState
    d_free_energy_d_pair_quadratic: float
    euler_fields: np.ndarray
    gauge_constants: np.ndarray
    stationarity_residuals: np.ndarray
    max_stationarity_residual: float


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixCoupledResidual:
    """Phase and ODF residuals for the pair-matrix effective-cell theory."""

    cloud: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState
    shadow: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState
    cloud_derivative: Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative
    shadow_derivative: Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative
    phase_residual: Chapter6LengthDependentCylinderPhaseResidual
    residual_vector: np.ndarray
    max_phase_residual: float
    max_cloud_stationarity_residual: float
    max_shadow_stationarity_residual: float
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixBinodalResidualVector:
    """Block residual vector for a Chapter 6 cloud-shadow binodal point."""

    solver_kind: str
    block_labels: tuple[str, ...]
    phase_residual_vector: np.ndarray
    cloud_stationarity_residuals: np.ndarray
    shadow_stationarity_residuals: np.ndarray
    lever_rule_residuals: np.ndarray
    residual_vector: np.ndarray
    parent_number_fractions: np.ndarray
    reconstructed_parent_fractions: np.ndarray
    phase_fraction_candidate: float
    phase_fraction_identifiability: float
    max_phase_residual: float
    max_cloud_stationarity_residual: float
    max_shadow_stationarity_residual: float
    max_lever_rule_residual: float
    max_abs_residual: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixODFIterationResult:
    """Fixed-count ODF descent result for the pair-matrix effective-cell theory."""

    distributions: np.ndarray
    free_energy_history: tuple[float, ...]
    stationarity_residual_history: tuple[float, ...]
    step_residual_history: tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter6ArbitraryOrientationEntropyClosureLedger:
    """Single-phase closure ledger for arbitrary-orientation cylinder entropy."""

    closure_kind: str
    initial: Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative
    relaxed: Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative
    relaxation: Chapter6EffectiveExcludedCellPairMatrixODFIterationResult
    pair_angular_excluded_volume_average: np.ndarray
    pair_parallel_lattice_excluded_cells: np.ndarray
    pair_angular_excluded_cell_contribution: np.ndarray
    pair_excluded_cell_matrix: np.ndarray
    max_pair_matrix_asymmetry: float
    initial_free_energy_over_kbt: float
    relaxed_free_energy_over_kbt: float
    free_energy_reduction: float
    initial_max_stationarity_residual: float
    relaxed_max_stationarity_residual: float
    relaxed_distributions: np.ndarray
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectionStep:
    """One ODF step chosen to reduce pair-matrix Euler stationarity residual."""

    initial: Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative
    corrected: Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative
    step_kind: str
    initial_distributions: np.ndarray
    corrected_distributions: np.ndarray
    requested_damping: float
    accepted_damping: float
    accepted: bool
    initial_max_stationarity_residual: float
    corrected_max_stationarity_residual: float
    stationarity_residual_reduction: float
    initial_free_energy_over_kbt: float
    corrected_free_energy_over_kbt: float
    free_energy_cost: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixAlternatingStep:
    """One alternating counts-root and fixed-count ODF-relaxation step."""

    initial: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    root: Chapter6EffectiveExcludedCellPairMatrixCloudShadowRoot
    root_coupled: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    relaxed_cloud_odf: Chapter6EffectiveExcludedCellPairMatrixODFIterationResult
    relaxed_shadow_odf: Chapter6EffectiveExcludedCellPairMatrixODFIterationResult
    relaxed: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectedCloudShadowStep:
    """One fixed-count cloud/shadow root followed by ODF residual correction."""

    initial: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    root: Chapter6EffectiveExcludedCellPairMatrixCloudShadowRoot
    root_coupled: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    cloud_correction: Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectionStep
    shadow_correction: Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectionStep
    corrected: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    step_kind: str
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectedSplitIteration:
    """Repeated split cloud-shadow count roots and ODF residual corrections."""

    iteration_kind: str
    steps: tuple[
        Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectedCloudShadowStep,
        ...,
    ]
    initial: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    final: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    initial_max_abs_residual: float
    final_max_abs_residual: float
    corrected_max_abs_residual_history: np.ndarray
    corrected_phase_residual_history: np.ndarray
    corrected_cloud_stationarity_history: np.ndarray
    corrected_shadow_stationarity_history: np.ndarray
    iterations: int
    converged: bool
    termination_reason: str
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixP2CoupledCorrector:
    """Finite-dimensional counts/P2-ODF corrector for the pair-matrix ledger."""

    solver_kind: str
    initial: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    final: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    initial_cloud_counts: np.ndarray
    initial_shadow_counts: np.ndarray
    corrected_cloud_counts: np.ndarray
    corrected_shadow_counts: np.ndarray
    initial_cloud_p2_strengths: np.ndarray
    initial_shadow_p2_strengths: np.ndarray
    corrected_cloud_p2_strengths: np.ndarray
    corrected_shadow_p2_strengths: np.ndarray
    initial_max_abs_residual: float
    final_max_abs_residual: float
    initial_max_phase_residual: float
    final_max_phase_residual: float
    initial_max_cloud_stationarity_residual: float
    final_max_cloud_stationarity_residual: float
    initial_max_shadow_stationarity_residual: float
    final_max_shadow_stationarity_residual: float
    scaled_residual_history: tuple[float, ...]
    raw_residual_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixMultimodeCoupledCorrector:
    """Counts/even-Legendre ODF corrector for the pair-matrix ledger."""

    solver_kind: str
    mode_degrees: np.ndarray
    initial: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    final: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    initial_cloud_counts: np.ndarray
    initial_shadow_counts: np.ndarray
    corrected_cloud_counts: np.ndarray
    corrected_shadow_counts: np.ndarray
    initial_cloud_mode_strengths: np.ndarray
    initial_shadow_mode_strengths: np.ndarray
    corrected_cloud_mode_strengths: np.ndarray
    corrected_shadow_mode_strengths: np.ndarray
    initial_max_abs_residual: float
    final_max_abs_residual: float
    initial_max_phase_residual: float
    final_max_phase_residual: float
    initial_max_cloud_stationarity_residual: float
    final_max_cloud_stationarity_residual: float
    initial_max_shadow_stationarity_residual: float
    final_max_shadow_stationarity_residual: float
    scaled_residual_history: tuple[float, ...]
    raw_residual_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixBarrierMultimodeCorrector:
    """Feasibility-barrier version of the multimode pair-matrix corrector."""

    solver_kind: str
    mode_degrees: np.ndarray
    initial: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    final: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    initial_cloud_counts: np.ndarray
    initial_shadow_counts: np.ndarray
    corrected_cloud_counts: np.ndarray
    corrected_shadow_counts: np.ndarray
    initial_cloud_mode_strengths: np.ndarray
    initial_shadow_mode_strengths: np.ndarray
    corrected_cloud_mode_strengths: np.ndarray
    corrected_shadow_mode_strengths: np.ndarray
    initial_max_abs_residual: float
    final_max_abs_residual: float
    initial_max_phase_residual: float
    final_max_phase_residual: float
    initial_max_shadow_stationarity_residual: float
    final_max_shadow_stationarity_residual: float
    scaled_residual_history: tuple[float, ...]
    raw_residual_history: tuple[float, ...]
    barrier_objective_history: tuple[float, ...]
    remaining_cell_fraction_history: tuple[float, ...]
    min_remaining_cell_fraction: float
    feasibility_margin_floor: float
    barrier_weight: float
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierMultimodeCorrector:
    """Barrier multimode corrector with count-collapse guardrails."""

    solver_kind: str
    mode_degrees: np.ndarray
    initial: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    final: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual
    corrected_cloud_counts: np.ndarray
    corrected_shadow_counts: np.ndarray
    corrected_cloud_mode_strengths: np.ndarray
    corrected_shadow_mode_strengths: np.ndarray
    initial_max_abs_residual: float
    final_max_abs_residual: float
    initial_cloud_total_count: float
    final_cloud_total_count: float
    initial_shadow_total_count: float
    final_shadow_total_count: float
    total_count_fraction_history: tuple[float, ...]
    min_total_count_fraction: float
    minimum_total_count_fraction: float
    remaining_cell_fraction_history: tuple[float, ...]
    min_remaining_cell_fraction: float
    feasibility_margin_floor: float
    count_anchor_weight: float
    scaled_residual_history: tuple[float, ...]
    raw_residual_history: tuple[float, ...]
    anchored_objective_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierParentDensityContinuation:
    """Parent-density continuation using anchored multimode local correctors."""

    solver_kind: str
    parent_density_scale_factors: np.ndarray
    points: tuple[Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierMultimodeCorrector, ...]
    initial_max_abs_residuals: np.ndarray
    final_max_abs_residuals: np.ndarray
    max_final_abs_residual: float
    final_cloud_total_counts: np.ndarray
    final_shadow_total_counts: np.ndarray
    final_pressure_residuals: np.ndarray
    final_max_chemical_potential_residuals: np.ndarray
    final_cloud_stationarity_residuals: np.ndarray
    final_shadow_stationarity_residuals: np.ndarray
    isotropic_mean_lengths: np.ndarray
    nematic_mean_lengths: np.ndarray
    fractionation_ratios: np.ndarray
    parent_phase_fraction_candidates: np.ndarray
    parent_fraction_reconstruction_max_errors: np.ndarray
    phase_fraction_identifiability: np.ndarray
    min_total_count_fraction: float
    minimum_total_count_fraction: float
    min_remaining_cell_fraction: float
    feasibility_margin_floor: float
    next_problem: str
    interpretation: str


@dataclass(frozen=True)
class Chapter6PolydisperseCylinderMixingEntropyState:
    """Separated Chapter 6 entropy terms for a length distribution and one ODF."""

    lengths: np.ndarray
    number_densities: np.ndarray
    cylinder_diameter: float
    total_number_density: float
    molecular_length_density: float
    angular_excluded_volume_average: float
    length_mixing_free_energy_density: float
    orientational_entropy_density: float
    excluded_volume_free_energy_density: float
    total_free_energy_density: float


@dataclass(frozen=True)
class Chapter6LengthDependentCylinderMixingEntropyState:
    """Chapter 6 entropy terms for length-dependent orientational distributions."""

    lengths: np.ndarray
    number_densities: np.ndarray
    distributions: np.ndarray
    cylinder_diameter: float
    total_number_density: float
    molecular_length_density: float
    pair_angular_excluded_volume_average: np.ndarray
    order_parameters: np.ndarray
    meanfield_order_density: float
    maier_saupe_strength: float
    parsons_lee_packing_length_scale: float
    parsons_lee_packing_fraction: float
    parsons_lee_scale: float
    molecular_excess_coefficient: float
    osmotic_offset_free_energy_density: float
    length_mixing_free_energy_density: float
    orientational_entropy_density: float
    base_excluded_volume_free_energy_density: float
    excluded_volume_free_energy_density: float
    meanfield_free_energy_density: float
    molecular_excess_free_energy_density: float
    total_free_energy_density: float


@dataclass(frozen=True)
class Chapter6LengthDependentCylinderVariationalDerivative:
    """Functional derivative of the length-dependent Chapter 6 ODF ledger."""

    lengths: np.ndarray
    number_densities: np.ndarray
    distributions: np.ndarray
    excluded_fields: np.ndarray
    meanfield_fields: np.ndarray
    euler_fields: np.ndarray
    gauge_constants: np.ndarray
    stationarity_residuals: np.ndarray
    max_stationarity_residual: float


@dataclass(frozen=True)
class Chapter6LengthDependentCylinderIterationResult:
    """Natural-iteration result for Chapter 6 length-dependent cylinder ODFs."""

    distributions: np.ndarray
    free_energy_history: tuple[float, ...]
    stationarity_residual_history: tuple[float, ...]
    step_residual_history: tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter6LengthDependentCylinderThermodynamicState:
    """Chapter 6 length-dependent cylinder `F -> mu_l, Pi` state."""

    free_energy: Chapter6LengthDependentCylinderMixingEntropyState
    orientational_entropies: np.ndarray
    aggregate_chemical_potentials: np.ndarray
    ideal_mixing_pressure: float
    excluded_volume_pressure: float
    meanfield_pressure: float
    molecular_excess_pressure: float
    osmotic_offset_pressure: float
    osmotic_pressure: float


@dataclass(frozen=True)
class Chapter6LengthDependentCylinderPhaseResidual:
    """Two-phase residual from converged Chapter 6 cylinder ODF states."""

    lengths: np.ndarray
    chemical_potential_residuals: np.ndarray
    max_chemical_potential_residual: float
    pressure_residual: float
    isotropic_mean_length: float
    nematic_mean_length: float
    fractionation_ratio: float


@dataclass(frozen=True)
class Chapter6LengthDependentCylinderCloudShadowRoot:
    """Cloud/shadow root for the Chapter 6 length-dependent cylinder ledger."""

    isotropic_cloud_densities: np.ndarray
    nematic_shadow_densities: np.ndarray
    isotropic_odf: Chapter6LengthDependentCylinderIterationResult
    nematic_odf: Chapter6LengthDependentCylinderIterationResult
    isotropic: Chapter6LengthDependentCylinderThermodynamicState
    nematic: Chapter6LengthDependentCylinderThermodynamicState
    residual: Chapter6LengthDependentCylinderPhaseResidual
    residual_vector: np.ndarray
    max_abs_residual: float
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter6EffectiveExcludedCellPairMatrixCloudShadowRoot:
    """Fixed-ODF cloud/shadow root for the Chapter 6 pair-matrix cell ledger."""

    cloud_counts: np.ndarray
    shadow_counts: np.ndarray
    cloud: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState
    shadow: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState
    residual: Chapter6LengthDependentCylinderPhaseResidual
    residual_vector: np.ndarray
    max_abs_residual: float
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class Chapter6MolecularOsmoticGridRoot:
    """A Chapter 6 molecular/osmotic cloud root tied to a quadrature grid."""

    grid_points: int
    azimuth_points: int
    root: Chapter6LengthDependentCylinderCloudShadowRoot


@dataclass(frozen=True)
class Chapter6MolecularOsmoticGridRefinement:
    """Grid-refinement comparison for the molecular/osmotic cloud root."""

    candidate: Chapter6MolecularOsmoticGridRoot
    reference: Chapter6MolecularOsmoticGridRoot
    fractionation_ratio_error: float
    max_cloud_density_error: float
    max_shadow_density_error: float
    max_residual: float


@dataclass(frozen=True)
class Chapter6ScreenedFreeEnergyCloudShadowRoot:
    """Chapter 6 cloud root driven by a screened free-energy prediction."""

    debye_length_nm: float
    prediction: object
    root: Chapter6LengthDependentCylinderCloudShadowRoot


@dataclass(frozen=True)
class Chapter6ScreenedFreeEnergyAmplitudeGap:
    """Gap between screened-response and target Chapter 6 fractionation."""

    screened: Chapter6ScreenedFreeEnergyCloudShadowRoot
    target: Chapter6LengthDependentCylinderCloudShadowRoot
    target_nematic_molecular_excess_coefficient: float
    target_nematic_osmotic_offset_free_energy_density: float
    molecular_coefficient_amplification: float
    osmotic_offset_amplification: float
    screened_fractionation_signal: float
    target_fractionation_signal: float
    fractionation_signal_amplification: float
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter6ScaledScreenedFreeEnergyCloudShadowRoot:
    """Chapter 6 root with screened coefficients multiplied by one scale."""

    response_scale: float
    prediction: object
    scaled_nematic_molecular_excess_coefficient: float
    scaled_nematic_osmotic_offset_free_energy_density: float
    root: Chapter6LengthDependentCylinderCloudShadowRoot


@dataclass(frozen=True)
class Chapter6ScreenedFreeEnergyScaleCalibration:
    """Uniform screened-response scale needed to match a target fractionation."""

    target: Chapter6LengthDependentCylinderCloudShadowRoot
    scaled: Chapter6ScaledScreenedFreeEnergyCloudShadowRoot
    target_fractionation_ratio: float
    scaled_fractionation_ratio: float
    target_fractionation_signal: float
    scaled_fractionation_signal: float
    fractionation_ratio_error: float
    scaled_nematic_molecular_excess_coefficient: float
    scaled_nematic_osmotic_offset_free_energy_density: float
    response_scale: float
    lower_scale: float
    upper_scale: float
    iterations: int
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter6MolecularChannelScaleCalibration:
    """Molecular-channel scale needed at fixed osmotic offset."""

    target: Chapter6LengthDependentCylinderCloudShadowRoot
    scaled: Chapter6ScaledScreenedFreeEnergyCloudShadowRoot
    target_fractionation_ratio: float
    scaled_fractionation_ratio: float
    fractionation_ratio_error: float
    molecular_response_scale: float
    scaled_nematic_molecular_excess_coefficient: float
    fixed_nematic_osmotic_offset_free_energy_density: float
    osmotic_offset_amplification_against_target: float
    lower_scale: float
    upper_scale: float
    iterations: int
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter6MolecularChannelMechanismCandidate:
    """Candidate mechanism scored against the Chapter 6 molecular-channel target."""

    candidate_name: str
    target_molecular_response_scale: float
    candidate_molecular_response_scale: float
    molecular_relative_error: float
    molecular_scale_matches: bool
    target_osmotic_offset_amplification: float
    candidate_osmotic_offset_amplification: float
    osmotic_amplification_error: float
    osmotic_offset_matches: bool
    passes: bool


@dataclass(frozen=True)
class Chapter6MolecularChannelMechanismLedger:
    """Coefficient budget implied by the molecular-channel target."""

    beta: float
    molecular_response_scale: float
    screened_molecular_coefficient: float
    target_molecular_coefficient: float
    additional_molecular_coefficient: float
    equivalent_stacking_shift: float
    screened_stacking_shift: float
    additional_stacking_shift: float
    fixed_osmotic_offset: float
    osmotic_offset_preserved: bool


@dataclass(frozen=True)
class Chapter6CounterionReleaseTarget:
    """Counterion-release target for the missing molecular-channel coefficient."""

    salt_mM: float
    reference_salt_mM: float
    log_salt_ratio: float
    released_counterions_per_monomer: float
    target_additional_molecular_coefficient: float
    predicted_additional_molecular_coefficient: float
    residual: float
    osmotic_offset_preserved: bool


@dataclass(frozen=True)
class Chapter6CounterionReleaseSaltWindowSensitivity:
    """Counterion-release targets across candidate salt windows."""

    points: tuple[Chapter6CounterionReleaseTarget, ...]
    min_released_counterions_per_monomer: float
    max_released_counterions_per_monomer: float


@dataclass(frozen=True)
class Chapter6CounterionBindingFeasibilityPoint:
    """Bound-counterion occupancy implied by one release target."""

    release_target: Chapter6CounterionReleaseTarget
    charged_sites_per_monomer: float
    isotropic_bound_fraction: float
    required_bound_fraction_drop_per_site: float
    nematic_bound_fraction: float
    binding_constant_ratio: float
    predicted_released_counterions_per_monomer: float
    predicted_additional_molecular_coefficient: float
    coefficient_residual: float
    feasible: bool


@dataclass(frozen=True)
class Chapter6CounterionBindingFeasibility:
    """Langmuir-style counterion-binding feasibility across salt windows."""

    points: tuple[Chapter6CounterionBindingFeasibilityPoint, ...]
    charged_sites_per_monomer: float
    isotropic_bound_fraction: float
    max_required_bound_fraction_drop_per_site: float
    min_binding_constant_ratio: float
    all_feasible: bool


@dataclass(frozen=True)
class Chapter6CounterionBindingFreeEnergyPoint:
    """Explicit binding free-energy accounting for one release target."""

    feasibility_point: Chapter6CounterionBindingFeasibilityPoint
    langmuir_site_free_energy_difference: float
    release_entropy_coefficient: float
    net_counterion_coefficient: float
    target_additional_molecular_coefficient: float
    remaining_coefficient_to_target: float
    required_binding_bonus_per_released_counterion: float


@dataclass(frozen=True)
class Chapter6CounterionBindingFreeEnergyClosure:
    """Counterion-release entropy plus Langmuir binding-cost ledger."""

    points: tuple[Chapter6CounterionBindingFreeEnergyPoint, ...]
    max_langmuir_site_free_energy_difference: float
    min_required_binding_bonus_per_released_counterion: float
    max_required_binding_bonus_per_released_counterion: float
    all_feasible: bool


@dataclass(frozen=True)
class Chapter6CounterionOrderCoupledBindingPoint:
    """Order-coupled binding bonus prediction for one counterion ledger point."""

    free_energy_point: Chapter6CounterionBindingFreeEnergyPoint
    isotropic_order_parameter: float
    nematic_order_parameter: float
    order_parameter_gap: float
    required_order_coupling: float
    candidate_order_coupling: float
    predicted_binding_bonus_per_released_counterion: float
    predicted_bonus_coefficient: float
    predicted_total_counterion_coefficient: float
    target_additional_molecular_coefficient: float
    coefficient_residual: float


@dataclass(frozen=True)
class Chapter6CounterionOrderCoupledBindingClosure:
    """Single-parameter order-coupled binding model for the counterion bonus."""

    points: tuple[Chapter6CounterionOrderCoupledBindingPoint, ...]
    isotropic_order_parameter: float
    nematic_order_parameter: float
    order_parameter_gap: float
    candidate_order_coupling: float
    min_required_order_coupling: float
    max_required_order_coupling: float
    max_abs_coefficient_residual: float
    closes_within_tolerance: bool


@dataclass(frozen=True)
class Chapter6CounterionBindingLawPoint:
    """Explicit Langmuir binding-law prediction for one salt window."""

    release_target: Chapter6CounterionReleaseTarget
    salt_mM: float
    reference_salt_mM: float
    binding_constant_baseline_per_mM: float
    order_coupling: float
    isotropic_order_parameter: float
    nematic_order_parameter: float
    charged_sites_per_monomer: float
    isotropic_bound_fraction: float
    nematic_bound_fraction: float
    released_counterions_per_monomer: float
    release_entropy_coefficient: float
    langmuir_site_free_energy_difference: float
    order_bonus_coefficient: float
    predicted_total_counterion_coefficient: float
    target_additional_molecular_coefficient: float
    coefficient_residual: float


@dataclass(frozen=True)
class Chapter6CounterionBindingLawClosure:
    """Explicit `theta(c_s, S)` binding law checked against release targets."""

    points: tuple[Chapter6CounterionBindingLawPoint, ...]
    binding_constant_baseline_per_mM: float
    order_coupling: float
    isotropic_order_parameter: float
    nematic_order_parameter: float
    charged_sites_per_monomer: float
    max_abs_coefficient_residual: float
    closes_within_tolerance: bool


@dataclass(frozen=True)
class Chapter6CounterionBindingLawReleaseCalibrationPoint:
    """Order weakening needed to match release, compared with bonus demand."""

    feasibility_point: Chapter6CounterionBindingFeasibilityPoint
    order_parameter_gap: float
    release_matching_order_coupling: float
    release_matching_bonus_per_released_counterion: float
    required_bonus_per_released_counterion: float
    bonus_deficit_per_released_counterion: float
    predicted_bonus_coefficient: float
    required_bonus_coefficient: float
    bonus_coefficient_deficit: float


@dataclass(frozen=True)
class Chapter6CounterionBindingLawReleaseCalibration:
    """Mismatch between occupancy-calibrated binding law and free-energy bonus."""

    points: tuple[Chapter6CounterionBindingLawReleaseCalibrationPoint, ...]
    isotropic_order_parameter: float
    nematic_order_parameter: float
    order_parameter_gap: float
    min_release_matching_order_coupling: float
    max_release_matching_order_coupling: float
    min_bonus_deficit_per_released_counterion: float
    max_bonus_deficit_per_released_counterion: float


@dataclass(frozen=True)
class Chapter6CounterionTwoChannelBindingPoint:
    """Two-channel counterion closure for one salt window."""

    calibration_point: Chapter6CounterionBindingLawReleaseCalibrationPoint
    occupancy_order_coupling: float
    bonus_order_coupling: float
    order_parameter_gap: float
    released_counterions_per_monomer: float
    release_entropy_coefficient: float
    langmuir_site_free_energy_difference: float
    occupancy_order_bonus_coefficient: float
    extra_order_bonus_coefficient: float
    predicted_total_counterion_coefficient: float
    target_additional_molecular_coefficient: float
    coefficient_residual: float


@dataclass(frozen=True)
class Chapter6CounterionTwoChannelBindingClosure:
    """Two-channel counterion binding model separating occupancy and bonus."""

    points: tuple[Chapter6CounterionTwoChannelBindingPoint, ...]
    isotropic_order_parameter: float
    nematic_order_parameter: float
    order_parameter_gap: float
    min_occupancy_order_coupling: float
    max_occupancy_order_coupling: float
    min_bonus_order_coupling: float
    max_bonus_order_coupling: float
    max_abs_coefficient_residual: float
    closes_within_tolerance: bool


@dataclass(frozen=True)
class Chapter6CounterionTwoChannelThermodynamicLedger:
    """`F -> mu_l, Pi` ledger for one two-channel counterion point."""

    point: Chapter6CounterionTwoChannelBindingPoint
    lengths: np.ndarray
    number_densities: np.ndarray
    molecular_length_density: float
    release_entropy_free_energy_density: float
    langmuir_site_free_energy_density: float
    occupancy_order_bonus_free_energy_density: float
    extra_order_bonus_free_energy_density: float
    total_counterion_free_energy_density: float
    release_entropy_chemical_potentials: np.ndarray
    langmuir_site_chemical_potentials: np.ndarray
    occupancy_order_bonus_chemical_potentials: np.ndarray
    extra_order_bonus_chemical_potentials: np.ndarray
    total_counterion_chemical_potentials: np.ndarray
    release_entropy_pressure: float
    langmuir_site_pressure: float
    occupancy_order_bonus_pressure: float
    extra_order_bonus_pressure: float
    total_counterion_pressure: float


@dataclass(frozen=True)
class Chapter6CounterionBonusAssignmentDiagnostic:
    """Compare molecular vs reservoir assignment of the extra counterion bonus."""

    thermodynamic: Chapter6CounterionTwoChannelThermodynamicLedger
    molecular_assignment_chemical_potentials: np.ndarray
    molecular_assignment_pressure: float
    reservoir_assignment_chemical_potentials: np.ndarray
    reservoir_assignment_pressure: float
    chemical_potential_gap_if_reservoir: np.ndarray
    max_abs_chemical_potential_gap_if_reservoir: float
    reservoir_pressure_shift: float
    reservoir_preserves_molecular_closure: bool


def _validate_positive_finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _validate_nonnegative_finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _validate_finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _validate_polydisperse_state(
    lengths: np.ndarray,
    number_densities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray(lengths, dtype=float)
    densities = np.asarray(number_densities, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if densities.shape != lengths.shape:
        raise ValueError("number_densities must match lengths")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    if np.any(~np.isfinite(densities)) or np.any(densities <= 0.0):
        raise ValueError("number_densities must be finite and positive")
    return lengths, densities


def _normalize_length_distributions(
    grid: AngularGrid,
    distributions: np.ndarray,
    length_count: int,
) -> np.ndarray:
    distributions = np.asarray(distributions, dtype=float)
    if distributions.shape != (length_count, len(grid.nodes)):
        raise ValueError("distributions must have shape (len(lengths), len(grid.nodes))")
    return np.vstack([normalize_odf(grid, row) for row in distributions])


def _validate_parent_fractions(
    parent_number_fractions: np.ndarray,
    length_count: int,
) -> np.ndarray:
    fractions = np.asarray(parent_number_fractions, dtype=float)
    if fractions.shape != (length_count,):
        raise ValueError("parent_number_fractions must match lengths")
    if np.any(~np.isfinite(fractions)) or np.any(fractions <= 0.0):
        raise ValueError("parent_number_fractions must be finite and positive")
    total = float(np.sum(fractions))
    if total <= 0.0:
        raise ValueError("parent_number_fractions must have positive sum")
    return fractions / total


def parallel_cylinder_excluded_volume(
    cylinder_length: float,
    cylinder_diameter: float,
) -> float:
    """Return the leading slender-rod excluded volume for parallel cylinders."""

    _validate_positive_finite(cylinder_length, "cylinder_length")
    _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    return 0.0


def orientation_averaged_excluded_volume(
    grid: AngularGrid,
    distribution: np.ndarray,
    cylinder_length: float,
    cylinder_diameter: float,
    azimuth_points: int = 192,
) -> float:
    """Average the slender-cylinder excluded volume over an axisymmetric ODF.

    The leading Onsager excluded volume for two long cylinders is

        V_excl(Omega, Omega') = 2 L^2 D |sin gamma|.

    For an arbitrary axisymmetric ODF this routine computes

        integral integral f(Omega) f(Omega') V_excl(Omega, Omega') dOmega dOmega',

    using the half-range apolar ODF normalization already used by Chapter 5.
    """

    length = _validate_positive_finite(cylinder_length, "cylinder_length")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    normalized = normalize_odf(grid, distribution)
    field = onsager_field(
        grid,
        normalized,
        azimuth_points=azimuth_points,
    )
    angular_average = integrate(grid, normalized * field)
    return float(2.0 * length**2 * diameter * angular_average)


def cylinder_mixing_entropy_state(
    grid: AngularGrid,
    distribution: np.ndarray,
    number_density: float,
    cylinder_length: float,
    cylinder_diameter: float,
    azimuth_points: int = 192,
) -> Chapter6CylinderMixingEntropyState:
    """Compute the first arbitrary-orientation Chapter 6 free-energy closure."""

    density = _validate_positive_finite(number_density, "number_density")
    length = _validate_positive_finite(cylinder_length, "cylinder_length")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    normalized = normalize_odf(grid, distribution)
    excluded_volume = orientation_averaged_excluded_volume(
        grid,
        normalized,
        cylinder_length=length,
        cylinder_diameter=diameter,
        azimuth_points=azimuth_points,
    )
    ideal_mixing = density * (np.log(density) - 1.0)
    orientational = density * orientational_entropy(grid, normalized)
    excluded = 0.5 * density**2 * excluded_volume
    total = ideal_mixing + orientational + excluded
    return Chapter6CylinderMixingEntropyState(
        number_density=density,
        cylinder_length=length,
        cylinder_diameter=diameter,
        orientation_averaged_excluded_volume=excluded_volume,
        ideal_mixing_free_energy_density=float(ideal_mixing),
        orientational_entropy_density=float(orientational),
        excluded_volume_free_energy_density=float(excluded),
        total_free_energy_density=float(total),
    )


def diagnose_chapter6_orientation_limit_ledger(
    grid: AngularGrid,
    kappa_values: tuple[float, ...],
    number_density: float,
    cylinder_length: float,
    cylinder_diameter: float,
    azimuth_points: int = 192,
) -> Chapter6OrientationLimitLedger:
    """Trace arbitrary-orientation cylinder entropy from isotropic to aligned."""

    if len(kappa_values) == 0:
        raise ValueError("kappa_values must be nonempty")
    kappas = tuple(float(value) for value in kappa_values)
    if any(not np.isfinite(value) or value < 0.0 for value in kappas):
        raise ValueError("kappa_values must be finite and nonnegative")
    if tuple(sorted(kappas)) != kappas:
        raise ValueError("kappa_values must be sorted")

    density = _validate_positive_finite(number_density, "number_density")
    length = _validate_positive_finite(cylinder_length, "cylinder_length")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    mode = legendre_p2(grid.nodes)
    parallel_limit = parallel_cylinder_excluded_volume(length, diameter)

    points = []
    for kappa in kappas:
        distribution = boltzmann_odf(grid, -kappa * mode)
        state = cylinder_mixing_entropy_state(
            grid,
            distribution,
            number_density=density,
            cylinder_length=length,
            cylinder_diameter=diameter,
            azimuth_points=azimuth_points,
        )
        angular_average = state.orientation_averaged_excluded_volume / (
            2.0 * length**2 * diameter
        )
        points.append(
            Chapter6OrientationLimitLedgerPoint(
                kappa=float(kappa),
                angular_excluded_volume_average=float(angular_average),
                orientation_averaged_excluded_volume=(
                    state.orientation_averaged_excluded_volume
                ),
                excluded_volume_free_energy_density=(
                    state.excluded_volume_free_energy_density
                ),
                orientational_entropy_per_particle=float(
                    state.orientational_entropy_density / density
                ),
                orientational_entropy_density=state.orientational_entropy_density,
                order_parameter=float(integrate(grid, distribution * mode)),
                parallel_limit_excess_volume=parallel_limit,
            )
        )

    angular = np.asarray(
        [point.angular_excluded_volume_average for point in points],
        dtype=float,
    )
    entropy = np.asarray(
        [point.orientational_entropy_per_particle for point in points],
        dtype=float,
    )
    excluded = np.asarray(
        [point.excluded_volume_free_energy_density for point in points],
        dtype=float,
    )
    isotropic_error = abs(float(angular[0]) - np.pi / 4.0)
    aligned_ratio = float(
        points[-1].orientation_averaged_excluded_volume
        / (2.0 * length**2 * diameter * np.pi / 4.0)
    )
    return Chapter6OrientationLimitLedger(
        points=tuple(points),
        limit_statement="isotropic pi/4 to aligned zero",
        isotropic_pi_over_four_error=float(isotropic_error),
        aligned_excluded_volume_ratio=aligned_ratio,
        excluded_volume_monotone_decreasing=bool(np.all(np.diff(excluded) < 0.0)),
        orientational_entropy_monotone_increasing=bool(
            np.all(np.diff(entropy) > 0.0)
        ),
    )


def chapter6_less_dilute_mixing_entropy_over_kb(
    cylinder_count: float,
    total_lattice_cells: float,
    excluded_cells_per_cylinder: float,
) -> float:
    """Return the Chapter 6 less-dilute rigid-body mixing entropy divided by kB."""

    count = _validate_positive_finite(cylinder_count, "cylinder_count")
    total_cells = _validate_positive_finite(total_lattice_cells, "total_lattice_cells")
    excluded_cells = _validate_positive_finite(
        excluded_cells_per_cylinder,
        "excluded_cells_per_cylinder",
    )
    remaining_cells = total_cells - count * excluded_cells
    if remaining_cells <= 0.0:
        raise ValueError(
            "total_lattice_cells must exceed cylinder_count * excluded_cells_per_cylinder"
        )
    return float(
        -count * np.log(count / total_cells)
        - (remaining_cells / excluded_cells) * np.log(remaining_cells / total_cells)
    )


def chapter6_effective_excluded_cell_entropy_bridge(
    grid: AngularGrid,
    distribution: np.ndarray,
    cylinder_count: float,
    solvent_cell_count: float,
    cylinder_length: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellEntropyBridge:
    """Bridge Chapter 6 aligned cell counting to arbitrary orientation.

    The aligned Chapter 6 less-dilute entropy uses `g(L) = 2L - 1`. The
    arbitrary-orientation correction adds the ODF-averaged Onsager excluded
    volume converted to solvent-cell units.
    """

    count = _validate_positive_finite(cylinder_count, "cylinder_count")
    solvent_cells = _validate_positive_finite(solvent_cell_count, "solvent_cell_count")
    length = _validate_positive_finite(cylinder_length, "cylinder_length")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    cell_volume = _validate_positive_finite(solvent_cell_volume, "solvent_cell_volume")
    normalized = normalize_odf(grid, distribution)

    total_cells = count * length + solvent_cells
    parallel_cells = 2.0 * length - 1.0
    if parallel_cells <= 0.0:
        raise ValueError("2 * cylinder_length - 1 must be positive")
    orientation_volume = orientation_averaged_excluded_volume(
        grid,
        normalized,
        cylinder_length=length,
        cylinder_diameter=diameter,
        azimuth_points=azimuth_points,
    )
    angular_cells = orientation_volume / cell_volume
    effective_cells = parallel_cells + angular_cells
    ideal_entropy = float(
        -count * np.log(count / total_cells)
        - solvent_cells * np.log(solvent_cells / total_cells)
    )
    aligned_entropy = chapter6_less_dilute_mixing_entropy_over_kb(
        count,
        total_cells,
        parallel_cells,
    )
    arbitrary_entropy = chapter6_less_dilute_mixing_entropy_over_kb(
        count,
        total_cells,
        effective_cells,
    )
    return Chapter6EffectiveExcludedCellEntropyBridge(
        cylinder_count=count,
        solvent_cell_count=solvent_cells,
        cylinder_length=length,
        cylinder_diameter=diameter,
        solvent_cell_volume=cell_volume,
        total_lattice_cells=float(total_cells),
        orientation_averaged_excluded_volume=float(orientation_volume),
        parallel_lattice_excluded_cells=float(parallel_cells),
        angular_excluded_cell_contribution=float(angular_cells),
        effective_excluded_cells=float(effective_cells),
        ideal_dilute_mixing_entropy_over_kb=ideal_entropy,
        aligned_chapter6_mixing_entropy_over_kb=aligned_entropy,
        parallel_lattice_mixing_entropy_over_kb=aligned_entropy,
        arbitrary_orientation_mixing_entropy_over_kb=arbitrary_entropy,
    )


def diagnose_chapter6_arbitrary_orientation_effective_entropy_functional(
    grid: AngularGrid,
    distribution: np.ndarray,
    cylinder_count: float,
    solvent_cell_count: float,
    cylinder_length: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    azimuth_points: int = 192,
) -> Chapter6ArbitraryOrientationEffectiveEntropyFunctional:
    """Expose the Chapter 6 arbitrary-orientation entropy as one formula ledger."""

    normalized = normalize_odf(grid, distribution)
    bridge = chapter6_effective_excluded_cell_entropy_bridge(
        grid=grid,
        distribution=normalized,
        cylinder_count=cylinder_count,
        solvent_cell_count=solvent_cell_count,
        cylinder_length=cylinder_length,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    count = bridge.cylinder_count
    orient_per_particle = orientational_entropy(grid, normalized)
    orient_free = float(count * orient_per_particle)
    orient_entropy = float(-orient_free)
    positional_entropy = bridge.arbitrary_orientation_mixing_entropy_over_kb
    total_entropy = float(positional_entropy + orient_entropy)
    positional_free = float(-positional_entropy)
    total_free = float(positional_free + orient_free)
    aligned_error = float(
        abs(
            bridge.arbitrary_orientation_mixing_entropy_over_kb
            - bridge.aligned_chapter6_mixing_entropy_over_kb
        )
    )

    return Chapter6ArbitraryOrientationEffectiveEntropyFunctional(
        closure_kind="chapter6_g_eff_arbitrary_orientation_entropy",
        entropy_formula="S/kB = S_pos[g_eff[f]]/kB - N int f log f",
        free_energy_formula="F/kBT = -S_pos[g_eff[f]]/kB + N int f log f",
        bridge=bridge,
        cylinder_count=count,
        orientational_entropy_per_particle=float(orient_per_particle),
        orientational_entropy_over_kb=orient_entropy,
        orientational_free_energy_over_kbt=orient_free,
        positional_mixing_entropy_over_kb=float(positional_entropy),
        total_entropy_over_kb=total_entropy,
        positional_free_energy_over_kbt=positional_free,
        total_free_energy_over_kbt=total_free,
        parallel_lattice_excluded_cells=bridge.parallel_lattice_excluded_cells,
        angular_excluded_cell_contribution=bridge.angular_excluded_cell_contribution,
        effective_excluded_cells=bridge.effective_excluded_cells,
        aligned_positional_entropy_error=aligned_error,
        limit_statement=(
            "isotropic adds pi/4 angular cells; aligned recovers Chapter 6 "
            "positional entropy"
        ),
        interpretation=(
            "The Chapter 6 aligned-cylinder entropy is extended by replacing "
            "the aligned excluded-cell count with g_eff[f] and adding the "
            "standard orientational relative-entropy free-energy term. The "
            "positional part recovers the aligned formula when the angular "
            "excluded-volume average vanishes."
        ),
    )


def chapter6_effective_excluded_cell_thermodynamic_bridge(
    grid: AngularGrid,
    distribution: np.ndarray,
    cylinder_count: float,
    solvent_cell_count: float,
    cylinder_length: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellThermodynamicBridge:
    """Return `F -> mu, Pi` for the Chapter 6 effective-cell bridge.

    The derivative is taken with respect to cylinder count at fixed solvent
    cell count, ODF, and `g_eff`.
    """

    bridge = chapter6_effective_excluded_cell_entropy_bridge(
        grid,
        distribution,
        cylinder_count=cylinder_count,
        solvent_cell_count=solvent_cell_count,
        cylinder_length=cylinder_length,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    count = bridge.cylinder_count
    length = bridge.cylinder_length
    total_cells = bridge.total_lattice_cells
    excluded_cells = bridge.effective_excluded_cells
    remaining_cells = total_cells - count * excluded_cells
    d_remaining_d_count = length - excluded_cells

    free_energy = float(-bridge.arbitrary_orientation_mixing_entropy_over_kb)
    chemical_potential = float(
        np.log(count / total_cells)
        + 1.0
        - count * length / total_cells
        + (
            d_remaining_d_count / excluded_cells
            * np.log(remaining_cells / total_cells)
        )
        + d_remaining_d_count / excluded_cells
        - remaining_cells * length / (excluded_cells * total_cells)
    )
    pressure_proxy = float(count * chemical_potential - free_energy)
    return Chapter6EffectiveExcludedCellThermodynamicBridge(
        bridge=bridge,
        free_energy_over_kbt=free_energy,
        cylinder_chemical_potential_over_kbt=chemical_potential,
        osmotic_pressure_proxy_over_kbt=pressure_proxy,
    )


def chapter6_effective_excluded_cell_mixture_thermodynamic_state(
    grid: AngularGrid,
    distribution: np.ndarray,
    cylinder_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellMixtureThermodynamicState:
    """Return length-resolved `F -> mu_l, Pi` for the effective-cell bridge.

    This first mixture closure uses a common ODF and a species-specific
    excluded-cell count

        g_l[f] = 2 L_l - 1 + 2 L_l^2 D <|sin gamma|>_f / v_cell.

    The Chapter 6 less-dilute entropy is generalized by using
    `G = sum_l N_l g_l` and `gbar = G / sum_l N_l`.
    """

    lengths, counts = _validate_polydisperse_state(cylinder_lengths, cylinder_counts)
    solvent_cells = _validate_positive_finite(solvent_cell_count, "solvent_cell_count")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    cell_volume = _validate_positive_finite(solvent_cell_volume, "solvent_cell_volume")
    normalized = normalize_odf(grid, distribution)
    field = onsager_field(
        grid,
        normalized,
        azimuth_points=azimuth_points,
    )
    angular_average = float(integrate(grid, normalized * field))

    parallel_cells = 2.0 * lengths - 1.0
    if np.any(parallel_cells <= 0.0):
        raise ValueError("2 * cylinder_lengths - 1 must be positive")
    angular_cells = 2.0 * lengths**2 * diameter * angular_average / cell_volume
    effective_cells = parallel_cells + angular_cells

    total_count = float(np.sum(counts))
    total_cells = float(solvent_cells + np.dot(counts, lengths))
    total_excluded = float(np.dot(counts, effective_cells))
    remaining_cells = total_cells - total_excluded
    if remaining_cells <= 0.0:
        raise ValueError(
            "total_lattice_cells must exceed total effective excluded cells"
        )
    average_excluded = float(total_excluded / total_count)
    entropy = float(
        -np.sum(counts * np.log(counts / total_cells))
        - (remaining_cells / average_excluded)
        * np.log(remaining_cells / total_cells)
    )
    free_energy = float(-entropy)

    chemical_potentials = []
    log_remaining_ratio = np.log(remaining_cells / total_cells)
    quotient = total_count * remaining_cells / total_excluded
    for index, (length, excluded_cells) in enumerate(zip(lengths, effective_cells)):
        d_remaining = length - excluded_cells
        d_quotient = (
            (remaining_cells + total_count * d_remaining) / total_excluded
            - total_count
            * remaining_cells
            * excluded_cells
            / total_excluded**2
        )
        d_log_ratio = d_remaining / remaining_cells - length / total_cells
        ideal_derivative = (
            np.log(counts[index] / total_cells)
            + 1.0
            - total_count * length / total_cells
        )
        chemical_potentials.append(
            float(ideal_derivative + d_quotient * log_remaining_ratio + quotient * d_log_ratio)
        )
    chemical_potentials = np.asarray(chemical_potentials, dtype=float)
    pressure_proxy = float(np.dot(counts, chemical_potentials) - free_energy)
    return Chapter6EffectiveExcludedCellMixtureThermodynamicState(
        cylinder_lengths=lengths.copy(),
        cylinder_counts=counts.copy(),
        solvent_cell_count=solvent_cells,
        cylinder_diameter=diameter,
        solvent_cell_volume=cell_volume,
        angular_excluded_volume_average=angular_average,
        parallel_lattice_excluded_cells_by_length=parallel_cells.copy(),
        angular_excluded_cell_contribution_by_length=angular_cells.copy(),
        effective_excluded_cells_by_length=effective_cells.copy(),
        total_cylinder_count=total_count,
        total_lattice_cells=total_cells,
        total_excluded_cells=total_excluded,
        average_excluded_cells=average_excluded,
        arbitrary_orientation_mixing_entropy_over_kb=entropy,
        free_energy_over_kbt=free_energy,
        cylinder_chemical_potentials_over_kbt=chemical_potentials,
        osmotic_pressure_proxy_over_kbt=pressure_proxy,
    )


def chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
    grid: AngularGrid,
    distributions: np.ndarray,
    cylinder_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixThermodynamicState:
    """Return pair-matrix `F -> mu_l, Pi` for Chapter 6 effective cells.

    The pair excluded-cell count is

        g_lm = L_l + L_m - 1 + 2 L_l L_m D <|sin gamma|>_lm / v_cell.

    The total excluded cells use the composition-averaged pair count:

        G = (n^T g n) / sum_l n_l.
    """

    lengths, counts = _validate_polydisperse_state(cylinder_lengths, cylinder_counts)
    solvent_cells = _validate_positive_finite(solvent_cell_count, "solvent_cell_count")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    cell_volume = _validate_positive_finite(solvent_cell_volume, "solvent_cell_volume")
    normalized = _normalize_length_distributions(grid, distributions, len(lengths))

    kernel = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)
    pair_averages = np.empty((len(lengths), len(lengths)), dtype=float)
    for row in range(len(lengths)):
        weighted_row = normalized[row] * grid.weights
        for column in range(len(lengths)):
            field = np.sum(kernel * normalized[column][None, :], axis=1)
            pair_averages[row, column] = float(np.sum(weighted_row * field))
    pair_averages = 0.5 * (pair_averages + pair_averages.T)

    parallel_cells = lengths[:, None] + lengths[None, :] - 1.0
    if np.any(parallel_cells <= 0.0):
        raise ValueError("L_l + L_m - 1 must be positive for all retained lengths")
    angular_cells = (
        2.0
        * lengths[:, None]
        * lengths[None, :]
        * diameter
        * pair_averages
        / cell_volume
    )
    pair_cells = parallel_cells + angular_cells

    total_count = float(np.sum(counts))
    total_cells = float(solvent_cells + np.dot(counts, lengths))
    pair_quadratic = float(counts @ pair_cells @ counts)
    total_excluded = float(pair_quadratic / total_count)
    remaining_cells = total_cells - total_excluded
    if remaining_cells <= 0.0:
        raise ValueError(
            "total_lattice_cells must exceed composition-averaged excluded cells"
        )
    average_excluded = float(total_excluded / total_count)
    entropy = float(
        -np.sum(counts * np.log(counts / total_cells))
        - (remaining_cells / average_excluded)
        * np.log(remaining_cells / total_cells)
    )
    free_energy = float(-entropy)

    log_remaining_ratio = np.log(remaining_cells / total_cells)
    quotient = remaining_cells / average_excluded
    chemical_potentials = []
    pair_times_counts = pair_cells @ counts
    for index, length in enumerate(lengths):
        d_pair_quadratic = 2.0 * pair_times_counts[index]
        d_total_excluded = (
            d_pair_quadratic * total_count - pair_quadratic
        ) / total_count**2
        d_average_excluded = (
            d_total_excluded * total_count - total_excluded
        ) / total_count**2
        d_remaining = length - d_total_excluded
        d_quotient = (
            d_remaining * average_excluded
            - remaining_cells * d_average_excluded
        ) / average_excluded**2
        d_log_ratio = d_remaining / remaining_cells - length / total_cells
        ideal_derivative = (
            np.log(counts[index] / total_cells)
            + 1.0
            - total_count * length / total_cells
        )
        chemical_potentials.append(
            float(ideal_derivative + d_quotient * log_remaining_ratio + quotient * d_log_ratio)
        )
    chemical_potentials = np.asarray(chemical_potentials, dtype=float)
    pressure_proxy = float(np.dot(counts, chemical_potentials) - free_energy)
    return Chapter6EffectiveExcludedCellPairMatrixThermodynamicState(
        cylinder_lengths=lengths.copy(),
        cylinder_counts=counts.copy(),
        distributions=normalized.copy(),
        solvent_cell_count=solvent_cells,
        cylinder_diameter=diameter,
        solvent_cell_volume=cell_volume,
        pair_angular_excluded_volume_average=pair_averages.copy(),
        pair_parallel_lattice_excluded_cells=parallel_cells.copy(),
        pair_angular_excluded_cell_contribution=angular_cells.copy(),
        pair_excluded_cell_matrix=pair_cells.copy(),
        total_cylinder_count=total_count,
        total_lattice_cells=total_cells,
        total_pair_excluded_cells=total_excluded,
        average_excluded_cells=average_excluded,
        arbitrary_orientation_mixing_entropy_over_kb=entropy,
        free_energy_over_kbt=free_energy,
        cylinder_chemical_potentials_over_kbt=chemical_potentials,
        osmotic_pressure_proxy_over_kbt=pressure_proxy,
    )


def chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
    grid: AngularGrid,
    distributions: np.ndarray,
    cylinder_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative:
    """Return ODF Euler fields for the pair-matrix effective-cell free energy."""

    state = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
        grid,
        distributions,
        cylinder_counts=cylinder_counts,
        cylinder_lengths=cylinder_lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    counts = state.cylinder_counts
    lengths = state.cylinder_lengths
    total_count = state.total_cylinder_count
    remaining_cells = state.total_lattice_cells - state.total_pair_excluded_cells
    average_excluded = state.average_excluded_cells
    log_remaining_ratio = np.log(remaining_cells / state.total_lattice_cells)
    quotient = remaining_cells / average_excluded
    pair_quadratic = state.total_pair_excluded_cells * total_count

    d_remaining = -1.0 / total_count
    d_average_excluded = 1.0 / total_count**2
    d_quotient = (
        d_remaining * average_excluded
        - remaining_cells * d_average_excluded
    ) / average_excluded**2
    d_log_ratio = d_remaining / remaining_cells
    d_free_energy_d_pair_quadratic = float(
        d_quotient * log_remaining_ratio + quotient * d_log_ratio
    )
    if not np.isfinite(pair_quadratic):
        raise ValueError("pair quadratic must be finite")

    kernel = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)
    fields = []
    for row, (length, count) in enumerate(zip(lengths, counts)):
        field = np.zeros_like(grid.nodes, dtype=float)
        for column, (other_length, other_count) in enumerate(zip(lengths, counts)):
            kernel_field = np.sum(
                kernel * state.distributions[column][None, :],
                axis=1,
            )
            coefficient = (
                2.0
                * length
                * other_length
                * state.cylinder_diameter
                / state.solvent_cell_volume
            )
            field += other_count * coefficient * kernel_field
        fields.append(2.0 * count * d_free_energy_d_pair_quadratic * field)
    euler_fields = np.vstack(fields)
    gauge_constants = np.asarray(
        [
            integrate(grid, distribution * field)
            for distribution, field in zip(state.distributions, euler_fields)
        ],
        dtype=float,
    )
    stationarity_residuals = euler_fields - gauge_constants[:, None]
    return Chapter6EffectiveExcludedCellPairMatrixVariationalDerivative(
        state=state,
        d_free_energy_d_pair_quadratic=d_free_energy_d_pair_quadratic,
        euler_fields=euler_fields,
        gauge_constants=gauge_constants,
        stationarity_residuals=stationarity_residuals,
        max_stationarity_residual=float(np.max(np.abs(stationarity_residuals))),
    )


def chapter6_effective_excluded_cell_pair_matrix_phase_residual(
    isotropic: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState,
    nematic: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState,
) -> Chapter6LengthDependentCylinderPhaseResidual:
    """Compare two pair-matrix effective-cell phases at the thermodynamic level."""

    if isotropic.cylinder_lengths.shape != nematic.cylinder_lengths.shape or not np.allclose(
        isotropic.cylinder_lengths,
        nematic.cylinder_lengths,
    ):
        raise ValueError("phase lengths must match")
    chemical_residuals = (
        nematic.cylinder_chemical_potentials_over_kbt
        - isotropic.cylinder_chemical_potentials_over_kbt
    )
    isotropic_mean_length = float(
        np.dot(isotropic.cylinder_lengths, isotropic.cylinder_counts)
        / np.sum(isotropic.cylinder_counts)
    )
    nematic_mean_length = float(
        np.dot(nematic.cylinder_lengths, nematic.cylinder_counts)
        / np.sum(nematic.cylinder_counts)
    )
    return Chapter6LengthDependentCylinderPhaseResidual(
        lengths=isotropic.cylinder_lengths.copy(),
        chemical_potential_residuals=chemical_residuals,
        max_chemical_potential_residual=float(np.max(np.abs(chemical_residuals))),
        pressure_residual=float(
            nematic.osmotic_pressure_proxy_over_kbt
            - isotropic.osmotic_pressure_proxy_over_kbt
        ),
        isotropic_mean_length=isotropic_mean_length,
        nematic_mean_length=nematic_mean_length,
        fractionation_ratio=float(nematic_mean_length / isotropic_mean_length),
    )


def evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
    grid: AngularGrid,
    cloud_distributions: np.ndarray,
    cloud_counts: np.ndarray,
    shadow_distributions: np.ndarray,
    shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixCoupledResidual:
    """Evaluate phase and ODF residuals for a pair-matrix two-phase state."""

    cloud_derivative = (
        chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
            grid,
            cloud_distributions,
            cylinder_counts=cloud_counts,
            cylinder_lengths=cylinder_lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )
    )
    shadow_derivative = (
        chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
            grid,
            shadow_distributions,
            cylinder_counts=shadow_counts,
            cylinder_lengths=cylinder_lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )
    )
    phase = chapter6_effective_excluded_cell_pair_matrix_phase_residual(
        cloud_derivative.state,
        shadow_derivative.state,
    )
    max_phase = float(
        max(abs(phase.pressure_residual), phase.max_chemical_potential_residual)
    )
    vector = np.concatenate(
        [
            np.array([phase.pressure_residual], dtype=float),
            phase.chemical_potential_residuals,
            cloud_derivative.stationarity_residuals.ravel(),
            shadow_derivative.stationarity_residuals.ravel(),
        ]
    )
    return Chapter6EffectiveExcludedCellPairMatrixCoupledResidual(
        cloud=cloud_derivative.state,
        shadow=shadow_derivative.state,
        cloud_derivative=cloud_derivative,
        shadow_derivative=shadow_derivative,
        phase_residual=phase,
        residual_vector=vector.copy(),
        max_phase_residual=max_phase,
        max_cloud_stationarity_residual=(
            cloud_derivative.max_stationarity_residual
        ),
        max_shadow_stationarity_residual=(
            shadow_derivative.max_stationarity_residual
        ),
        max_abs_residual=float(np.max(np.abs(vector))),
    )


def chapter6_effective_excluded_cell_pair_matrix_natural_iteration_step(
    grid: AngularGrid,
    distributions: np.ndarray,
    cylinder_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    damping: float = 1.0,
    azimuth_points: int = 192,
) -> np.ndarray:
    """Take one damped natural step for the pair-matrix effective-cell ODFs."""

    damping = float(damping)
    if not np.isfinite(damping) or not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")
    derivative = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        distributions,
        cylinder_counts=cylinder_counts,
        cylinder_lengths=cylinder_lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    updated = []
    for distribution, residual in zip(
        derivative.state.distributions,
        derivative.stationarity_residuals,
    ):
        candidate = distribution - damping * residual
        if np.any(candidate <= 0.0):
            candidate = np.maximum(candidate, 1e-300)
        updated.append(
            normalize_odf(
                grid,
                candidate,
            )
        )
    return np.vstack(updated)


def solve_chapter6_effective_excluded_cell_pair_matrix_odf(
    grid: AngularGrid,
    initial_distributions: np.ndarray,
    cylinder_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    damping: float = 0.25,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixODFIterationResult:
    """Relax pair-matrix effective-cell ODFs at fixed counts and lengths."""

    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    lengths, counts = _validate_polydisperse_state(cylinder_lengths, cylinder_counts)
    current = _normalize_length_distributions(
        grid,
        initial_distributions,
        len(lengths),
    )
    derivative = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        current,
        cylinder_counts=counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    free_energy_history = [derivative.state.free_energy_over_kbt]
    stationarity_history = [derivative.max_stationarity_residual]
    step_history = [float("inf")]
    converged = False

    for _ in range(max_iterations):
        updated = chapter6_effective_excluded_cell_pair_matrix_natural_iteration_step(
            grid,
            current,
            cylinder_counts=counts,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            damping=damping,
            azimuth_points=azimuth_points,
        )
        step_residual = float(np.max(np.abs(updated - current)))
        current = updated
        derivative = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
            grid,
            current,
            cylinder_counts=counts,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )
        free_energy_history.append(derivative.state.free_energy_over_kbt)
        stationarity_history.append(derivative.max_stationarity_residual)
        step_history.append(step_residual)
        if step_residual < tolerance:
            converged = True
            break

    return Chapter6EffectiveExcludedCellPairMatrixODFIterationResult(
        distributions=current.copy(),
        free_energy_history=tuple(free_energy_history),
        stationarity_residual_history=tuple(stationarity_history),
        step_residual_history=tuple(step_history),
        iterations=len(step_history) - 1,
        converged=converged,
    )


def diagnose_chapter6_arbitrary_orientation_entropy_closure(
    grid: AngularGrid,
    distributions: np.ndarray,
    cylinder_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    damping: float = 0.25,
    relaxation_steps: int = 4,
    azimuth_points: int = 192,
) -> Chapter6ArbitraryOrientationEntropyClosureLedger:
    """Diagnose the Chapter 6 arbitrary-orientation entropy ODF closure."""

    if relaxation_steps < 1:
        raise ValueError("relaxation_steps must be at least 1")
    initial = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        distributions,
        cylinder_counts=cylinder_counts,
        cylinder_lengths=cylinder_lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    relaxation = solve_chapter6_effective_excluded_cell_pair_matrix_odf(
        grid,
        distributions,
        cylinder_counts=cylinder_counts,
        cylinder_lengths=cylinder_lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        damping=damping,
        tolerance=0.0 + np.finfo(float).tiny,
        max_iterations=relaxation_steps,
        azimuth_points=azimuth_points,
    )
    relaxed = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        relaxation.distributions,
        cylinder_counts=cylinder_counts,
        cylinder_lengths=cylinder_lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    pair_matrix = initial.state.pair_excluded_cell_matrix
    asymmetry = float(np.max(np.abs(pair_matrix - pair_matrix.T)))
    return Chapter6ArbitraryOrientationEntropyClosureLedger(
        closure_kind="chapter6_arbitrary_orientation_entropy_closure",
        initial=initial,
        relaxed=relaxed,
        relaxation=relaxation,
        pair_angular_excluded_volume_average=(
            initial.state.pair_angular_excluded_volume_average.copy()
        ),
        pair_parallel_lattice_excluded_cells=(
            initial.state.pair_parallel_lattice_excluded_cells.copy()
        ),
        pair_angular_excluded_cell_contribution=(
            initial.state.pair_angular_excluded_cell_contribution.copy()
        ),
        pair_excluded_cell_matrix=pair_matrix.copy(),
        max_pair_matrix_asymmetry=asymmetry,
        initial_free_energy_over_kbt=initial.state.free_energy_over_kbt,
        relaxed_free_energy_over_kbt=relaxed.state.free_energy_over_kbt,
        free_energy_reduction=float(
            initial.state.free_energy_over_kbt - relaxed.state.free_energy_over_kbt
        ),
        initial_max_stationarity_residual=initial.max_stationarity_residual,
        relaxed_max_stationarity_residual=relaxed.max_stationarity_residual,
        relaxed_distributions=relaxation.distributions.copy(),
        next_problem="couple_arbitrary_orientation_entropy_to_cloud_shadow_root",
        interpretation=(
            "This ledger writes the Chapter 6 arbitrary-orientation cylinder "
            "entropy as a pair excluded-cell matrix and reports the associated "
            "ODF Euler residual before and after fixed-count natural "
            "relaxation. It is a single-phase closure diagnostic, not a full "
            "two-phase cloud-shadow solve."
        ),
    )


def chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step(
    grid: AngularGrid,
    distributions: np.ndarray,
    cylinder_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    damping: float = 1.0,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectionStep:
    """Take a damped ODF step that lowers the Euler residual norm."""

    requested_damping = float(damping)
    if not np.isfinite(requested_damping) or not 0.0 < requested_damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")
    initial = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
        grid,
        distributions,
        cylinder_counts=cylinder_counts,
        cylinder_lengths=cylinder_lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    initial_distributions = initial.state.distributions.copy()
    corrected = initial
    corrected_distributions = initial_distributions.copy()
    accepted_damping = 0.0
    accepted = False

    for trial_damping in (
        requested_damping,
        requested_damping * 0.5,
        requested_damping * 0.25,
        requested_damping * 0.125,
        requested_damping * 0.0625,
        requested_damping * 0.03125,
        requested_damping * 0.015625,
    ):
        candidate = []
        for distribution, residual in zip(
            initial_distributions,
            initial.stationarity_residuals,
        ):
            row = distribution + trial_damping * residual
            row = np.maximum(row, 1e-300)
            candidate.append(normalize_odf(grid, row))
        candidate = np.vstack(candidate)
        trial = chapter6_effective_excluded_cell_pair_matrix_variational_derivative(
            grid,
            candidate,
            cylinder_counts=cylinder_counts,
            cylinder_lengths=cylinder_lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )
        if trial.max_stationarity_residual < initial.max_stationarity_residual:
            corrected = trial
            corrected_distributions = candidate.copy()
            accepted_damping = float(trial_damping)
            accepted = True
            break

    reduction = float(
        initial.max_stationarity_residual - corrected.max_stationarity_residual
    )
    free_energy_cost = float(
        corrected.state.free_energy_over_kbt - initial.state.free_energy_over_kbt
    )
    return Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectionStep(
        initial=initial,
        corrected=corrected,
        step_kind="pair_matrix_stationarity_residual_correction_step",
        initial_distributions=initial_distributions.copy(),
        corrected_distributions=corrected_distributions.copy(),
        requested_damping=requested_damping,
        accepted_damping=accepted_damping,
        accepted=accepted,
        initial_max_stationarity_residual=initial.max_stationarity_residual,
        corrected_max_stationarity_residual=corrected.max_stationarity_residual,
        stationarity_residual_reduction=reduction,
        initial_free_energy_over_kbt=initial.state.free_energy_over_kbt,
        corrected_free_energy_over_kbt=corrected.state.free_energy_over_kbt,
        free_energy_cost=free_energy_cost,
        next_problem="iterate_stationarity_corrector_or_build_coupled_newton",
        interpretation=(
            "This step moves along the positive Euler-residual direction and "
            "accepts the first damped candidate that lowers the projected "
            "stationarity residual. It is intentionally separate from the "
            "energy-descent natural step because the two objectives point in "
            "opposite directions for this Chapter 6 effective-cell ledger."
        ),
    )


def iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_once(
    grid: AngularGrid,
    cloud_distributions: np.ndarray,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    shadow_distributions: np.ndarray | None = None,
    odf_damping: float = 1.0,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectedCloudShadowStep:
    """Take a fixed-ODF counts root followed by ODF residual correction."""

    lengths = np.asarray(cylinder_lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("cylinder_lengths must be a nonempty one-dimensional array")
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        len(lengths),
    )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow_counts = np.asarray(initial_shadow_counts, dtype=float)
    if shadow_counts.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")
    if np.any(~np.isfinite(shadow_counts)) or np.any(shadow_counts <= 0.0):
        raise ValueError("initial_shadow_counts must be finite and positive")
    cloud_odfs = _normalize_length_distributions(
        grid,
        cloud_distributions,
        len(lengths),
    )
    if shadow_distributions is None:
        shadow_odfs = cloud_odfs.copy()
    else:
        shadow_odfs = _normalize_length_distributions(
            grid,
            shadow_distributions,
            len(lengths),
        )

    initial = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_odfs,
        cloud_counts=cloud_total * parent_fractions,
        shadow_distributions=shadow_odfs,
        shadow_counts=shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    root = solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root(
        grid,
        cloud_odfs,
        parent_number_fractions=parent_fractions,
        initial_cloud_total_count=cloud_total,
        initial_shadow_counts=shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        shadow_distributions=shadow_odfs,
        root_tolerance=root_tolerance,
        root_max_iterations=root_max_iterations,
        jacobian_step=jacobian_step,
        azimuth_points=azimuth_points,
    )
    root_coupled = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_odfs,
        cloud_counts=root.cloud_counts,
        shadow_distributions=shadow_odfs,
        shadow_counts=root.shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    cloud_correction = chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step(
        grid,
        cloud_odfs,
        cylinder_counts=root.cloud_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        damping=odf_damping,
        azimuth_points=azimuth_points,
    )
    shadow_correction = chapter6_effective_excluded_cell_pair_matrix_stationarity_correction_step(
        grid,
        shadow_odfs,
        cylinder_counts=root.shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        damping=odf_damping,
        azimuth_points=azimuth_points,
    )
    corrected = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_correction.corrected_distributions,
        cloud_counts=root.cloud_counts,
        shadow_distributions=shadow_correction.corrected_distributions,
        shadow_counts=root.shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    return Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectedCloudShadowStep(
        initial=initial,
        root=root,
        root_coupled=root_coupled,
        cloud_correction=cloud_correction,
        shadow_correction=shadow_correction,
        corrected=corrected,
        step_kind="pair_matrix_cloud_shadow_stationarity_corrected_step",
        next_problem="build_full_pair_matrix_cloud_shadow_odf_newton",
        interpretation=(
            "This diagnostic links the fixed-ODF cloud-shadow count root to "
            "the pair-matrix ODF residual corrector. It reduces cloud and "
            "shadow stationarity residuals at fixed root counts, but it is "
            "still a split step rather than a simultaneous counts/ODF Newton "
            "solve."
        ),
    )


def iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_split(
    grid: AngularGrid,
    cloud_distributions: np.ndarray,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    shadow_distributions: np.ndarray | None = None,
    odf_damping: float = 1.0,
    max_iterations: int = 3,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
    convergence_tolerance: float = 1e-8,
) -> Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectedSplitIteration:
    """Iterate the split cloud-shadow count root and ODF residual corrector."""

    max_iterations = int(max_iterations)
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    tolerance = float(convergence_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("convergence_tolerance must be finite and positive")
    lengths = np.asarray(cylinder_lengths, dtype=float)
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        len(lengths),
    )
    cloud_odfs = _normalize_length_distributions(
        grid,
        cloud_distributions,
        len(lengths),
    )
    if shadow_distributions is None:
        shadow_odfs = cloud_odfs.copy()
    else:
        shadow_odfs = _normalize_length_distributions(
            grid,
            shadow_distributions,
            len(lengths),
        )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow_counts = np.asarray(initial_shadow_counts, dtype=float)
    if shadow_counts.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")

    initial = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_odfs,
        cloud_counts=cloud_total * parent_fractions,
        shadow_distributions=shadow_odfs,
        shadow_counts=shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    steps = []
    history = [initial.max_abs_residual]
    phase_history = [initial.max_phase_residual]
    cloud_stationarity_history = [initial.max_cloud_stationarity_residual]
    shadow_stationarity_history = [initial.max_shadow_stationarity_residual]
    final = initial
    termination_reason = "max_iterations"
    converged = False

    for _ in range(max_iterations):
        try:
            step = iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_stationarity_corrected_once(
                grid,
                cloud_distributions=cloud_odfs,
                parent_number_fractions=parent_fractions,
                initial_cloud_total_count=cloud_total,
                initial_shadow_counts=shadow_counts,
                cylinder_lengths=lengths,
                solvent_cell_count=solvent_cell_count,
                cylinder_diameter=cylinder_diameter,
                solvent_cell_volume=solvent_cell_volume,
                shadow_distributions=shadow_odfs,
                odf_damping=odf_damping,
                root_tolerance=root_tolerance,
                root_max_iterations=root_max_iterations,
                jacobian_step=jacobian_step,
                azimuth_points=azimuth_points,
            )
        except ValueError:
            termination_reason = "root_failed"
            break
        steps.append(step)
        final = step.corrected
        history.append(final.max_abs_residual)
        phase_history.append(final.max_phase_residual)
        cloud_stationarity_history.append(final.max_cloud_stationarity_residual)
        shadow_stationarity_history.append(final.max_shadow_stationarity_residual)
        if final.max_abs_residual < tolerance:
            converged = True
            termination_reason = "converged"
            break
        cloud_odfs = final.cloud.distributions.copy()
        shadow_odfs = final.shadow.distributions.copy()
        cloud_total = float(np.sum(step.root.cloud_counts))
        shadow_counts = step.root.shadow_counts.copy()

    return Chapter6EffectiveExcludedCellPairMatrixStationarityCorrectedSplitIteration(
        iteration_kind="pair_matrix_cloud_shadow_stationarity_corrected_split_iteration",
        steps=tuple(steps),
        initial=initial,
        final=final,
        initial_max_abs_residual=initial.max_abs_residual,
        final_max_abs_residual=final.max_abs_residual,
        corrected_max_abs_residual_history=np.asarray(history, dtype=float),
        corrected_phase_residual_history=np.asarray(phase_history, dtype=float),
        corrected_cloud_stationarity_history=np.asarray(
            cloud_stationarity_history,
            dtype=float,
        ),
        corrected_shadow_stationarity_history=np.asarray(
            shadow_stationarity_history,
            dtype=float,
        ),
        iterations=len(steps),
        converged=converged,
        termination_reason=termination_reason,
        next_problem="replace_split_iteration_with_coupled_newton",
        interpretation=(
            "This diagnostic repeats the split Chapter 6 pair-matrix "
            "cloud-shadow count root followed by fixed-count ODF residual "
            "correction. It records where the split iteration improves the "
            "coupled residual and where the next fixed-ODF root leaves the "
            "feasible excluded-cell domain."
        ),
    )


def _chapter6_p2_boltzmann_distributions(
    grid: AngularGrid,
    strengths: np.ndarray,
) -> np.ndarray:
    strengths = np.asarray(strengths, dtype=float)
    if strengths.ndim != 1 or np.any(~np.isfinite(strengths)):
        raise ValueError("P2 strengths must be a finite one-dimensional array")
    mode = legendre_p2(grid.nodes)
    return np.vstack([boltzmann_odf(grid, -strength * mode) for strength in strengths])


def _validate_even_legendre_modes(mode_degrees: np.ndarray) -> np.ndarray:
    modes = np.asarray(mode_degrees, dtype=int)
    if modes.ndim != 1 or len(modes) == 0:
        raise ValueError("mode_degrees must be a nonempty one-dimensional array")
    if np.any(modes < 2) or np.any(modes % 2 != 0):
        raise ValueError("mode_degrees must contain positive even Legendre degrees")
    if len(np.unique(modes)) != len(modes):
        raise ValueError("mode_degrees must not contain duplicates")
    return modes


def _chapter6_multimode_boltzmann_distributions(
    grid: AngularGrid,
    mode_degrees: np.ndarray,
    strengths: np.ndarray,
) -> np.ndarray:
    modes = _validate_even_legendre_modes(mode_degrees)
    strengths = np.asarray(strengths, dtype=float)
    if strengths.ndim != 2 or strengths.shape[1] != len(modes):
        raise ValueError("mode strengths must have shape (len(lengths), len(mode_degrees))")
    if np.any(~np.isfinite(strengths)):
        raise ValueError("mode strengths must be finite")
    basis = np.vstack(
        [
            np.polynomial.legendre.Legendre.basis(int(mode))(grid.nodes)
            for mode in modes
        ]
    )
    return np.vstack(
        [
            boltzmann_odf(grid, -(coefficients @ basis))
            for coefficients in strengths
        ]
    )


def solve_chapter6_effective_excluded_cell_pair_matrix_multimode_coupled_corrector(
    grid: AngularGrid,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    mode_degrees: np.ndarray,
    initial_cloud_mode_strengths: np.ndarray | None = None,
    initial_shadow_mode_strengths: np.ndarray | None = None,
    max_iterations: int = 8,
    root_tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixMultimodeCoupledCorrector:
    """Solve a simultaneous count/even-Legendre ODF least-squares corrector."""

    lengths = np.asarray(cylinder_lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("cylinder_lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("cylinder_lengths must be finite and positive")
    length_count = len(lengths)
    modes = _validate_even_legendre_modes(mode_degrees)
    mode_count = len(modes)
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        length_count,
    )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow_counts = np.asarray(initial_shadow_counts, dtype=float)
    if shadow_counts.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")
    if np.any(~np.isfinite(shadow_counts)) or np.any(shadow_counts <= 0.0):
        raise ValueError("initial_shadow_counts must be finite and positive")

    shape = (length_count, mode_count)
    if initial_cloud_mode_strengths is None:
        cloud_strengths = np.zeros(shape, dtype=float)
    else:
        cloud_strengths = np.asarray(initial_cloud_mode_strengths, dtype=float)
    if initial_shadow_mode_strengths is None:
        shadow_strengths = np.zeros(shape, dtype=float)
    else:
        shadow_strengths = np.asarray(initial_shadow_mode_strengths, dtype=float)
    if cloud_strengths.shape != shape:
        raise ValueError("initial_cloud_mode_strengths has the wrong shape")
    if shadow_strengths.shape != shape:
        raise ValueError("initial_shadow_mode_strengths has the wrong shape")
    if np.any(~np.isfinite(cloud_strengths)) or np.any(~np.isfinite(shadow_strengths)):
        raise ValueError("initial mode strengths must be finite")

    iteration_count = int(max_iterations)
    if iteration_count < 1:
        raise ValueError("max_iterations must be at least 1")
    tolerance = _validate_positive_finite(root_tolerance, "root_tolerance")
    fd_step = _validate_positive_finite(jacobian_step, "jacobian_step")

    mode_block = length_count * mode_count

    def unpack(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cloud_count = float(np.exp(values[0]))
        cloud_counts = cloud_count * parent_fractions
        shadow = np.exp(values[1 : 1 + length_count])
        start = 1 + length_count
        cloud_modes = values[start : start + mode_block].reshape(shape)
        shadow_modes = values[start + mode_block : start + 2 * mode_block].reshape(shape)
        return cloud_counts, shadow, cloud_modes, shadow_modes

    def evaluate(values: np.ndarray) -> Chapter6EffectiveExcludedCellPairMatrixCoupledResidual:
        cloud_counts, shadow, cloud_modes, shadow_modes = unpack(values)
        return evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
            grid,
            cloud_distributions=_chapter6_multimode_boltzmann_distributions(
                grid,
                modes,
                cloud_modes,
            ),
            cloud_counts=cloud_counts,
            shadow_distributions=_chapter6_multimode_boltzmann_distributions(
                grid,
                modes,
                shadow_modes,
            ),
            shadow_counts=shadow,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )

    x = np.concatenate(
        [
            np.array([np.log(cloud_total)], dtype=float),
            np.log(shadow_counts),
            cloud_strengths.ravel(),
            shadow_strengths.ravel(),
        ]
    )
    initial = evaluate(x)
    phase_scale = max(initial.max_phase_residual, 1e-12)
    stationarity_scale_floor = 1e-6
    cloud_scale = max(initial.max_cloud_stationarity_residual, stationarity_scale_floor)
    shadow_scale = max(initial.max_shadow_stationarity_residual, stationarity_scale_floor)

    def scaled_vector(
        residual: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
    ) -> np.ndarray:
        phase_vector = np.concatenate(
            [
                np.array([residual.phase_residual.pressure_residual], dtype=float),
                residual.phase_residual.chemical_potential_residuals,
            ]
        )
        return np.concatenate(
            [
                phase_vector / phase_scale,
                residual.cloud_derivative.stationarity_residuals.ravel() / cloud_scale,
                residual.shadow_derivative.stationarity_residuals.ravel() / shadow_scale,
            ]
        )

    def objective(values: np.ndarray) -> tuple[
        Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
        np.ndarray,
        float,
    ]:
        residual = evaluate(values)
        vector = scaled_vector(residual)
        return residual, vector, float(np.max(np.abs(vector)))

    current, current_vector, current_scaled_norm = objective(x)
    scaled_history = [current_scaled_norm]
    raw_history = [current.max_abs_residual]
    step_history: list[float] = []
    converged = False

    for _ in range(iteration_count):
        if current_scaled_norm < tolerance:
            converged = True
            break
        jacobian = np.empty((len(current_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            try:
                _, perturbed_vector, _ = objective(perturbed)
            except ValueError:
                perturbed_vector = current_vector.copy()
            jacobian[:, column] = (perturbed_vector - current_vector) / step

        delta = np.linalg.lstsq(jacobian, -current_vector, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                try:
                    trial, trial_vector, trial_scaled_norm = objective(candidate)
                except ValueError:
                    trial = None
                    trial_vector = None
                    trial_scaled_norm = float("inf")
                if trial is not None and trial_scaled_norm < current_scaled_norm:
                    x = candidate
                    current = trial
                    current_vector = trial_vector
                    current_scaled_norm = trial_scaled_norm
                    scaled_history.append(current_scaled_norm)
                    raw_history.append(current.max_abs_residual)
                    step_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    if current_scaled_norm < tolerance:
        converged = True
    cloud_counts, shadow_counts_final, cloud_modes_final, shadow_modes_final = unpack(x)
    initial_cloud_counts = cloud_total * parent_fractions
    return Chapter6EffectiveExcludedCellPairMatrixMultimodeCoupledCorrector(
        solver_kind="pair_matrix_cloud_shadow_multimode_coupled_corrector",
        mode_degrees=modes.copy(),
        initial=initial,
        final=current,
        initial_cloud_counts=initial_cloud_counts.copy(),
        initial_shadow_counts=shadow_counts.copy(),
        corrected_cloud_counts=cloud_counts.copy(),
        corrected_shadow_counts=shadow_counts_final.copy(),
        initial_cloud_mode_strengths=cloud_strengths.copy(),
        initial_shadow_mode_strengths=shadow_strengths.copy(),
        corrected_cloud_mode_strengths=cloud_modes_final.copy(),
        corrected_shadow_mode_strengths=shadow_modes_final.copy(),
        initial_max_abs_residual=initial.max_abs_residual,
        final_max_abs_residual=current.max_abs_residual,
        initial_max_phase_residual=initial.max_phase_residual,
        final_max_phase_residual=current.max_phase_residual,
        initial_max_cloud_stationarity_residual=initial.max_cloud_stationarity_residual,
        final_max_cloud_stationarity_residual=current.max_cloud_stationarity_residual,
        initial_max_shadow_stationarity_residual=initial.max_shadow_stationarity_residual,
        final_max_shadow_stationarity_residual=current.max_shadow_stationarity_residual,
        scaled_residual_history=tuple(scaled_history),
        raw_residual_history=tuple(raw_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        next_problem="add_feasibility_barrier_and_continue_multimode_branch",
        interpretation=(
            "This Chapter 6 diagnostic solves counts and even-Legendre ODF "
            "strengths in one scaled least-squares residual. It moves beyond "
            "the P2-only scaffold, but still needs feasibility barriers and "
            "continuation before it can serve as the full arbitrary-ODF solver."
        ),
    )


def _chapter6_remaining_cell_fraction(
    state: Chapter6EffectiveExcludedCellPairMatrixThermodynamicState,
) -> float:
    remaining = state.total_lattice_cells - state.total_pair_excluded_cells
    return float(remaining / state.total_lattice_cells)


def _chapter6_coupled_remaining_cell_fraction(
    residual: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
) -> float:
    return float(
        min(
            _chapter6_remaining_cell_fraction(residual.cloud),
            _chapter6_remaining_cell_fraction(residual.shadow),
        )
    )


def solve_chapter6_effective_excluded_cell_pair_matrix_barrier_multimode_corrector(
    grid: AngularGrid,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    mode_degrees: np.ndarray,
    initial_cloud_mode_strengths: np.ndarray | None = None,
    initial_shadow_mode_strengths: np.ndarray | None = None,
    max_iterations: int = 10,
    root_tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
    feasibility_margin_floor: float = 0.05,
    barrier_weight: float = 0.1,
) -> Chapter6EffectiveExcludedCellPairMatrixBarrierMultimodeCorrector:
    """Solve the multimode corrector while enforcing remaining-cell margin."""

    lengths = np.asarray(cylinder_lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("cylinder_lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("cylinder_lengths must be finite and positive")
    length_count = len(lengths)
    modes = _validate_even_legendre_modes(mode_degrees)
    mode_count = len(modes)
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        length_count,
    )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow_counts = np.asarray(initial_shadow_counts, dtype=float)
    if shadow_counts.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")
    if np.any(~np.isfinite(shadow_counts)) or np.any(shadow_counts <= 0.0):
        raise ValueError("initial_shadow_counts must be finite and positive")

    shape = (length_count, mode_count)
    if initial_cloud_mode_strengths is None:
        cloud_strengths = np.zeros(shape, dtype=float)
    else:
        cloud_strengths = np.asarray(initial_cloud_mode_strengths, dtype=float)
    if initial_shadow_mode_strengths is None:
        shadow_strengths = np.zeros(shape, dtype=float)
    else:
        shadow_strengths = np.asarray(initial_shadow_mode_strengths, dtype=float)
    if cloud_strengths.shape != shape:
        raise ValueError("initial_cloud_mode_strengths has the wrong shape")
    if shadow_strengths.shape != shape:
        raise ValueError("initial_shadow_mode_strengths has the wrong shape")
    if np.any(~np.isfinite(cloud_strengths)) or np.any(~np.isfinite(shadow_strengths)):
        raise ValueError("initial mode strengths must be finite")

    iteration_count = int(max_iterations)
    if iteration_count < 1:
        raise ValueError("max_iterations must be at least 1")
    tolerance = _validate_positive_finite(root_tolerance, "root_tolerance")
    fd_step = _validate_positive_finite(jacobian_step, "jacobian_step")
    margin_floor = _validate_positive_finite(
        feasibility_margin_floor,
        "feasibility_margin_floor",
    )
    if margin_floor >= 1.0:
        raise ValueError("feasibility_margin_floor must be less than 1")
    barrier = _validate_nonnegative_finite(barrier_weight, "barrier_weight")

    mode_block = length_count * mode_count

    def unpack(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cloud_count = float(np.exp(values[0]))
        cloud_counts = cloud_count * parent_fractions
        shadow = np.exp(values[1 : 1 + length_count])
        start = 1 + length_count
        cloud_modes = values[start : start + mode_block].reshape(shape)
        shadow_modes = values[start + mode_block : start + 2 * mode_block].reshape(shape)
        return cloud_counts, shadow, cloud_modes, shadow_modes

    def evaluate(values: np.ndarray) -> Chapter6EffectiveExcludedCellPairMatrixCoupledResidual:
        cloud_counts, shadow, cloud_modes, shadow_modes = unpack(values)
        return evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
            grid,
            cloud_distributions=_chapter6_multimode_boltzmann_distributions(
                grid,
                modes,
                cloud_modes,
            ),
            cloud_counts=cloud_counts,
            shadow_distributions=_chapter6_multimode_boltzmann_distributions(
                grid,
                modes,
                shadow_modes,
            ),
            shadow_counts=shadow,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )

    x = np.concatenate(
        [
            np.array([np.log(cloud_total)], dtype=float),
            np.log(shadow_counts),
            cloud_strengths.ravel(),
            shadow_strengths.ravel(),
        ]
    )
    initial = evaluate(x)
    initial_margin = _chapter6_coupled_remaining_cell_fraction(initial)
    if initial_margin < margin_floor:
        raise ValueError("initial state violates feasibility_margin_floor")
    phase_scale = max(initial.max_phase_residual, 1e-12)
    stationarity_scale_floor = 1e-6
    cloud_scale = max(initial.max_cloud_stationarity_residual, stationarity_scale_floor)
    shadow_scale = max(initial.max_shadow_stationarity_residual, stationarity_scale_floor)

    def scaled_vector(
        residual: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
    ) -> np.ndarray:
        phase_vector = np.concatenate(
            [
                np.array([residual.phase_residual.pressure_residual], dtype=float),
                residual.phase_residual.chemical_potential_residuals,
            ]
        )
        return np.concatenate(
            [
                phase_vector / phase_scale,
                residual.cloud_derivative.stationarity_residuals.ravel() / cloud_scale,
                residual.shadow_derivative.stationarity_residuals.ravel() / shadow_scale,
            ]
        )

    def objective(values: np.ndarray) -> tuple[
        Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
        np.ndarray,
        float,
        float,
        float,
    ]:
        residual = evaluate(values)
        margin = _chapter6_coupled_remaining_cell_fraction(residual)
        vector = scaled_vector(residual)
        scaled_norm = float(np.max(np.abs(vector)))
        if margin <= 0.0:
            barrier_objective = float("inf")
        else:
            shortfall = max(0.0, margin_floor - margin) / margin_floor
            barrier_objective = scaled_norm + barrier * shortfall * shortfall
        return residual, vector, scaled_norm, margin, float(barrier_objective)

    current, current_vector, current_scaled_norm, current_margin, current_barrier = objective(x)
    scaled_history = [current_scaled_norm]
    raw_history = [current.max_abs_residual]
    margin_history = [current_margin]
    barrier_history = [current_barrier]
    step_history: list[float] = []
    converged = False

    for _ in range(iteration_count):
        if current_scaled_norm < tolerance:
            converged = True
            break
        jacobian = np.empty((len(current_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            try:
                _, perturbed_vector, _, _, _ = objective(perturbed)
            except ValueError:
                perturbed_vector = current_vector.copy()
            jacobian[:, column] = (perturbed_vector - current_vector) / step

        delta = np.linalg.lstsq(jacobian, -current_vector, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(28):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                try:
                    (
                        trial,
                        trial_vector,
                        trial_scaled_norm,
                        trial_margin,
                        trial_barrier,
                    ) = objective(candidate)
                except ValueError:
                    trial = None
                    trial_vector = None
                    trial_scaled_norm = float("inf")
                    trial_margin = -float("inf")
                    trial_barrier = float("inf")
                if (
                    trial is not None
                    and trial_margin >= margin_floor
                    and trial_barrier < current_barrier
                ):
                    x = candidate
                    current = trial
                    current_vector = trial_vector
                    current_scaled_norm = trial_scaled_norm
                    current_margin = trial_margin
                    current_barrier = trial_barrier
                    scaled_history.append(current_scaled_norm)
                    raw_history.append(current.max_abs_residual)
                    margin_history.append(current_margin)
                    barrier_history.append(current_barrier)
                    step_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    if current_scaled_norm < tolerance:
        converged = True
    cloud_counts, shadow_counts_final, cloud_modes_final, shadow_modes_final = unpack(x)
    initial_cloud_counts = cloud_total * parent_fractions
    return Chapter6EffectiveExcludedCellPairMatrixBarrierMultimodeCorrector(
        solver_kind="pair_matrix_cloud_shadow_barrier_multimode_corrector",
        mode_degrees=modes.copy(),
        initial=initial,
        final=current,
        initial_cloud_counts=initial_cloud_counts.copy(),
        initial_shadow_counts=shadow_counts.copy(),
        corrected_cloud_counts=cloud_counts.copy(),
        corrected_shadow_counts=shadow_counts_final.copy(),
        initial_cloud_mode_strengths=cloud_strengths.copy(),
        initial_shadow_mode_strengths=shadow_strengths.copy(),
        corrected_cloud_mode_strengths=cloud_modes_final.copy(),
        corrected_shadow_mode_strengths=shadow_modes_final.copy(),
        initial_max_abs_residual=initial.max_abs_residual,
        final_max_abs_residual=current.max_abs_residual,
        initial_max_phase_residual=initial.max_phase_residual,
        final_max_phase_residual=current.max_phase_residual,
        initial_max_shadow_stationarity_residual=initial.max_shadow_stationarity_residual,
        final_max_shadow_stationarity_residual=current.max_shadow_stationarity_residual,
        scaled_residual_history=tuple(scaled_history),
        raw_residual_history=tuple(raw_history),
        barrier_objective_history=tuple(barrier_history),
        remaining_cell_fraction_history=tuple(margin_history),
        min_remaining_cell_fraction=float(np.min(margin_history)),
        feasibility_margin_floor=margin_floor,
        barrier_weight=barrier,
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        next_problem="continue_barrier_multimode_branch_over_parent_or_activity",
        interpretation=(
            "This Chapter 6 solver keeps the simultaneous even-Legendre "
            "count/ODF corrector inside a prescribed remaining-cell feasibility "
            "margin. It is the scaffold for continuation, not yet a full phase "
            "diagram calculation."
        ),
    )


def solve_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_multimode_corrector(
    grid: AngularGrid,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    mode_degrees: np.ndarray,
    initial_cloud_mode_strengths: np.ndarray | None = None,
    initial_shadow_mode_strengths: np.ndarray | None = None,
    max_iterations: int = 10,
    root_tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
    feasibility_margin_floor: float = 0.05,
    minimum_total_count_fraction: float = 0.25,
    count_anchor_weight: float = 0.05,
    barrier_weight: float = 0.1,
) -> Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierMultimodeCorrector:
    """Solve the multimode corrector while preventing count collapse.

    The unanchored feasibility-barrier corrector can reduce stationarity
    residuals by moving both phases to a nearly empty count scale.  This variant
    keeps the same thermodynamic residual but augments the Newton system with
    log-total-count anchors and rejects any line-search step that drops below a
    prescribed fraction of the starting cloud or shadow total count.
    """

    lengths = np.asarray(cylinder_lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("cylinder_lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("cylinder_lengths must be finite and positive")
    length_count = len(lengths)
    modes = _validate_even_legendre_modes(mode_degrees)
    mode_count = len(modes)
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        length_count,
    )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow_counts = np.asarray(initial_shadow_counts, dtype=float)
    if shadow_counts.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")
    if np.any(~np.isfinite(shadow_counts)) or np.any(shadow_counts <= 0.0):
        raise ValueError("initial_shadow_counts must be finite and positive")
    shadow_total = float(np.sum(shadow_counts))

    shape = (length_count, mode_count)
    if initial_cloud_mode_strengths is None:
        cloud_strengths = np.zeros(shape, dtype=float)
    else:
        cloud_strengths = np.asarray(initial_cloud_mode_strengths, dtype=float)
    if initial_shadow_mode_strengths is None:
        shadow_strengths = np.zeros(shape, dtype=float)
    else:
        shadow_strengths = np.asarray(initial_shadow_mode_strengths, dtype=float)
    if cloud_strengths.shape != shape:
        raise ValueError("initial_cloud_mode_strengths has the wrong shape")
    if shadow_strengths.shape != shape:
        raise ValueError("initial_shadow_mode_strengths has the wrong shape")
    if np.any(~np.isfinite(cloud_strengths)) or np.any(~np.isfinite(shadow_strengths)):
        raise ValueError("initial mode strengths must be finite")

    iteration_count = int(max_iterations)
    if iteration_count < 1:
        raise ValueError("max_iterations must be at least 1")
    tolerance = _validate_positive_finite(root_tolerance, "root_tolerance")
    fd_step = _validate_positive_finite(jacobian_step, "jacobian_step")
    margin_floor = _validate_positive_finite(
        feasibility_margin_floor,
        "feasibility_margin_floor",
    )
    if margin_floor >= 1.0:
        raise ValueError("feasibility_margin_floor must be less than 1")
    count_floor = _validate_positive_finite(
        minimum_total_count_fraction,
        "minimum_total_count_fraction",
    )
    if count_floor >= 1.0:
        raise ValueError("minimum_total_count_fraction must be less than 1")
    anchor_weight = _validate_nonnegative_finite(
        count_anchor_weight,
        "count_anchor_weight",
    )
    barrier = _validate_nonnegative_finite(barrier_weight, "barrier_weight")

    mode_block = length_count * mode_count

    def unpack(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cloud_count = float(np.exp(values[0]))
        cloud_counts = cloud_count * parent_fractions
        shadow = np.exp(values[1 : 1 + length_count])
        start = 1 + length_count
        cloud_modes = values[start : start + mode_block].reshape(shape)
        shadow_modes = values[start + mode_block : start + 2 * mode_block].reshape(shape)
        return cloud_counts, shadow, cloud_modes, shadow_modes

    def evaluate(values: np.ndarray) -> Chapter6EffectiveExcludedCellPairMatrixCoupledResidual:
        cloud_counts, shadow, cloud_modes, shadow_modes = unpack(values)
        return evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
            grid,
            cloud_distributions=_chapter6_multimode_boltzmann_distributions(
                grid,
                modes,
                cloud_modes,
            ),
            cloud_counts=cloud_counts,
            shadow_distributions=_chapter6_multimode_boltzmann_distributions(
                grid,
                modes,
                shadow_modes,
            ),
            shadow_counts=shadow,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )

    def total_count_fraction(values: np.ndarray) -> tuple[float, float, float]:
        cloud_counts, shadow, _, _ = unpack(values)
        cloud_ratio = float(np.sum(cloud_counts) / cloud_total)
        shadow_ratio = float(np.sum(shadow) / shadow_total)
        return cloud_ratio, shadow_ratio, min(cloud_ratio, shadow_ratio)

    x = np.concatenate(
        [
            np.array([np.log(cloud_total)], dtype=float),
            np.log(shadow_counts),
            cloud_strengths.ravel(),
            shadow_strengths.ravel(),
        ]
    )
    initial = evaluate(x)
    initial_margin = _chapter6_coupled_remaining_cell_fraction(initial)
    if initial_margin < margin_floor:
        raise ValueError("initial state violates feasibility_margin_floor")
    _, _, initial_count_fraction = total_count_fraction(x)
    if initial_count_fraction < count_floor:
        raise ValueError("initial state violates minimum_total_count_fraction")

    phase_scale = max(initial.max_phase_residual, 1e-12)
    stationarity_scale_floor = 1e-6
    cloud_scale = max(initial.max_cloud_stationarity_residual, stationarity_scale_floor)
    shadow_scale = max(initial.max_shadow_stationarity_residual, stationarity_scale_floor)

    def scaled_residual_vector(
        residual: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
    ) -> np.ndarray:
        phase_vector = np.concatenate(
            [
                np.array([residual.phase_residual.pressure_residual], dtype=float),
                residual.phase_residual.chemical_potential_residuals,
            ]
        )
        return np.concatenate(
            [
                phase_vector / phase_scale,
                residual.cloud_derivative.stationarity_residuals.ravel() / cloud_scale,
                residual.shadow_derivative.stationarity_residuals.ravel() / shadow_scale,
            ]
        )

    def objective(values: np.ndarray) -> tuple[
        Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
        np.ndarray,
        np.ndarray,
        float,
        float,
        float,
        float,
        float,
    ]:
        residual = evaluate(values)
        margin = _chapter6_coupled_remaining_cell_fraction(residual)
        cloud_ratio, shadow_ratio, count_fraction = total_count_fraction(values)
        vector = scaled_residual_vector(residual)
        scaled_norm = float(np.max(np.abs(vector)))
        if margin <= 0.0 or count_fraction <= 0.0:
            anchored_objective = float("inf")
        else:
            margin_shortfall = max(0.0, margin_floor - margin) / margin_floor
            count_shortfall = max(0.0, count_floor - count_fraction) / count_floor
            count_anchor = float(
                np.log(cloud_ratio) * np.log(cloud_ratio)
                + np.log(shadow_ratio) * np.log(shadow_ratio)
            )
            anchored_objective = (
                scaled_norm
                + barrier * margin_shortfall * margin_shortfall
                + anchor_weight * count_anchor
                + anchor_weight * count_shortfall * count_shortfall
            )
        if anchor_weight > 0.0:
            anchor_scale = float(np.sqrt(anchor_weight))
            augmented = np.concatenate(
                [
                    vector,
                    anchor_scale
                    * np.array(
                        [
                            np.log(cloud_ratio),
                            np.log(shadow_ratio),
                        ],
                        dtype=float,
                    ),
                ]
            )
        else:
            augmented = vector
        return (
            residual,
            vector,
            augmented,
            scaled_norm,
            margin,
            count_fraction,
            float(anchored_objective),
            residual.max_abs_residual,
        )

    (
        current,
        current_vector,
        current_augmented,
        current_scaled_norm,
        current_margin,
        current_count_fraction,
        current_objective,
        _,
    ) = objective(x)
    scaled_history = [current_scaled_norm]
    raw_history = [current.max_abs_residual]
    margin_history = [current_margin]
    count_fraction_history = [current_count_fraction]
    objective_history = [current_objective]
    step_history: list[float] = []
    converged = False

    for _ in range(iteration_count):
        if current_scaled_norm < tolerance:
            converged = True
            break
        jacobian = np.empty((len(current_augmented), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            try:
                _, _, perturbed_augmented, _, _, _, _, _ = objective(perturbed)
            except ValueError:
                perturbed_augmented = current_augmented.copy()
            jacobian[:, column] = (perturbed_augmented - current_augmented) / step

        delta = np.linalg.lstsq(jacobian, -current_augmented, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(32):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                try:
                    (
                        trial,
                        trial_vector,
                        trial_augmented,
                        trial_scaled_norm,
                        trial_margin,
                        trial_count_fraction,
                        trial_objective,
                        _,
                    ) = objective(candidate)
                except ValueError:
                    trial = None
                    trial_objective = float("inf")
                    trial_margin = -float("inf")
                    trial_count_fraction = -float("inf")
                if (
                    trial is not None
                    and trial_margin >= margin_floor
                    and trial_count_fraction >= count_floor
                    and trial_objective < current_objective
                ):
                    x = candidate
                    current = trial
                    current_vector = trial_vector
                    current_augmented = trial_augmented
                    current_scaled_norm = trial_scaled_norm
                    current_margin = trial_margin
                    current_count_fraction = trial_count_fraction
                    current_objective = trial_objective
                    scaled_history.append(current_scaled_norm)
                    raw_history.append(current.max_abs_residual)
                    margin_history.append(current_margin)
                    count_fraction_history.append(current_count_fraction)
                    objective_history.append(current_objective)
                    step_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    if current_scaled_norm < tolerance:
        converged = True
    cloud_counts, shadow_counts_final, cloud_modes_final, shadow_modes_final = unpack(x)
    final_cloud_total = float(np.sum(cloud_counts))
    final_shadow_total = float(np.sum(shadow_counts_final))
    return Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierMultimodeCorrector(
        solver_kind="pair_matrix_cloud_shadow_anchored_barrier_multimode_corrector",
        mode_degrees=modes.copy(),
        initial=initial,
        final=current,
        corrected_cloud_counts=cloud_counts.copy(),
        corrected_shadow_counts=shadow_counts_final.copy(),
        corrected_cloud_mode_strengths=cloud_modes_final.copy(),
        corrected_shadow_mode_strengths=shadow_modes_final.copy(),
        initial_max_abs_residual=initial.max_abs_residual,
        final_max_abs_residual=current.max_abs_residual,
        initial_cloud_total_count=cloud_total,
        final_cloud_total_count=final_cloud_total,
        initial_shadow_total_count=shadow_total,
        final_shadow_total_count=final_shadow_total,
        total_count_fraction_history=tuple(count_fraction_history),
        min_total_count_fraction=float(np.min(count_fraction_history)),
        minimum_total_count_fraction=count_floor,
        remaining_cell_fraction_history=tuple(margin_history),
        min_remaining_cell_fraction=float(np.min(margin_history)),
        feasibility_margin_floor=margin_floor,
        count_anchor_weight=anchor_weight,
        scaled_residual_history=tuple(scaled_history),
        raw_residual_history=tuple(raw_history),
        anchored_objective_history=tuple(objective_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        next_problem="continue_anchored_barrier_branch_over_parent_density",
        interpretation=(
            "This Chapter 6 diagnostic keeps the even-Legendre barrier "
            "corrector attached to the initial cloud and shadow count scale. "
            "It prevents the low-density collapse seen in the unanchored "
            "residual minimizer, so the next step is continuation over parent "
            "density rather than accepting a near-empty algebraic branch."
        ),
    )


def _chapter6_parent_lever_rule_diagnostic(
    parent_fractions: np.ndarray,
    cloud_counts: np.ndarray,
    shadow_counts: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, float, float]:
    cloud_total = float(np.sum(cloud_counts))
    shadow_total = float(np.sum(shadow_counts))
    if cloud_total <= 0.0 or shadow_total <= 0.0:
        raise ValueError("cloud and shadow counts must have positive totals")
    cloud_fraction = cloud_counts / cloud_total
    shadow_fraction = shadow_counts / shadow_total
    phase_difference = shadow_fraction - cloud_fraction
    denominator = float(np.dot(phase_difference, phase_difference))
    if denominator <= 1e-24:
        phase_fraction = 0.0
    else:
        phase_fraction = float(
            np.dot(parent_fractions - cloud_fraction, phase_difference)
            / denominator
        )
        phase_fraction = min(1.0, max(0.0, phase_fraction))
    reconstructed = (
        (1.0 - phase_fraction) * cloud_fraction
        + phase_fraction * shadow_fraction
    )
    lever_rule_residuals = reconstructed - parent_fractions
    reconstruction_error = float(np.max(np.abs(lever_rule_residuals)))
    identifiability = float(np.max(np.abs(phase_difference)))
    return (
        phase_fraction,
        reconstructed,
        lever_rule_residuals,
        reconstruction_error,
        identifiability,
    )


def chapter6_effective_excluded_cell_pair_matrix_binodal_residual_vector(
    point: Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierMultimodeCorrector,
    parent_number_fractions: np.ndarray,
    phase_fraction: float | None = None,
) -> Chapter6EffectiveExcludedCellPairMatrixBinodalResidualVector:
    """Append a parent lever-rule block to a corrected Chapter 6 point."""

    length_count = len(point.corrected_cloud_counts)
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        length_count,
    )
    (
        candidate_phase_fraction,
        reconstructed,
        lever_rule_residuals,
        lever_rule_error,
        identifiability,
    ) = _chapter6_parent_lever_rule_diagnostic(
        parent_fractions,
        point.corrected_cloud_counts,
        point.corrected_shadow_counts,
    )
    if phase_fraction is not None:
        candidate_phase_fraction = float(phase_fraction)
        if (
            not np.isfinite(candidate_phase_fraction)
            or candidate_phase_fraction < 0.0
            or candidate_phase_fraction > 1.0
        ):
            raise ValueError("phase_fraction must be finite and in [0, 1]")
        cloud_fraction = point.corrected_cloud_counts / point.final_cloud_total_count
        shadow_fraction = point.corrected_shadow_counts / point.final_shadow_total_count
        reconstructed = (
            (1.0 - candidate_phase_fraction) * cloud_fraction
            + candidate_phase_fraction * shadow_fraction
        )
        lever_rule_residuals = reconstructed - parent_fractions
        lever_rule_error = float(np.max(np.abs(lever_rule_residuals)))
        identifiability = float(np.max(np.abs(shadow_fraction - cloud_fraction)))

    phase_vector = np.concatenate(
        [
            np.array([point.final.phase_residual.pressure_residual], dtype=float),
            point.final.phase_residual.chemical_potential_residuals,
        ]
    )
    cloud_stationarity = point.final.cloud_derivative.stationarity_residuals.ravel()
    shadow_stationarity = point.final.shadow_derivative.stationarity_residuals.ravel()
    residual_vector = np.concatenate(
        [
            phase_vector,
            cloud_stationarity,
            shadow_stationarity,
            lever_rule_residuals,
        ]
    )
    return Chapter6EffectiveExcludedCellPairMatrixBinodalResidualVector(
        solver_kind="pair_matrix_cloud_shadow_binodal_residual_vector",
        block_labels=(
            "pressure",
            "chemical_potentials",
            "cloud_stationarity",
            "shadow_stationarity",
            "lever_rule",
        ),
        phase_residual_vector=phase_vector.copy(),
        cloud_stationarity_residuals=cloud_stationarity.copy(),
        shadow_stationarity_residuals=shadow_stationarity.copy(),
        lever_rule_residuals=lever_rule_residuals.copy(),
        residual_vector=residual_vector.copy(),
        parent_number_fractions=parent_fractions.copy(),
        reconstructed_parent_fractions=reconstructed.copy(),
        phase_fraction_candidate=candidate_phase_fraction,
        phase_fraction_identifiability=identifiability,
        max_phase_residual=point.final.max_phase_residual,
        max_cloud_stationarity_residual=point.final.max_cloud_stationarity_residual,
        max_shadow_stationarity_residual=point.final.max_shadow_stationarity_residual,
        max_lever_rule_residual=lever_rule_error,
        max_abs_residual=float(np.max(np.abs(residual_vector))),
        next_problem="solve_binodal_unknowns_instead_of_diagnosing_corrected_point",
        interpretation=(
            "This vector is the explicit Chapter 6 binodal residual block: "
            "pressure, length-resolved chemical potentials, cloud ODF "
            "stationarity, shadow ODF stationarity, and parent lever rule. It "
            "turns the current corrected point into the residual interface for "
            "a future root solve over parent density and phase fraction."
        ),
    )


def continue_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_parent_density(
    grid: AngularGrid,
    parent_number_fractions: np.ndarray,
    base_cloud_total_count: float,
    base_shadow_counts: np.ndarray,
    parent_density_scale_factors: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    mode_degrees: np.ndarray,
    initial_cloud_mode_strengths: np.ndarray | None = None,
    initial_shadow_mode_strengths: np.ndarray | None = None,
    max_iterations: int = 10,
    root_tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
    feasibility_margin_floor: float = 0.05,
    minimum_total_count_fraction: float = 0.25,
    count_anchor_weight: float = 0.05,
    barrier_weight: float = 0.1,
) -> Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierParentDensityContinuation:
    """Continue the anchored Chapter 6 local corrector over parent density."""

    scales = np.asarray(parent_density_scale_factors, dtype=float)
    if scales.ndim != 1 or len(scales) == 0:
        raise ValueError("parent_density_scale_factors must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("parent_density_scale_factors must be finite and positive")

    base_cloud_total = _validate_positive_finite(
        base_cloud_total_count,
        "base_cloud_total_count",
    )
    base_shadow = np.asarray(base_shadow_counts, dtype=float)
    if base_shadow.ndim != 1 or len(base_shadow) == 0:
        raise ValueError("base_shadow_counts must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(base_shadow)) or np.any(base_shadow <= 0.0):
        raise ValueError("base_shadow_counts must be finite and positive")
    base_shadow_total = float(np.sum(base_shadow))
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        len(base_shadow),
    )

    cloud_modes = None if initial_cloud_mode_strengths is None else np.asarray(
        initial_cloud_mode_strengths,
        dtype=float,
    )
    shadow_modes = None if initial_shadow_mode_strengths is None else np.asarray(
        initial_shadow_mode_strengths,
        dtype=float,
    )
    shadow_seed_fractions = base_shadow / base_shadow_total

    points: list[Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierMultimodeCorrector] = []
    for scale in scales:
        target_cloud_total = base_cloud_total * float(scale)
        target_shadow_total = base_shadow_total * float(scale)
        shadow_seed = shadow_seed_fractions * target_shadow_total
        point = solve_chapter6_effective_excluded_cell_pair_matrix_anchored_barrier_multimode_corrector(
            grid=grid,
            parent_number_fractions=parent_number_fractions,
            initial_cloud_total_count=target_cloud_total,
            initial_shadow_counts=shadow_seed,
            cylinder_lengths=cylinder_lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            mode_degrees=mode_degrees,
            initial_cloud_mode_strengths=cloud_modes,
            initial_shadow_mode_strengths=shadow_modes,
            max_iterations=max_iterations,
            root_tolerance=root_tolerance,
            jacobian_step=jacobian_step,
            azimuth_points=azimuth_points,
            feasibility_margin_floor=feasibility_margin_floor,
            minimum_total_count_fraction=minimum_total_count_fraction,
            count_anchor_weight=count_anchor_weight,
            barrier_weight=barrier_weight,
        )
        points.append(point)
        cloud_modes = point.corrected_cloud_mode_strengths
        shadow_modes = point.corrected_shadow_mode_strengths
        shadow_total = float(np.sum(point.corrected_shadow_counts))
        shadow_seed_fractions = point.corrected_shadow_counts / shadow_total

    initial_residuals = np.array(
        [point.initial_max_abs_residual for point in points],
        dtype=float,
    )
    final_residuals = np.array(
        [point.final_max_abs_residual for point in points],
        dtype=float,
    )
    cloud_totals = np.array(
        [point.final_cloud_total_count for point in points],
        dtype=float,
    )
    shadow_totals = np.array(
        [point.final_shadow_total_count for point in points],
        dtype=float,
    )
    total_count_floors = np.array(
        [point.min_total_count_fraction for point in points],
        dtype=float,
    )
    remaining_floors = np.array(
        [point.min_remaining_cell_fraction for point in points],
        dtype=float,
    )
    pressure_residuals = np.array(
        [point.final.phase_residual.pressure_residual for point in points],
        dtype=float,
    )
    chemical_residuals = np.array(
        [
            point.final.phase_residual.max_chemical_potential_residual
            for point in points
        ],
        dtype=float,
    )
    cloud_stationarity = np.array(
        [point.final.max_cloud_stationarity_residual for point in points],
        dtype=float,
    )
    shadow_stationarity = np.array(
        [point.final.max_shadow_stationarity_residual for point in points],
        dtype=float,
    )
    isotropic_mean_lengths = np.array(
        [point.final.phase_residual.isotropic_mean_length for point in points],
        dtype=float,
    )
    nematic_mean_lengths = np.array(
        [point.final.phase_residual.nematic_mean_length for point in points],
        dtype=float,
    )
    fractionation_ratios = np.array(
        [point.final.phase_residual.fractionation_ratio for point in points],
        dtype=float,
    )
    phase_fraction_candidates: list[float] = []
    parent_reconstruction_errors: list[float] = []
    phase_fraction_identifiability: list[float] = []
    for point in points:
        (
            phase_fraction,
            _,
            _,
            reconstruction_error,
            identifiability,
        ) = _chapter6_parent_lever_rule_diagnostic(
            parent_fractions,
            point.corrected_cloud_counts,
            point.corrected_shadow_counts,
        )
        phase_fraction_candidates.append(phase_fraction)
        parent_reconstruction_errors.append(reconstruction_error)
        phase_fraction_identifiability.append(identifiability)
    return Chapter6EffectiveExcludedCellPairMatrixAnchoredBarrierParentDensityContinuation(
        solver_kind="pair_matrix_cloud_shadow_anchored_barrier_parent_density_continuation",
        parent_density_scale_factors=scales.copy(),
        points=tuple(points),
        initial_max_abs_residuals=initial_residuals,
        final_max_abs_residuals=final_residuals,
        max_final_abs_residual=float(np.max(final_residuals)),
        final_cloud_total_counts=cloud_totals,
        final_shadow_total_counts=shadow_totals,
        final_pressure_residuals=pressure_residuals,
        final_max_chemical_potential_residuals=chemical_residuals,
        final_cloud_stationarity_residuals=cloud_stationarity,
        final_shadow_stationarity_residuals=shadow_stationarity,
        isotropic_mean_lengths=isotropic_mean_lengths,
        nematic_mean_lengths=nematic_mean_lengths,
        fractionation_ratios=fractionation_ratios,
        parent_phase_fraction_candidates=np.array(
            phase_fraction_candidates,
            dtype=float,
        ),
        parent_fraction_reconstruction_max_errors=np.array(
            parent_reconstruction_errors,
            dtype=float,
        ),
        phase_fraction_identifiability=np.array(
            phase_fraction_identifiability,
            dtype=float,
        ),
        min_total_count_fraction=float(np.min(total_count_floors)),
        minimum_total_count_fraction=float(minimum_total_count_fraction),
        min_remaining_cell_fraction=float(np.min(remaining_floors)),
        feasibility_margin_floor=float(feasibility_margin_floor),
        next_problem="extend_anchored_parent_density_continuation_to_cloud_shadow_binodal",
        interpretation=(
            "This Chapter 6 diagnostic reuses the anchored barrier multimode "
            "corrector as a local Newton block over a prescribed parent-density "
            "scale grid. It is a continuation scaffold for a binodal solve, not "
            "yet the completed cloud-shadow phase diagram."
        ),
    )


def solve_chapter6_effective_excluded_cell_pair_matrix_p2_coupled_corrector(
    grid: AngularGrid,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    initial_cloud_p2_strengths: np.ndarray | None = None,
    initial_shadow_p2_strengths: np.ndarray | None = None,
    max_iterations: int = 8,
    root_tolerance: float = 1e-8,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixP2CoupledCorrector:
    """Solve a small simultaneous counts/P2-ODF least-squares corrector."""

    lengths = np.asarray(cylinder_lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("cylinder_lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("cylinder_lengths must be finite and positive")
    length_count = len(lengths)
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        length_count,
    )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow_counts = np.asarray(initial_shadow_counts, dtype=float)
    if shadow_counts.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")
    if np.any(~np.isfinite(shadow_counts)) or np.any(shadow_counts <= 0.0):
        raise ValueError("initial_shadow_counts must be finite and positive")

    if initial_cloud_p2_strengths is None:
        cloud_strengths = np.zeros(length_count, dtype=float)
    else:
        cloud_strengths = np.asarray(initial_cloud_p2_strengths, dtype=float)
    if initial_shadow_p2_strengths is None:
        shadow_strengths = np.zeros(length_count, dtype=float)
    else:
        shadow_strengths = np.asarray(initial_shadow_p2_strengths, dtype=float)
    if cloud_strengths.shape != lengths.shape:
        raise ValueError("initial_cloud_p2_strengths must match cylinder_lengths")
    if shadow_strengths.shape != lengths.shape:
        raise ValueError("initial_shadow_p2_strengths must match cylinder_lengths")
    if np.any(~np.isfinite(cloud_strengths)) or np.any(~np.isfinite(shadow_strengths)):
        raise ValueError("initial P2 strengths must be finite")

    iteration_count = int(max_iterations)
    if iteration_count < 1:
        raise ValueError("max_iterations must be at least 1")
    tolerance = _validate_positive_finite(root_tolerance, "root_tolerance")
    fd_step = _validate_positive_finite(jacobian_step, "jacobian_step")

    def unpack(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cloud_count = float(np.exp(values[0]))
        cloud_counts = cloud_count * parent_fractions
        shadow = np.exp(values[1 : 1 + length_count])
        cloud_modes = values[1 + length_count : 1 + 2 * length_count]
        shadow_modes = values[1 + 2 * length_count : 1 + 3 * length_count]
        return cloud_counts, shadow, cloud_modes, shadow_modes

    def evaluate(values: np.ndarray) -> Chapter6EffectiveExcludedCellPairMatrixCoupledResidual:
        cloud_counts, shadow, cloud_modes, shadow_modes = unpack(values)
        return evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
            grid,
            cloud_distributions=_chapter6_p2_boltzmann_distributions(
                grid,
                cloud_modes,
            ),
            cloud_counts=cloud_counts,
            shadow_distributions=_chapter6_p2_boltzmann_distributions(
                grid,
                shadow_modes,
            ),
            shadow_counts=shadow,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )

    x = np.concatenate(
        [
            np.array([np.log(cloud_total)], dtype=float),
            np.log(shadow_counts),
            cloud_strengths,
            shadow_strengths,
        ]
    )
    initial = evaluate(x)
    phase_scale = max(initial.max_phase_residual, 1e-12)
    cloud_scale = max(initial.max_cloud_stationarity_residual, 1e-12)
    shadow_scale = max(initial.max_shadow_stationarity_residual, 1e-12)

    def scaled_vector(
        residual: Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
    ) -> np.ndarray:
        phase_vector = np.concatenate(
            [
                np.array([residual.phase_residual.pressure_residual], dtype=float),
                residual.phase_residual.chemical_potential_residuals,
            ]
        )
        return np.concatenate(
            [
                phase_vector / phase_scale,
                residual.cloud_derivative.stationarity_residuals.ravel() / cloud_scale,
                residual.shadow_derivative.stationarity_residuals.ravel() / shadow_scale,
            ]
        )

    def objective(values: np.ndarray) -> tuple[
        Chapter6EffectiveExcludedCellPairMatrixCoupledResidual,
        np.ndarray,
        float,
    ]:
        residual = evaluate(values)
        vector = scaled_vector(residual)
        return residual, vector, float(np.max(np.abs(vector)))

    current, current_vector, current_scaled_norm = objective(x)
    scaled_history = [current_scaled_norm]
    raw_history = [current.max_abs_residual]
    step_history: list[float] = []
    converged = False

    for _ in range(iteration_count):
        if current_scaled_norm < tolerance:
            converged = True
            break
        jacobian = np.empty((len(current_vector), len(x)), dtype=float)
        for column in range(len(x)):
            step = fd_step * max(1.0, abs(x[column]))
            perturbed = x.copy()
            perturbed[column] += step
            try:
                _, perturbed_vector, _ = objective(perturbed)
            except ValueError:
                perturbed_vector = current_vector.copy()
            jacobian[:, column] = (perturbed_vector - current_vector) / step

        delta = np.linalg.lstsq(jacobian, -current_vector, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(24):
            candidate = x + damping * delta
            if np.all(np.isfinite(candidate)):
                try:
                    trial, trial_vector, trial_scaled_norm = objective(candidate)
                except ValueError:
                    trial = None
                    trial_vector = None
                    trial_scaled_norm = float("inf")
                if trial is not None and trial_scaled_norm < current_scaled_norm:
                    x = candidate
                    current = trial
                    current_vector = trial_vector
                    current_scaled_norm = trial_scaled_norm
                    scaled_history.append(current_scaled_norm)
                    raw_history.append(current.max_abs_residual)
                    step_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    if current_scaled_norm < tolerance:
        converged = True
    cloud_counts, shadow_counts_final, cloud_modes_final, shadow_modes_final = unpack(x)
    initial_cloud_counts = cloud_total * parent_fractions
    return Chapter6EffectiveExcludedCellPairMatrixP2CoupledCorrector(
        solver_kind="pair_matrix_cloud_shadow_p2_coupled_corrector",
        initial=initial,
        final=current,
        initial_cloud_counts=initial_cloud_counts.copy(),
        initial_shadow_counts=shadow_counts.copy(),
        corrected_cloud_counts=cloud_counts.copy(),
        corrected_shadow_counts=shadow_counts_final.copy(),
        initial_cloud_p2_strengths=cloud_strengths.copy(),
        initial_shadow_p2_strengths=shadow_strengths.copy(),
        corrected_cloud_p2_strengths=cloud_modes_final.copy(),
        corrected_shadow_p2_strengths=shadow_modes_final.copy(),
        initial_max_abs_residual=initial.max_abs_residual,
        final_max_abs_residual=current.max_abs_residual,
        initial_max_phase_residual=initial.max_phase_residual,
        final_max_phase_residual=current.max_phase_residual,
        initial_max_cloud_stationarity_residual=initial.max_cloud_stationarity_residual,
        final_max_cloud_stationarity_residual=current.max_cloud_stationarity_residual,
        initial_max_shadow_stationarity_residual=initial.max_shadow_stationarity_residual,
        final_max_shadow_stationarity_residual=current.max_shadow_stationarity_residual,
        scaled_residual_history=tuple(scaled_history),
        raw_residual_history=tuple(raw_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        next_problem="extend_p2_corrector_to_multimode_constrained_newton",
        interpretation=(
            "This finite-dimensional Chapter 6 diagnostic solves counts and "
            "P2 Boltzmann ODF strengths in one scaled least-squares residual. "
            "It is a simultaneous corrector scaffold, not the full multimode "
            "constrained Newton solve for arbitrary ODFs."
        ),
    )


def iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_once(
    grid: AngularGrid,
    cloud_distributions: np.ndarray,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    shadow_distributions: np.ndarray | None = None,
    odf_damping: float = 0.25,
    odf_steps: int = 4,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixAlternatingStep:
    """Take one fixed-ODF counts root followed by fixed-count ODF relaxation."""

    lengths = np.asarray(cylinder_lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("cylinder_lengths must be a nonempty one-dimensional array")
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        len(lengths),
    )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow_counts = np.asarray(initial_shadow_counts, dtype=float)
    if shadow_counts.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")
    if np.any(~np.isfinite(shadow_counts)) or np.any(shadow_counts <= 0.0):
        raise ValueError("initial_shadow_counts must be finite and positive")
    cloud_odf = _normalize_length_distributions(
        grid,
        cloud_distributions,
        len(lengths),
    )
    if shadow_distributions is None:
        shadow_odf = cloud_odf
    else:
        shadow_odf = _normalize_length_distributions(
            grid,
            shadow_distributions,
            len(lengths),
        )
    steps = int(odf_steps)
    if steps < 1:
        raise ValueError("odf_steps must be at least 1")
    initial_cloud_counts = cloud_total * parent_fractions
    initial = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_odf,
        cloud_counts=initial_cloud_counts,
        shadow_distributions=shadow_odf,
        shadow_counts=shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    root = solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root(
        grid,
        cloud_odf,
        parent_number_fractions=parent_fractions,
        initial_cloud_total_count=cloud_total,
        initial_shadow_counts=shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        shadow_distributions=shadow_odf,
        root_tolerance=root_tolerance,
        root_max_iterations=root_max_iterations,
        jacobian_step=jacobian_step,
        azimuth_points=azimuth_points,
    )
    root_coupled = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_odf,
        cloud_counts=root.cloud_counts,
        shadow_distributions=shadow_odf,
        shadow_counts=root.shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    cloud_relaxed = solve_chapter6_effective_excluded_cell_pair_matrix_odf(
        grid,
        cloud_odf,
        cylinder_counts=root.cloud_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        damping=odf_damping,
        tolerance=1e-300,
        max_iterations=steps,
        azimuth_points=azimuth_points,
    )
    shadow_relaxed = solve_chapter6_effective_excluded_cell_pair_matrix_odf(
        grid,
        shadow_odf,
        cylinder_counts=root.shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        damping=odf_damping,
        tolerance=1e-300,
        max_iterations=steps,
        azimuth_points=azimuth_points,
    )
    relaxed = evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(
        grid,
        cloud_distributions=cloud_relaxed.distributions,
        cloud_counts=root.cloud_counts,
        shadow_distributions=shadow_relaxed.distributions,
        shadow_counts=root.shadow_counts,
        cylinder_lengths=lengths,
        solvent_cell_count=solvent_cell_count,
        cylinder_diameter=cylinder_diameter,
        solvent_cell_volume=solvent_cell_volume,
        azimuth_points=azimuth_points,
    )
    return Chapter6EffectiveExcludedCellPairMatrixAlternatingStep(
        initial=initial,
        root=root,
        root_coupled=root_coupled,
        relaxed_cloud_odf=cloud_relaxed,
        relaxed_shadow_odf=shadow_relaxed,
        relaxed=relaxed,
    )


def solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root(
    grid: AngularGrid,
    cloud_distributions: np.ndarray,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_count: float,
    initial_shadow_counts: np.ndarray,
    cylinder_lengths: np.ndarray,
    solvent_cell_count: float,
    cylinder_diameter: float,
    solvent_cell_volume: float,
    shadow_distributions: np.ndarray | None = None,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
) -> Chapter6EffectiveExcludedCellPairMatrixCloudShadowRoot:
    """Solve a fixed-ODF cloud/shadow root for the pair-matrix entropy bridge."""

    lengths = np.asarray(cylinder_lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("cylinder_lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("cylinder_lengths must be finite and positive")
    parent_fractions = _validate_parent_fractions(
        parent_number_fractions,
        len(lengths),
    )
    cloud_total = _validate_positive_finite(
        initial_cloud_total_count,
        "initial_cloud_total_count",
    )
    shadow = np.asarray(initial_shadow_counts, dtype=float)
    if shadow.shape != lengths.shape:
        raise ValueError("initial_shadow_counts must match cylinder_lengths")
    if np.any(~np.isfinite(shadow)) or np.any(shadow <= 0.0):
        raise ValueError("initial_shadow_counts must be finite and positive")
    cloud_odf = _normalize_length_distributions(
        grid,
        cloud_distributions,
        len(lengths),
    )
    if shadow_distributions is None:
        shadow_odf = cloud_odf
    else:
        shadow_odf = _normalize_length_distributions(
            grid,
            shadow_distributions,
            len(lengths),
        )
    tol = float(root_tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("root_tolerance must be finite and positive")
    if root_max_iterations < 1:
        raise ValueError("root_max_iterations must be at least 1")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")

    def unpack(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cloud_count = float(np.exp(values[0]))
        cloud_counts = cloud_count * parent_fractions
        shadow_counts = np.exp(values[1:])
        return cloud_counts, shadow_counts

    def evaluate(
        values: np.ndarray,
    ) -> tuple[
        Chapter6EffectiveExcludedCellPairMatrixThermodynamicState,
        Chapter6EffectiveExcludedCellPairMatrixThermodynamicState,
        Chapter6LengthDependentCylinderPhaseResidual,
        np.ndarray,
    ]:
        cloud_counts, shadow_counts = unpack(values)
        cloud = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
            grid,
            cloud_odf,
            cylinder_counts=cloud_counts,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )
        shadow = chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(
            grid,
            shadow_odf,
            cylinder_counts=shadow_counts,
            cylinder_lengths=lengths,
            solvent_cell_count=solvent_cell_count,
            cylinder_diameter=cylinder_diameter,
            solvent_cell_volume=solvent_cell_volume,
            azimuth_points=azimuth_points,
        )
        residual = chapter6_effective_excluded_cell_pair_matrix_phase_residual(
            cloud,
            shadow,
        )
        vector = np.concatenate(
            [
                np.array([residual.pressure_residual], dtype=float),
                residual.chemical_potential_residuals,
            ]
        )
        return cloud, shadow, residual, vector

    def vector(values: np.ndarray) -> np.ndarray:
        return evaluate(values)[3]

    x = np.concatenate(
        [
            np.array([np.log(cloud_total)], dtype=float),
            np.log(shadow),
        ]
    )
    residual_norm_history: list[float] = []
    step_norm_history: list[float] = []
    converged = False

    for _ in range(root_max_iterations):
        current = evaluate(x)
        root_vector = current[3]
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
                candidate_vector = vector(candidate)
                candidate_norm = float(np.max(np.abs(candidate_vector)))
                if candidate_norm < residual_norm:
                    x = candidate
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    cloud, shadow, residual, final_vector = evaluate(x)
    cloud_counts, shadow_counts = unpack(x)
    max_abs_residual = float(np.max(np.abs(final_vector)))
    if max_abs_residual < tol:
        converged = True
    return Chapter6EffectiveExcludedCellPairMatrixCloudShadowRoot(
        cloud_counts=cloud_counts.copy(),
        shadow_counts=shadow_counts.copy(),
        cloud=cloud,
        shadow=shadow,
        residual=residual,
        residual_vector=final_vector.copy(),
        max_abs_residual=max_abs_residual,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
    )


def polydisperse_cylinder_mixing_entropy_state(
    grid: AngularGrid,
    distribution: np.ndarray,
    lengths: np.ndarray,
    number_densities: np.ndarray,
    cylinder_diameter: float,
    azimuth_points: int = 192,
) -> Chapter6PolydisperseCylinderMixingEntropyState:
    """Compute the arbitrary-orientation Chapter 6 entropy for many lengths."""

    lengths, densities = _validate_polydisperse_state(lengths, number_densities)
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    normalized = normalize_odf(grid, distribution)
    total_density = float(np.sum(densities))
    molecular_length_density = float(np.dot(lengths, densities))
    field = onsager_field(
        grid,
        normalized,
        azimuth_points=azimuth_points,
    )
    angular_average = integrate(grid, normalized * field)
    length_mixing = float(np.sum(densities * (np.log(densities) - 1.0)))
    orientational = total_density * orientational_entropy(grid, normalized)
    excluded = diameter * angular_average * molecular_length_density**2
    total = length_mixing + orientational + excluded
    return Chapter6PolydisperseCylinderMixingEntropyState(
        lengths=lengths.copy(),
        number_densities=densities.copy(),
        cylinder_diameter=diameter,
        total_number_density=total_density,
        molecular_length_density=molecular_length_density,
        angular_excluded_volume_average=float(angular_average),
        length_mixing_free_energy_density=length_mixing,
        orientational_entropy_density=float(orientational),
        excluded_volume_free_energy_density=float(excluded),
        total_free_energy_density=float(total),
    )


def length_dependent_cylinder_mixing_entropy_state(
    grid: AngularGrid,
    distributions: np.ndarray,
    lengths: np.ndarray,
    number_densities: np.ndarray,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    molecular_excess_coefficient: float = 0.0,
    osmotic_offset_free_energy_density: float = 0.0,
    azimuth_points: int = 192,
) -> Chapter6LengthDependentCylinderMixingEntropyState:
    """Compute the Chapter 6 entropy with a separate ODF for each length."""

    lengths, densities = _validate_polydisperse_state(lengths, number_densities)
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    strength = _validate_nonnegative_finite(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    packing_length_scale = _validate_nonnegative_finite(
        parsons_lee_packing_length_scale,
        "parsons_lee_packing_length_scale",
    )
    molecular_excess_coefficient = _validate_finite(
        molecular_excess_coefficient,
        "molecular_excess_coefficient",
    )
    osmotic_offset = _validate_finite(
        osmotic_offset_free_energy_density,
        "osmotic_offset_free_energy_density",
    )
    normalized = _normalize_length_distributions(grid, distributions, len(lengths))
    total_density = float(np.sum(densities))
    molecular_length_density = float(np.dot(lengths, densities))
    packing_fraction = float(packing_length_scale * molecular_length_density)
    pl_scale = parsons_lee_scale(packing_fraction)
    kernel = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)
    pair_averages = np.empty((len(lengths), len(lengths)), dtype=float)
    for row in range(len(lengths)):
        weighted_row = normalized[row] * grid.weights
        for column in range(len(lengths)):
            field = np.sum(kernel * normalized[column][None, :], axis=1)
            pair_averages[row, column] = float(
                np.sum(weighted_row * field)
            )

    length_mixing = float(np.sum(densities * (np.log(densities) - 1.0)))
    orientational = float(
        np.sum(
            [
                density * orientational_entropy(grid, distribution)
                for density, distribution in zip(densities, normalized)
            ]
        )
    )
    pair_weights = (
        densities[:, None]
        * densities[None, :]
        * lengths[:, None]
        * lengths[None, :]
    )
    base_excluded = float(diameter * np.sum(pair_weights * pair_averages))
    excluded = float(pl_scale * base_excluded)
    order_basis = legendre_p2(grid.nodes)
    order_parameters = np.asarray(
        [integrate(grid, distribution * order_basis) for distribution in normalized],
        dtype=float,
    )
    meanfield_order_density = float(np.dot(densities * lengths, order_parameters))
    meanfield = float(-0.5 * strength * meanfield_order_density**2)
    molecular_excess = float(molecular_excess_coefficient * molecular_length_density)
    total = (
        length_mixing
        + orientational
        + excluded
        + meanfield
        + molecular_excess
        + osmotic_offset
    )
    return Chapter6LengthDependentCylinderMixingEntropyState(
        lengths=lengths.copy(),
        number_densities=densities.copy(),
        distributions=normalized.copy(),
        cylinder_diameter=diameter,
        total_number_density=total_density,
        molecular_length_density=molecular_length_density,
        pair_angular_excluded_volume_average=pair_averages,
        order_parameters=order_parameters,
        meanfield_order_density=meanfield_order_density,
        maier_saupe_strength=strength,
        parsons_lee_packing_length_scale=packing_length_scale,
        parsons_lee_packing_fraction=packing_fraction,
        parsons_lee_scale=pl_scale,
        molecular_excess_coefficient=molecular_excess_coefficient,
        osmotic_offset_free_energy_density=osmotic_offset,
        length_mixing_free_energy_density=length_mixing,
        orientational_entropy_density=orientational,
        base_excluded_volume_free_energy_density=base_excluded,
        excluded_volume_free_energy_density=excluded,
        meanfield_free_energy_density=meanfield,
        molecular_excess_free_energy_density=molecular_excess,
        total_free_energy_density=float(total),
    )


def length_dependent_cylinder_thermodynamic_state(
    grid: AngularGrid,
    distributions: np.ndarray,
    lengths: np.ndarray,
    number_densities: np.ndarray,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    molecular_excess_coefficient: float = 0.0,
    osmotic_offset_free_energy_density: float = 0.0,
    azimuth_points: int = 192,
) -> Chapter6LengthDependentCylinderThermodynamicState:
    """Compute fixed-ODF Chapter 6 chemical potentials and pressure.

    At a converged ODF fixed point the envelope theorem lets the same formulas
    provide density derivatives of the minimized orientational free energy.
    """

    state = length_dependent_cylinder_mixing_entropy_state(
        grid,
        distributions,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        molecular_excess_coefficient=molecular_excess_coefficient,
        osmotic_offset_free_energy_density=osmotic_offset_free_energy_density,
        azimuth_points=azimuth_points,
    )
    normalized = state.distributions
    orientational_entropies = np.asarray(
        [orientational_entropy(grid, distribution) for distribution in normalized],
        dtype=float,
    )
    weighted_lengths = state.number_densities * state.lengths
    pair_sums = (
        state.pair_angular_excluded_volume_average
        + state.pair_angular_excluded_volume_average.T
    ) @ weighted_lengths
    excluded_chemical_potentials = (
        state.parsons_lee_scale
        * state.cylinder_diameter
        * state.lengths
        * pair_sums
    )
    parsons_lee_density_chemical_potentials = (
        state.base_excluded_volume_free_energy_density
        * parsons_lee_scale_derivative(state.parsons_lee_packing_fraction)
        * state.parsons_lee_packing_length_scale
        * state.lengths
    )
    excluded_chemical_potentials = (
        excluded_chemical_potentials
        + parsons_lee_density_chemical_potentials
    )
    meanfield_chemical_potentials = (
        -state.maier_saupe_strength
        * state.meanfield_order_density
        * state.lengths
        * state.order_parameters
    )
    aggregate_chemical_potentials = (
        np.log(state.number_densities)
        + orientational_entropies
        + excluded_chemical_potentials
        + meanfield_chemical_potentials
        + state.molecular_excess_coefficient * state.lengths
    )
    ideal_mixing_pressure = state.total_number_density
    excluded_volume_pressure = state.excluded_volume_free_energy_density
    meanfield_pressure = state.meanfield_free_energy_density
    molecular_excess_pressure = 0.0
    osmotic_offset_pressure = -state.osmotic_offset_free_energy_density
    osmotic_pressure = float(
        np.dot(state.number_densities, aggregate_chemical_potentials)
        - state.total_free_energy_density
    )
    return Chapter6LengthDependentCylinderThermodynamicState(
        free_energy=state,
        orientational_entropies=orientational_entropies,
        aggregate_chemical_potentials=aggregate_chemical_potentials,
        ideal_mixing_pressure=float(ideal_mixing_pressure),
        excluded_volume_pressure=float(excluded_volume_pressure),
        meanfield_pressure=float(meanfield_pressure),
        molecular_excess_pressure=float(molecular_excess_pressure),
        osmotic_offset_pressure=float(osmotic_offset_pressure),
        osmotic_pressure=osmotic_pressure,
    )


def length_dependent_cylinder_phase_residual(
    isotropic: Chapter6LengthDependentCylinderThermodynamicState,
    nematic: Chapter6LengthDependentCylinderThermodynamicState,
) -> Chapter6LengthDependentCylinderPhaseResidual:
    """Compare two Chapter 6 cylinder phases at the thermodynamic level."""

    if (
        isotropic.free_energy.lengths.shape != nematic.free_energy.lengths.shape
        or not np.allclose(isotropic.free_energy.lengths, nematic.free_energy.lengths)
    ):
        raise ValueError("phase states must use the same length grid")
    chemical_residuals = (
        nematic.aggregate_chemical_potentials
        - isotropic.aggregate_chemical_potentials
    )
    isotropic_mean_length = (
        isotropic.free_energy.molecular_length_density
        / isotropic.free_energy.total_number_density
    )
    nematic_mean_length = (
        nematic.free_energy.molecular_length_density
        / nematic.free_energy.total_number_density
    )
    return Chapter6LengthDependentCylinderPhaseResidual(
        lengths=isotropic.free_energy.lengths.copy(),
        chemical_potential_residuals=chemical_residuals,
        max_chemical_potential_residual=float(np.max(np.abs(chemical_residuals))),
        pressure_residual=float(nematic.osmotic_pressure - isotropic.osmotic_pressure),
        isotropic_mean_length=float(isotropic_mean_length),
        nematic_mean_length=float(nematic_mean_length),
        fractionation_ratio=float(nematic_mean_length / isotropic_mean_length),
    )


def length_dependent_cylinder_variational_derivative(
    grid: AngularGrid,
    distributions: np.ndarray,
    lengths: np.ndarray,
    number_densities: np.ndarray,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    azimuth_points: int = 192,
) -> Chapter6LengthDependentCylinderVariationalDerivative:
    """Return the ODF Euler fields for the length-dependent Chapter 6 ledger."""

    lengths, densities = _validate_polydisperse_state(lengths, number_densities)
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    strength = _validate_nonnegative_finite(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    packing_length_scale = _validate_nonnegative_finite(
        parsons_lee_packing_length_scale,
        "parsons_lee_packing_length_scale",
    )
    normalized = _normalize_length_distributions(grid, distributions, len(lengths))
    molecular_length_density = float(np.dot(lengths, densities))
    packing_fraction = float(packing_length_scale * molecular_length_density)
    pl_scale = parsons_lee_scale(packing_fraction)
    kernel = onsager_kernel_matrix(grid, azimuth_points=azimuth_points)
    weighted_field = np.zeros_like(grid.nodes, dtype=float)
    for length, density, distribution in zip(lengths, densities, normalized):
        field = np.sum(kernel * distribution[None, :], axis=1)
        weighted_field += density * length * field

    excluded_fields = np.vstack(
        [2.0 * pl_scale * diameter * length * weighted_field for length in lengths]
    )
    order_basis = legendre_p2(grid.nodes)
    order_parameters = np.asarray(
        [integrate(grid, distribution * order_basis) for distribution in normalized],
        dtype=float,
    )
    meanfield_order_density = float(np.dot(densities * lengths, order_parameters))
    meanfield_fields = np.vstack(
        [
            -strength * length * meanfield_order_density * order_basis
            for length in lengths
        ]
    )
    positive = normalized > 0.0
    log_distributions = np.where(positive, np.log(normalized), -np.inf)
    euler_fields = log_distributions + excluded_fields + meanfield_fields
    gauge_constants = np.asarray(
        [integrate(grid, distribution * field) for distribution, field in zip(normalized, euler_fields)],
        dtype=float,
    )
    stationarity_residuals = euler_fields - gauge_constants[:, None]
    max_residual = float(np.max(np.abs(stationarity_residuals)))
    return Chapter6LengthDependentCylinderVariationalDerivative(
        lengths=lengths.copy(),
        number_densities=densities.copy(),
        distributions=normalized.copy(),
        excluded_fields=excluded_fields,
        meanfield_fields=meanfield_fields,
        euler_fields=euler_fields,
        gauge_constants=gauge_constants,
        stationarity_residuals=stationarity_residuals,
        max_stationarity_residual=max_residual,
    )


def length_dependent_cylinder_natural_iteration_step(
    grid: AngularGrid,
    distributions: np.ndarray,
    lengths: np.ndarray,
    number_densities: np.ndarray,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    damping: float = 1.0,
    azimuth_points: int = 192,
) -> np.ndarray:
    """Take one natural-iteration step from the Chapter 6 Euler fields."""

    damping = float(damping)
    if not np.isfinite(damping) or not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")
    derivative = length_dependent_cylinder_variational_derivative(
        grid,
        distributions,
        lengths=lengths,
        number_densities=number_densities,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        azimuth_points=azimuth_points,
    )
    updated = []
    for distribution, excluded_field, meanfield_field in zip(
        derivative.distributions,
        derivative.excluded_fields,
        derivative.meanfield_fields,
    ):
        candidate = boltzmann_odf(grid, excluded_field + meanfield_field)
        updated.append(normalize_odf(grid, (1.0 - damping) * distribution + damping * candidate))
    return np.vstack(updated)


def solve_length_dependent_cylinder_odf(
    grid: AngularGrid,
    initial_distributions: np.ndarray,
    lengths: np.ndarray,
    number_densities: np.ndarray,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    molecular_excess_coefficient: float = 0.0,
    osmotic_offset_free_energy_density: float = 0.0,
    damping: float = 0.25,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    azimuth_points: int = 192,
) -> Chapter6LengthDependentCylinderIterationResult:
    """Iterate Chapter 6 length-dependent cylinder ODFs to a fixed point."""

    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    lengths, densities = _validate_polydisperse_state(lengths, number_densities)
    current = _normalize_length_distributions(grid, initial_distributions, len(lengths))

    initial_state = length_dependent_cylinder_mixing_entropy_state(
        grid,
        current,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        molecular_excess_coefficient=molecular_excess_coefficient,
        osmotic_offset_free_energy_density=osmotic_offset_free_energy_density,
        azimuth_points=azimuth_points,
    )
    initial_derivative = length_dependent_cylinder_variational_derivative(
        grid,
        current,
        lengths=lengths,
        number_densities=densities,
        cylinder_diameter=cylinder_diameter,
        maier_saupe_strength=maier_saupe_strength,
        parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
        azimuth_points=azimuth_points,
    )
    free_energy_history = [initial_state.total_free_energy_density]
    stationarity_residual_history = [
        initial_derivative.max_stationarity_residual,
    ]
    step_residual_history = [float("inf")]

    converged = False
    for _ in range(max_iterations):
        updated = length_dependent_cylinder_natural_iteration_step(
            grid,
            current,
            lengths=lengths,
            number_densities=densities,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=maier_saupe_strength,
            parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
            damping=damping,
            azimuth_points=azimuth_points,
        )
        step_residual = float(np.max(np.abs(updated - current)))
        current = updated

        state = length_dependent_cylinder_mixing_entropy_state(
            grid,
            current,
            lengths=lengths,
            number_densities=densities,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=maier_saupe_strength,
            parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
            molecular_excess_coefficient=molecular_excess_coefficient,
            osmotic_offset_free_energy_density=osmotic_offset_free_energy_density,
            azimuth_points=azimuth_points,
        )
        derivative = length_dependent_cylinder_variational_derivative(
            grid,
            current,
            lengths=lengths,
            number_densities=densities,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=maier_saupe_strength,
            parsons_lee_packing_length_scale=parsons_lee_packing_length_scale,
            azimuth_points=azimuth_points,
        )
        free_energy_history.append(state.total_free_energy_density)
        stationarity_residual_history.append(derivative.max_stationarity_residual)
        step_residual_history.append(step_residual)

        if step_residual < tolerance:
            converged = True
            break

    return Chapter6LengthDependentCylinderIterationResult(
        distributions=current.copy(),
        free_energy_history=tuple(free_energy_history),
        stationarity_residual_history=tuple(stationarity_residual_history),
        step_residual_history=tuple(step_residual_history),
        iterations=len(step_residual_history) - 1,
        converged=converged,
    )


def solve_length_dependent_cylinder_cloud_shadow_root(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_number_fractions: np.ndarray,
    initial_cloud_total_density: float,
    initial_shadow_densities: np.ndarray,
    cylinder_diameter: float,
    maier_saupe_strength: float = 0.0,
    parsons_lee_packing_length_scale: float = 0.0,
    isotropic_molecular_excess_coefficient: float = 0.0,
    isotropic_osmotic_offset_free_energy_density: float = 0.0,
    nematic_molecular_excess_coefficient: float = 0.0,
    nematic_osmotic_offset_free_energy_density: float = 0.0,
    isotropic_initial_distributions: np.ndarray | None = None,
    nematic_initial_distributions: np.ndarray | None = None,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 400,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    jacobian_step: float = 1e-6,
    azimuth_points: int = 192,
) -> Chapter6LengthDependentCylinderCloudShadowRoot:
    """Solve fixed-parent cloud and length-resolved shadow coexistence equations."""

    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("lengths must be finite and positive")
    parent_fractions = _validate_parent_fractions(parent_number_fractions, len(lengths))
    cloud_density = _validate_positive_finite(
        initial_cloud_total_density,
        "initial_cloud_total_density",
    )
    shadow = np.asarray(initial_shadow_densities, dtype=float)
    if shadow.shape != lengths.shape:
        raise ValueError("initial_shadow_densities must match lengths")
    if np.any(~np.isfinite(shadow)) or np.any(shadow <= 0.0):
        raise ValueError("initial_shadow_densities must be finite and positive")
    strength = _validate_nonnegative_finite(
        maier_saupe_strength,
        "maier_saupe_strength",
    )
    packing_length_scale = _validate_nonnegative_finite(
        parsons_lee_packing_length_scale,
        "parsons_lee_packing_length_scale",
    )
    isotropic_molecular_excess = _validate_finite(
        isotropic_molecular_excess_coefficient,
        "isotropic_molecular_excess_coefficient",
    )
    isotropic_osmotic_offset = _validate_finite(
        isotropic_osmotic_offset_free_energy_density,
        "isotropic_osmotic_offset_free_energy_density",
    )
    nematic_molecular_excess = _validate_finite(
        nematic_molecular_excess_coefficient,
        "nematic_molecular_excess_coefficient",
    )
    nematic_osmotic_offset = _validate_finite(
        nematic_osmotic_offset_free_energy_density,
        "nematic_osmotic_offset_free_energy_density",
    )
    tol = float(root_tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("root_tolerance must be finite and positive")
    if root_max_iterations < 1:
        raise ValueError("root_max_iterations must be at least 1")
    fd_step = float(jacobian_step)
    if not np.isfinite(fd_step) or fd_step <= 0.0:
        raise ValueError("jacobian_step must be finite and positive")

    if isotropic_initial_distributions is None:
        isotropic_initial = np.ones((len(lengths), len(grid.nodes)), dtype=float)
    else:
        isotropic_initial = _normalize_length_distributions(
            grid,
            isotropic_initial_distributions,
            len(lengths),
        )
    if nematic_initial_distributions is None:
        nematic_initial = isotropic_initial
    else:
        nematic_initial = _normalize_length_distributions(
            grid,
            nematic_initial_distributions,
            len(lengths),
        )

    def unpack(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cloud = float(np.exp(values[0]))
        isotropic_densities = cloud * parent_fractions
        nematic_densities = np.exp(values[1:])
        return isotropic_densities, nematic_densities

    def evaluate(
        values: np.ndarray,
    ) -> tuple[
        Chapter6LengthDependentCylinderIterationResult,
        Chapter6LengthDependentCylinderIterationResult,
        Chapter6LengthDependentCylinderThermodynamicState,
        Chapter6LengthDependentCylinderThermodynamicState,
        Chapter6LengthDependentCylinderPhaseResidual,
        np.ndarray,
    ]:
        isotropic_densities, nematic_densities = unpack(values)
        isotropic_odf = solve_length_dependent_cylinder_odf(
            grid,
            isotropic_initial,
            lengths=lengths,
            number_densities=isotropic_densities,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=strength,
            parsons_lee_packing_length_scale=packing_length_scale,
            damping=odf_damping,
            tolerance=odf_tolerance,
            max_iterations=odf_max_iterations,
            azimuth_points=azimuth_points,
        )
        nematic_odf = solve_length_dependent_cylinder_odf(
            grid,
            nematic_initial,
            lengths=lengths,
            number_densities=nematic_densities,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=strength,
            parsons_lee_packing_length_scale=packing_length_scale,
            damping=odf_damping,
            tolerance=odf_tolerance,
            max_iterations=odf_max_iterations,
            azimuth_points=azimuth_points,
        )
        isotropic = length_dependent_cylinder_thermodynamic_state(
            grid,
            isotropic_odf.distributions,
            lengths=lengths,
            number_densities=isotropic_densities,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=strength,
            parsons_lee_packing_length_scale=packing_length_scale,
            molecular_excess_coefficient=isotropic_molecular_excess,
            osmotic_offset_free_energy_density=isotropic_osmotic_offset,
            azimuth_points=azimuth_points,
        )
        nematic = length_dependent_cylinder_thermodynamic_state(
            grid,
            nematic_odf.distributions,
            lengths=lengths,
            number_densities=nematic_densities,
            cylinder_diameter=cylinder_diameter,
            maier_saupe_strength=strength,
            parsons_lee_packing_length_scale=packing_length_scale,
            molecular_excess_coefficient=nematic_molecular_excess,
            osmotic_offset_free_energy_density=nematic_osmotic_offset,
            azimuth_points=azimuth_points,
        )
        residual = length_dependent_cylinder_phase_residual(isotropic, nematic)
        vector = np.concatenate(
            [
                np.array([residual.pressure_residual], dtype=float),
                residual.chemical_potential_residuals,
            ]
        )
        return isotropic_odf, nematic_odf, isotropic, nematic, residual, vector

    def vector(values: np.ndarray) -> np.ndarray:
        return evaluate(values)[5]

    x = np.concatenate(
        [
            np.array([np.log(cloud_density)], dtype=float),
            np.log(shadow),
        ]
    )
    residual_norm_history: list[float] = []
    step_norm_history: list[float] = []
    converged = False

    for _ in range(root_max_iterations):
        current = evaluate(x)
        root_vector = current[5]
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
                candidate_vector = vector(candidate)
                candidate_norm = float(np.max(np.abs(candidate_vector)))
                if candidate_norm < residual_norm:
                    x = candidate
                    step_norm_history.append(float(np.max(np.abs(damping * delta))))
                    accepted = True
                    break
            damping *= 0.5
        if not accepted:
            break

    (
        final_isotropic_odf,
        final_nematic_odf,
        final_isotropic,
        final_nematic,
        final_residual,
        final_vector,
    ) = evaluate(x)
    isotropic_densities, nematic_densities = unpack(x)
    max_abs_residual = float(np.max(np.abs(final_vector)))
    if max_abs_residual < tol:
        converged = True
    return Chapter6LengthDependentCylinderCloudShadowRoot(
        isotropic_cloud_densities=isotropic_densities.copy(),
        nematic_shadow_densities=nematic_densities.copy(),
        isotropic_odf=final_isotropic_odf,
        nematic_odf=final_nematic_odf,
        isotropic=final_isotropic,
        nematic=final_nematic,
        residual=final_residual,
        residual_vector=final_vector.copy(),
        max_abs_residual=max_abs_residual,
        residual_norm_history=tuple(residual_norm_history),
        step_norm_history=tuple(step_norm_history),
        iterations=len(residual_norm_history),
        converged=converged,
    )


def diagnose_length_dependent_cylinder_molecular_osmotic_grid_refinement(
    lengths: np.ndarray,
    parent_number_densities: np.ndarray,
    initial_shadow_densities: np.ndarray,
    cylinder_diameter: float,
    nematic_molecular_excess_coefficient: float,
    nematic_osmotic_offset_free_energy_density: float,
    candidate_grid_points: int = 24,
    candidate_azimuth_points: int = 96,
    reference_grid_points: int = 32,
    reference_azimuth_points: int = 128,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 300,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
) -> Chapter6MolecularOsmoticGridRefinement:
    """Compare the phase-dependent molecular/osmotic cloud root across grids."""

    lengths, parent_densities = _validate_polydisperse_state(
        lengths,
        parent_number_densities,
    )
    shadow = np.asarray(initial_shadow_densities, dtype=float)
    if shadow.shape != lengths.shape:
        raise ValueError("initial_shadow_densities must match lengths")
    if np.any(~np.isfinite(shadow)) or np.any(shadow <= 0.0):
        raise ValueError("initial_shadow_densities must be finite and positive")
    diameter = _validate_positive_finite(cylinder_diameter, "cylinder_diameter")
    molecular_excess = _validate_finite(
        nematic_molecular_excess_coefficient,
        "nematic_molecular_excess_coefficient",
    )
    osmotic_offset = _validate_finite(
        nematic_osmotic_offset_free_energy_density,
        "nematic_osmotic_offset_free_energy_density",
    )
    if candidate_grid_points < 2 or reference_grid_points < 2:
        raise ValueError("grid point counts must be at least 2")
    if candidate_azimuth_points < 1 or reference_azimuth_points < 1:
        raise ValueError("azimuth point counts must be positive")

    parent_fractions = parent_densities / np.sum(parent_densities)

    def run(grid_points: int, azimuth_points: int) -> Chapter6MolecularOsmoticGridRoot:
        grid = axisymmetric_grid(num_points=grid_points)
        isotropic_initial = np.vstack([uniform_odf(grid) for _ in lengths])
        nematic_initial = np.vstack(
            [
                boltzmann_odf(grid, -0.5 * legendre_p2(grid.nodes)),
                boltzmann_odf(grid, -2.0 * legendre_p2(grid.nodes)),
                boltzmann_odf(grid, -5.0 * legendre_p2(grid.nodes)),
            ]
        )
        root = solve_length_dependent_cylinder_cloud_shadow_root(
            grid,
            lengths=lengths,
            parent_number_fractions=parent_fractions,
            initial_cloud_total_density=float(np.sum(parent_densities)),
            initial_shadow_densities=shadow,
            cylinder_diameter=diameter,
            nematic_molecular_excess_coefficient=molecular_excess,
            nematic_osmotic_offset_free_energy_density=osmotic_offset,
            isotropic_initial_distributions=isotropic_initial,
            nematic_initial_distributions=nematic_initial,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            root_tolerance=root_tolerance,
            root_max_iterations=root_max_iterations,
            azimuth_points=azimuth_points,
        )
        return Chapter6MolecularOsmoticGridRoot(
            grid_points=grid_points,
            azimuth_points=azimuth_points,
            root=root,
        )

    candidate = run(candidate_grid_points, candidate_azimuth_points)
    reference = run(reference_grid_points, reference_azimuth_points)
    fractionation_error = abs(
        candidate.root.residual.fractionation_ratio
        - reference.root.residual.fractionation_ratio
    )
    cloud_error = float(
        np.max(
            np.abs(
                candidate.root.isotropic_cloud_densities
                - reference.root.isotropic_cloud_densities
            )
        )
    )
    shadow_error = float(
        np.max(
            np.abs(
                candidate.root.nematic_shadow_densities
                - reference.root.nematic_shadow_densities
            )
        )
    )
    max_residual = max(candidate.root.max_abs_residual, reference.root.max_abs_residual)
    return Chapter6MolecularOsmoticGridRefinement(
        candidate=candidate,
        reference=reference,
        fractionation_ratio_error=float(fractionation_error),
        max_cloud_density_error=cloud_error,
        max_shadow_density_error=shadow_error,
        max_residual=float(max_residual),
    )


def solve_length_dependent_cylinder_screened_free_energy_cloud_shadow_root(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_number_densities: np.ndarray,
    initial_shadow_densities: np.ndarray,
    cylinder_diameter: float,
    screened_free_energy_model: object,
    debye_length_nm: float,
    isotropic_initial_distributions: np.ndarray | None = None,
    nematic_initial_distributions: np.ndarray | None = None,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 300,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    azimuth_points: int = 96,
) -> Chapter6ScreenedFreeEnergyCloudShadowRoot:
    """Solve a Chapter 6 root using k_N and omega_N predicted from Debye screening."""

    from chromonic.chapter5_residual import predict_chapter5_screened_free_energy

    lengths, parent_densities = _validate_polydisperse_state(
        lengths,
        parent_number_densities,
    )
    shadow = np.asarray(initial_shadow_densities, dtype=float)
    if shadow.shape != lengths.shape:
        raise ValueError("initial_shadow_densities must match lengths")
    if np.any(~np.isfinite(shadow)) or np.any(shadow <= 0.0):
        raise ValueError("initial_shadow_densities must be finite and positive")

    prediction = predict_chapter5_screened_free_energy(
        screened_free_energy_model,
        debye_length_nm=debye_length_nm,
    )
    if isotropic_initial_distributions is None:
        isotropic_initial_distributions = np.vstack([uniform_odf(grid) for _ in lengths])
    if nematic_initial_distributions is None:
        strengths = np.linspace(0.5, 5.0, len(lengths))
        nematic_initial_distributions = np.vstack(
            [
                boltzmann_odf(grid, -strength * legendre_p2(grid.nodes))
                for strength in strengths
            ]
        )

    root = solve_length_dependent_cylinder_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_fractions=parent_densities / np.sum(parent_densities),
        initial_cloud_total_density=float(np.sum(parent_densities)),
        initial_shadow_densities=shadow,
        cylinder_diameter=cylinder_diameter,
        nematic_molecular_excess_coefficient=(
            prediction.nematic_molecular_excess_coefficient
        ),
        nematic_osmotic_offset_free_energy_density=(
            prediction.nematic_osmotic_offset_free_energy_density
        ),
        isotropic_initial_distributions=isotropic_initial_distributions,
        nematic_initial_distributions=nematic_initial_distributions,
        odf_damping=odf_damping,
        odf_tolerance=odf_tolerance,
        odf_max_iterations=odf_max_iterations,
        root_tolerance=root_tolerance,
        root_max_iterations=root_max_iterations,
        azimuth_points=azimuth_points,
    )
    return Chapter6ScreenedFreeEnergyCloudShadowRoot(
        debye_length_nm=float(prediction.debye_length_nm),
        prediction=prediction,
        root=root,
    )


def diagnose_length_dependent_cylinder_screened_free_energy_amplitude_gap(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_number_densities: np.ndarray,
    initial_shadow_densities: np.ndarray,
    cylinder_diameter: float,
    screened_free_energy_model: object,
    debye_length_nm: float,
    target_nematic_molecular_excess_coefficient: float,
    target_nematic_osmotic_offset_free_energy_density: float,
    isotropic_initial_distributions: np.ndarray | None = None,
    nematic_initial_distributions: np.ndarray | None = None,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 300,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    azimuth_points: int = 96,
) -> Chapter6ScreenedFreeEnergyAmplitudeGap:
    """Compare a screened-response root with a target effective-response root."""

    lengths, parent_densities = _validate_polydisperse_state(
        lengths,
        parent_number_densities,
    )
    target_molecular = _validate_finite(
        target_nematic_molecular_excess_coefficient,
        "target_nematic_molecular_excess_coefficient",
    )
    target_osmotic = _validate_finite(
        target_nematic_osmotic_offset_free_energy_density,
        "target_nematic_osmotic_offset_free_energy_density",
    )
    if isotropic_initial_distributions is None:
        isotropic_initial_distributions = np.vstack([uniform_odf(grid) for _ in lengths])
    if nematic_initial_distributions is None:
        strengths = np.linspace(0.5, 5.0, len(lengths))
        nematic_initial_distributions = np.vstack(
            [
                boltzmann_odf(grid, -strength * legendre_p2(grid.nodes))
                for strength in strengths
            ]
        )

    screened = solve_length_dependent_cylinder_screened_free_energy_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_densities=parent_densities,
        initial_shadow_densities=initial_shadow_densities,
        cylinder_diameter=cylinder_diameter,
        screened_free_energy_model=screened_free_energy_model,
        debye_length_nm=debye_length_nm,
        isotropic_initial_distributions=isotropic_initial_distributions,
        nematic_initial_distributions=nematic_initial_distributions,
        odf_damping=odf_damping,
        odf_tolerance=odf_tolerance,
        odf_max_iterations=odf_max_iterations,
        root_tolerance=root_tolerance,
        root_max_iterations=root_max_iterations,
        azimuth_points=azimuth_points,
    )
    target = solve_length_dependent_cylinder_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_fractions=parent_densities / np.sum(parent_densities),
        initial_cloud_total_density=float(np.sum(parent_densities)),
        initial_shadow_densities=initial_shadow_densities,
        cylinder_diameter=cylinder_diameter,
        nematic_molecular_excess_coefficient=target_molecular,
        nematic_osmotic_offset_free_energy_density=target_osmotic,
        isotropic_initial_distributions=isotropic_initial_distributions,
        nematic_initial_distributions=nematic_initial_distributions,
        odf_damping=odf_damping,
        odf_tolerance=odf_tolerance,
        odf_max_iterations=odf_max_iterations,
        root_tolerance=root_tolerance,
        root_max_iterations=root_max_iterations,
        azimuth_points=azimuth_points,
    )

    predicted_molecular = float(
        screened.prediction.nematic_molecular_excess_coefficient
    )
    predicted_osmotic = float(
        screened.prediction.nematic_osmotic_offset_free_energy_density
    )
    screened_signal = float(screened.root.residual.fractionation_ratio - 1.0)
    target_signal = float(target.residual.fractionation_ratio - 1.0)
    if predicted_molecular == 0.0:
        raise ValueError("screened molecular coefficient must be nonzero")
    if predicted_osmotic == 0.0:
        raise ValueError("screened osmotic offset must be nonzero")
    if screened_signal == 0.0:
        raise ValueError("screened fractionation signal must be nonzero")

    return Chapter6ScreenedFreeEnergyAmplitudeGap(
        screened=screened,
        target=target,
        target_nematic_molecular_excess_coefficient=target_molecular,
        target_nematic_osmotic_offset_free_energy_density=target_osmotic,
        molecular_coefficient_amplification=float(
            target_molecular / predicted_molecular
        ),
        osmotic_offset_amplification=float(target_osmotic / predicted_osmotic),
        screened_fractionation_signal=screened_signal,
        target_fractionation_signal=target_signal,
        fractionation_signal_amplification=float(target_signal / screened_signal),
        max_abs_residual=float(max(screened.root.max_abs_residual, target.max_abs_residual)),
    )


def diagnose_length_dependent_cylinder_screened_free_energy_scale_to_target(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_number_densities: np.ndarray,
    initial_shadow_densities: np.ndarray,
    cylinder_diameter: float,
    screened_free_energy_model: object,
    debye_length_nm: float,
    target_nematic_molecular_excess_coefficient: float,
    target_nematic_osmotic_offset_free_energy_density: float,
    lower_scale: float = 1.0,
    upper_scale: float = 32.0,
    scale_tolerance: float = 1e-3,
    max_scale_iterations: int = 16,
    isotropic_initial_distributions: np.ndarray | None = None,
    nematic_initial_distributions: np.ndarray | None = None,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 300,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    azimuth_points: int = 96,
) -> Chapter6ScreenedFreeEnergyScaleCalibration:
    """Find one response scale that matches a target Chapter 6 fractionation."""

    from chromonic.chapter5_residual import predict_chapter5_screened_free_energy

    lengths, parent_densities = _validate_polydisperse_state(
        lengths,
        parent_number_densities,
    )
    target_molecular = _validate_finite(
        target_nematic_molecular_excess_coefficient,
        "target_nematic_molecular_excess_coefficient",
    )
    target_osmotic = _validate_finite(
        target_nematic_osmotic_offset_free_energy_density,
        "target_nematic_osmotic_offset_free_energy_density",
    )
    lower = _validate_positive_finite(lower_scale, "lower_scale")
    upper = _validate_positive_finite(upper_scale, "upper_scale")
    if not lower < upper:
        raise ValueError("lower_scale must be smaller than upper_scale")
    tolerance = _validate_positive_finite(scale_tolerance, "scale_tolerance")
    if max_scale_iterations < 1:
        raise ValueError("max_scale_iterations must be positive")
    shadow = np.asarray(initial_shadow_densities, dtype=float)
    if shadow.shape != lengths.shape:
        raise ValueError("initial_shadow_densities must match lengths")
    if np.any(~np.isfinite(shadow)) or np.any(shadow <= 0.0):
        raise ValueError("initial_shadow_densities must be finite and positive")
    if isotropic_initial_distributions is None:
        isotropic_initial_distributions = np.vstack([uniform_odf(grid) for _ in lengths])
    if nematic_initial_distributions is None:
        strengths = np.linspace(0.5, 5.0, len(lengths))
        nematic_initial_distributions = np.vstack(
            [
                boltzmann_odf(grid, -strength * legendre_p2(grid.nodes))
                for strength in strengths
            ]
        )

    prediction = predict_chapter5_screened_free_energy(
        screened_free_energy_model,
        debye_length_nm=debye_length_nm,
    )

    def run_scaled(scale: float) -> Chapter6ScaledScreenedFreeEnergyCloudShadowRoot:
        scaled_molecular = (
            float(scale) * prediction.nematic_molecular_excess_coefficient
        )
        scaled_osmotic = (
            float(scale) * prediction.nematic_osmotic_offset_free_energy_density
        )
        root = solve_length_dependent_cylinder_cloud_shadow_root(
            grid,
            lengths=lengths,
            parent_number_fractions=parent_densities / np.sum(parent_densities),
            initial_cloud_total_density=float(np.sum(parent_densities)),
            initial_shadow_densities=shadow,
            cylinder_diameter=cylinder_diameter,
            nematic_molecular_excess_coefficient=scaled_molecular,
            nematic_osmotic_offset_free_energy_density=scaled_osmotic,
            isotropic_initial_distributions=isotropic_initial_distributions,
            nematic_initial_distributions=nematic_initial_distributions,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            root_tolerance=root_tolerance,
            root_max_iterations=root_max_iterations,
            azimuth_points=azimuth_points,
        )
        return Chapter6ScaledScreenedFreeEnergyCloudShadowRoot(
            response_scale=float(scale),
            prediction=prediction,
            scaled_nematic_molecular_excess_coefficient=float(scaled_molecular),
            scaled_nematic_osmotic_offset_free_energy_density=float(scaled_osmotic),
            root=root,
        )

    target = solve_length_dependent_cylinder_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_fractions=parent_densities / np.sum(parent_densities),
        initial_cloud_total_density=float(np.sum(parent_densities)),
        initial_shadow_densities=shadow,
        cylinder_diameter=cylinder_diameter,
        nematic_molecular_excess_coefficient=target_molecular,
        nematic_osmotic_offset_free_energy_density=target_osmotic,
        isotropic_initial_distributions=isotropic_initial_distributions,
        nematic_initial_distributions=nematic_initial_distributions,
        odf_damping=odf_damping,
        odf_tolerance=odf_tolerance,
        odf_max_iterations=odf_max_iterations,
        root_tolerance=root_tolerance,
        root_max_iterations=root_max_iterations,
        azimuth_points=azimuth_points,
    )
    target_ratio = float(target.residual.fractionation_ratio)
    target_signal = float(target_ratio - 1.0)
    lower_root = run_scaled(lower)
    upper_root = run_scaled(upper)
    lower_delta = lower_root.root.residual.fractionation_ratio - target_ratio
    upper_delta = upper_root.root.residual.fractionation_ratio - target_ratio
    if lower_delta == 0.0:
        best = lower_root
        iterations = 0
    elif upper_delta == 0.0:
        best = upper_root
        iterations = 0
    else:
        if lower_delta * upper_delta > 0.0:
            raise ValueError("target fractionation ratio is not bracketed")
        best = lower_root if abs(lower_delta) < abs(upper_delta) else upper_root
        lo = lower
        hi = upper
        lo_delta = float(lower_delta)
        iterations = 0
        for iterations in range(1, max_scale_iterations + 1):
            mid = 0.5 * (lo + hi)
            mid_root = run_scaled(mid)
            mid_delta = float(mid_root.root.residual.fractionation_ratio - target_ratio)
            if abs(mid_delta) < abs(
                best.root.residual.fractionation_ratio - target_ratio
            ):
                best = mid_root
            if (hi - lo) < tolerance:
                break
            if lo_delta * mid_delta <= 0.0:
                hi = mid
            else:
                lo = mid
                lo_delta = mid_delta

    scaled_ratio = float(best.root.residual.fractionation_ratio)
    return Chapter6ScreenedFreeEnergyScaleCalibration(
        target=target,
        scaled=best,
        target_fractionation_ratio=target_ratio,
        scaled_fractionation_ratio=scaled_ratio,
        target_fractionation_signal=target_signal,
        scaled_fractionation_signal=float(scaled_ratio - 1.0),
        fractionation_ratio_error=float(abs(scaled_ratio - target_ratio)),
        scaled_nematic_molecular_excess_coefficient=(
            best.scaled_nematic_molecular_excess_coefficient
        ),
        scaled_nematic_osmotic_offset_free_energy_density=(
            best.scaled_nematic_osmotic_offset_free_energy_density
        ),
        response_scale=float(best.response_scale),
        lower_scale=lower,
        upper_scale=upper,
        iterations=int(iterations),
        max_abs_residual=float(max(target.max_abs_residual, best.root.max_abs_residual)),
    )


def diagnose_length_dependent_cylinder_molecular_channel_scale_to_target(
    grid: AngularGrid,
    lengths: np.ndarray,
    parent_number_densities: np.ndarray,
    initial_shadow_densities: np.ndarray,
    cylinder_diameter: float,
    screened_free_energy_model: object,
    debye_length_nm: float,
    target_nematic_molecular_excess_coefficient: float,
    fixed_nematic_osmotic_offset_free_energy_density: float,
    lower_scale: float = 1.0,
    upper_scale: float = 20.0,
    scale_tolerance: float = 1e-3,
    max_scale_iterations: int = 16,
    isotropic_initial_distributions: np.ndarray | None = None,
    nematic_initial_distributions: np.ndarray | None = None,
    odf_damping: float = 0.25,
    odf_tolerance: float = 1e-8,
    odf_max_iterations: int = 300,
    root_tolerance: float = 1e-8,
    root_max_iterations: int = 32,
    azimuth_points: int = 96,
) -> Chapter6MolecularChannelScaleCalibration:
    """Scale only the screened molecular channel at a fixed osmotic offset."""

    from chromonic.chapter5_residual import predict_chapter5_screened_free_energy

    lengths, parent_densities = _validate_polydisperse_state(
        lengths,
        parent_number_densities,
    )
    target_molecular = _validate_finite(
        target_nematic_molecular_excess_coefficient,
        "target_nematic_molecular_excess_coefficient",
    )
    fixed_osmotic = _validate_finite(
        fixed_nematic_osmotic_offset_free_energy_density,
        "fixed_nematic_osmotic_offset_free_energy_density",
    )
    lower = _validate_positive_finite(lower_scale, "lower_scale")
    upper = _validate_positive_finite(upper_scale, "upper_scale")
    if not lower < upper:
        raise ValueError("lower_scale must be smaller than upper_scale")
    tolerance = _validate_positive_finite(scale_tolerance, "scale_tolerance")
    if max_scale_iterations < 1:
        raise ValueError("max_scale_iterations must be positive")
    shadow = np.asarray(initial_shadow_densities, dtype=float)
    if shadow.shape != lengths.shape:
        raise ValueError("initial_shadow_densities must match lengths")
    if np.any(~np.isfinite(shadow)) or np.any(shadow <= 0.0):
        raise ValueError("initial_shadow_densities must be finite and positive")
    if isotropic_initial_distributions is None:
        isotropic_initial_distributions = np.vstack([uniform_odf(grid) for _ in lengths])
    if nematic_initial_distributions is None:
        strengths = np.linspace(0.5, 5.0, len(lengths))
        nematic_initial_distributions = np.vstack(
            [
                boltzmann_odf(grid, -strength * legendre_p2(grid.nodes))
                for strength in strengths
            ]
        )

    prediction = predict_chapter5_screened_free_energy(
        screened_free_energy_model,
        debye_length_nm=debye_length_nm,
    )

    def run_scaled(scale: float) -> Chapter6ScaledScreenedFreeEnergyCloudShadowRoot:
        scaled_molecular = (
            float(scale) * prediction.nematic_molecular_excess_coefficient
        )
        root = solve_length_dependent_cylinder_cloud_shadow_root(
            grid,
            lengths=lengths,
            parent_number_fractions=parent_densities / np.sum(parent_densities),
            initial_cloud_total_density=float(np.sum(parent_densities)),
            initial_shadow_densities=shadow,
            cylinder_diameter=cylinder_diameter,
            nematic_molecular_excess_coefficient=scaled_molecular,
            nematic_osmotic_offset_free_energy_density=fixed_osmotic,
            isotropic_initial_distributions=isotropic_initial_distributions,
            nematic_initial_distributions=nematic_initial_distributions,
            odf_damping=odf_damping,
            odf_tolerance=odf_tolerance,
            odf_max_iterations=odf_max_iterations,
            root_tolerance=root_tolerance,
            root_max_iterations=root_max_iterations,
            azimuth_points=azimuth_points,
        )
        return Chapter6ScaledScreenedFreeEnergyCloudShadowRoot(
            response_scale=float(scale),
            prediction=prediction,
            scaled_nematic_molecular_excess_coefficient=float(scaled_molecular),
            scaled_nematic_osmotic_offset_free_energy_density=float(fixed_osmotic),
            root=root,
        )

    target = solve_length_dependent_cylinder_cloud_shadow_root(
        grid,
        lengths=lengths,
        parent_number_fractions=parent_densities / np.sum(parent_densities),
        initial_cloud_total_density=float(np.sum(parent_densities)),
        initial_shadow_densities=shadow,
        cylinder_diameter=cylinder_diameter,
        nematic_molecular_excess_coefficient=target_molecular,
        nematic_osmotic_offset_free_energy_density=fixed_osmotic,
        isotropic_initial_distributions=isotropic_initial_distributions,
        nematic_initial_distributions=nematic_initial_distributions,
        odf_damping=odf_damping,
        odf_tolerance=odf_tolerance,
        odf_max_iterations=odf_max_iterations,
        root_tolerance=root_tolerance,
        root_max_iterations=root_max_iterations,
        azimuth_points=azimuth_points,
    )
    target_ratio = float(target.residual.fractionation_ratio)
    lower_root = run_scaled(lower)
    upper_root = run_scaled(upper)
    lower_delta = lower_root.root.residual.fractionation_ratio - target_ratio
    upper_delta = upper_root.root.residual.fractionation_ratio - target_ratio
    if lower_delta * upper_delta > 0.0:
        raise ValueError("target fractionation ratio is not bracketed")

    best = lower_root if abs(lower_delta) < abs(upper_delta) else upper_root
    lo = lower
    hi = upper
    lo_delta = float(lower_delta)
    iterations = 0
    for iterations in range(1, max_scale_iterations + 1):
        mid = 0.5 * (lo + hi)
        mid_root = run_scaled(mid)
        mid_delta = float(mid_root.root.residual.fractionation_ratio - target_ratio)
        if abs(mid_delta) < abs(best.root.residual.fractionation_ratio - target_ratio):
            best = mid_root
        if (hi - lo) < tolerance:
            break
        if lo_delta * mid_delta <= 0.0:
            hi = mid
        else:
            lo = mid
            lo_delta = mid_delta

    scaled_ratio = float(best.root.residual.fractionation_ratio)
    return Chapter6MolecularChannelScaleCalibration(
        target=target,
        scaled=best,
        target_fractionation_ratio=target_ratio,
        scaled_fractionation_ratio=scaled_ratio,
        fractionation_ratio_error=float(abs(scaled_ratio - target_ratio)),
        molecular_response_scale=float(best.response_scale),
        scaled_nematic_molecular_excess_coefficient=(
            best.scaled_nematic_molecular_excess_coefficient
        ),
        fixed_nematic_osmotic_offset_free_energy_density=fixed_osmotic,
        osmotic_offset_amplification_against_target=1.0,
        lower_scale=lower,
        upper_scale=upper,
        iterations=int(iterations),
        max_abs_residual=float(max(target.max_abs_residual, best.root.max_abs_residual)),
    )


def diagnose_chapter6_molecular_channel_mechanism_candidate(
    calibration: Chapter6MolecularChannelScaleCalibration,
    candidate_name: str,
    candidate_molecular_response_scale: float,
    candidate_osmotic_offset_amplification: float,
    max_molecular_relative_error: float = 0.05,
    max_osmotic_amplification_error: float = 0.05,
) -> Chapter6MolecularChannelMechanismCandidate:
    """Score a candidate mechanism against the Chapter 6 channel-specific target."""

    if not candidate_name:
        raise ValueError("candidate_name must be nonempty")
    target_scale = _validate_positive_finite(
        calibration.molecular_response_scale,
        "calibration.molecular_response_scale",
    )
    candidate_scale = _validate_positive_finite(
        candidate_molecular_response_scale,
        "candidate_molecular_response_scale",
    )
    target_osmotic = _validate_positive_finite(
        calibration.osmotic_offset_amplification_against_target,
        "calibration.osmotic_offset_amplification_against_target",
    )
    candidate_osmotic = _validate_positive_finite(
        candidate_osmotic_offset_amplification,
        "candidate_osmotic_offset_amplification",
    )
    molecular_tolerance = _validate_nonnegative_finite(
        max_molecular_relative_error,
        "max_molecular_relative_error",
    )
    osmotic_tolerance = _validate_nonnegative_finite(
        max_osmotic_amplification_error,
        "max_osmotic_amplification_error",
    )

    molecular_error = abs(candidate_scale - target_scale) / target_scale
    osmotic_error = abs(candidate_osmotic - target_osmotic)
    molecular_matches = molecular_error <= molecular_tolerance
    osmotic_matches = osmotic_error <= osmotic_tolerance
    return Chapter6MolecularChannelMechanismCandidate(
        candidate_name=str(candidate_name),
        target_molecular_response_scale=float(target_scale),
        candidate_molecular_response_scale=float(candidate_scale),
        molecular_relative_error=float(molecular_error),
        molecular_scale_matches=bool(molecular_matches),
        target_osmotic_offset_amplification=float(target_osmotic),
        candidate_osmotic_offset_amplification=float(candidate_osmotic),
        osmotic_amplification_error=float(osmotic_error),
        osmotic_offset_matches=bool(osmotic_matches),
        passes=bool(molecular_matches and osmotic_matches),
    )


def diagnose_chapter6_molecular_channel_mechanism_ledger(
    calibration: Chapter6MolecularChannelScaleCalibration,
    beta: float = 1.0,
) -> Chapter6MolecularChannelMechanismLedger:
    """Extract the coefficient target for a molecular/effective-stacking mechanism."""

    beta_value = _validate_positive_finite(beta, "beta")
    scale = _validate_positive_finite(
        calibration.molecular_response_scale,
        "calibration.molecular_response_scale",
    )
    target_molecular = _validate_finite(
        calibration.scaled_nematic_molecular_excess_coefficient,
        "calibration.scaled_nematic_molecular_excess_coefficient",
    )
    fixed_osmotic = _validate_finite(
        calibration.fixed_nematic_osmotic_offset_free_energy_density,
        "calibration.fixed_nematic_osmotic_offset_free_energy_density",
    )
    screened_molecular = target_molecular / scale
    additional_molecular = target_molecular - screened_molecular
    target_stacking = target_molecular / beta_value
    screened_stacking = screened_molecular / beta_value
    additional_stacking = additional_molecular / beta_value
    return Chapter6MolecularChannelMechanismLedger(
        beta=float(beta_value),
        molecular_response_scale=float(scale),
        screened_molecular_coefficient=float(screened_molecular),
        target_molecular_coefficient=float(target_molecular),
        additional_molecular_coefficient=float(additional_molecular),
        equivalent_stacking_shift=float(target_stacking),
        screened_stacking_shift=float(screened_stacking),
        additional_stacking_shift=float(additional_stacking),
        fixed_osmotic_offset=float(fixed_osmotic),
        osmotic_offset_preserved=bool(
            np.isclose(calibration.osmotic_offset_amplification_against_target, 1.0)
        ),
    )


def diagnose_chapter6_counterion_release_target(
    ledger: Chapter6MolecularChannelMechanismLedger,
    salt_mM: float,
    reference_salt_mM: float,
) -> Chapter6CounterionReleaseTarget:
    """Infer counterion release per monomer for the missing Chapter 6 k_N."""

    salt = _validate_positive_finite(salt_mM, "salt_mM")
    reference = _validate_positive_finite(reference_salt_mM, "reference_salt_mM")
    log_ratio = float(np.log(reference / salt))
    if log_ratio <= 0.0:
        raise ValueError("reference_salt_mM must be greater than salt_mM")
    target_delta = _validate_finite(
        ledger.additional_molecular_coefficient,
        "ledger.additional_molecular_coefficient",
    )
    released = -target_delta / log_ratio
    predicted = -released * log_ratio
    return Chapter6CounterionReleaseTarget(
        salt_mM=float(salt),
        reference_salt_mM=float(reference),
        log_salt_ratio=float(log_ratio),
        released_counterions_per_monomer=float(released),
        target_additional_molecular_coefficient=float(target_delta),
        predicted_additional_molecular_coefficient=float(predicted),
        residual=float(predicted - target_delta),
        osmotic_offset_preserved=bool(ledger.osmotic_offset_preserved),
    )


def diagnose_chapter6_counterion_release_salt_window_sensitivity(
    ledger: Chapter6MolecularChannelMechanismLedger,
    salt_windows_mM: tuple[tuple[float, float], ...],
) -> Chapter6CounterionReleaseSaltWindowSensitivity:
    """Evaluate counterion-release targets over multiple salt windows."""

    if len(salt_windows_mM) == 0:
        raise ValueError("salt_windows_mM must be nonempty")
    points = tuple(
        diagnose_chapter6_counterion_release_target(
            ledger,
            salt_mM=salt,
            reference_salt_mM=reference,
        )
        for salt, reference in salt_windows_mM
    )
    releases = np.array(
        [point.released_counterions_per_monomer for point in points],
        dtype=float,
    )
    return Chapter6CounterionReleaseSaltWindowSensitivity(
        points=points,
        min_released_counterions_per_monomer=float(np.min(releases)),
        max_released_counterions_per_monomer=float(np.max(releases)),
    )


def diagnose_chapter6_counterion_binding_feasibility(
    sensitivity: Chapter6CounterionReleaseSaltWindowSensitivity,
    charged_sites_per_monomer: float,
    isotropic_bound_fraction: float,
) -> Chapter6CounterionBindingFeasibility:
    """Translate release targets into a minimal counterion-binding occupancy shift.

    This is a deliberately small Langmuir-style check.  If one monovalent
    bound counterion per charged site can be released, then

        nu_release = q_site * (theta_I - theta_N)

    and at fixed salt the corresponding binding-constant ratio is

        K_N / K_I = [theta_N / (1 - theta_N)] / [theta_I / (1 - theta_I)].

    The diagnostic does not claim a microscopic binding law; it checks whether
    the required release is small enough to be a plausible next target.
    """

    if len(sensitivity.points) == 0:
        raise ValueError("sensitivity.points must be nonempty")
    sites = _validate_positive_finite(
        charged_sites_per_monomer,
        "charged_sites_per_monomer",
    )
    theta_i = _validate_finite(
        isotropic_bound_fraction,
        "isotropic_bound_fraction",
    )
    if theta_i <= 0.0 or theta_i >= 1.0:
        raise ValueError("isotropic_bound_fraction must be between 0 and 1")

    points = []
    for target in sensitivity.points:
        release = _validate_nonnegative_finite(
            target.released_counterions_per_monomer,
            "target.released_counterions_per_monomer",
        )
        drop = release / sites
        theta_n = theta_i - drop
        feasible = 0.0 < theta_n < 1.0
        if feasible:
            binding_ratio = (theta_n / (1.0 - theta_n)) / (
                theta_i / (1.0 - theta_i)
            )
        else:
            binding_ratio = np.nan
        predicted_release = sites * (theta_i - theta_n)
        predicted_coefficient = -predicted_release * target.log_salt_ratio
        points.append(
            Chapter6CounterionBindingFeasibilityPoint(
                release_target=target,
                charged_sites_per_monomer=float(sites),
                isotropic_bound_fraction=float(theta_i),
                required_bound_fraction_drop_per_site=float(drop),
                nematic_bound_fraction=float(theta_n),
                binding_constant_ratio=float(binding_ratio),
                predicted_released_counterions_per_monomer=float(predicted_release),
                predicted_additional_molecular_coefficient=float(
                    predicted_coefficient
                ),
                coefficient_residual=float(
                    predicted_coefficient
                    - target.target_additional_molecular_coefficient
                ),
                feasible=bool(feasible),
            )
        )

    drops = np.array(
        [point.required_bound_fraction_drop_per_site for point in points],
        dtype=float,
    )
    ratios = np.array(
        [point.binding_constant_ratio for point in points if point.feasible],
        dtype=float,
    )
    min_ratio = float(np.min(ratios)) if len(ratios) > 0 else float("nan")
    return Chapter6CounterionBindingFeasibility(
        points=tuple(points),
        charged_sites_per_monomer=float(sites),
        isotropic_bound_fraction=float(theta_i),
        max_required_bound_fraction_drop_per_site=float(np.max(drops)),
        min_binding_constant_ratio=min_ratio,
        all_feasible=bool(all(point.feasible for point in points)),
    )


def diagnose_chapter6_counterion_binding_free_energy_closure(
    feasibility: Chapter6CounterionBindingFeasibility,
) -> Chapter6CounterionBindingFreeEnergyClosure:
    """Add explicit Langmuir binding-cost accounting to the release target.

    The counterion-release entropy target uses

        Delta k_release = -nu_release log(c_ref / c_s).

    A Langmuir binding site with bound fraction `theta` has grand potential
    `ln(1 - theta)` in reduced units.  Reducing the nematic bound fraction from
    `theta_I` to `theta_N` therefore adds the site free-energy difference

        q_site log[(1 - theta_N) / (1 - theta_I)].

    This diagnostic keeps those two terms separate.  If the binding-cost term is
    nonzero, a microscopic theory must supply a matching nematic
    binding/electrostatic bonus before the release target is actually closed.
    """

    if len(feasibility.points) == 0:
        raise ValueError("feasibility.points must be nonempty")

    points = []
    for point in feasibility.points:
        if not point.feasible:
            points.append(
                Chapter6CounterionBindingFreeEnergyPoint(
                    feasibility_point=point,
                    langmuir_site_free_energy_difference=float("nan"),
                    release_entropy_coefficient=float("nan"),
                    net_counterion_coefficient=float("nan"),
                    target_additional_molecular_coefficient=float(
                        point.release_target.target_additional_molecular_coefficient
                    ),
                    remaining_coefficient_to_target=float("nan"),
                    required_binding_bonus_per_released_counterion=float("nan"),
                )
            )
            continue
        theta_i = point.isotropic_bound_fraction
        theta_n = point.nematic_bound_fraction
        sites = point.charged_sites_per_monomer
        binding_cost = sites * np.log((1.0 - theta_n) / (1.0 - theta_i))
        release_entropy = point.predicted_additional_molecular_coefficient
        net = release_entropy + binding_cost
        target = point.release_target.target_additional_molecular_coefficient
        remaining = target - net
        released = point.predicted_released_counterions_per_monomer
        if released > 0.0:
            bonus_per_counterion = remaining / released
        else:
            bonus_per_counterion = float("nan")
        points.append(
            Chapter6CounterionBindingFreeEnergyPoint(
                feasibility_point=point,
                langmuir_site_free_energy_difference=float(binding_cost),
                release_entropy_coefficient=float(release_entropy),
                net_counterion_coefficient=float(net),
                target_additional_molecular_coefficient=float(target),
                remaining_coefficient_to_target=float(remaining),
                required_binding_bonus_per_released_counterion=float(
                    bonus_per_counterion
                ),
            )
        )

    feasible_points = [point for point in points if point.feasibility_point.feasible]
    costs = np.array(
        [point.langmuir_site_free_energy_difference for point in feasible_points],
        dtype=float,
    )
    bonuses = np.array(
        [
            point.required_binding_bonus_per_released_counterion
            for point in feasible_points
        ],
        dtype=float,
    )
    return Chapter6CounterionBindingFreeEnergyClosure(
        points=tuple(points),
        max_langmuir_site_free_energy_difference=(
            float(np.max(costs)) if len(costs) > 0 else float("nan")
        ),
        min_required_binding_bonus_per_released_counterion=(
            float(np.min(bonuses)) if len(bonuses) > 0 else float("nan")
        ),
        max_required_binding_bonus_per_released_counterion=(
            float(np.max(bonuses)) if len(bonuses) > 0 else float("nan")
        ),
        all_feasible=bool(feasibility.all_feasible),
    )


def diagnose_chapter6_counterion_order_coupled_binding_closure(
    free_energy: Chapter6CounterionBindingFreeEnergyClosure,
    isotropic_order_parameter: float,
    nematic_order_parameter: float,
    candidate_order_coupling: Optional[float] = None,
    coefficient_tolerance: float = 1e-3,
) -> Chapter6CounterionOrderCoupledBindingClosure:
    """Test whether an order-coupled binding bonus can close the counterion gap.

    The minimal model is

        Delta k_bonus / nu_release = -epsilon_order (S_N - S_I),

    where `epsilon_order` is a reduced binding/electrostatic coupling per
    released counterion.  The function reports the pointwise required
    `epsilon_order` values and the residual from one shared candidate coupling.
    """

    if len(free_energy.points) == 0:
        raise ValueError("free_energy.points must be nonempty")
    s_i = _validate_finite(isotropic_order_parameter, "isotropic_order_parameter")
    s_n = _validate_finite(nematic_order_parameter, "nematic_order_parameter")
    order_gap = s_n - s_i
    if order_gap <= 0.0:
        raise ValueError("nematic_order_parameter must exceed isotropic_order_parameter")
    tolerance = _validate_nonnegative_finite(
        coefficient_tolerance,
        "coefficient_tolerance",
    )

    required = []
    for point in free_energy.points:
        bonus = point.required_binding_bonus_per_released_counterion
        if np.isfinite(bonus):
            required.append(-bonus / order_gap)
    required_values = np.array(required, dtype=float)
    if len(required_values) == 0:
        inferred_candidate = float("nan")
    else:
        inferred_candidate = float(np.mean(required_values))
    if candidate_order_coupling is None:
        candidate = inferred_candidate
    else:
        candidate = _validate_finite(
            candidate_order_coupling,
            "candidate_order_coupling",
        )

    points = []
    for point in free_energy.points:
        release = point.feasibility_point.predicted_released_counterions_per_monomer
        target = point.target_additional_molecular_coefficient
        if not np.isfinite(point.required_binding_bonus_per_released_counterion):
            required_coupling = float("nan")
            bonus_per_counterion = float("nan")
            bonus_coefficient = float("nan")
            total = float("nan")
            residual = float("nan")
        else:
            required_coupling = (
                -point.required_binding_bonus_per_released_counterion / order_gap
            )
            bonus_per_counterion = -candidate * order_gap
            bonus_coefficient = release * bonus_per_counterion
            total = point.net_counterion_coefficient + bonus_coefficient
            residual = total - target
        points.append(
            Chapter6CounterionOrderCoupledBindingPoint(
                free_energy_point=point,
                isotropic_order_parameter=float(s_i),
                nematic_order_parameter=float(s_n),
                order_parameter_gap=float(order_gap),
                required_order_coupling=float(required_coupling),
                candidate_order_coupling=float(candidate),
                predicted_binding_bonus_per_released_counterion=float(
                    bonus_per_counterion
                ),
                predicted_bonus_coefficient=float(bonus_coefficient),
                predicted_total_counterion_coefficient=float(total),
                target_additional_molecular_coefficient=float(target),
                coefficient_residual=float(residual),
            )
        )

    residuals = np.array(
        [
            abs(point.coefficient_residual)
            for point in points
            if np.isfinite(point.coefficient_residual)
        ],
        dtype=float,
    )
    max_residual = float(np.max(residuals)) if len(residuals) > 0 else float("nan")
    return Chapter6CounterionOrderCoupledBindingClosure(
        points=tuple(points),
        isotropic_order_parameter=float(s_i),
        nematic_order_parameter=float(s_n),
        order_parameter_gap=float(order_gap),
        candidate_order_coupling=float(candidate),
        min_required_order_coupling=(
            float(np.min(required_values)) if len(required_values) > 0 else float("nan")
        ),
        max_required_order_coupling=(
            float(np.max(required_values)) if len(required_values) > 0 else float("nan")
        ),
        max_abs_coefficient_residual=max_residual,
        closes_within_tolerance=bool(max_residual <= tolerance),
    )


def diagnose_chapter6_counterion_binding_law_closure(
    sensitivity: Chapter6CounterionReleaseSaltWindowSensitivity,
    charged_sites_per_monomer: float,
    isotropic_bound_fraction: float,
    isotropic_order_parameter: float,
    nematic_order_parameter: float,
    order_coupling: float,
    binding_constant_baseline_per_mM: Optional[float] = None,
    coefficient_tolerance: float = 1e-3,
) -> Chapter6CounterionBindingLawClosure:
    """Evaluate an explicit order-weakened Langmuir binding law.

    The binding law is

        theta_alpha = K_alpha c_s / (1 + K_alpha c_s)
        ln K_alpha = ln K0 - epsilon_order S_alpha.

    The negative sign makes stronger nematic order weaken counterion binding,
    so that `theta_N < theta_I` and counterion release can supply the molecular
    channel.  If no baseline `K0` is supplied, it is inferred from the requested
    isotropic bound fraction at the first salt point.
    """

    if len(sensitivity.points) == 0:
        raise ValueError("sensitivity.points must be nonempty")
    sites = _validate_positive_finite(
        charged_sites_per_monomer,
        "charged_sites_per_monomer",
    )
    theta_i_target = _validate_finite(
        isotropic_bound_fraction,
        "isotropic_bound_fraction",
    )
    if theta_i_target <= 0.0 or theta_i_target >= 1.0:
        raise ValueError("isotropic_bound_fraction must be between 0 and 1")
    s_i = _validate_finite(isotropic_order_parameter, "isotropic_order_parameter")
    s_n = _validate_finite(nematic_order_parameter, "nematic_order_parameter")
    if s_n <= s_i:
        raise ValueError("nematic_order_parameter must exceed isotropic_order_parameter")
    epsilon = _validate_nonnegative_finite(order_coupling, "order_coupling")
    tolerance = _validate_nonnegative_finite(
        coefficient_tolerance,
        "coefficient_tolerance",
    )
    first_salt = _validate_positive_finite(
        sensitivity.points[0].salt_mM,
        "sensitivity.points[0].salt_mM",
    )
    if binding_constant_baseline_per_mM is None:
        k_i = theta_i_target / ((1.0 - theta_i_target) * first_salt)
        k0 = k_i * np.exp(epsilon * s_i)
    else:
        k0 = _validate_positive_finite(
            binding_constant_baseline_per_mM,
            "binding_constant_baseline_per_mM",
        )

    points = []
    for target in sensitivity.points:
        salt = _validate_positive_finite(target.salt_mM, "target.salt_mM")
        reference = _validate_positive_finite(
            target.reference_salt_mM,
            "target.reference_salt_mM",
        )
        k_i = k0 * np.exp(-epsilon * s_i)
        k_n = k0 * np.exp(-epsilon * s_n)
        theta_i = k_i * salt / (1.0 + k_i * salt)
        theta_n = k_n * salt / (1.0 + k_n * salt)
        released = sites * (theta_i - theta_n)
        release_entropy = -released * target.log_salt_ratio
        binding_cost = sites * np.log((1.0 - theta_n) / (1.0 - theta_i))
        order_bonus = -released * epsilon * (s_n - s_i)
        total = release_entropy + binding_cost + order_bonus
        target_coefficient = target.target_additional_molecular_coefficient
        residual = total - target_coefficient
        points.append(
            Chapter6CounterionBindingLawPoint(
                release_target=target,
                salt_mM=float(salt),
                reference_salt_mM=float(reference),
                binding_constant_baseline_per_mM=float(k0),
                order_coupling=float(epsilon),
                isotropic_order_parameter=float(s_i),
                nematic_order_parameter=float(s_n),
                charged_sites_per_monomer=float(sites),
                isotropic_bound_fraction=float(theta_i),
                nematic_bound_fraction=float(theta_n),
                released_counterions_per_monomer=float(released),
                release_entropy_coefficient=float(release_entropy),
                langmuir_site_free_energy_difference=float(binding_cost),
                order_bonus_coefficient=float(order_bonus),
                predicted_total_counterion_coefficient=float(total),
                target_additional_molecular_coefficient=float(target_coefficient),
                coefficient_residual=float(residual),
            )
        )

    residuals = np.array(
        [abs(point.coefficient_residual) for point in points],
        dtype=float,
    )
    max_residual = float(np.max(residuals)) if len(residuals) > 0 else float("nan")
    return Chapter6CounterionBindingLawClosure(
        points=tuple(points),
        binding_constant_baseline_per_mM=float(k0),
        order_coupling=float(epsilon),
        isotropic_order_parameter=float(s_i),
        nematic_order_parameter=float(s_n),
        charged_sites_per_monomer=float(sites),
        max_abs_coefficient_residual=max_residual,
        closes_within_tolerance=bool(max_residual <= tolerance),
    )


def diagnose_chapter6_counterion_binding_law_release_calibration(
    free_energy: Chapter6CounterionBindingFreeEnergyClosure,
    isotropic_order_parameter: float,
    nematic_order_parameter: float,
) -> Chapter6CounterionBindingLawReleaseCalibration:
    """Compare release-matching Langmuir weakening with required bonus scale."""

    if len(free_energy.points) == 0:
        raise ValueError("free_energy.points must be nonempty")
    s_i = _validate_finite(isotropic_order_parameter, "isotropic_order_parameter")
    s_n = _validate_finite(nematic_order_parameter, "nematic_order_parameter")
    order_gap = s_n - s_i
    if order_gap <= 0.0:
        raise ValueError("nematic_order_parameter must exceed isotropic_order_parameter")

    points = []
    for point in free_energy.points:
        feasibility = point.feasibility_point
        if not feasibility.feasible:
            release_coupling = float("nan")
            release_bonus = float("nan")
            required_bonus = float("nan")
            bonus_deficit = float("nan")
            predicted_bonus_coefficient = float("nan")
            required_bonus_coefficient = float("nan")
            coefficient_deficit = float("nan")
        else:
            release_coupling = -np.log(feasibility.binding_constant_ratio) / order_gap
            release_bonus = -release_coupling * order_gap
            required_bonus = point.required_binding_bonus_per_released_counterion
            bonus_deficit = required_bonus - release_bonus
            released = feasibility.predicted_released_counterions_per_monomer
            predicted_bonus_coefficient = released * release_bonus
            required_bonus_coefficient = point.remaining_coefficient_to_target
            coefficient_deficit = required_bonus_coefficient - predicted_bonus_coefficient
        points.append(
            Chapter6CounterionBindingLawReleaseCalibrationPoint(
                feasibility_point=feasibility,
                order_parameter_gap=float(order_gap),
                release_matching_order_coupling=float(release_coupling),
                release_matching_bonus_per_released_counterion=float(release_bonus),
                required_bonus_per_released_counterion=float(required_bonus),
                bonus_deficit_per_released_counterion=float(bonus_deficit),
                predicted_bonus_coefficient=float(predicted_bonus_coefficient),
                required_bonus_coefficient=float(required_bonus_coefficient),
                bonus_coefficient_deficit=float(coefficient_deficit),
            )
        )

    release_couplings = np.array(
        [
            point.release_matching_order_coupling
            for point in points
            if np.isfinite(point.release_matching_order_coupling)
        ],
        dtype=float,
    )
    deficits = np.array(
        [
            point.bonus_deficit_per_released_counterion
            for point in points
            if np.isfinite(point.bonus_deficit_per_released_counterion)
        ],
        dtype=float,
    )
    return Chapter6CounterionBindingLawReleaseCalibration(
        points=tuple(points),
        isotropic_order_parameter=float(s_i),
        nematic_order_parameter=float(s_n),
        order_parameter_gap=float(order_gap),
        min_release_matching_order_coupling=(
            float(np.min(release_couplings))
            if len(release_couplings) > 0
            else float("nan")
        ),
        max_release_matching_order_coupling=(
            float(np.max(release_couplings))
            if len(release_couplings) > 0
            else float("nan")
        ),
        min_bonus_deficit_per_released_counterion=(
            float(np.min(deficits)) if len(deficits) > 0 else float("nan")
        ),
        max_bonus_deficit_per_released_counterion=(
            float(np.max(deficits)) if len(deficits) > 0 else float("nan")
        ),
    )


def diagnose_chapter6_counterion_two_channel_binding_closure(
    calibration: Chapter6CounterionBindingLawReleaseCalibration,
    coefficient_tolerance: float = 1e-12,
) -> Chapter6CounterionTwoChannelBindingClosure:
    """Close the counterion target with separate occupancy and bonus channels."""

    if len(calibration.points) == 0:
        raise ValueError("calibration.points must be nonempty")
    tolerance = _validate_nonnegative_finite(
        coefficient_tolerance,
        "coefficient_tolerance",
    )
    order_gap = _validate_positive_finite(
        calibration.order_parameter_gap,
        "calibration.order_parameter_gap",
    )

    points = []
    for point in calibration.points:
        feasibility = point.feasibility_point
        if not feasibility.feasible:
            occupancy_coupling = float("nan")
            bonus_coupling = float("nan")
            released = float("nan")
            release_entropy = float("nan")
            binding_cost = float("nan")
            occupancy_bonus = float("nan")
            extra_bonus = float("nan")
            total = float("nan")
            target = feasibility.release_target.target_additional_molecular_coefficient
            residual = float("nan")
        else:
            occupancy_coupling = point.release_matching_order_coupling
            bonus_coupling = -point.bonus_deficit_per_released_counterion / order_gap
            released = feasibility.predicted_released_counterions_per_monomer
            release_entropy = feasibility.predicted_additional_molecular_coefficient
            theta_i = feasibility.isotropic_bound_fraction
            theta_n = feasibility.nematic_bound_fraction
            sites = feasibility.charged_sites_per_monomer
            binding_cost = sites * np.log((1.0 - theta_n) / (1.0 - theta_i))
            occupancy_bonus = point.predicted_bonus_coefficient
            extra_bonus = point.bonus_coefficient_deficit
            target = feasibility.release_target.target_additional_molecular_coefficient
            total = release_entropy + binding_cost + occupancy_bonus + extra_bonus
            residual = total - target
        points.append(
            Chapter6CounterionTwoChannelBindingPoint(
                calibration_point=point,
                occupancy_order_coupling=float(occupancy_coupling),
                bonus_order_coupling=float(bonus_coupling),
                order_parameter_gap=float(order_gap),
                released_counterions_per_monomer=float(released),
                release_entropy_coefficient=float(release_entropy),
                langmuir_site_free_energy_difference=float(binding_cost),
                occupancy_order_bonus_coefficient=float(occupancy_bonus),
                extra_order_bonus_coefficient=float(extra_bonus),
                predicted_total_counterion_coefficient=float(total),
                target_additional_molecular_coefficient=float(target),
                coefficient_residual=float(residual),
            )
        )

    occupancy = np.array(
        [
            point.occupancy_order_coupling
            for point in points
            if np.isfinite(point.occupancy_order_coupling)
        ],
        dtype=float,
    )
    bonus = np.array(
        [
            point.bonus_order_coupling
            for point in points
            if np.isfinite(point.bonus_order_coupling)
        ],
        dtype=float,
    )
    residuals = np.array(
        [
            abs(point.coefficient_residual)
            for point in points
            if np.isfinite(point.coefficient_residual)
        ],
        dtype=float,
    )
    max_residual = float(np.max(residuals)) if len(residuals) > 0 else float("nan")
    return Chapter6CounterionTwoChannelBindingClosure(
        points=tuple(points),
        isotropic_order_parameter=calibration.isotropic_order_parameter,
        nematic_order_parameter=calibration.nematic_order_parameter,
        order_parameter_gap=float(order_gap),
        min_occupancy_order_coupling=(
            float(np.min(occupancy)) if len(occupancy) > 0 else float("nan")
        ),
        max_occupancy_order_coupling=(
            float(np.max(occupancy)) if len(occupancy) > 0 else float("nan")
        ),
        min_bonus_order_coupling=(
            float(np.min(bonus)) if len(bonus) > 0 else float("nan")
        ),
        max_bonus_order_coupling=(
            float(np.max(bonus)) if len(bonus) > 0 else float("nan")
        ),
        max_abs_coefficient_residual=max_residual,
        closes_within_tolerance=bool(max_residual <= tolerance),
    )


def diagnose_chapter6_counterion_two_channel_thermodynamic_ledger(
    point: Chapter6CounterionTwoChannelBindingPoint,
    lengths: np.ndarray,
    number_densities: np.ndarray,
) -> Chapter6CounterionTwoChannelThermodynamicLedger:
    """Map a two-channel counterion point into the Chapter 6 `F -> mu_l, Pi` form."""

    lengths, densities = _validate_polydisperse_state(lengths, number_densities)
    molecular_length_density = float(np.dot(lengths, densities))

    def chemical_potential(coefficient: float) -> np.ndarray:
        coefficient = _validate_finite(coefficient, "coefficient")
        return coefficient * lengths

    def free_energy_density(coefficient: float) -> float:
        coefficient = _validate_finite(coefficient, "coefficient")
        return float(coefficient * molecular_length_density)

    def pressure(coefficient: float) -> float:
        mu = chemical_potential(coefficient)
        free_energy = free_energy_density(coefficient)
        return float(np.dot(densities, mu) - free_energy)

    release_mu = chemical_potential(point.release_entropy_coefficient)
    binding_mu = chemical_potential(point.langmuir_site_free_energy_difference)
    occupancy_mu = chemical_potential(point.occupancy_order_bonus_coefficient)
    extra_mu = chemical_potential(point.extra_order_bonus_coefficient)
    total_mu = release_mu + binding_mu + occupancy_mu + extra_mu

    release_free = free_energy_density(point.release_entropy_coefficient)
    binding_free = free_energy_density(point.langmuir_site_free_energy_difference)
    occupancy_free = free_energy_density(point.occupancy_order_bonus_coefficient)
    extra_free = free_energy_density(point.extra_order_bonus_coefficient)
    total_free = release_free + binding_free + occupancy_free + extra_free

    return Chapter6CounterionTwoChannelThermodynamicLedger(
        point=point,
        lengths=lengths.copy(),
        number_densities=densities.copy(),
        molecular_length_density=molecular_length_density,
        release_entropy_free_energy_density=float(release_free),
        langmuir_site_free_energy_density=float(binding_free),
        occupancy_order_bonus_free_energy_density=float(occupancy_free),
        extra_order_bonus_free_energy_density=float(extra_free),
        total_counterion_free_energy_density=float(total_free),
        release_entropy_chemical_potentials=release_mu,
        langmuir_site_chemical_potentials=binding_mu,
        occupancy_order_bonus_chemical_potentials=occupancy_mu,
        extra_order_bonus_chemical_potentials=extra_mu,
        total_counterion_chemical_potentials=total_mu,
        release_entropy_pressure=pressure(point.release_entropy_coefficient),
        langmuir_site_pressure=pressure(point.langmuir_site_free_energy_difference),
        occupancy_order_bonus_pressure=pressure(point.occupancy_order_bonus_coefficient),
        extra_order_bonus_pressure=pressure(point.extra_order_bonus_coefficient),
        total_counterion_pressure=float(np.dot(densities, total_mu) - total_free),
    )


def diagnose_chapter6_counterion_bonus_assignment(
    thermodynamic: Chapter6CounterionTwoChannelThermodynamicLedger,
    tolerance: float = 1e-12,
) -> Chapter6CounterionBonusAssignmentDiagnostic:
    """Check that the extra counterion bonus is a molecular, not reservoir, term."""

    tol = _validate_nonnegative_finite(tolerance, "tolerance")
    molecular_mu = thermodynamic.extra_order_bonus_chemical_potentials.copy()
    molecular_pressure = float(thermodynamic.extra_order_bonus_pressure)

    reservoir_mu = np.zeros_like(molecular_mu)
    reservoir_pressure = float(
        -thermodynamic.extra_order_bonus_free_energy_density
    )
    gap = molecular_mu - reservoir_mu
    max_gap = float(np.max(np.abs(gap))) if gap.size > 0 else 0.0

    preserves = bool(
        max_gap <= tol
        and abs(reservoir_pressure - molecular_pressure) <= tol
    )
    return Chapter6CounterionBonusAssignmentDiagnostic(
        thermodynamic=thermodynamic,
        molecular_assignment_chemical_potentials=molecular_mu,
        molecular_assignment_pressure=molecular_pressure,
        reservoir_assignment_chemical_potentials=reservoir_mu,
        reservoir_assignment_pressure=reservoir_pressure,
        chemical_potential_gap_if_reservoir=gap,
        max_abs_chemical_potential_gap_if_reservoir=max_gap,
        reservoir_pressure_shift=reservoir_pressure,
        reservoir_preserves_molecular_closure=preserves,
    )
