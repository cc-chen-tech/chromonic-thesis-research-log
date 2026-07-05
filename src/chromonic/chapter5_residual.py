"""Finite-dimensional residuals for the Chapter 5 Onsager closure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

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
)
from chromonic.odf import AngularGrid, integrate, legendre_p2, onsager_kernel_matrix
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
class Chapter5CoexistencePhaseState:
    """One phase state for the Chapter 5 I-N coexistence residual scaffold."""

    aggregate_density: float
    molecule_density: float
    osmotic_pressure: float
    lengths: np.ndarray
    length_probabilities: np.ndarray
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
    pressure_residual: float
    global_molecule_residual: float
    phase_fraction_residual: float
    chemical_potential_constant_residual: float
    chemical_potential_linear_residual: float
    max_abs_residual: float
    residual_vector: np.ndarray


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
    boltzmann = np.exp(-2.0 * d_rho * lengths[:, None] * field[None, :])
    z_l = boltzmann @ grid.weights
    distributions = boltzmann / z_l[:, None]
    positive = distributions > 0.0
    return (np.where(positive, distributions * np.log(distributions), 0.0)) @ grid.weights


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
) -> Chapter5SinglePhaseResidual:
    """Evaluate the finite Chapter 5 residual for a trial field and lambda."""

    beta = float(beta)
    stacking_energy = float(stacking_energy)
    d_rho = float(d_rho)
    excluded_volume_scale = float(excluded_volume_scale)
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
        field_numerator += length * prefactor * np.sum(kernel * row[None, :], axis=1)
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
        internal_log_factors=log_partition_factors + effective_d_rho * residual.h_excl_squared,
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


def chapter5_coexistence_phase_state(
    diagnostic: Chapter5SinglePhaseFreeEnergyDiagnostic,
    aggregate_density: float,
) -> Chapter5CoexistencePhaseState:
    """Convert a branch diagnostic into a density-aware coexistence phase state."""

    density = float(aggregate_density)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("aggregate_density must be finite and positive")

    aggregate_counts = density * diagnostic.length_probabilities
    chemical_potentials = (
        np.log(aggregate_counts)
        + diagnostic.stacking_term
        - diagnostic.internal_log_factors
    )
    stationarity_values = chemical_potentials + diagnostic.beta_lambda_1 * diagnostic.lengths
    stationarity_constant = float(np.mean(stationarity_values))
    stationarity_residual = float(np.max(np.abs(stationarity_values - stationarity_constant)))

    return Chapter5CoexistencePhaseState(
        aggregate_density=density,
        molecule_density=density * diagnostic.mean_length,
        osmotic_pressure=density,
        lengths=diagnostic.lengths.copy(),
        length_probabilities=diagnostic.length_probabilities.copy(),
        aggregate_chemical_potentials=chemical_potentials,
        stationarity_values=stationarity_values,
        stationarity_constant=stationarity_constant,
        stationarity_residual=stationarity_residual,
        mean_length=diagnostic.mean_length,
        beta_lambda_1=diagnostic.beta_lambda_1,
        p2_amplitude=diagnostic.p2_amplitude,
        anisotropy_norm=diagnostic.anisotropy_norm,
    )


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
) -> Chapter5LowOrderDensityFractionResidual:
    """Evaluate the explicit low-order density/fraction coexistence residual."""

    pressure_quadratic_coefficient = float(pressure_quadratic_coefficient)
    if not np.isfinite(pressure_quadratic_coefficient):
        raise ValueError("pressure_quadratic_coefficient must be finite")
    excess_free_energy_quadratic_coefficient = float(excess_free_energy_quadratic_coefficient)
    if not np.isfinite(excess_free_energy_quadratic_coefficient):
        raise ValueError("excess_free_energy_quadratic_coefficient must be finite")
    iso_state = chapter5_coexistence_phase_state(
        isotropic,
        aggregate_density=isotropic_aggregate_density,
    )
    nem_state = chapter5_coexistence_phase_state(
        nematic,
        aggregate_density=nematic_aggregate_density,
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
        pressure_residual=pressure_residual,
        global_molecule_residual=residual.global_molecule_residual,
        phase_fraction_residual=residual.phase_fraction_residual,
        chemical_potential_constant_residual=constant,
        chemical_potential_linear_residual=linear,
        max_abs_residual=float(np.max(np.abs(vector))),
        residual_vector=vector,
    )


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
