"""Reduced phase-equilibrium diagnostics for finite aggregate distributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

from chromonic.isotropic import IsotropicDistribution


@dataclass(frozen=True)
class PhaseDiagnostic:
    """Single-phase reduced quantities needed by later coexistence solvers."""

    lengths: np.ndarray
    aggregate_chemical_potentials: np.ndarray
    stationarity_values: np.ndarray
    stationarity_constant: float
    stationarity_residual: float
    osmotic_pressure: float
    total_molecules: float
    total_aggregates: float
    average_length: float
    lambda_1: float


@dataclass(frozen=True)
class TwoPhaseResidual:
    """Direct residuals between two phase diagnostics."""

    aggregate_chemical_potential_differences: np.ndarray
    max_chemical_potential_difference: float
    osmotic_pressure_difference: float


@dataclass(frozen=True)
class PressureMatchedResidual:
    """Chemical-potential residual after matching ideal aggregate pressure."""

    lengths: np.ndarray
    aggregate_chemical_potential_differences: np.ndarray
    max_chemical_potential_difference: float
    osmotic_pressure_difference: float
    pressure_scale_factor: float


@dataclass(frozen=True)
class LengthResidualProjection:
    """Least-squares projection of a length-resolved residual onto low moments."""

    basis_order: int
    basis_names: Tuple[str, ...]
    coefficients: np.ndarray
    reconstructed: np.ndarray
    residuals: np.ndarray
    max_reconstruction_residual: float


@dataclass(frozen=True)
class ProjectionControlFit:
    """Linear response of a projection coefficient to a scalar control."""

    control_name: str
    coefficient_index: int
    control_values: np.ndarray
    target_values: np.ndarray
    intercept: float
    slope: float
    estimated_zero_control: float
    fitted_values: np.ndarray
    fit_residuals: np.ndarray
    max_fit_residual: float


@dataclass(frozen=True)
class ConstrainedCalibrationScore:
    """Dimensionless score for residual closure with observable constraints."""

    linear_error: float
    length_error: float
    projection_error: float
    total_score: float


@dataclass(frozen=True)
class ScoredCalibrationCandidate:
    """A candidate row paired with its constrained calibration score."""

    candidate: Mapping[str, object]
    score: ConstrainedCalibrationScore


def _validate_log_factors(
    distribution: IsotropicDistribution,
    log_factors: Optional[np.ndarray],
) -> np.ndarray:
    if log_factors is None:
        return np.zeros_like(distribution.lengths, dtype=float)

    log_factors = np.asarray(log_factors, dtype=float)
    if log_factors.shape != distribution.lengths.shape:
        raise ValueError("log_factors must match the distribution length grid")
    if not np.all(np.isfinite(log_factors)):
        raise ValueError("log_factors must be finite")
    return log_factors


def phase_diagnostic(
    distribution: IsotropicDistribution,
    log_factors: Optional[np.ndarray] = None,
) -> PhaseDiagnostic:
    """Compute reduced chemical-potential and pressure diagnostics.

    For the ideal finite-aggregate free energy used in the current reduced
    model, the aggregate chemical potential is

        mu_l = log(n_l) + beta J - log_factor_l.

    A distribution produced by the mass-constrained lambda solve should satisfy

        mu_l + beta lambda_1 l = constant

    across all populated lengths. This stationarity check is the local
    prerequisite for a later two-phase I-N coexistence solve.
    """

    lengths = np.asarray(distribution.lengths, dtype=float)
    aggregate_counts = np.asarray(distribution.aggregate_counts, dtype=float)
    if lengths.ndim != 1 or len(lengths) < 1:
        raise ValueError("distribution lengths must be a nonempty one-dimensional array")
    if lengths.shape != aggregate_counts.shape:
        raise ValueError("distribution lengths and aggregate counts must match")
    if np.any(lengths <= 0):
        raise ValueError("distribution lengths must be positive")
    if np.any(aggregate_counts <= 0):
        raise ValueError("aggregate counts must be positive for log chemical potentials")

    log_factors = _validate_log_factors(distribution, log_factors)
    chemical_potentials = (
        np.log(aggregate_counts)
        + distribution.beta * distribution.stacking_energy
        - log_factors
    )
    stationarity_values = chemical_potentials + distribution.beta * distribution.lambda_1 * lengths
    stationarity_constant = float(np.mean(stationarity_values))
    stationarity_residual = float(np.max(np.abs(stationarity_values - stationarity_constant)))

    return PhaseDiagnostic(
        lengths=lengths.copy(),
        aggregate_chemical_potentials=chemical_potentials,
        stationarity_values=stationarity_values,
        stationarity_constant=stationarity_constant,
        stationarity_residual=stationarity_residual,
        osmotic_pressure=distribution.total_aggregates,
        total_molecules=distribution.total_molecules,
        total_aggregates=distribution.total_aggregates,
        average_length=distribution.average_length,
        lambda_1=distribution.lambda_1,
    )


def length_biased_phase_diagnostic(
    distribution: IsotropicDistribution,
    log_factors: Optional[np.ndarray] = None,
    length_bias: float = 0.0,
) -> PhaseDiagnostic:
    """Compute diagnostics with an added linear-in-length log factor.

    This is a small scaffold for testing whether an explicit length-dependent
    solvent/crowding or phase-lambda correction can move coexistence residuals.
    """

    if not np.isfinite(length_bias):
        raise ValueError("length_bias must be finite")
    base_log_factors = _validate_log_factors(distribution, log_factors)
    shifted_log_factors = base_log_factors + float(length_bias) * distribution.lengths
    return phase_diagnostic(distribution, log_factors=shifted_log_factors)


def two_phase_residual(
    first: PhaseDiagnostic,
    second: PhaseDiagnostic,
) -> TwoPhaseResidual:
    """Compare direct chemical-potential and osmotic-pressure residuals."""

    if first.lengths.shape != second.lengths.shape or not np.allclose(first.lengths, second.lengths):
        raise ValueError("phase diagnostics must use the same length grid")

    chemical_potential_differences = (
        second.aggregate_chemical_potentials - first.aggregate_chemical_potentials
    )
    return TwoPhaseResidual(
        aggregate_chemical_potential_differences=chemical_potential_differences,
        max_chemical_potential_difference=float(np.max(np.abs(chemical_potential_differences))),
        osmotic_pressure_difference=second.osmotic_pressure - first.osmotic_pressure,
    )


def pressure_matched_residual(
    reference: PhaseDiagnostic,
    candidate: PhaseDiagnostic,
) -> PressureMatchedResidual:
    """Compare phases after scaling the candidate pressure to the reference.

    In the current ideal-aggregate diagnostic, scaling every `n_l` in one phase
    by a common factor scales the reduced osmotic pressure by the same factor
    and shifts every aggregate chemical potential by `log(scale)`. This removes
    the trivial density offset and leaves the length-dependent mismatch.
    """

    if reference.lengths.shape != candidate.lengths.shape or not np.allclose(
        reference.lengths,
        candidate.lengths,
    ):
        raise ValueError("phase diagnostics must use the same length grid")
    if reference.osmotic_pressure <= 0 or candidate.osmotic_pressure <= 0:
        raise ValueError("osmotic pressures must be positive")

    scale = reference.osmotic_pressure / candidate.osmotic_pressure
    chemical_potential_differences = (
        candidate.aggregate_chemical_potentials
        + np.log(scale)
        - reference.aggregate_chemical_potentials
    )
    return PressureMatchedResidual(
        lengths=reference.lengths.copy(),
        aggregate_chemical_potential_differences=chemical_potential_differences,
        max_chemical_potential_difference=float(np.max(np.abs(chemical_potential_differences))),
        osmotic_pressure_difference=0.0,
        pressure_scale_factor=float(scale),
    )


def project_length_residual(
    lengths: np.ndarray,
    residuals: np.ndarray,
    basis_order: int = 2,
) -> LengthResidualProjection:
    """Project length-resolved residuals onto powers of aggregate length.

    `basis_order=2` gives the first finite-dimensional coexistence target used
    by the current scaffold: the constant and linear-in-length mismatch.
    """

    lengths = np.asarray(lengths, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    if lengths.ndim != 1 or len(lengths) < 1:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if residuals.shape != lengths.shape:
        raise ValueError("residuals must match lengths")
    if np.any(lengths <= 0):
        raise ValueError("lengths must be positive")
    if basis_order < 1:
        raise ValueError("basis_order must be at least 1")
    if basis_order > len(lengths):
        raise ValueError("basis_order cannot exceed the number of lengths")

    basis = np.vstack([lengths**power for power in range(basis_order)]).T
    coefficients, *_ = np.linalg.lstsq(basis, residuals, rcond=None)
    reconstructed = basis @ coefficients
    reconstruction_residuals = residuals - reconstructed
    basis_names = tuple("1" if power == 0 else "l" if power == 1 else f"l^{power}" for power in range(basis_order))
    return LengthResidualProjection(
        basis_order=basis_order,
        basis_names=basis_names,
        coefficients=coefficients,
        reconstructed=reconstructed,
        residuals=reconstruction_residuals,
        max_reconstruction_residual=float(np.max(np.abs(reconstruction_residuals))),
    )


def fit_projection_coefficient_vs_control(
    control_values: np.ndarray,
    coefficient_rows: np.ndarray,
    coefficient_index: int,
    control_name: str = "control",
) -> ProjectionControlFit:
    """Fit one projection coefficient as affine in a scalar control."""

    control_values = np.asarray(control_values, dtype=float)
    coefficient_rows = np.asarray(coefficient_rows, dtype=float)
    if control_values.ndim != 1 or len(control_values) < 2:
        raise ValueError("control_values must contain at least two values")
    if coefficient_rows.ndim != 2 or coefficient_rows.shape[0] != len(control_values):
        raise ValueError("coefficient_rows must have one row per control value")
    if not 0 <= coefficient_index < coefficient_rows.shape[1]:
        raise ValueError("coefficient_index is out of range")
    if not np.all(np.isfinite(control_values)) or not np.all(np.isfinite(coefficient_rows)):
        raise ValueError("control values and coefficients must be finite")

    target_values = coefficient_rows[:, coefficient_index]
    basis = np.vstack([np.ones_like(control_values), control_values]).T
    intercept, slope = np.linalg.lstsq(basis, target_values, rcond=None)[0]
    fitted_values = intercept + slope * control_values
    fit_residuals = target_values - fitted_values
    estimated_zero = float("inf") if abs(slope) < 1e-15 else float(-intercept / slope)
    return ProjectionControlFit(
        control_name=control_name,
        coefficient_index=coefficient_index,
        control_values=control_values.copy(),
        target_values=target_values.copy(),
        intercept=float(intercept),
        slope=float(slope),
        estimated_zero_control=estimated_zero,
        fitted_values=fitted_values,
        fit_residuals=fit_residuals,
        max_fit_residual=float(np.max(np.abs(fit_residuals))),
    )


def constrained_calibration_score(
    linear_coefficient: float,
    average_length: float,
    target_average_length: float,
    linear_scale: float,
    length_tolerance: float,
    target_linear_coefficient: float = 0.0,
    projection_residual: float = 0.0,
    projection_residual_scale: float = 1.0,
    length_weight: float = 1.0,
    projection_weight: float = 0.0,
) -> ConstrainedCalibrationScore:
    """Score a closure candidate against residual and aggregate-length targets.

    The score is intentionally dimensionless and explicit about scales. It is a
    calibration scaffold, not a physical free energy: lower values mean a row is
    closer to the requested residual target while preserving the chosen
    aggregate-length observable.
    """

    values = np.array(
        [
            linear_coefficient,
            average_length,
            target_average_length,
            linear_scale,
            length_tolerance,
            target_linear_coefficient,
            projection_residual,
            projection_residual_scale,
            length_weight,
            projection_weight,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("calibration inputs must be finite")
    if linear_scale <= 0.0:
        raise ValueError("linear_scale must be positive")
    if length_tolerance <= 0.0:
        raise ValueError("length_tolerance must be positive")
    if projection_residual_scale <= 0.0:
        raise ValueError("projection_residual_scale must be positive")
    if length_weight < 0.0 or projection_weight < 0.0:
        raise ValueError("calibration weights must be nonnegative")

    linear_error = (linear_coefficient - target_linear_coefficient) / linear_scale
    length_error = (average_length - target_average_length) / length_tolerance
    projection_error = projection_residual / projection_residual_scale
    total_score = (
        linear_error**2
        + length_weight * length_error**2
        + projection_weight * projection_error**2
    )
    return ConstrainedCalibrationScore(
        linear_error=float(linear_error),
        length_error=float(length_error),
        projection_error=float(projection_error),
        total_score=float(total_score),
    )


def select_best_constrained_calibration_candidate(
    candidates: Sequence[Mapping[str, object]],
    target_average_length: float,
    linear_scale: float,
    length_tolerance: float,
    target_linear_coefficient: float = 0.0,
    projection_residual_scale: float = 1.0,
    length_weight: float = 1.0,
    projection_weight: float = 0.0,
) -> ScoredCalibrationCandidate:
    """Return the lowest-score calibration candidate for one length target."""

    if len(candidates) == 0:
        raise ValueError("candidates must be nonempty")

    best: Optional[ScoredCalibrationCandidate] = None
    for candidate in candidates:
        linear_coefficient = float(candidate["linear_coefficient"])
        average_length = float(candidate["average_length"])
        projection_residual = float(candidate.get("projection_residual", 0.0))
        score = constrained_calibration_score(
            linear_coefficient=linear_coefficient,
            average_length=average_length,
            target_average_length=target_average_length,
            linear_scale=linear_scale,
            length_tolerance=length_tolerance,
            target_linear_coefficient=target_linear_coefficient,
            projection_residual=projection_residual,
            projection_residual_scale=projection_residual_scale,
            length_weight=length_weight,
            projection_weight=projection_weight,
        )
        scored = ScoredCalibrationCandidate(candidate=candidate, score=score)
        if best is None or scored.score.total_score < best.score.total_score:
            best = scored

    return best
