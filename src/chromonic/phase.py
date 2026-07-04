"""Reduced phase-equilibrium diagnostics for finite aggregate distributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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
