"""Finite Chapter 6 C1 admissibility gate for a Chapter 5 coexistence source."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral


@dataclass(frozen=True)
class Chapter6CoexistenceStabilityGate:
    """One fail-closed coexistence and zero-high-base C1 theorem ledger."""

    coexistence_maximum_degree: int
    certificate_source_maximum_degree: int
    isotropic_density: float
    nematic_density: float
    certificate_source_density: float
    source_density_error: float
    certificate_source_residual: float
    multiplier_residual: float
    pressure_residual: float
    coexistence_tolerance: float
    source_density_tolerance: float
    maximum_complete_c1_upper: float
    mixed_fourth_target: float
    minimum_target_margin_factor: float
    minimum_projected_spectral_gap_lower: float
    c1_source_leaf_count: int
    c1_enclosed_leaf_count: int
    c1_failed_leaf_count: int
    coexistence_chemical_potential_closed: bool
    coexistence_pressure_closed: bool
    coexistence_tails_normalizable: bool
    coexistence_candidate_closed: bool
    source_signature_matches: bool
    certificate_source_closed: bool
    certificate_source_identified: bool
    p2468_artifact_integrity: bool
    c1_source_keys_exactly_once: bool
    c1_full_p2468_ball_enclosed: bool
    c1_cover_closed: bool
    finite_axisymmetric_zero_high_c1_gate_closed: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    global_phase_selection: bool
    modal_converged_binodal: bool
    status: str


def _positive(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _positive_even_degree(value: int, name: str) -> int:
    result = _nonnegative_integer(value, name)
    if result <= 0 or result % 2:
        raise ValueError(f"{name} must be positive and even")
    return result


def evaluate_chapter6_coexistence_stability_gate(
    *,
    coexistence_maximum_degree: int,
    certificate_source_maximum_degree: int,
    isotropic_density: float,
    nematic_density: float,
    certificate_source_density: float,
    certificate_source_residual: float,
    certificate_source_converged: bool,
    multiplier_residual: float,
    pressure_residual: float,
    coexistence_solver_converged: bool,
    isotropic_tail_normalizable: bool,
    nematic_tail_normalizable: bool,
    source_signature_matches: bool,
    p2468_artifact_integrity: bool,
    c1_source_leaf_count: int,
    c1_enclosed_leaf_count: int,
    c1_failed_leaf_count: int,
    c1_source_keys_exactly_once: bool,
    c1_full_p2468_ball_enclosed: bool,
    maximum_complete_c1_upper: float,
    mixed_fourth_target: float,
    minimum_target_margin_factor: float,
    minimum_projected_spectral_gap_lower: float,
    coexistence_tolerance: float = 5e-8,
    source_density_tolerance: float = 5e-8,
) -> Chapter6CoexistenceStabilityGate:
    """Combine phase equilibrium and the matching finite C1 certificate."""

    coexistence_degree = _positive_even_degree(
        coexistence_maximum_degree,
        "coexistence_maximum_degree",
    )
    source_degree = _positive_even_degree(
        certificate_source_maximum_degree,
        "certificate_source_maximum_degree",
    )
    if source_degree < coexistence_degree:
        raise ValueError(
            "certificate_source_maximum_degree must refine the coexistence degree"
        )
    isotropic = _positive(isotropic_density, "isotropic_density")
    nematic = _positive(nematic_density, "nematic_density")
    source_density = _positive(
        certificate_source_density,
        "certificate_source_density",
    )
    source_residual = _finite(
        certificate_source_residual,
        "certificate_source_residual",
    )
    multiplier = _finite(multiplier_residual, "multiplier_residual")
    pressure = _finite(pressure_residual, "pressure_residual")
    coexistence_tol = _positive(
        coexistence_tolerance,
        "coexistence_tolerance",
    )
    source_tol = _positive(
        source_density_tolerance,
        "source_density_tolerance",
    )
    maximum_c1 = _positive(
        maximum_complete_c1_upper,
        "maximum_complete_c1_upper",
    )
    target = _positive(mixed_fourth_target, "mixed_fourth_target")
    margin = _positive(
        minimum_target_margin_factor,
        "minimum_target_margin_factor",
    )
    gap = _finite(
        minimum_projected_spectral_gap_lower,
        "minimum_projected_spectral_gap_lower",
    )
    leaf_count = _nonnegative_integer(
        c1_source_leaf_count,
        "c1_source_leaf_count",
    )
    enclosed_count = _nonnegative_integer(
        c1_enclosed_leaf_count,
        "c1_enclosed_leaf_count",
    )
    failed_count = _nonnegative_integer(
        c1_failed_leaf_count,
        "c1_failed_leaf_count",
    )
    expected_margin = target / maximum_c1
    if not math.isclose(
        margin,
        expected_margin,
        rel_tol=2e-13,
        abs_tol=2e-13,
    ):
        raise ValueError("minimum target margin does not match C1 summary")

    chemical_closed = abs(multiplier) <= coexistence_tol
    pressure_closed = abs(pressure) <= coexistence_tol
    tails_closed = bool(
        isotropic_tail_normalizable and nematic_tail_normalizable
    )
    candidate_closed = bool(
        coexistence_solver_converged
        and chemical_closed
        and pressure_closed
        and tails_closed
    )
    density_error = abs(source_density - nematic)
    source_closed = bool(
        certificate_source_converged
        and abs(source_residual) <= source_tol
    )
    source_identified = bool(
        source_signature_matches
        and source_closed
        and density_error <= source_tol
    )
    c1_closed = bool(
        leaf_count == 478
        and enclosed_count == 478
        and failed_count == 0
        and c1_source_keys_exactly_once
        and c1_full_p2468_ball_enclosed
        and maximum_c1 < target
        and margin > 1.0
        and gap > 0.0
    )
    finite_gate = bool(
        candidate_closed
        and source_identified
        and p2468_artifact_integrity
        and c1_closed
    )
    return Chapter6CoexistenceStabilityGate(
        coexistence_maximum_degree=coexistence_degree,
        certificate_source_maximum_degree=source_degree,
        isotropic_density=isotropic,
        nematic_density=nematic,
        certificate_source_density=source_density,
        source_density_error=density_error,
        certificate_source_residual=source_residual,
        multiplier_residual=multiplier,
        pressure_residual=pressure,
        coexistence_tolerance=coexistence_tol,
        source_density_tolerance=source_tol,
        maximum_complete_c1_upper=maximum_c1,
        mixed_fourth_target=target,
        minimum_target_margin_factor=margin,
        minimum_projected_spectral_gap_lower=gap,
        c1_source_leaf_count=leaf_count,
        c1_enclosed_leaf_count=enclosed_count,
        c1_failed_leaf_count=failed_count,
        coexistence_chemical_potential_closed=chemical_closed,
        coexistence_pressure_closed=pressure_closed,
        coexistence_tails_normalizable=tails_closed,
        coexistence_candidate_closed=candidate_closed,
        source_signature_matches=bool(source_signature_matches),
        certificate_source_closed=source_closed,
        certificate_source_identified=source_identified,
        p2468_artifact_integrity=bool(p2468_artifact_integrity),
        c1_source_keys_exactly_once=bool(c1_source_keys_exactly_once),
        c1_full_p2468_ball_enclosed=bool(
            c1_full_p2468_ball_enclosed
        ),
        c1_cover_closed=c1_closed,
        finite_axisymmetric_zero_high_c1_gate_closed=finite_gate,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        global_phase_selection=False,
        modal_converged_binodal=False,
        status=(
            "chapter6_coexistence_c1_gate_closed"
            if finite_gate
            else "chapter6_coexistence_c1_gate_open"
        ),
    )
