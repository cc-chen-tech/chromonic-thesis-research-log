#!/usr/bin/env python3
"""Audit the baseline P2 Arb response against the low-block variation budget."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts.check_chapter5_wlc_source_sobolev import (
        CHAPTER5_SOURCE_SOBOLEV_WORKING_RADIUS,
        _evaluate_row as _evaluate_source_row,
        _solve_refined_root,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_source_sobolev import (  # type: ignore[no-redef]
        CHAPTER5_SOURCE_SOBOLEV_WORKING_RADIUS,
        _evaluate_row as _evaluate_source_row,
        _solve_refined_root,
    )

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_p2_center_fourth_response,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
CHAPTER5_ARB_LOW_MAXIMUM_DEGREE = 200
CHAPTER5_ARB_LOW_LENGTH_CUTOFF = 200
CHAPTER5_ARB_LOW_PRECISION_BITS = 128
CHAPTER5_ARB_LOW_BARTA_GRID_POINTS = 5001


@dataclass(frozen=True)
class Chapter5WLCArbLowBlockRow:
    maximum_degree: int
    length_cutoff: int
    precision_bits: int
    root_max_abs_residual: float
    working_field_radius: float
    working_energy_radius: float
    low_variation_allowance: float
    normalized_fourth_lower: float
    normalized_fourth_upper: float
    diagonal_fourth_upper_bound: float
    diagonal_variation_charge: float
    polarization_constant: float
    polarized_variation_charge: float
    remaining_diagonal_allowance: float
    remaining_polarized_allowance: float
    authoritative_source_evaluated: bool
    arb_fixed_mass_jet_closed: bool
    p2_diagonal_enclosed: bool
    p2_diagonal_budget_positive: bool
    generic_polarization_budget_positive: bool
    finite_low_tensor_certified: bool
    finite_low_block_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter5WLCArbLowBlockRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    field = None
    root = None
    for maximum_degree in (12, 40, 80, 120, 160, 200):
        root = _solve_refined_root(maximum_degree, field)
        field = np.asarray(
            root.result.nematic.result.state.field_coefficients,
            dtype=float,
        )
    if root is None:
        raise RuntimeError("baseline continuation schedule is empty")
    source_row = _evaluate_source_row(root)
    phase = root.result.nematic
    state = phase.result.state
    occupation = evaluate_chapter6_continuum_occupation_bound(
        phase,
        field_error_bound=0.0,
        angular_excluded_scale=1.0,
        barta_grid_points=CHAPTER5_ARB_LOW_BARTA_GRID_POINTS,
    )
    p2_interaction_weight = float(
        -2.0
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[1]
    )
    embedding = math.sqrt(
        2.0
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
    )
    working_energy_radius = (
        CHAPTER5_SOURCE_SOBOLEV_WORKING_RADIUS / embedding
    )
    jet = evaluate_chapter6_arb_fixed_mass_p2_jet(
        generator=state.propagator.generator,
        p2_gaunt_matrix=state.basis.gaunt_tensors[1],
        interaction_weight=p2_interaction_weight,
        lambda_effective=phase.result.lambda_effective,
        activity_prefactor=1.0,
        target_molecular_density=state.target_molecular_density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        length_cutoff=CHAPTER5_ARB_LOW_LENGTH_CUTOFF,
        precision_bits=CHAPTER5_ARB_LOW_PRECISION_BITS,
    )
    response = evaluate_chapter6_arb_p2_center_fourth_response(
        jet,
        working_energy_radius=working_energy_radius,
        outward_tensor_variation_allowance=(
            source_row.low_response_variation_budget
        ),
    )
    lower = float(response.normalized_fourth_derivative_ball.lower())
    upper = float(response.normalized_fourth_derivative_ball.upper())
    diagonal_charge = float(
        response.diagonal_fourth_derivative_upper_bound
        * response.working_energy_radius
    )
    diagonal_remaining = float(
        response.outward_tensor_variation_allowance - diagonal_charge
    )
    diagonal_positive = bool(
        response.p2_center_fourth_response_enclosed
        and diagonal_remaining > 0.0
    )
    return Chapter5WLCArbLowBlockRow(
        maximum_degree=CHAPTER5_ARB_LOW_MAXIMUM_DEGREE,
        length_cutoff=jet.length_cutoff,
        precision_bits=jet.precision_bits,
        root_max_abs_residual=float(phase.result.max_abs_residual),
        working_field_radius=CHAPTER5_SOURCE_SOBOLEV_WORKING_RADIUS,
        working_energy_radius=response.working_energy_radius,
        low_variation_allowance=response.outward_tensor_variation_allowance,
        normalized_fourth_lower=lower,
        normalized_fourth_upper=upper,
        diagonal_fourth_upper_bound=(
            response.diagonal_fourth_derivative_upper_bound
        ),
        diagonal_variation_charge=diagonal_charge,
        polarization_constant=response.polarization_constant,
        polarized_variation_charge=response.p2_tensor_variation_charge,
        remaining_diagonal_allowance=diagonal_remaining,
        remaining_polarized_allowance=response.remaining_outward_allowance,
        authoritative_source_evaluated=True,
        arb_fixed_mass_jet_closed=bool(jet.closed),
        p2_diagonal_enclosed=bool(
            response.p2_center_fourth_response_enclosed
        ),
        p2_diagonal_budget_positive=diagonal_positive,
        generic_polarization_budget_positive=bool(
            response.p2_outward_budget_positive
        ),
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "p2_diagonal_closed_generic_polarization_insufficient"
            if diagonal_positive and not response.p2_outward_budget_positive
            else "p2_low_block_route_changed"
        ),
    )


def _evaluate_smoke_row() -> Chapter5WLCArbLowBlockRow:
    return Chapter5WLCArbLowBlockRow(
        maximum_degree=200,
        length_cutoff=200,
        precision_bits=128,
        root_max_abs_residual=3.175534216499042e-12,
        working_field_radius=0.04,
        working_energy_radius=0.020750919207541706,
        low_variation_allowance=0.05656512182108997,
        normalized_fourth_lower=1.5757378041744232,
        normalized_fourth_upper=1.7290170136839151,
        diagonal_fourth_upper_bound=1.7290170136839151,
        diagonal_variation_charge=0.035878692359419956,
        polarization_constant=10.666666666666666,
        polarized_variation_charge=0.38270605183381284,
        remaining_diagonal_allowance=0.020686429461670014,
        remaining_polarized_allowance=-0.3261409300127229,
        authoritative_source_evaluated=False,
        arb_fixed_mass_jet_closed=True,
        p2_diagonal_enclosed=True,
        p2_diagonal_budget_positive=True,
        generic_polarization_budget_positive=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="p2_diagonal_closed_generic_polarization_insufficient",
    )


def _failed_gate(
    row: Chapter5WLCArbLowBlockRow,
    *,
    expected_full: bool,
) -> str | None:
    if not isinstance(row, Chapter5WLCArbLowBlockRow):
        return "row_type"
    scalars = (
        row.root_max_abs_residual,
        row.working_field_radius,
        row.working_energy_radius,
        row.low_variation_allowance,
        row.normalized_fourth_lower,
        row.normalized_fourth_upper,
        row.diagonal_fourth_upper_bound,
        row.diagonal_variation_charge,
        row.polarization_constant,
        row.polarized_variation_charge,
        row.remaining_diagonal_allowance,
        row.remaining_polarized_allowance,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    if not (
        row.maximum_degree == CHAPTER5_ARB_LOW_MAXIMUM_DEGREE
        and row.length_cutoff == CHAPTER5_ARB_LOW_LENGTH_CUTOFF
        and row.precision_bits == CHAPTER5_ARB_LOW_PRECISION_BITS
        and row.authoritative_source_evaluated == expected_full
        and 0.0 <= row.root_max_abs_residual < 1e-8
        and row.working_field_radius > 0.0
        and row.working_energy_radius > 0.0
        and row.low_variation_allowance > 0.0
        and row.normalized_fourth_lower <= row.normalized_fourth_upper
        and row.diagonal_fourth_upper_bound
        >= max(abs(row.normalized_fourth_lower), abs(row.normalized_fourth_upper))
    ):
        return "source"
    expected_diagonal = (
        row.diagonal_fourth_upper_bound * row.working_energy_radius
    )
    expected_polarized = row.polarization_constant * expected_diagonal
    if not (
        math.isclose(
            row.diagonal_variation_charge,
            expected_diagonal,
            rel_tol=2e-12,
            abs_tol=1e-14,
        )
        and math.isclose(
            row.polarized_variation_charge,
            expected_polarized,
            rel_tol=2e-12,
            abs_tol=1e-14,
        )
        and math.isclose(
            row.remaining_diagonal_allowance,
            row.low_variation_allowance - row.diagonal_variation_charge,
            rel_tol=2e-12,
            abs_tol=1e-14,
        )
        and math.isclose(
            row.remaining_polarized_allowance,
            row.low_variation_allowance - row.polarized_variation_charge,
            rel_tol=2e-12,
            abs_tol=1e-14,
        )
    ):
        return "arithmetic_identity"
    if not (
        row.arb_fixed_mass_jet_closed
        and row.p2_diagonal_enclosed
        and row.p2_diagonal_budget_positive
        and row.remaining_diagonal_allowance > 0.0
    ):
        return "p2_diagonal"
    if not (
        not row.generic_polarization_budget_positive
        and row.remaining_polarized_allowance < 0.0
        and row.status
        == "p2_diagonal_closed_generic_polarization_insufficient"
    ):
        return "generic_polarization"
    if not (
        not row.finite_low_tensor_certified
        and not row.finite_low_block_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def _print_row(row: Chapter5WLCArbLowBlockRow) -> None:
    print(f"normalized_fourth_lower={row.normalized_fourth_lower:.12g}")
    print(f"normalized_fourth_upper={row.normalized_fourth_upper:.12g}")
    print(f"diagonal_variation_charge={row.diagonal_variation_charge:.12g}")
    print(f"polarized_variation_charge={row.polarized_variation_charge:.12g}")
    print(f"low_variation_allowance={row.low_variation_allowance:.12g}")
    print(
        "p2_diagonal_budget_positive="
        f"{str(row.p2_diagonal_budget_positive).lower()}"
    )
    print(
        "generic_polarization_budget_positive="
        f"{str(row.generic_polarization_budget_positive).lower()}"
    )
    print(
        "finite_low_tensor_certified="
        f"{str(row.finite_low_tensor_certified).lower()}"
    )
    print(
        "continuum_source_enclosed="
        f"{str(row.continuum_source_enclosed).lower()}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[bool], Chapter5WLCArbLowBlockRow] = (
        lambda full: _evaluate_full_row() if full else _evaluate_smoke_row()
    ),
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = row_evaluator(full)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: Chapter 5 Arb low-block row unavailable")
        return 1
    _print_row(row)
    failed = _failed_gate(row, expected_full=full)
    if failed is not None:
        print(f"first_failed_gate={failed}")
        print("check=failed: Chapter 5 Arb low-block audit did not close")
        return 1
    print("check=passed: P2 diagonal enclosed; generic tensor route insufficient")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
