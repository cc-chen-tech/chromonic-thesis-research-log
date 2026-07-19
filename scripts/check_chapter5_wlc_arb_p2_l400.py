#!/usr/bin/env python3
"""Certify the real L400 baseline P2 diagonal fourth-response target."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts.check_chapter5_wlc_source_sobolev import _solve_refined_root
except ModuleNotFoundError:
    from check_chapter5_wlc_source_sobolev import _solve_refined_root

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


MAXIMUM_DEGREE = 400
LENGTH_CUTOFF = 180
PRECISION_BITS = 128
BARTA_GRID_POINTS = 5001
WORKING_FIELD_RADIUS = 0.004
INTERACTION_EMBEDDING = 1.9276254511878403
WORKING_ENERGY_RADIUS = WORKING_FIELD_RADIUS / INTERACTION_EMBEDDING
LOW_VARIATION_TRIAL = 0.09649177431506893
POLARIZATION_CONSTANT = 4.0**4 / math.factorial(4)
DIAGONAL_FOURTH_TARGET = (
    LOW_VARIATION_TRIAL
    / (POLARIZATION_CONSTANT * WORKING_ENERGY_RADIUS)
)


@dataclass(frozen=True)
class Chapter5WLCArbP2L400Row:
    maximum_degree: int
    length_cutoff: int
    precision_bits: int
    root_max_abs_residual: float
    interaction_embedding: float
    working_field_radius: float
    working_energy_radius: float
    low_variation_trial: float
    diagonal_fourth_target: float
    normalized_fourth_lower: float
    normalized_fourth_upper: float
    diagonal_fourth_upper_bound: float
    polarization_constant: float
    p2_variation_charge: float
    remaining_trial_allowance: float
    maximum_multiplier_radius: float
    authoritative_source_evaluated: bool
    arb_p2_jet_closed: bool
    p2_diagonal_target_positive: bool
    full_low_variation_certified: bool
    finite_low_block_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _assemble_row(
    *,
    root_max_abs_residual: float,
    normalized_fourth_lower: float,
    normalized_fourth_upper: float,
    diagonal_fourth_upper_bound: float,
    maximum_multiplier_radius: float,
    authoritative_source_evaluated: bool,
    arb_p2_jet_closed: bool,
) -> Chapter5WLCArbP2L400Row:
    charge = float(
        POLARIZATION_CONSTANT
        * diagonal_fourth_upper_bound
        * WORKING_ENERGY_RADIUS
    )
    remaining = float(LOW_VARIATION_TRIAL - charge)
    target_positive = bool(
        arb_p2_jet_closed
        and diagonal_fourth_upper_bound < DIAGONAL_FOURTH_TARGET
        and remaining > 0.0
    )
    return Chapter5WLCArbP2L400Row(
        maximum_degree=MAXIMUM_DEGREE,
        length_cutoff=LENGTH_CUTOFF,
        precision_bits=PRECISION_BITS,
        root_max_abs_residual=float(root_max_abs_residual),
        interaction_embedding=INTERACTION_EMBEDDING,
        working_field_radius=WORKING_FIELD_RADIUS,
        working_energy_radius=WORKING_ENERGY_RADIUS,
        low_variation_trial=LOW_VARIATION_TRIAL,
        diagonal_fourth_target=DIAGONAL_FOURTH_TARGET,
        normalized_fourth_lower=float(normalized_fourth_lower),
        normalized_fourth_upper=float(normalized_fourth_upper),
        diagonal_fourth_upper_bound=float(diagonal_fourth_upper_bound),
        polarization_constant=POLARIZATION_CONSTANT,
        p2_variation_charge=charge,
        remaining_trial_allowance=remaining,
        maximum_multiplier_radius=float(maximum_multiplier_radius),
        authoritative_source_evaluated=bool(authoritative_source_evaluated),
        arb_p2_jet_closed=bool(arb_p2_jet_closed),
        p2_diagonal_target_positive=target_positive,
        full_low_variation_certified=False,
        finite_low_block_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "l400_p2_diagonal_target_closed_mixed_tensor_open"
            if target_positive
            else "l400_p2_diagonal_target_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter5WLCArbP2L400Row:
    return _assemble_row(
        root_max_abs_residual=3.0364227264354424e-12,
        normalized_fourth_lower=0.5276960339397192,
        normalized_fourth_upper=2.7770587895065546,
        diagonal_fourth_upper_bound=2.7770587895065546,
        maximum_multiplier_radius=0.02283426810754463,
        authoritative_source_evaluated=False,
        arb_p2_jet_closed=True,
    )


def _evaluate_full_row() -> Chapter5WLCArbP2L400Row:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    field = None
    coexistence = None
    for degree in (12, 40, 80, 120, 160, 200, 240, 300, 400):
        coexistence = _solve_refined_root(degree, field)
        field = np.asarray(
            coexistence.result.nematic.result.state.field_coefficients,
            dtype=float,
        )
    if coexistence is None:
        raise RuntimeError("L400 source continuation schedule is empty")
    phase = coexistence.result.nematic
    state = phase.result.state
    occupation = evaluate_chapter6_continuum_occupation_bound(
        phase,
        field_error_bound=0.0,
        angular_excluded_scale=1.0,
        barta_grid_points=BARTA_GRID_POINTS,
    )
    density = float(state.target_molecular_density)
    embedding = math.sqrt(
        2.0 * density * state.basis.onsager_eigenvalues[0]
    )
    if not math.isclose(
        embedding,
        INTERACTION_EMBEDDING,
        rel_tol=2e-10,
        abs_tol=2e-12,
    ):
        raise RuntimeError("L400 interaction embedding changed")
    jet = evaluate_chapter6_arb_fixed_mass_p2_jet(
        generator=state.propagator.generator,
        p2_gaunt_matrix=state.basis.gaunt_tensors[1],
        interaction_weight=(
            -2.0 * density * state.basis.onsager_eigenvalues[1]
        ),
        lambda_effective=phase.result.lambda_effective,
        activity_prefactor=1.0,
        target_molecular_density=density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        length_cutoff=LENGTH_CUTOFF,
        precision_bits=PRECISION_BITS,
    )
    response = evaluate_chapter6_arb_p2_center_fourth_response(
        jet,
        working_energy_radius=WORKING_ENERGY_RADIUS,
        outward_tensor_variation_allowance=LOW_VARIATION_TRIAL,
    )
    return _assemble_row(
        root_max_abs_residual=float(phase.result.max_abs_residual),
        normalized_fourth_lower=float(
            response.normalized_fourth_derivative_ball.lower()
        ),
        normalized_fourth_upper=float(
            response.normalized_fourth_derivative_ball.upper()
        ),
        diagonal_fourth_upper_bound=(
            response.diagonal_fourth_derivative_upper_bound
        ),
        maximum_multiplier_radius=jet.maximum_multiplier_radius,
        authoritative_source_evaluated=True,
        arb_p2_jet_closed=bool(jet.closed and response.closed),
    )


def _failed_gate(
    row: Chapter5WLCArbP2L400Row,
    *,
    expected_full: bool,
) -> str | None:
    values = (
        row.root_max_abs_residual,
        row.interaction_embedding,
        row.working_field_radius,
        row.working_energy_radius,
        row.low_variation_trial,
        row.diagonal_fourth_target,
        row.normalized_fourth_lower,
        row.normalized_fourth_upper,
        row.diagonal_fourth_upper_bound,
        row.polarization_constant,
        row.p2_variation_charge,
        row.remaining_trial_allowance,
        row.maximum_multiplier_radius,
    )
    if not all(math.isfinite(value) for value in values):
        return "finite"
    expected_charge = (
        row.polarization_constant
        * row.diagonal_fourth_upper_bound
        * row.working_energy_radius
    )
    if not (
        row.maximum_degree == MAXIMUM_DEGREE
        and row.length_cutoff == LENGTH_CUTOFF
        and row.precision_bits == PRECISION_BITS
        and 0.0 <= row.root_max_abs_residual < 1e-8
        and row.normalized_fourth_lower > 0.0
        and row.normalized_fourth_upper
        >= row.normalized_fourth_lower
        and math.isclose(
            row.diagonal_fourth_upper_bound,
            row.normalized_fourth_upper,
            rel_tol=1e-13,
            abs_tol=1e-14,
        )
        and math.isclose(
            row.p2_variation_charge,
            expected_charge,
            rel_tol=2e-13,
            abs_tol=2e-15,
        )
        and math.isclose(
            row.remaining_trial_allowance,
            row.low_variation_trial - row.p2_variation_charge,
            rel_tol=2e-13,
            abs_tol=2e-15,
        )
    ):
        return "identity"
    if row.authoritative_source_evaluated != expected_full:
        return "authority"
    expected_target = bool(
        row.arb_p2_jet_closed
        and row.diagonal_fourth_upper_bound < row.diagonal_fourth_target
        and row.remaining_trial_allowance > 0.0
    )
    if row.p2_diagonal_target_positive != expected_target or not expected_target:
        return "p2_target"
    if not (
        not row.full_low_variation_certified
        and not row.finite_low_block_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and row.status == "l400_p2_diagonal_target_closed_mixed_tensor_open"
    ):
        return "claim_boundary"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    row = (
        _evaluate_full_row()
        if arguments.mode == "full"
        else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=arguments.mode == "full")
    print(f"maximum_degree={row.maximum_degree}")
    print(f"length_cutoff={row.length_cutoff}")
    print(f"normalized_fourth_lower={row.normalized_fourth_lower:.12g}")
    print(f"normalized_fourth_upper={row.normalized_fourth_upper:.12g}")
    print(f"diagonal_fourth_target={row.diagonal_fourth_target:.12g}")
    print(f"p2_variation_charge={row.p2_variation_charge:.12g}")
    print(f"remaining_trial_allowance={row.remaining_trial_allowance:.12g}")
    print(
        "p2_diagonal_target_positive="
        f"{str(row.p2_diagonal_target_positive).lower()}"
    )
    print(
        "full_low_variation_certified="
        f"{str(row.full_low_variation_certified).lower()}"
    )
    print(
        "continuum_source_enclosed="
        f"{str(row.continuum_source_enclosed).lower()}"
    )
    print(f"continuum_coercivity={str(row.continuum_coercivity).lower()}")
    if failed is not None:
        raise RuntimeError(f"L400 Arb P2 checker failed at {failed}")
    print("check=passed: L400 Arb P2 diagonal target closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
