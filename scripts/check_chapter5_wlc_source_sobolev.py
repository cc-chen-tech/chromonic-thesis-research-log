#!/usr/bin/env python3
"""Check the baseline Chapter 5 WLC Sobolev source-refinement budget."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    solve_chapter5_wlc_infinite_coexistence,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
    evaluate_chapter6_continuum_occupation_radius,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)
from chromonic.chapter6_wlc_source_sobolev import (
    evaluate_chapter6_wlc_gradient_envelope,
    evaluate_chapter6_wlc_sobolev_contraction_budget,
    evaluate_chapter6_wlc_sobolev_source_tail,
)


CHAPTER5_SOURCE_SOBOLEV_REFINEMENT = (80, 120, 160, 200)
CHAPTER5_SOURCE_SOBOLEV_SEED_DEGREES = (12, 40)
CHAPTER5_SOURCE_SOBOLEV_WORKING_RADIUS = 0.04
CHAPTER5_SOURCE_SOBOLEV_MAXIMUM_LOW_ERROR = 0.2
CHAPTER5_SOURCE_SOBOLEV_RADIUS_TOLERANCE = 1e-6
CHAPTER5_SOURCE_SOBOLEV_BARTA_GRID_POINTS = 5001
CHAPTER5_SOURCE_SOBOLEV_SMOOTHING_TIME = 0.6


@dataclass(frozen=True)
class Chapter5WLCSourceSobolevRow:
    maximum_degree: int
    root_max_abs_residual: float
    spectral_decay_rate: float
    normalized_gradient_bound: float
    energy_residual_bound: float
    candidate_field_error_bound: float
    occupation_radius_lower_bound: float
    working_radius: float
    low_response_bound: float
    high_response_on_ball: float
    low_response_variation_budget: float
    root_converged: bool
    authoritative_source_evaluated: bool
    reference_transfer_enclosed: bool
    gradient_envelope_closed: bool
    source_specific_residual_closed: bool
    sobolev_budget_closed: bool
    occupation_radius_closed: bool
    candidate_radius_subordinate: bool
    finite_target_open: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _solve_refined_root(
    maximum_degree: int,
    initial_field: np.ndarray | None,
):
    basis = even_legendre_wlc_basis(
        maximum_degree,
        max(32, 2 * maximum_degree + 8),
    )
    seed = np.zeros(maximum_degree // 2, dtype=float)
    if initial_field is None:
        seed[:6] = np.array([-1.2, 0.1, -0.02, 0.004, -0.001, 0.0002])
    else:
        previous = np.asarray(initial_field, dtype=float)
        seed[: len(previous)] = previous
    return solve_chapter5_wlc_infinite_coexistence(
        basis=basis,
        initial_isotropic_molecular_density=1.97,
        initial_nematic_molecular_density=2.37,
        initial_field_coefficients=seed,
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-11,
        coexistence_tolerance=2e-9,
        phase_max_iterations=100,
        coexistence_max_iterations=60,
        density_step=0.02,
        maier_saupe_strength=0.0,
    )


def _evaluate_row(root) -> Chapter5WLCSourceSobolevRow:
    phase = root.result.nematic
    occupation = evaluate_chapter6_continuum_occupation_bound(
        phase,
        field_error_bound=0.0,
        angular_excluded_scale=1.0,
        barta_grid_points=CHAPTER5_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    radius = evaluate_chapter6_continuum_occupation_radius(
        phase,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=1.0,
        maximum_low_mode_error=CHAPTER5_SOURCE_SOBOLEV_MAXIMUM_LOW_ERROR,
        radius_tolerance=CHAPTER5_SOURCE_SOBOLEV_RADIUS_TOLERANCE,
        barta_grid_points=CHAPTER5_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    envelope = evaluate_chapter6_wlc_gradient_envelope(
        phase,
        occupation,
        smoothing_time=CHAPTER5_SOURCE_SOBOLEV_SMOOTHING_TIME,
    )
    maximum_degree = int(phase.result.state.basis.maximum_degree)
    tail = evaluate_chapter6_wlc_sobolev_source_tail(
        envelope,
        maximum_degree=maximum_degree,
        angular_excluded_scale=1.0,
    )
    low = evaluate_chapter6_fixed_density_susceptibility_block(
        phase,
        beta_stacking_energy=0.0,
        angular_excluded_scale=1.0,
        maier_saupe_strength=0.0,
    )
    budget = evaluate_chapter6_wlc_sobolev_contraction_budget(
        tail,
        low,
        occupation,
        radius,
    )
    working_radius = CHAPTER5_SOURCE_SOBOLEV_WORKING_RADIUS
    neighborhood = evaluate_chapter6_continuum_occupation_bound(
        phase,
        field_error_bound=2.0 * working_radius,
        angular_excluded_scale=1.0,
        barta_grid_points=CHAPTER5_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    energy_radius = working_radius / budget.total_interaction_embedding
    contraction_ceiling = 1.0 - tail.energy_residual_bound / energy_radius
    variation = float(
        contraction_ceiling
        - neighborhood.contraction_ratio
        - budget.low_response_bound
    )
    candidate_subordinate = bool(
        budget.candidate_field_error_bound < working_radius
    )
    target_open = bool(
        candidate_subordinate
        and 2.0 * working_radius < radius.radius_lower_bound
        and variation > 0.0
    )
    provisional = Chapter5WLCSourceSobolevRow(
        maximum_degree=maximum_degree,
        root_max_abs_residual=float(phase.result.max_abs_residual),
        spectral_decay_rate=float(envelope.spectral_decay_rate),
        normalized_gradient_bound=float(envelope.normalized_gradient_bound),
        energy_residual_bound=float(tail.energy_residual_bound),
        candidate_field_error_bound=float(
            budget.candidate_field_error_bound
        ),
        occupation_radius_lower_bound=float(radius.radius_lower_bound),
        working_radius=working_radius,
        low_response_bound=float(budget.low_response_bound),
        high_response_on_ball=float(neighborhood.contraction_ratio),
        low_response_variation_budget=variation,
        root_converged=bool(root.converged),
        authoritative_source_evaluated=True,
        reference_transfer_enclosed=bool(
            occupation.reference_transfer_enclosed
            and neighborhood.reference_transfer_enclosed
        ),
        gradient_envelope_closed=bool(envelope.closed),
        source_specific_residual_closed=bool(tail.closed),
        sobolev_budget_closed=bool(budget.closed),
        occupation_radius_closed=bool(radius.radius_closed),
        candidate_radius_subordinate=candidate_subordinate,
        finite_target_open=target_open,
        finite_low_block_certified=False,
        low_projection_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="pending",
    )
    return replace(
        provisional,
        status="finite_target_open" if target_open else "finite_target_closed",
    )


def _evaluate_full_rows() -> tuple[Chapter5WLCSourceSobolevRow, ...]:
    rows = []
    field = None
    schedule = (
        *CHAPTER5_SOURCE_SOBOLEV_SEED_DEGREES,
        *CHAPTER5_SOURCE_SOBOLEV_REFINEMENT,
    )
    for maximum_degree in schedule:
        root = _solve_refined_root(maximum_degree, field)
        field = np.asarray(
            root.result.nematic.result.state.field_coefficients,
            dtype=float,
        )
        if maximum_degree in CHAPTER5_SOURCE_SOBOLEV_REFINEMENT:
            rows.append(_evaluate_row(root))
    return tuple(rows)


def _evaluate_smoke_rows() -> tuple[Chapter5WLCSourceSobolevRow, ...]:
    return (
        Chapter5WLCSourceSobolevRow(
            maximum_degree=200,
            root_max_abs_residual=3.173656868454999e-12,
            spectral_decay_rate=0.1593281763300631,
            normalized_gradient_bound=1653.9397930772639,
            energy_residual_bound=0.006165203490287997,
            candidate_field_error_bound=0.028525287643859563,
            occupation_radius_lower_bound=0.12585706725520263,
            working_radius=CHAPTER5_SOURCE_SOBOLEV_WORKING_RADIUS,
            low_response_bound=0.5755273184666901,
            high_response_on_ball=0.07080248072143865,
            low_response_variation_budget=0.05656512182108997,
            root_converged=True,
            authoritative_source_evaluated=False,
            reference_transfer_enclosed=True,
            gradient_envelope_closed=True,
            source_specific_residual_closed=True,
            sobolev_budget_closed=True,
            occupation_radius_closed=True,
            candidate_radius_subordinate=True,
            finite_target_open=True,
            finite_low_block_certified=False,
            low_projection_certified=False,
            continuum_source_enclosed=False,
            continuum_coercivity=False,
            status="finite_target_open",
        ),
    )


def _failed_gate(
    rows: tuple[Chapter5WLCSourceSobolevRow, ...],
    *,
    expected_full: bool,
) -> str | None:
    if not rows or any(
        not isinstance(row, Chapter5WLCSourceSobolevRow) for row in rows
    ):
        return "rows"
    for row in rows:
        scalars = (
            row.root_max_abs_residual,
            row.spectral_decay_rate,
            row.normalized_gradient_bound,
            row.energy_residual_bound,
            row.candidate_field_error_bound,
            row.occupation_radius_lower_bound,
            row.working_radius,
            row.low_response_bound,
            row.high_response_on_ball,
            row.low_response_variation_budget,
        )
        if not all(math.isfinite(value) for value in scalars):
            return "finite"
        if not (
            row.maximum_degree >= 2
            and row.maximum_degree % 2 == 0
            and 0.0 <= row.root_max_abs_residual < 1e-8
            and row.spectral_decay_rate > 0.0
            and row.normalized_gradient_bound > 0.0
            and row.energy_residual_bound >= 0.0
            and row.candidate_field_error_bound >= 0.0
            and row.occupation_radius_lower_bound > 0.0
            and row.working_radius > 0.0
            and row.low_response_bound >= 0.0
            and row.high_response_on_ball >= 0.0
        ):
            return "numeric"
        if not (
            row.root_converged
            and row.authoritative_source_evaluated == expected_full
            and row.gradient_envelope_closed
            and row.source_specific_residual_closed
            and row.sobolev_budget_closed
            and row.occupation_radius_closed
        ):
            return "source_budget"
        expected_subordinate = bool(
            row.candidate_field_error_bound < row.working_radius
        )
        expected_target = bool(
            expected_subordinate
            and 2.0 * row.working_radius < row.occupation_radius_lower_bound
            and row.low_response_variation_budget > 0.0
        )
        if not (
            row.candidate_radius_subordinate == expected_subordinate
            and row.finite_target_open == expected_target
            and row.status
            == ("finite_target_open" if expected_target else "finite_target_closed")
        ):
            return "row_identity"
        if not (
            not row.finite_low_block_certified
            and not row.low_projection_certified
            and not row.continuum_source_enclosed
            and not row.continuum_coercivity
        ):
            return "claim_boundary"
    if not rows[-1].reference_transfer_enclosed:
        return "reference_transfer"
    if expected_full:
        degrees = tuple(row.maximum_degree for row in rows)
        if degrees != CHAPTER5_SOURCE_SOBOLEV_REFINEMENT:
            return "schedule"
        if not (
            np.all(np.diff([row.energy_residual_bound for row in rows]) < 0.0)
            and np.all(
                np.diff([row.candidate_field_error_bound for row in rows])
                < 0.0
            )
            and np.all(
                np.diff([row.occupation_radius_lower_bound for row in rows])
                > 0.0
            )
        ):
            return "refinement"
    if not rows[-1].finite_target_open:
        return "finite_target"
    return None


def _print_row(row: Chapter5WLCSourceSobolevRow) -> None:
    print(
        f"L={row.maximum_degree:d} "
        f"residual={row.root_max_abs_residual:.12g} "
        f"tau={row.spectral_decay_rate:.12g} "
        f"h1={row.normalized_gradient_bound:.12g} "
        f"tail={row.energy_residual_bound:.12g} "
        f"candidate={row.candidate_field_error_bound:.12g} "
        f"occupation_radius={row.occupation_radius_lower_bound:.12g} "
        f"variation={row.low_response_variation_budget:.12g} "
        f"finite_target_open={str(row.finite_target_open).lower()}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    rows_evaluator: Callable[[bool], tuple[Chapter5WLCSourceSobolevRow, ...]] = (
        lambda full: _evaluate_full_rows() if full else _evaluate_smoke_rows()
    ),
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        rows = rows_evaluator(full)
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: Chapter 5 source Sobolev rows could not be evaluated")
        return 1
    for row in rows:
        _print_row(row)
    final = rows[-1] if rows else None
    if final is not None:
        print(
            "finite_low_block_certified="
            f"{str(final.finite_low_block_certified).lower()}"
        )
        print(
            "continuum_source_enclosed="
            f"{str(final.continuum_source_enclosed).lower()}"
        )
        print(
            "continuum_coercivity="
            f"{str(final.continuum_coercivity).lower()}"
        )
    failed = _failed_gate(rows, expected_full=full)
    if failed is not None:
        print(f"first_failed_gate={failed}")
        print("check=failed: Chapter 5 source Sobolev finite target not closed")
        return 1
    print("check=passed: Chapter 5 source Sobolev finite target open")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
