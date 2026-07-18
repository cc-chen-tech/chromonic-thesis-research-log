#!/usr/bin/env python3
"""Check the positive susceptibility reduction for the Chapter 6 source."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_wlc_continuum_occupation as continuum_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_continuum_occupation as continuum_checker

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCInfinitePhaseRoot,
    solve_chapter5_wlc_infinite_phase,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
    evaluate_chapter6_continuum_occupation_radius,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
    evaluate_chapter6_source_contraction_ball_target,
    evaluate_chapter6_source_contraction_budget,
)
from chromonic.chapter6_wlc_source_tail import (
    chapter6_axisymmetric_source_tail_bound,
)


CHAPTER6_SOURCE_CONTRACTION_REFINEMENT = (60, 80, 100, 120)
CHAPTER6_SOURCE_CONTRACTION_BETA_STACKING_ENERGY = 0.3
CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_SOURCE_CONTRACTION_MAIER_SAUPE_STRENGTH = 0.4
CHAPTER6_SOURCE_CONTRACTION_PERSISTENCE_LENGTH = 10.0
CHAPTER6_SOURCE_CONTRACTION_JACOBIAN_STEPS = (3e-6, 1e-6, 3e-7)
CHAPTER6_SOURCE_CONTRACTION_BARTA_GRID_POINTS = 5001
CHAPTER6_SOURCE_CONTRACTION_MAXIMUM_LOW_ERROR = 0.15
CHAPTER6_SOURCE_CONTRACTION_RADIUS_TOLERANCE = 1e-6
CHAPTER6_SOURCE_CONTRACTION_WORKING_RADIUS = 0.08


@dataclass(frozen=True)
class Chapter6WLCSourceContractionRow:
    maximum_degree: int
    molecular_density: float
    second_length_moment: float
    lambda_effective: float
    root_max_abs_residual: float
    source_linf_tail_bound: float
    mass_slope: float
    low_response_bound: float
    low_response_step_spread: float
    maximum_symmetry_error: float
    minimum_response_eigenvalue: float
    high_response_bound: float
    cross_block_bound: float
    center_block_operator_bound: float
    tail_energy_residual_bound: float
    total_interaction_embedding: float
    candidate_energy_error_bound: float
    candidate_field_error_bound: float
    candidate_multiplier_error_bound: float
    candidate_total_generator_error_bound: float
    occupation_radius_lower_bound: float
    occupation_radius_upper_bound: float
    working_radius: float
    high_response_on_ball: float
    invariance_contraction_ceiling: float
    allowable_uniform_low_response: float
    low_response_variation_budget: float
    root_converged: bool
    finite_block_closed: bool
    reference_transfer_enclosed: bool
    positive_block_reduction_closed: bool
    center_contraction_budget_closed: bool
    candidate_radius_subordinate: bool
    ball_target_open: bool
    finite_low_block_certified: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-9, atol=2e-10))


def _failed_gate(
    row: Chapter6WLCSourceContractionRow,
    *,
    expected_maximum_degree: int,
) -> str | None:
    if not isinstance(row, Chapter6WLCSourceContractionRow):
        return "row_type"
    finite = np.asarray(
        [
            row.molecular_density,
            row.second_length_moment,
            row.lambda_effective,
            row.root_max_abs_residual,
            row.source_linf_tail_bound,
            row.mass_slope,
            row.low_response_bound,
            row.low_response_step_spread,
            row.maximum_symmetry_error,
            row.minimum_response_eigenvalue,
            row.high_response_bound,
            row.cross_block_bound,
            row.center_block_operator_bound,
            row.tail_energy_residual_bound,
            row.total_interaction_embedding,
            row.candidate_energy_error_bound,
            row.candidate_field_error_bound,
            row.candidate_multiplier_error_bound,
            row.candidate_total_generator_error_bound,
            row.occupation_radius_lower_bound,
            row.occupation_radius_upper_bound,
            row.working_radius,
            row.high_response_on_ball,
            row.invariance_contraction_ceiling,
            row.allowable_uniform_low_response,
            row.low_response_variation_budget,
        ],
        dtype=float,
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"
    if not (
        isinstance(row.maximum_degree, (Integral, np.integer))
        and not isinstance(row.maximum_degree, (bool, np.bool_))
        and row.maximum_degree == expected_maximum_degree
    ):
        return "degree"
    if not (
        row.root_converged
        and row.root_max_abs_residual >= 0.0
        and row.root_max_abs_residual < 1e-8
        and row.molecular_density > 0.0
        and row.second_length_moment > 0.0
    ):
        return "root"
    if not (
        row.finite_block_closed
        and row.mass_slope < 0.0
        and 0.0 < row.low_response_bound < 1.0
        and 0.0 <= row.low_response_step_spread < 1e-4
        and 0.0 <= row.maximum_symmetry_error < 1e-6
        and row.minimum_response_eigenvalue > -1e-6
    ):
        return "finite_low_block"
    expected_cross = math.sqrt(
        row.low_response_bound * row.high_response_bound
    )
    expected_total = row.low_response_bound + row.high_response_bound
    if not (
        row.reference_transfer_enclosed
        and row.positive_block_reduction_closed
        and row.center_contraction_budget_closed
        and row.high_response_bound > 0.0
        and _close(row.cross_block_bound, expected_cross)
        and _close(row.center_block_operator_bound, expected_total)
        and row.center_block_operator_bound < 1.0
    ):
        return "positive_block_identity"
    if not (
        row.source_linf_tail_bound > 0.0
        and _close(
            row.tail_energy_residual_bound**2,
            row.source_linf_tail_bound,
        )
        and _close(
            row.candidate_energy_error_bound,
            row.tail_energy_residual_bound
            / (1.0 - row.center_block_operator_bound),
        )
        and _close(
            row.candidate_field_error_bound,
            row.total_interaction_embedding
            * row.candidate_energy_error_bound,
        )
        and _close(
            row.candidate_multiplier_error_bound,
            row.candidate_field_error_bound,
        )
        and _close(
            row.candidate_total_generator_error_bound,
            row.candidate_field_error_bound
            + row.candidate_multiplier_error_bound,
        )
    ):
        return "candidate_radius_identity"
    if not (
        row.occupation_radius_lower_bound > 0.0
        and row.occupation_radius_upper_bound
        >= row.occupation_radius_lower_bound
        and row.occupation_radius_upper_bound
        - row.occupation_radius_lower_bound
        <= CHAPTER6_SOURCE_CONTRACTION_RADIUS_TOLERANCE
    ):
        return "occupation_radius"
    expected_subordinate = bool(
        row.candidate_total_generator_error_bound
        < row.occupation_radius_lower_bound
    )
    if row.candidate_radius_subordinate != expected_subordinate:
        return "radius_classification"
    expected_energy_radius = (
        row.working_radius / row.total_interaction_embedding
    )
    expected_ceiling = (
        1.0 - row.tail_energy_residual_bound / expected_energy_radius
    )
    expected_allowable = expected_ceiling - row.high_response_on_ball
    expected_variation = expected_allowable - row.low_response_bound
    expected_target = bool(
        row.working_radius > row.candidate_field_error_bound
        and 2.0 * row.working_radius < row.occupation_radius_lower_bound
        and expected_ceiling > 0.0
        and expected_variation > 0.0
    )
    if not (
        _close(
            row.working_radius,
            CHAPTER6_SOURCE_CONTRACTION_WORKING_RADIUS,
        )
        and row.high_response_on_ball > 0.0
        and _close(row.invariance_contraction_ceiling, expected_ceiling)
        and _close(row.allowable_uniform_low_response, expected_allowable)
        and _close(row.low_response_variation_budget, expected_variation)
        and row.ball_target_open == expected_target
    ):
        return "ball_target"
    if not (
        not row.finite_low_block_certified
        and not row.low_projection_certified
        and not row.source_specific_p2_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


@lru_cache(maxsize=1)
def _authoritative_l60_root() -> Chapter5WLCInfinitePhaseRoot:
    root = continuum_checker.shifted_checker._authoritative_roots()[60]
    if not root.converged:
        raise RuntimeError("corrected L60 source did not converge")
    return root


def _solve_refined_root(
    maximum_degree: int,
    initial_field: np.ndarray | None,
) -> Chapter5WLCInfinitePhaseRoot:
    base = _authoritative_l60_root()
    if maximum_degree == 60:
        if initial_field is not None:
            raise ValueError("the L60 source must not receive a continuation seed")
        return base
    if initial_field is None:
        raise ValueError("a refined source requires the previous field seed")
    basis = even_legendre_wlc_basis(
        maximum_degree,
        max(64, 4 * maximum_degree + 8),
    )
    seed = np.asarray(initial_field, dtype=float)
    if seed.shape != (maximum_degree // 2,) or np.any(~np.isfinite(seed)):
        raise ValueError("the refined source seed has the wrong shape")
    return solve_chapter5_wlc_infinite_phase(
        basis=basis,
        molecular_density=base.result.state.target_molecular_density,
        initial_field_coefficients=seed,
        initial_lambda_effective=base.result.lambda_effective,
        beta=1.0,
        stacking_energy=CHAPTER6_SOURCE_CONTRACTION_BETA_STACKING_ENERGY,
        excluded_volume_scale=(
            CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE
        ),
        persistence_length=CHAPTER6_SOURCE_CONTRACTION_PERSISTENCE_LENGTH,
        tolerance=1e-11,
        max_iterations=100,
        finite_difference_step=1e-5,
        maier_saupe_strength=(
            CHAPTER6_SOURCE_CONTRACTION_MAIER_SAUPE_STRENGTH
        ),
        require_ordered=True,
    )


def _evaluate_authoritative_row(
    maximum_degree: int,
    initial_field: np.ndarray | None,
) -> tuple[Chapter6WLCSourceContractionRow, np.ndarray]:
    root = _solve_refined_root(maximum_degree, initial_field)
    state = root.result.state
    density = float(state.target_molecular_density)
    source_tail = chapter6_axisymmetric_source_tail_bound(
        maximum_degree,
        density,
        CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE,
    )
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=(
            CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=CHAPTER6_SOURCE_CONTRACTION_BARTA_GRID_POINTS,
    )
    radius = evaluate_chapter6_continuum_occupation_radius(
        root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=(
            CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE
        ),
        maximum_low_mode_error=(
            CHAPTER6_SOURCE_CONTRACTION_MAXIMUM_LOW_ERROR
        ),
        radius_tolerance=CHAPTER6_SOURCE_CONTRACTION_RADIUS_TOLERANCE,
        barta_grid_points=CHAPTER6_SOURCE_CONTRACTION_BARTA_GRID_POINTS,
    )
    neighborhood_occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=(
            2.0 * CHAPTER6_SOURCE_CONTRACTION_WORKING_RADIUS
        ),
        angular_excluded_scale=(
            CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=CHAPTER6_SOURCE_CONTRACTION_BARTA_GRID_POINTS,
    )
    low = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=(
            CHAPTER6_SOURCE_CONTRACTION_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            CHAPTER6_SOURCE_CONTRACTION_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            CHAPTER6_SOURCE_CONTRACTION_MAIER_SAUPE_STRENGTH
        ),
        jacobian_steps=CHAPTER6_SOURCE_CONTRACTION_JACOBIAN_STEPS,
    )
    budget = evaluate_chapter6_source_contraction_budget(
        low,
        source_tail,
        occupation,
        radius,
    )
    ball_target = evaluate_chapter6_source_contraction_ball_target(
        budget,
        neighborhood_occupation,
        CHAPTER6_SOURCE_CONTRACTION_WORKING_RADIUS,
    )
    provisional = Chapter6WLCSourceContractionRow(
        maximum_degree=maximum_degree,
        molecular_density=density,
        second_length_moment=float(state.second_length_moment),
        lambda_effective=float(root.result.lambda_effective),
        root_max_abs_residual=float(root.result.max_abs_residual),
        source_linf_tail_bound=float(source_tail.field_linf_tail_bound),
        mass_slope=float(low.mass_slopes[-1]),
        low_response_bound=float(low.response_norm_upper_bound),
        low_response_step_spread=float(low.step_spread_allowance),
        maximum_symmetry_error=float(low.maximum_symmetry_error),
        minimum_response_eigenvalue=float(low.minimum_response_eigenvalue),
        high_response_bound=float(budget.high_response_bound),
        cross_block_bound=float(budget.cross_block_bound),
        center_block_operator_bound=float(
            budget.center_block_operator_bound
        ),
        tail_energy_residual_bound=float(
            budget.tail_energy_residual_bound
        ),
        total_interaction_embedding=float(
            budget.total_interaction_embedding
        ),
        candidate_energy_error_bound=float(
            budget.candidate_energy_error_bound
        ),
        candidate_field_error_bound=float(
            budget.candidate_field_error_bound
        ),
        candidate_multiplier_error_bound=float(
            budget.candidate_multiplier_error_bound
        ),
        candidate_total_generator_error_bound=float(
            budget.candidate_total_generator_error_bound
        ),
        occupation_radius_lower_bound=float(radius.radius_lower_bound),
        occupation_radius_upper_bound=float(radius.radius_upper_bound),
        working_radius=float(ball_target.working_radius),
        high_response_on_ball=float(ball_target.high_response_on_ball),
        invariance_contraction_ceiling=float(
            ball_target.invariance_contraction_ceiling
        ),
        allowable_uniform_low_response=float(
            ball_target.allowable_uniform_low_response
        ),
        low_response_variation_budget=float(
            ball_target.low_response_variation_budget
        ),
        root_converged=bool(root.converged),
        finite_block_closed=bool(low.finite_block_closed),
        reference_transfer_enclosed=bool(
            occupation.reference_transfer_enclosed
        ),
        positive_block_reduction_closed=bool(
            budget.positive_block_reduction_closed
        ),
        center_contraction_budget_closed=bool(
            budget.center_contraction_budget_closed
        ),
        candidate_radius_subordinate=bool(
            budget.candidate_radius_subordinate
        ),
        ball_target_open=bool(ball_target.target_open),
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="not_closed",
    )
    status = (
        "closed"
        if _failed_gate(
            replace(provisional, status="closed"),
            expected_maximum_degree=maximum_degree,
        )
        is None
        else "not_closed"
    )
    return replace(provisional, status=status), np.array(
        state.field_coefficients,
        copy=True,
    )


def _print_row(row: Chapter6WLCSourceContractionRow) -> None:
    print(
        f"row L={row.maximum_degree:d} "
        f"residual={row.root_max_abs_residual:.12g} "
        f"tail={row.source_linf_tail_bound:.12g} "
        f"q_low={row.low_response_bound:.12g} "
        f"q_high={row.high_response_bound:.12g} "
        f"q_block={row.center_block_operator_bound:.12g} "
        f"candidate_error={row.candidate_field_error_bound:.12g} "
        f"occupation_radius={row.occupation_radius_lower_bound:.12g} "
        f"variation_budget={row.low_response_variation_budget:.12g} "
        f"target_open={int(row.ball_target_open)} "
        f"subordinate={int(row.candidate_radius_subordinate)} "
        f"status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[
        [int, np.ndarray | None],
        tuple[Chapter6WLCSourceContractionRow, np.ndarray],
    ] = _evaluate_authoritative_row,
) -> int:
    arguments = _arguments(argv)
    degrees = (
        CHAPTER6_SOURCE_CONTRACTION_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else CHAPTER6_SOURCE_CONTRACTION_REFINEMENT
    )
    print(f"mode={arguments.mode}")
    rows: list[Chapter6WLCSourceContractionRow] = []
    prior_field: np.ndarray | None = None
    for maximum_degree in degrees:
        initial_field = None
        if prior_field is not None:
            initial_field = np.zeros(maximum_degree // 2)
            initial_field[: len(prior_field)] = prior_field
        try:
            row, prior_field = row_evaluator(maximum_degree, initial_field)
        except (
            ArithmeticError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            print(f"source_error={type(error).__name__}")
            print("first_failed_gate=authoritative_source")
            print("check=failed: source contraction row could not be generated")
            return 1
        failure = _failed_gate(
            row,
            expected_maximum_degree=maximum_degree,
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: source contraction row did not close")
            return 1
        rows.append(row)
        _print_row(row)

    if len(rows) != len(degrees):
        print("first_failed_gate=schedule_length")
        print("check=failed: source contraction schedule is incomplete")
        return 1
    if len(rows) > 1:
        tails = np.asarray([row.source_linf_tail_bound for row in rows])
        high = np.asarray([row.high_response_bound for row in rows])
        errors = np.asarray(
            [row.candidate_total_generator_error_bound for row in rows]
        )
        radii = np.asarray([row.occupation_radius_lower_bound for row in rows])
        low = np.asarray([row.low_response_bound for row in rows])
        if not (
            np.all(np.diff(tails) < 0.0)
            and np.all(np.diff(high) < 0.0)
            and np.all(np.diff(errors) < 0.0)
            and np.all(np.diff(radii) >= 0.0)
            and float(np.max(low) - np.min(low)) < 1e-5
            and not any(row.candidate_radius_subordinate for row in rows)
            and not any(row.ball_target_open for row in rows)
        ):
            print("first_failed_gate=refinement_schedule")
            print("check=failed: source contraction refinement did not close")
            return 1

    final = rows[-1]
    print("positive_susceptibility_block_reduction=CLOSED")
    print(f"candidate_field_error={final.candidate_field_error_bound:.12g}")
    print(
        "candidate_multiplier_error="
        f"{final.candidate_multiplier_error_bound:.12g}"
    )
    print(
        "candidate_total_generator_error="
        f"{final.candidate_total_generator_error_bound:.12g}"
    )
    print(
        "continuum_occupation_radius="
        f"{final.occupation_radius_lower_bound:.12g}"
    )
    print(
        "required_low_response_variation_bound="
        f"{final.low_response_variation_budget:.12g}"
    )
    print("finite_low_block_certified=0")
    print("low_projection_certified=0")
    print("source_specific_p2_certified=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("universal_tail_route=OBSTRUCTED")
    print("check=passed: Chapter 6 source contraction audit is consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
