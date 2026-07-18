#!/usr/bin/env python3
"""Check the source-specific WLC Sobolev residual and candidate budget."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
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


CHAPTER6_SOURCE_SOBOLEV_REFINEMENT = (80, 120, 160, 200)
CHAPTER6_SOURCE_SOBOLEV_BETA_STACKING_ENERGY = 0.3
CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE = 0.7
CHAPTER6_SOURCE_SOBOLEV_MAIER_SAUPE_STRENGTH = 0.4
CHAPTER6_SOURCE_SOBOLEV_SMOOTHING_TIME = 0.6
CHAPTER6_SOURCE_SOBOLEV_BARTA_GRID_POINTS = 5001
CHAPTER6_SOURCE_SOBOLEV_MAXIMUM_LOW_ERROR = 0.15
CHAPTER6_SOURCE_SOBOLEV_RADIUS_TOLERANCE = 1e-6
CHAPTER6_SOURCE_SOBOLEV_WORKING_RADIUS = 0.07


@dataclass(frozen=True)
class Chapter6WLCSourceSobolevRow:
    maximum_degree: int
    molecular_density: float
    lambda_effective: float
    root_max_abs_residual: float
    spectral_decay_rate: float
    semigroup_decay_prefactor: float
    gradient_decay_constant: float
    normalized_gradient_bound: float
    interaction_h1_ratio: float
    inverse_fifth_scaled_ratio: float
    energy_residual_squared_bound: float
    energy_residual_bound: float
    low_response_bound: float
    high_response_bound: float
    center_block_operator_bound: float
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
    low_response_variation_budget: float
    root_converged: bool
    gradient_envelope_closed: bool
    recurrence_monotone_closed: bool
    source_specific_residual_closed: bool
    sobolev_budget_closed: bool
    candidate_radius_subordinate: bool
    finite_target_open: bool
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
    row: Chapter6WLCSourceSobolevRow,
    *,
    expected_maximum_degree: int,
) -> str | None:
    if not isinstance(row, Chapter6WLCSourceSobolevRow):
        return "row_type"
    finite = np.asarray(
        [
            row.molecular_density,
            row.lambda_effective,
            row.root_max_abs_residual,
            row.spectral_decay_rate,
            row.semigroup_decay_prefactor,
            row.gradient_decay_constant,
            row.normalized_gradient_bound,
            row.interaction_h1_ratio,
            row.inverse_fifth_scaled_ratio,
            row.energy_residual_squared_bound,
            row.energy_residual_bound,
            row.low_response_bound,
            row.high_response_bound,
            row.center_block_operator_bound,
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
        and 0.0 <= row.root_max_abs_residual < 1e-8
        and row.molecular_density > 0.0
        and row.spectral_decay_rate > 0.0
        and row.semigroup_decay_prefactor > 0.0
        and row.gradient_decay_constant > 0.0
        and row.normalized_gradient_bound > 0.0
    ):
        return "reference_envelope"
    next_degree = row.maximum_degree + 2
    expected_ratio = (
        2.0
        * CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE
        * row.molecular_density
        * -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
        / (next_degree * (next_degree + 1.0))
    )
    if not (
        row.gradient_envelope_closed
        and row.recurrence_monotone_closed
        and row.source_specific_residual_closed
        and _close(row.interaction_h1_ratio, expected_ratio)
        and _close(
            row.inverse_fifth_scaled_ratio,
            row.interaction_h1_ratio * next_degree**5,
        )
        and _close(
            row.energy_residual_squared_bound,
            row.interaction_h1_ratio * row.normalized_gradient_bound**2,
        )
        and _close(
            row.energy_residual_bound**2,
            row.energy_residual_squared_bound,
        )
    ):
        return "sobolev_tail_identity"
    if not (
        row.sobolev_budget_closed
        and 0.0 < row.low_response_bound < 1.0
        and 0.0 < row.high_response_bound < 1.0
        and _close(
            row.center_block_operator_bound,
            row.low_response_bound + row.high_response_bound,
        )
        and row.center_block_operator_bound < 1.0
        and row.total_interaction_embedding > 0.0
        and _close(
            row.candidate_energy_error_bound,
            row.energy_residual_bound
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
        return "contraction_budget_identity"
    if not (
        row.occupation_radius_lower_bound > 0.0
        and row.occupation_radius_upper_bound
        >= row.occupation_radius_lower_bound
        and row.occupation_radius_upper_bound
        - row.occupation_radius_lower_bound
        <= CHAPTER6_SOURCE_SOBOLEV_RADIUS_TOLERANCE
    ):
        return "occupation_radius"
    expected_subordinate = bool(
        row.candidate_total_generator_error_bound
        < row.occupation_radius_lower_bound
    )
    energy_radius = row.working_radius / row.total_interaction_embedding
    expected_ceiling = 1.0 - row.energy_residual_bound / energy_radius
    expected_variation = (
        expected_ceiling
        - row.high_response_on_ball
        - row.low_response_bound
    )
    expected_target = bool(
        row.candidate_field_error_bound < row.working_radius
        and 2.0 * row.working_radius < row.occupation_radius_lower_bound
        and expected_variation > 0.0
    )
    if not (
        row.candidate_radius_subordinate == expected_subordinate
        and _close(row.working_radius, CHAPTER6_SOURCE_SOBOLEV_WORKING_RADIUS)
        and row.high_response_on_ball > 0.0
        and _close(row.invariance_contraction_ceiling, expected_ceiling)
        and _close(row.low_response_variation_budget, expected_variation)
        and row.finite_target_open == expected_target
    ):
        return "finite_target_identity"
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


def _solve_refined_root(
    maximum_degree: int,
    initial_field: np.ndarray | None,
):
    if initial_field is None:
        base_field = np.asarray(
            source_checker._authoritative_l60_root().result.state.field_coefficients,
            dtype=float,
        )
        seed = np.zeros(maximum_degree // 2, dtype=float)
        seed[: len(base_field)] = base_field
    else:
        seed = np.asarray(initial_field, dtype=float)
    return source_checker._solve_refined_root(maximum_degree, seed)


def _evaluate_authoritative_row(
    maximum_degree: int,
    initial_field: np.ndarray | None,
) -> tuple[Chapter6WLCSourceSobolevRow, np.ndarray]:
    root = _solve_refined_root(maximum_degree, initial_field)
    state = root.result.state
    density = float(state.target_molecular_density)
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE,
        barta_grid_points=CHAPTER6_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    radius = evaluate_chapter6_continuum_occupation_radius(
        root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE,
        maximum_low_mode_error=CHAPTER6_SOURCE_SOBOLEV_MAXIMUM_LOW_ERROR,
        radius_tolerance=CHAPTER6_SOURCE_SOBOLEV_RADIUS_TOLERANCE,
        barta_grid_points=CHAPTER6_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    envelope = evaluate_chapter6_wlc_gradient_envelope(
        root,
        occupation,
        smoothing_time=CHAPTER6_SOURCE_SOBOLEV_SMOOTHING_TIME,
    )
    tail = evaluate_chapter6_wlc_sobolev_source_tail(
        envelope,
        maximum_degree=maximum_degree,
        angular_excluded_scale=CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE,
    )
    low = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=CHAPTER6_SOURCE_SOBOLEV_BETA_STACKING_ENERGY,
        angular_excluded_scale=CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE,
        maier_saupe_strength=CHAPTER6_SOURCE_SOBOLEV_MAIER_SAUPE_STRENGTH,
    )
    budget = evaluate_chapter6_wlc_sobolev_contraction_budget(
        tail,
        low,
        occupation,
        radius,
    )
    neighborhood = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=2.0 * CHAPTER6_SOURCE_SOBOLEV_WORKING_RADIUS,
        angular_excluded_scale=CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE,
        barta_grid_points=CHAPTER6_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    working_radius = CHAPTER6_SOURCE_SOBOLEV_WORKING_RADIUS
    energy_radius = working_radius / budget.total_interaction_embedding
    ceiling = float(1.0 - tail.energy_residual_bound / energy_radius)
    variation = float(
        ceiling - neighborhood.contraction_ratio - budget.low_response_bound
    )
    target_open = bool(
        budget.candidate_field_error_bound < working_radius
        and 2.0 * working_radius < radius.radius_lower_bound
        and variation > 0.0
    )
    provisional = Chapter6WLCSourceSobolevRow(
        maximum_degree=maximum_degree,
        molecular_density=density,
        lambda_effective=float(root.result.lambda_effective),
        root_max_abs_residual=float(root.result.max_abs_residual),
        spectral_decay_rate=float(envelope.spectral_decay_rate),
        semigroup_decay_prefactor=float(envelope.semigroup_decay_prefactor),
        gradient_decay_constant=float(envelope.gradient_decay_constant),
        normalized_gradient_bound=float(envelope.normalized_gradient_bound),
        interaction_h1_ratio=float(tail.interaction_ratio.interaction_h1_ratio),
        inverse_fifth_scaled_ratio=float(tail.inverse_fifth_scaled_ratio),
        energy_residual_squared_bound=float(
            tail.energy_residual_squared_bound
        ),
        energy_residual_bound=float(tail.energy_residual_bound),
        low_response_bound=float(budget.low_response_bound),
        high_response_bound=float(budget.high_response_bound),
        center_block_operator_bound=float(budget.center_block_operator_bound),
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
        working_radius=working_radius,
        high_response_on_ball=float(neighborhood.contraction_ratio),
        invariance_contraction_ceiling=ceiling,
        low_response_variation_budget=variation,
        root_converged=bool(root.converged),
        gradient_envelope_closed=bool(envelope.closed),
        recurrence_monotone_closed=bool(
            tail.interaction_ratio.recurrence_monotone_closed
        ),
        source_specific_residual_closed=bool(tail.closed),
        sobolev_budget_closed=bool(budget.closed),
        candidate_radius_subordinate=bool(budget.candidate_radius_subordinate),
        finite_target_open=target_open,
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


def _print_row(row: Chapter6WLCSourceSobolevRow) -> None:
    print(
        f"row L={row.maximum_degree:d} "
        f"residual={row.root_max_abs_residual:.12g} "
        f"tau={row.spectral_decay_rate:.12g} "
        f"grad={row.normalized_gradient_bound:.12g} "
        f"Y_H1={row.energy_residual_bound:.12g} "
        f"q_block={row.center_block_operator_bound:.12g} "
        f"generator_error={row.candidate_total_generator_error_bound:.12g} "
        f"occupation_radius={row.occupation_radius_lower_bound:.12g} "
        f"variation={row.low_response_variation_budget:.12g} "
        f"subordinate={int(row.candidate_radius_subordinate)} "
        f"target_open={int(row.finite_target_open)} "
        f"status={row.status}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[
        [int, np.ndarray | None],
        tuple[Chapter6WLCSourceSobolevRow, np.ndarray],
    ] = _evaluate_authoritative_row,
) -> int:
    arguments = _arguments(argv)
    degrees = (
        CHAPTER6_SOURCE_SOBOLEV_REFINEMENT[:1]
        if arguments.mode == "smoke"
        else CHAPTER6_SOURCE_SOBOLEV_REFINEMENT
    )
    print(f"mode={arguments.mode}")
    rows: list[Chapter6WLCSourceSobolevRow] = []
    prior_field: np.ndarray | None = None
    for maximum_degree in degrees:
        initial_field = None
        if prior_field is not None:
            initial_field = np.zeros(maximum_degree // 2, dtype=float)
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
            print("check=failed: Sobolev source row could not be generated")
            return 1
        failure = _failed_gate(
            row,
            expected_maximum_degree=maximum_degree,
        )
        if failure is not None:
            print(f"first_failed_gate={failure}")
            print("check=failed: Sobolev source row did not close")
            return 1
        rows.append(row)
        _print_row(row)

    if len(rows) > 1:
        residuals = np.asarray([row.energy_residual_bound for row in rows])
        ratios = np.asarray([row.interaction_h1_ratio for row in rows])
        scaled = np.asarray([row.inverse_fifth_scaled_ratio for row in rows])
        gradients = np.asarray([row.normalized_gradient_bound for row in rows])
        if not (
            np.all(np.diff(residuals) < 0.0)
            and np.all(np.diff(ratios) < 0.0)
            and float(np.max(scaled) / np.min(scaled)) < 1.08
            and float(np.max(gradients) - np.min(gradients)) < 2e-4
            and not rows[0].candidate_radius_subordinate
            and rows[-1].candidate_radius_subordinate
            and rows[-1].finite_target_open
        ):
            print("first_failed_gate=refinement_schedule")
            print("check=failed: Sobolev refinement schedule did not close")
            return 1

    final = rows[-1]
    print("wlc_gradient_envelope=CLOSED")
    print("source_specific_h1_tail=CLOSED")
    print(
        "candidate_total_generator_error="
        f"{final.candidate_total_generator_error_bound:.12g}"
    )
    print(
        "continuum_occupation_radius="
        f"{final.occupation_radius_lower_bound:.12g}"
    )
    print("finite_low_block_certified=0")
    print("low_projection_certified=0")
    print("source_specific_p2_certified=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print("check=passed: Chapter 6 WLC Sobolev source audit is consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
