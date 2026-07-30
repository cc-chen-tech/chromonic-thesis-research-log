#!/usr/bin/env python3
"""Check the analytic WLC length tail in the Chapter 6 outward budget."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

try:
    from scripts import check_chapter6_wlc_source_contraction as source_checker
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_contraction as source_checker
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
    evaluate_chapter6_continuum_occupation_radius,
)
from chromonic.chapter6_wlc_low_tensor import (
    evaluate_chapter6_wlc_fixed_mass_response_tensor,
    evaluate_chapter6_wlc_low_tensor_remainder_target,
)
from chromonic.chapter6_wlc_outward_length_tail import (
    evaluate_chapter6_wlc_outward_length_tail,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)
from chromonic.chapter6_wlc_source_sobolev import (
    evaluate_chapter6_wlc_gradient_envelope,
    evaluate_chapter6_wlc_sobolev_contraction_budget,
    evaluate_chapter6_wlc_sobolev_source_tail,
)


CHAPTER6_OUTWARD_MAXIMUM_DEGREE = 200
CHAPTER6_OUTWARD_LENGTH_CUTOFF = 200
CHAPTER6_OUTWARD_WORKING_FIELD_RADIUS = 0.025
CHAPTER6_OUTWARD_TENSOR_STEPS = (3e-4, 1e-4, 3e-5)
CHAPTER6_OUTWARD_RESPONSE_STEPS = (3e-6, 1e-6)
CHAPTER6_OUTWARD_DIRECTION_COUNT = 30
CHAPTER6_OUTWARD_MASS_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Chapter6WLCOutwardLengthTailRow:
    maximum_degree: int
    length_cutoff: int
    molecular_density: float
    root_max_abs_residual: float
    spectral_decay_rate: float
    activity_prefactor: float
    semigroup_decay_prefactor: float
    total_interaction_embedding: float
    working_field_radius: float
    working_energy_radius: float
    source_energy_residual_bound: float
    low_response_bound: float
    high_response_on_ball: float
    invariance_contraction_ceiling: float
    low_response_variation_budget: float
    finite_tensor_norm_upper_diagnostic: float
    linear_tensor_variation_diagnostic: float
    outward_remainder_allowance: float
    outward_tensor_variation_allowance: float
    candidate_field_error_bound: float
    occupation_radius_lower_bound: float
    shifted_spectral_gap: float
    geometric_ratio: float
    global_third_moment: float
    global_fourth_moment: float
    tail_second_moment: float
    tail_third_moment: float
    tail_fourth_moment: float
    multiplier_second_derivative_bound: float
    multiplier_third_derivative_bound: float
    diagonal_fourth_derivative_tail_bound: float
    polarization_constant: float
    multilinear_fourth_derivative_tail_bound: float
    tail_tensor_variation_bound: float
    remaining_finite_tensor_variation_allowance: float
    center_candidate_inside_ball: bool
    working_ball_inside_occupation: bool
    finite_tensor_diagnostic_closed: bool
    remainder_target_positive: bool
    geometric_moment_formula_closed: bool
    length_tail_budget_positive: bool
    finite_length_interval_certified: bool
    finite_angular_interval_certified: bool
    finite_low_tensor_certified: bool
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
    return bool(np.isclose(left, right, rtol=2e-8, atol=3e-11))


def _assemble_row(
    *,
    molecular_density: float,
    root_max_abs_residual: float,
    spectral_decay_rate: float,
    activity_prefactor: float,
    semigroup_decay_prefactor: float,
    total_interaction_embedding: float,
    source_energy_residual_bound: float,
    low_response_bound: float,
    high_response_on_ball: float,
    finite_tensor_norm_upper_diagnostic: float,
    candidate_field_error_bound: float,
    occupation_radius_lower_bound: float,
    finite_tensor_diagnostic_closed: bool,
) -> Chapter6WLCOutwardLengthTailRow:
    field_radius = CHAPTER6_OUTWARD_WORKING_FIELD_RADIUS
    energy_radius = field_radius / total_interaction_embedding
    ceiling = 1.0 - source_energy_residual_bound / energy_radius
    variation = ceiling - high_response_on_ball - low_response_bound
    linear = finite_tensor_norm_upper_diagnostic * energy_radius
    outward_remainder = variation - linear
    outward_tensor_allowance = outward_remainder / energy_radius
    tail = evaluate_chapter6_wlc_outward_length_tail(
        spectral_decay_rate=spectral_decay_rate,
        activity_prefactor=activity_prefactor,
        molecular_density=molecular_density,
        total_interaction_embedding=total_interaction_embedding,
        working_field_radius=field_radius,
        outward_tensor_variation_allowance=outward_tensor_allowance,
        length_cutoff=CHAPTER6_OUTWARD_LENGTH_CUTOFF,
    )
    center_inside = candidate_field_error_bound < field_radius
    ball_inside = 2.0 * field_radius < occupation_radius_lower_bound
    target_positive = outward_remainder > 0.0
    closed = bool(
        root_max_abs_residual < 1e-8
        and center_inside
        and ball_inside
        and finite_tensor_diagnostic_closed
        and target_positive
        and tail.closed
    )
    return Chapter6WLCOutwardLengthTailRow(
        maximum_degree=CHAPTER6_OUTWARD_MAXIMUM_DEGREE,
        length_cutoff=CHAPTER6_OUTWARD_LENGTH_CUTOFF,
        molecular_density=float(molecular_density),
        root_max_abs_residual=float(root_max_abs_residual),
        spectral_decay_rate=float(spectral_decay_rate),
        activity_prefactor=float(activity_prefactor),
        semigroup_decay_prefactor=float(semigroup_decay_prefactor),
        total_interaction_embedding=float(total_interaction_embedding),
        working_field_radius=field_radius,
        working_energy_radius=float(energy_radius),
        source_energy_residual_bound=float(source_energy_residual_bound),
        low_response_bound=float(low_response_bound),
        high_response_on_ball=float(high_response_on_ball),
        invariance_contraction_ceiling=float(ceiling),
        low_response_variation_budget=float(variation),
        finite_tensor_norm_upper_diagnostic=float(
            finite_tensor_norm_upper_diagnostic
        ),
        linear_tensor_variation_diagnostic=float(linear),
        outward_remainder_allowance=float(outward_remainder),
        outward_tensor_variation_allowance=float(outward_tensor_allowance),
        candidate_field_error_bound=float(candidate_field_error_bound),
        occupation_radius_lower_bound=float(occupation_radius_lower_bound),
        shifted_spectral_gap=tail.shifted_spectral_gap,
        geometric_ratio=tail.geometric_ratio,
        global_third_moment=tail.global_third_moment,
        global_fourth_moment=tail.global_fourth_moment,
        tail_second_moment=tail.tail_second_moment,
        tail_third_moment=tail.tail_third_moment,
        tail_fourth_moment=tail.tail_fourth_moment,
        multiplier_second_derivative_bound=(
            tail.multiplier_second_derivative_bound
        ),
        multiplier_third_derivative_bound=(
            tail.multiplier_third_derivative_bound
        ),
        diagonal_fourth_derivative_tail_bound=(
            tail.diagonal_fourth_derivative_tail_bound
        ),
        polarization_constant=tail.polarization_constant,
        multilinear_fourth_derivative_tail_bound=(
            tail.multilinear_fourth_derivative_tail_bound
        ),
        tail_tensor_variation_bound=tail.tail_tensor_variation_bound,
        remaining_finite_tensor_variation_allowance=(
            tail.remaining_finite_tensor_variation_allowance
        ),
        center_candidate_inside_ball=center_inside,
        working_ball_inside_occupation=ball_inside,
        finite_tensor_diagnostic_closed=finite_tensor_diagnostic_closed,
        remainder_target_positive=target_positive,
        geometric_moment_formula_closed=tail.geometric_moment_formula_closed,
        length_tail_budget_positive=tail.length_tail_budget_positive,
        finite_length_interval_certified=False,
        finite_angular_interval_certified=False,
        finite_low_tensor_certified=False,
        finite_low_block_certified=False,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCOutwardLengthTailRow:
    return _assemble_row(
        molecular_density=2.745984325468291,
        root_max_abs_residual=8.24788018354e-14,
        spectral_decay_rate=0.2247148367922813,
        activity_prefactor=0.7408182206817179,
        semigroup_decay_prefactor=4.94519603617898,
        total_interaction_embedding=2.0292267479275656,
        source_energy_residual_bound=0.003961129933730626,
        low_response_bound=0.3169436916382368,
        high_response_on_ball=0.007448576548659563,
        finite_tensor_norm_upper_diagnostic=0.397446972896,
        candidate_field_error_bound=0.011825349672204433,
        occupation_radius_lower_bound=0.15,
        finite_tensor_diagnostic_closed=True,
    )


def _authoritative_l200_root():
    prior_field = None
    for maximum_degree in (80, 120, 160):
        initial_field = None
        if prior_field is not None:
            initial_field = np.zeros(maximum_degree // 2, dtype=float)
            initial_field[: len(prior_field)] = prior_field
        _, prior_field = sobolev_checker._evaluate_authoritative_row(
            maximum_degree,
            initial_field,
        )
    seed = np.zeros(CHAPTER6_OUTWARD_MAXIMUM_DEGREE // 2, dtype=float)
    seed[: len(prior_field)] = prior_field
    return sobolev_checker._solve_refined_root(
        CHAPTER6_OUTWARD_MAXIMUM_DEGREE,
        seed,
    )


def _evaluate_full_row() -> Chapter6WLCOutwardLengthTailRow:
    root = _authoritative_l200_root()
    excluded = sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_ANGULAR_EXCLUDED_SCALE
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=excluded,
        barta_grid_points=sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    radius = evaluate_chapter6_continuum_occupation_radius(
        root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=excluded,
        maximum_low_mode_error=(
            sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_MAXIMUM_LOW_ERROR
        ),
        radius_tolerance=(
            sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_RADIUS_TOLERANCE
        ),
        barta_grid_points=sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    envelope = evaluate_chapter6_wlc_gradient_envelope(
        root,
        occupation,
        smoothing_time=sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_SMOOTHING_TIME,
    )
    source_tail = evaluate_chapter6_wlc_sobolev_source_tail(
        envelope,
        maximum_degree=CHAPTER6_OUTWARD_MAXIMUM_DEGREE,
        angular_excluded_scale=excluded,
    )
    low = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=(
            sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=excluded,
        maier_saupe_strength=(
            sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_MAIER_SAUPE_STRENGTH
        ),
    )
    budget = evaluate_chapter6_wlc_sobolev_contraction_budget(
        source_tail,
        low,
        occupation,
        radius,
    )
    neighborhood = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=2.0 * CHAPTER6_OUTWARD_WORKING_FIELD_RADIUS,
        angular_excluded_scale=excluded,
        barta_grid_points=sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_BARTA_GRID_POINTS,
    )
    tensor = evaluate_chapter6_wlc_fixed_mass_response_tensor(
        source_checker._authoritative_l60_root(),
        beta_stacking_energy=(
            sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=excluded,
        maier_saupe_strength=(
            sobolev_checker.CHAPTER6_SOURCE_SOBOLEV_MAIER_SAUPE_STRENGTH
        ),
        direction_count=CHAPTER6_OUTWARD_DIRECTION_COUNT,
        tensor_steps=CHAPTER6_OUTWARD_TENSOR_STEPS,
        response_jacobian_steps=CHAPTER6_OUTWARD_RESPONSE_STEPS,
        mass_tolerance=CHAPTER6_OUTWARD_MASS_TOLERANCE,
    )
    energy_radius = (
        CHAPTER6_OUTWARD_WORKING_FIELD_RADIUS
        / budget.total_interaction_embedding
    )
    ceiling = 1.0 - source_tail.energy_residual_bound / energy_radius
    variation = (
        ceiling - neighborhood.contraction_ratio - budget.low_response_bound
    )
    target = evaluate_chapter6_wlc_low_tensor_remainder_target(
        tensor,
        working_field_radius=CHAPTER6_OUTWARD_WORKING_FIELD_RADIUS,
        total_interaction_embedding=budget.total_interaction_embedding,
        low_response_variation_budget=variation,
    )
    return _assemble_row(
        molecular_density=root.result.state.target_molecular_density,
        root_max_abs_residual=root.result.max_abs_residual,
        spectral_decay_rate=envelope.spectral_decay_rate,
        activity_prefactor=envelope.activity_prefactor,
        semigroup_decay_prefactor=envelope.semigroup_decay_prefactor,
        total_interaction_embedding=budget.total_interaction_embedding,
        source_energy_residual_bound=source_tail.energy_residual_bound,
        low_response_bound=budget.low_response_bound,
        high_response_on_ball=neighborhood.contraction_ratio,
        finite_tensor_norm_upper_diagnostic=(
            tensor.finite_tensor_norm_upper_diagnostic
        ),
        candidate_field_error_bound=budget.candidate_field_error_bound,
        occupation_radius_lower_bound=radius.radius_lower_bound,
        finite_tensor_diagnostic_closed=bool(
            tensor.closed and target.remainder_target_positive
        ),
    )


def _evaluate_row(full: bool) -> Chapter6WLCOutwardLengthTailRow:
    if not isinstance(full, (bool, np.bool_)):
        raise TypeError("full must be boolean")
    return _evaluate_full_row() if full else _evaluate_smoke_row()


def _failed_gate(row: Chapter6WLCOutwardLengthTailRow) -> str | None:
    if not isinstance(row, Chapter6WLCOutwardLengthTailRow):
        return "row_type"
    finite = np.asarray(
        [
            row.molecular_density,
            row.root_max_abs_residual,
            row.spectral_decay_rate,
            row.activity_prefactor,
            row.semigroup_decay_prefactor,
            row.total_interaction_embedding,
            row.working_field_radius,
            row.working_energy_radius,
            row.source_energy_residual_bound,
            row.low_response_bound,
            row.high_response_on_ball,
            row.invariance_contraction_ceiling,
            row.low_response_variation_budget,
            row.finite_tensor_norm_upper_diagnostic,
            row.linear_tensor_variation_diagnostic,
            row.outward_remainder_allowance,
            row.outward_tensor_variation_allowance,
            row.candidate_field_error_bound,
            row.occupation_radius_lower_bound,
            row.shifted_spectral_gap,
            row.geometric_ratio,
            row.global_third_moment,
            row.global_fourth_moment,
            row.tail_second_moment,
            row.tail_third_moment,
            row.tail_fourth_moment,
            row.multiplier_second_derivative_bound,
            row.multiplier_third_derivative_bound,
            row.diagonal_fourth_derivative_tail_bound,
            row.polarization_constant,
            row.multilinear_fourth_derivative_tail_bound,
            row.tail_tensor_variation_bound,
            row.remaining_finite_tensor_variation_allowance,
        ],
        dtype=float,
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"
    if not (
        isinstance(row.maximum_degree, (Integral, np.integer))
        and not isinstance(row.maximum_degree, (bool, np.bool_))
        and row.maximum_degree == CHAPTER6_OUTWARD_MAXIMUM_DEGREE
        and isinstance(row.length_cutoff, (Integral, np.integer))
        and not isinstance(row.length_cutoff, (bool, np.bool_))
        and row.length_cutoff == CHAPTER6_OUTWARD_LENGTH_CUTOFF
    ):
        return "cutoffs"
    if not (
        0.0 <= row.root_max_abs_residual < 1e-8
        and row.molecular_density > 0.0
        and row.spectral_decay_rate > 0.0
        and row.activity_prefactor > 0.0
        and row.semigroup_decay_prefactor > 0.0
        and not _close(row.activity_prefactor, row.semigroup_decay_prefactor)
    ):
        return "source"
    energy_radius = row.working_field_radius / row.total_interaction_embedding
    ceiling = 1.0 - row.source_energy_residual_bound / energy_radius
    variation = ceiling - row.high_response_on_ball - row.low_response_bound
    linear = row.finite_tensor_norm_upper_diagnostic * energy_radius
    remainder = variation - linear
    tensor_allowance = remainder / energy_radius
    if not (
        _close(row.working_field_radius, CHAPTER6_OUTWARD_WORKING_FIELD_RADIUS)
        and _close(row.working_energy_radius, energy_radius)
        and _close(row.invariance_contraction_ceiling, ceiling)
        and _close(row.low_response_variation_budget, variation)
        and _close(row.linear_tensor_variation_diagnostic, linear)
        and _close(row.outward_remainder_allowance, remainder)
        and _close(row.outward_tensor_variation_allowance, tensor_allowance)
        and row.center_candidate_inside_ball
        == (row.candidate_field_error_bound < row.working_field_radius)
        and row.working_ball_inside_occupation
        == (2.0 * row.working_field_radius < row.occupation_radius_lower_bound)
        and row.finite_tensor_diagnostic_closed
        and row.remainder_target_positive == (remainder > 0.0)
        and row.remainder_target_positive
    ):
        return "outward_target_identity"
    expected = evaluate_chapter6_wlc_outward_length_tail(
        spectral_decay_rate=row.spectral_decay_rate,
        activity_prefactor=row.activity_prefactor,
        molecular_density=row.molecular_density,
        total_interaction_embedding=row.total_interaction_embedding,
        working_field_radius=row.working_field_radius,
        outward_tensor_variation_allowance=row.outward_tensor_variation_allowance,
        length_cutoff=row.length_cutoff,
    )
    pairs = (
        (row.shifted_spectral_gap, expected.shifted_spectral_gap),
        (row.geometric_ratio, expected.geometric_ratio),
        (row.global_third_moment, expected.global_third_moment),
        (row.global_fourth_moment, expected.global_fourth_moment),
        (row.tail_second_moment, expected.tail_second_moment),
        (row.tail_third_moment, expected.tail_third_moment),
        (row.tail_fourth_moment, expected.tail_fourth_moment),
        (
            row.multiplier_second_derivative_bound,
            expected.multiplier_second_derivative_bound,
        ),
        (
            row.multiplier_third_derivative_bound,
            expected.multiplier_third_derivative_bound,
        ),
        (
            row.diagonal_fourth_derivative_tail_bound,
            expected.diagonal_fourth_derivative_tail_bound,
        ),
        (row.polarization_constant, expected.polarization_constant),
        (
            row.multilinear_fourth_derivative_tail_bound,
            expected.multilinear_fourth_derivative_tail_bound,
        ),
        (row.tail_tensor_variation_bound, expected.tail_tensor_variation_bound),
        (
            row.remaining_finite_tensor_variation_allowance,
            expected.remaining_finite_tensor_variation_allowance,
        ),
    )
    if not (
        all(_close(left, right) for left, right in pairs)
        and row.geometric_moment_formula_closed
        == expected.geometric_moment_formula_closed
        and row.length_tail_budget_positive == expected.length_tail_budget_positive
        and expected.closed
    ):
        return "tail_identity"
    if not (
        not row.finite_length_interval_certified
        and not row.finite_angular_interval_certified
        and not row.finite_low_tensor_certified
        and not row.finite_low_block_certified
        and not row.low_projection_certified
        and not row.source_specific_p2_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[bool], Chapter6WLCOutwardLengthTailRow] = _evaluate_row,
) -> int:
    args = _arguments(argv)
    row = row_evaluator(args.mode == "full")
    failed = _failed_gate(row)
    print(f"mode={args.mode}")
    print(
        "proof_point="
        f"L{row.maximum_degree} N{row.length_cutoff} "
        f"r_h={row.working_field_radius:.12g}"
    )
    print(f"shifted_spectral_gap={row.shifted_spectral_gap:.12g}")
    print(f"activity_prefactor={row.activity_prefactor:.12g}")
    print(f"semigroup_decay_prefactor={row.semigroup_decay_prefactor:.12g}")
    print(
        "outward_tensor_variation_allowance="
        f"{row.outward_tensor_variation_allowance:.12g}"
    )
    print(
        "diagonal_fourth_derivative_tail_bound="
        f"{row.diagonal_fourth_derivative_tail_bound:.12g}"
    )
    print(f"polarization_constant={row.polarization_constant:.12g}")
    print(
        "tail_tensor_variation_bound="
        f"{row.tail_tensor_variation_bound:.12g}"
    )
    print(
        "remaining_finite_tensor_variation_allowance="
        f"{row.remaining_finite_tensor_variation_allowance:.12g}"
    )
    print(
        "finite_length_interval_certified="
        f"{int(row.finite_length_interval_certified)}"
    )
    print(
        "finite_angular_interval_certified="
        f"{int(row.finite_angular_interval_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: Chapter 6 outward WLC length-tail audit is consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
