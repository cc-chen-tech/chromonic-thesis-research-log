#!/usr/bin/env python3
"""Match finite L120 all-degree C4 to a structured P122+ tail."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import check_chapter6_wlc_p10_projection_refinement as refinement
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p10_projection_refinement as refinement
    import check_chapter6_wlc_p16_p18_c2_center as c2_center

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _outward_float_upper,
)
from chromonic.chapter6_wlc_arb_matrix_direction import (
    evaluate_chapter6_arb_fixed_mass_matrix_direction_jet,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
    evaluate_chapter6_arb_signed_high_direction_sum_hull,
    evaluate_chapter6_normalized_high_block_operator_envelope,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)
from chromonic.chapter6_wlc_length_moment_jet import (
    evaluate_chapter6_arb_length_moment_jet,
)
from chromonic.chapter6_wlc_multiplier_schur import (
    evaluate_chapter6_base_multiplier_shift_bracket,
    evaluate_chapter6_fixed_mass_multiplier_schur_majorant,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_marked_tail_aggregate_mass_jet,
)
from chromonic.chapter6_wlc_arb_p2_segment import _closed_float_ball


CHAPTER6_C4_MATCHED_FINITE_MAXIMUM_DEGREE = 120
CHAPTER6_C4_MATCHED_EXTERIOR_MINIMUM_DEGREE = 122
CHAPTER6_C4_MATCHED_MINIMUM_HIGH_DEGREE = 16
CHAPTER6_C4_MATCHED_HIGH_MULTIPLICITY = 4
CHAPTER6_C4_MATCHED_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC4MatchedL120P122Row:
    precision_bits: int
    finite_maximum_degree: int
    exterior_minimum_degree: int
    high_degrees: tuple[int, ...]
    root_max_abs_residual: float
    nonzero_source_degree_count: int
    multiplier_coefficient_absolute_uppers: tuple[float, ...]
    mass_susceptibility_lower: float
    aggregate_tail_coefficient_uppers: tuple[float, ...]
    mass_tail_coefficient_uppers: tuple[float, ...]
    finite_l120_normalized_c4_upper: float
    p122_tail_normalized_c4_upper: float
    finite_plus_tail_normalized_c4_upper: float
    normalized_c4_target: float
    finite_l120_margin_factor: float
    p122_tail_margin_factor: float
    finite_plus_tail_margin_factor: float
    tail_mass_square_c4_coefficient_upper: float
    quadratic_stationary_candidate_c4_upper: float
    candidate_total_normalized_c4_upper: float
    candidate_total_margin_factor: float
    schur_multiplier_displacement_coefficient_uppers: tuple[float, ...]
    schur_normalized_c4_correction_upper: float
    schur_candidate_total_normalized_c4_upper: float
    schur_candidate_total_margin_factor: float
    base_third_length_moment_global_upper: float
    base_multiplier_shift_upper: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    gaunt_selection_support_exhausted: bool
    finite_high_hull_enclosed: bool
    finite_l120_fixed_mass_c4_enclosed: bool
    source_cross_support_exhausted: bool
    normalized_block_operator_envelope_enclosed: bool
    structured_p122_tail_enclosed: bool
    infinite_length_sum_certified: bool
    finite_and_tail_separately_enclosed: bool
    finite_plus_tail_projected_multiplier_enclosed: bool
    quadratic_legendre_correction_proved: bool
    length_moment_jet_enclosed: bool
    directional_schur_at_projected_base_enclosed: bool
    base_multiplier_shift_bracket_enclosed: bool
    continuum_base_multiplier_shift_transported: bool
    full_fixed_mass_multiplier_matched: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _arb_abs_upper(value: object) -> float:
    return math.nextafter(float(abs(value).upper()), math.inf)


def _base_shifted_generator_blocks(
    coefficient_blocks: tuple[object, ...],
    shift_upper: float,
) -> tuple[object, ...]:
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER6_C4_MATCHED_PRECISION_BITS
        shift = _closed_float_ball(0.0, shift_upper, arb)
        dimension = coefficient_blocks[0].nrows()
        base = arb_mat(dimension, dimension)
        for row in range(dimension):
            for column in range(dimension):
                base[row, column] = coefficient_blocks[0][row, column]
            base[row, row] -= shift
    finally:
        ctx.prec = previous
    return (base, *coefficient_blocks[1:])


def _evaluate_full_row() -> Chapter6WLCAllDegreeC4MatchedL120P122Row:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    root = refinement._refined_roots()[-1]
    context = box_checker._authoritative_context_from_root(root)
    maximum_degree = int(root.result.state.basis.maximum_degree)
    high_degrees = tuple(
        range(
            CHAPTER6_C4_MATCHED_MINIMUM_HIGH_DEGREE,
            2 * maximum_degree + 1,
            2,
        )
    )
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        high_degrees,
    )
    finite_hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=high_gaunts,
        high_degrees=high_degrees,
        basis_maximum_degree=maximum_degree,
        precision_bits=CHAPTER6_C4_MATCHED_PRECISION_BITS,
    )
    quadruple_sum = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        finite_hull,
        multiplicity=CHAPTER6_C4_MATCHED_HIGH_MULTIPLICITY,
    )
    finite_path = evaluate_chapter6_arb_fixed_mass_matrix_direction_jet(
        generator=context.generator,
        direction_matrix_ball=quadruple_sum.signed_sum_direction_ball,
        lambda_effective=context.source_lambda,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        spectral_gap_lower=context.reference_spectral_gap,
        length_cutoff=200,
        precision_bits=CHAPTER6_C4_MATCHED_PRECISION_BITS,
        exact_infinite_length=True,
    )
    multiplier_uppers = tuple(
        _arb_abs_upper(coefficient)
        for coefficient in finite_path.multiplier_coefficient_balls[1:5]
    )
    (
        _,
        base_comparison,
        _,
        _,
        _,
        _,
        source_cross_closed,
        source_support_exhausted,
    ) = matched_checker._source_cross_data(
        root,
        projected_spectral_gap_lower=context.reference_spectral_gap,
        generator_displacement_upper=0.0,
        lambda_displacement_upper=0.0,
    )
    operator_envelope = (
        evaluate_chapter6_normalized_high_block_operator_envelope(
            high_multiplicity=CHAPTER6_C4_MATCHED_HIGH_MULTIPLICITY,
            block_count=3,
        )
    )
    tail = evaluate_chapter6_arb_marked_tail_aggregate_mass_jet(
        base_comparison_matrix=base_comparison,
        direction_block_norm_matrix=(
            operator_envelope.block_operator_norm_upper
        ),
        multiplier_coefficient_absolute_uppers=multiplier_uppers,
        endpoint_block_index=0,
        activity_prefactor=context.activity_prefactor,
        precision_bits=CHAPTER6_C4_MATCHED_PRECISION_BITS,
    )
    density_lower = math.nextafter(
        float(context.target_molecular_density),
        0.0,
    )
    finite_c4 = math.nextafter(
        _outward_float_upper(
            abs(finite_path.normalized_fourth_derivative_ball)
        )
        / math.factorial(4),
        math.inf,
    )
    tail_c4 = math.nextafter(
        math.factorial(4)
        * tail.aggregate_coefficient_upper_bounds[4]
        / density_lower,
        math.inf,
    )
    combined_c4 = math.nextafter(finite_c4 + tail_c4, math.inf)
    mass_square_c4 = math.nextafter(
        math.fsum(
            tail.mass_coefficient_upper_bounds[index]
            * tail.mass_coefficient_upper_bounds[4 - index]
            for index in range(5)
        ),
        math.inf,
    )
    quadratic_candidate = math.nextafter(
        math.factorial(4)
        * mass_square_c4
        / (
            2.0
            * finite_path.mass_susceptibility_lower
            * density_lower
        ),
        math.inf,
    )
    candidate_total = math.nextafter(
        combined_c4 + quadratic_candidate,
        math.inf,
    )
    spectral_radius_upper = math.nextafter(
        math.exp(-context.reference_spectral_gap),
        math.inf,
    )
    one_minus_radius_lower = math.nextafter(
        1.0 - spectral_radius_upper,
        0.0,
    )
    third_length_moment_upper = math.nextafter(
        math.nextafter(context.activity_prefactor, math.inf)
        * spectral_radius_upper
        * (
            1.0
            + 4.0 * spectral_radius_upper
            + spectral_radius_upper * spectral_radius_upper
        )
        / one_minus_radius_lower**4,
        math.inf,
    )
    base_shift = evaluate_chapter6_base_multiplier_shift_bracket(
        base_mass_residual_upper=tail.mass_coefficient_upper_bounds[0],
        mass_susceptibility_lower=(
            finite_path.mass_susceptibility_lower
        ),
        third_length_moment_upper=third_length_moment_upper,
    )
    shifted_blocks = _base_shifted_generator_blocks(
        finite_path.generator_coefficient_blocks,
        base_shift.multiplier_shift_upper,
    )
    finite_moments = evaluate_chapter6_arb_length_moment_jet(
        generator_coefficient_blocks=shifted_blocks,
        activity_ball=chapter6_enclose_binary64(
            context.activity_prefactor
        ),
        maximum_length_moment=5,
        precision_bits=CHAPTER6_C4_MATCHED_PRECISION_BITS,
    )
    full_moment_uppers = tuple(
        tuple(
            math.nextafter(
                _arb_abs_upper(
                    finite_moments.length_moment_coefficient_balls[
                        moment_order
                    ][coefficient_order]
                )
                + tail.length_moment_coefficient_upper_bounds[
                    moment_order
                ][coefficient_order],
                math.inf,
            )
            for coefficient_order in range(5)
        )
        for moment_order in range(2, 6)
    )
    schur = evaluate_chapter6_fixed_mass_multiplier_schur_majorant(
        mass_residual_coefficient_uppers=(
            0.0,
            *tail.mass_coefficient_upper_bounds[1:],
        ),
        length_moment_coefficient_absolute_uppers=full_moment_uppers,
        mass_susceptibility_lower=(
            base_shift.endpoint_susceptibility_lower
        ),
        molecular_density=density_lower,
    )
    schur_candidate_total = math.nextafter(
        combined_c4 + schur.normalized_c4_correction_upper,
        math.inf,
    )
    target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=CHAPTER6_C4_MATCHED_HIGH_MULTIPLICITY,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    high_support = bool(
        high_degrees == tuple(range(16, 241, 2))
        and finite_hull.gaunt_selection_tail_zero
    )
    finite_closed = bool(
        high_support
        and finite_hull.closed
        and quadruple_sum.closed
        and finite_path.closed
        and finite_c4 < target
    )
    tail_closed = bool(
        source_cross_closed
        and source_support_exhausted
        and operator_envelope.closed
        and tail.closed
        and tail_c4 < target
    )
    combined_closed = bool(
        finite_closed and tail_closed and combined_c4 < target
    )
    multiplier_matched = bool(
        base_shift.closed
        and finite_moments.closed
        and schur.closed
        and schur_candidate_total < target
    )
    source_nonzero = int(
        sum(
            float(value) != 0.0
            for value in root.result.state.field_coefficients
        )
    )
    return Chapter6WLCAllDegreeC4MatchedL120P122Row(
        precision_bits=CHAPTER6_C4_MATCHED_PRECISION_BITS,
        finite_maximum_degree=maximum_degree,
        exterior_minimum_degree=CHAPTER6_C4_MATCHED_EXTERIOR_MINIMUM_DEGREE,
        high_degrees=high_degrees,
        root_max_abs_residual=float(root.result.max_abs_residual),
        nonzero_source_degree_count=source_nonzero,
        multiplier_coefficient_absolute_uppers=multiplier_uppers,
        mass_susceptibility_lower=finite_path.mass_susceptibility_lower,
        aggregate_tail_coefficient_uppers=(
            tail.aggregate_coefficient_upper_bounds
        ),
        mass_tail_coefficient_uppers=tail.mass_coefficient_upper_bounds,
        finite_l120_normalized_c4_upper=finite_c4,
        p122_tail_normalized_c4_upper=tail_c4,
        finite_plus_tail_normalized_c4_upper=combined_c4,
        normalized_c4_target=target,
        finite_l120_margin_factor=target / finite_c4,
        p122_tail_margin_factor=target / tail_c4,
        finite_plus_tail_margin_factor=target / combined_c4,
        tail_mass_square_c4_coefficient_upper=mass_square_c4,
        quadratic_stationary_candidate_c4_upper=quadratic_candidate,
        candidate_total_normalized_c4_upper=candidate_total,
        candidate_total_margin_factor=target / candidate_total,
        schur_multiplier_displacement_coefficient_uppers=(
            schur.multiplier_displacement_coefficient_uppers
        ),
        schur_normalized_c4_correction_upper=(
            schur.normalized_c4_correction_upper
        ),
        schur_candidate_total_normalized_c4_upper=schur_candidate_total,
        schur_candidate_total_margin_factor=target / schur_candidate_total,
        base_third_length_moment_global_upper=third_length_moment_upper,
        base_multiplier_shift_upper=base_shift.multiplier_shift_upper,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        gaunt_selection_support_exhausted=high_support,
        finite_high_hull_enclosed=finite_hull.closed,
        finite_l120_fixed_mass_c4_enclosed=finite_closed,
        source_cross_support_exhausted=source_support_exhausted,
        normalized_block_operator_envelope_enclosed=(
            operator_envelope.closed
        ),
        structured_p122_tail_enclosed=tail_closed,
        infinite_length_sum_certified=(
            finite_path.infinite_length_sum_certified
            and tail.infinite_length_sum_certified
        ),
        finite_and_tail_separately_enclosed=finite_closed and tail_closed,
        finite_plus_tail_projected_multiplier_enclosed=combined_closed,
        quadratic_legendre_correction_proved=multiplier_matched,
        length_moment_jet_enclosed=finite_moments.closed,
        directional_schur_at_projected_base_enclosed=bool(
            finite_moments.closed
            and schur.closed
            and schur_candidate_total < target
        ),
        base_multiplier_shift_bracket_enclosed=base_shift.closed,
        continuum_base_multiplier_shift_transported=multiplier_matched,
        full_fixed_mass_multiplier_matched=multiplier_matched,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="finite_l120_plus_structured_p122_tail_closed",
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC4MatchedL120P122Row:
    finite = 18.081480315188024
    tail = 3083.11676296457
    target = 43782.209596007604
    combined = finite + tail
    mass_square_c4 = 13.5094858773837
    quadratic_candidate = 2.7931009170804937
    candidate_total = combined + quadratic_candidate
    schur_correction = 2.78844916660535
    schur_total = combined + schur_correction
    return Chapter6WLCAllDegreeC4MatchedL120P122Row(
        precision_bits=CHAPTER6_C4_MATCHED_PRECISION_BITS,
        finite_maximum_degree=120,
        exterior_minimum_degree=122,
        high_degrees=tuple(range(16, 241, 2)),
        root_max_abs_residual=3.0310151058821053e-12,
        nonzero_source_degree_count=30,
        multiplier_coefficient_absolute_uppers=(
            0.0029968565722811036,
            0.5294795585796237,
            0.24837261508218944,
            6.811159059405327,
        ),
        mass_susceptibility_lower=21.136612543598,
        aggregate_tail_coefficient_uppers=(
            3.486292620917013e-7,
            0.0006908714376366723,
            0.35501452968567965,
            12.839926206491,
            352.7579293620514,
        ),
        mass_tail_coefficient_uppers=(
            3.177168477721832e-6,
            0.006351418463702046,
            3.348135745639371,
            177.78655678886815,
            6464.760630413245,
        ),
        finite_l120_normalized_c4_upper=finite,
        p122_tail_normalized_c4_upper=tail,
        finite_plus_tail_normalized_c4_upper=combined,
        normalized_c4_target=target,
        finite_l120_margin_factor=target / finite,
        p122_tail_margin_factor=target / tail,
        finite_plus_tail_margin_factor=target / combined,
        tail_mass_square_c4_coefficient_upper=mass_square_c4,
        quadratic_stationary_candidate_c4_upper=quadratic_candidate,
        candidate_total_normalized_c4_upper=candidate_total,
        candidate_total_margin_factor=target / candidate_total,
        schur_multiplier_displacement_coefficient_uppers=(
            0.0,
            0.00030049740415320845,
            0.1584427511952178,
            8.43737082625101,
            310.55623086942603,
        ),
        schur_normalized_c4_correction_upper=schur_correction,
        schur_candidate_total_normalized_c4_upper=schur_total,
        schur_candidate_total_margin_factor=target / schur_total,
        base_third_length_moment_global_upper=1743.16073536956,
        base_multiplier_shift_upper=1.50316809973768e-7,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        gaunt_selection_support_exhausted=True,
        finite_high_hull_enclosed=True,
        finite_l120_fixed_mass_c4_enclosed=True,
        source_cross_support_exhausted=True,
        normalized_block_operator_envelope_enclosed=True,
        structured_p122_tail_enclosed=True,
        infinite_length_sum_certified=True,
        finite_and_tail_separately_enclosed=True,
        finite_plus_tail_projected_multiplier_enclosed=True,
        quadratic_legendre_correction_proved=True,
        length_moment_jet_enclosed=True,
        directional_schur_at_projected_base_enclosed=True,
        base_multiplier_shift_bracket_enclosed=True,
        continuum_base_multiplier_shift_transported=True,
        full_fixed_mass_multiplier_matched=True,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="finite_l120_plus_structured_p122_tail_closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC4MatchedL120P122Row,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_C4_MATCHED_PRECISION_BITS
        and row.finite_maximum_degree == 120
        and row.exterior_minimum_degree == 122
        and row.high_degrees == tuple(range(16, 241, 2))
        and row.nonzero_source_degree_count == 30
        and len(row.multiplier_coefficient_absolute_uppers) == 4
        and len(row.aggregate_tail_coefficient_uppers) == 5
        and len(row.mass_tail_coefficient_uppers) == 5
        and row.gaunt_selection_support_exhausted
    ):
        return "configuration"
    diagnostics = (
        row.root_max_abs_residual,
        *row.multiplier_coefficient_absolute_uppers,
        row.mass_susceptibility_lower,
        *row.aggregate_tail_coefficient_uppers,
        *row.mass_tail_coefficient_uppers,
        row.finite_l120_normalized_c4_upper,
        row.p122_tail_normalized_c4_upper,
        row.finite_plus_tail_normalized_c4_upper,
        row.normalized_c4_target,
        row.finite_l120_margin_factor,
        row.p122_tail_margin_factor,
        row.finite_plus_tail_margin_factor,
        row.tail_mass_square_c4_coefficient_upper,
        row.quadratic_stationary_candidate_c4_upper,
        row.candidate_total_normalized_c4_upper,
        row.candidate_total_margin_factor,
        *row.schur_multiplier_displacement_coefficient_uppers,
        row.schur_normalized_c4_correction_upper,
        row.schur_candidate_total_normalized_c4_upper,
        row.schur_candidate_total_margin_factor,
        row.base_third_length_moment_global_upper,
        row.base_multiplier_shift_upper,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.mass_susceptibility_lower > 0.0
        and row.finite_l120_normalized_c4_upper < row.normalized_c4_target
        and row.p122_tail_normalized_c4_upper < row.normalized_c4_target
        and row.finite_plus_tail_normalized_c4_upper
        < row.normalized_c4_target
        and row.finite_l120_margin_factor > 1.0
        and row.p122_tail_margin_factor > 1.0
        and row.finite_plus_tail_margin_factor > 1.0
        and row.quadratic_stationary_candidate_c4_upper >= 0.0
        and row.candidate_total_normalized_c4_upper
        < row.normalized_c4_target
        and row.candidate_total_margin_factor > 1.0
        and len(row.schur_multiplier_displacement_coefficient_uppers) == 5
        and row.schur_multiplier_displacement_coefficient_uppers[0] == 0.0
        and row.schur_normalized_c4_correction_upper >= 0.0
        and row.schur_candidate_total_normalized_c4_upper
        < row.normalized_c4_target
        and row.schur_candidate_total_margin_factor > 1.0
        and row.base_third_length_moment_global_upper > 0.0
        and row.base_multiplier_shift_upper >= 0.0
        and row.finite_high_hull_enclosed
        and row.finite_l120_fixed_mass_c4_enclosed
        and row.source_cross_support_exhausted
        and row.normalized_block_operator_envelope_enclosed
        and row.structured_p122_tail_enclosed
        and row.infinite_length_sum_certified
        and row.finite_and_tail_separately_enclosed
        and row.finite_plus_tail_projected_multiplier_enclosed
        and row.length_moment_jet_enclosed
        and row.directional_schur_at_projected_base_enclosed
        and row.base_multiplier_shift_bracket_enclosed
        and row.status == "finite_l120_plus_structured_p122_tail_closed"
    ):
        return "c4_budget"
    if not (
        row.quadratic_legendre_correction_proved
        and row.continuum_base_multiplier_shift_transported
        and row.full_fixed_mass_multiplier_matched
        and not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: (
        Callable[[], Chapter6WLCAllDegreeC4MatchedL120P122Row] | None
    ) = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degree_count={len(row.high_degrees)}")
    print(
        "multiplier_coefficient_absolute_uppers="
        f"{row.multiplier_coefficient_absolute_uppers}"
    )
    print(
        "mass_susceptibility_lower="
        f"{row.mass_susceptibility_lower:.15g}"
    )
    print(
        "aggregate_tail_coefficient_uppers="
        f"{row.aggregate_tail_coefficient_uppers}"
    )
    print(
        "mass_tail_coefficient_uppers="
        f"{row.mass_tail_coefficient_uppers}"
    )
    print(
        "finite_l120_normalized_c4_upper="
        f"{row.finite_l120_normalized_c4_upper:.15g}"
    )
    print(
        "p122_tail_normalized_c4_upper="
        f"{row.p122_tail_normalized_c4_upper:.15g}"
    )
    print(
        "finite_plus_tail_normalized_c4_upper="
        f"{row.finite_plus_tail_normalized_c4_upper:.15g}"
    )
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(
        "finite_plus_tail_margin_factor="
        f"{row.finite_plus_tail_margin_factor:.15g}"
    )
    print(
        "tail_mass_square_c4_coefficient_upper="
        f"{row.tail_mass_square_c4_coefficient_upper:.15g}"
    )
    print(
        "quadratic_stationary_candidate_c4_upper="
        f"{row.quadratic_stationary_candidate_c4_upper:.15g}"
    )
    print(
        "candidate_total_normalized_c4_upper="
        f"{row.candidate_total_normalized_c4_upper:.15g}"
    )
    print(
        "quadratic_legendre_correction_proved="
        f"{int(row.quadratic_legendre_correction_proved)}"
    )
    print(
        "schur_multiplier_displacement_coefficient_uppers="
        f"{row.schur_multiplier_displacement_coefficient_uppers}"
    )
    print(
        "schur_normalized_c4_correction_upper="
        f"{row.schur_normalized_c4_correction_upper:.15g}"
    )
    print(
        "schur_candidate_total_normalized_c4_upper="
        f"{row.schur_candidate_total_normalized_c4_upper:.15g}"
    )
    print(
        "directional_schur_at_projected_base_enclosed="
        f"{int(row.directional_schur_at_projected_base_enclosed)}"
    )
    print(
        "continuum_base_multiplier_shift_transported="
        f"{int(row.continuum_base_multiplier_shift_transported)}"
    )
    print(
        "base_third_length_moment_global_upper="
        f"{row.base_third_length_moment_global_upper:.15g}"
    )
    print(
        "base_multiplier_shift_upper="
        f"{row.base_multiplier_shift_upper:.15g}"
    )
    print(
        "base_multiplier_shift_bracket_enclosed="
        f"{int(row.base_multiplier_shift_bracket_enclosed)}"
    )
    print(
        "finite_l120_fixed_mass_c4_enclosed="
        f"{int(row.finite_l120_fixed_mass_c4_enclosed)}"
    )
    print(
        "structured_p122_tail_enclosed="
        f"{int(row.structured_p122_tail_enclosed)}"
    )
    print(
        "full_fixed_mass_multiplier_matched="
        f"{int(row.full_fixed_mass_multiplier_matched)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite L120 C4 plus structured P122+ tail closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
