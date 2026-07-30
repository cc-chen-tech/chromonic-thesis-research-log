#!/usr/bin/env python3
"""Transport the structured P122+ C4 tail over the full P2468 ball."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import (
        check_chapter6_wlc_all_degree_c34_cover as cover_checker,
    )
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_all_degree_c34_cover as cover_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_normalized_high_block_operator_envelope,
)
from chromonic.chapter6_wlc_length_moment_majorant import (
    evaluate_chapter6_arb_scalar_length_moment_majorant,
)
from chromonic.chapter6_wlc_multiplier_schur import (
    evaluate_chapter6_base_multiplier_shift_bracket,
    evaluate_chapter6_fixed_mass_multiplier_schur_majorant,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_marked_tail_aggregate_mass_jet,
)


CHAPTER6_C4_P2468_TAIL_PRECISION_BITS = 128
CHAPTER6_C4_P2468_TAIL_HIGH_MULTIPLICITY = 4


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC4P2468TailRow:
    precision_bits: int
    source_leaf_count: int
    enclosed_leaf_count: int
    minimum_spectral_gap_lower: float
    minimum_fixed_mass_spectral_gap_lower: float
    minimum_mass_susceptibility_lower: float
    maximum_generator_displacement_upper: float
    maximum_lambda_displacement_upper: float
    multiplier_coefficient_absolute_uppers: tuple[float, ...]
    normalized_block_operator_upper: float
    aggregate_tail_coefficient_uppers: tuple[float, ...]
    mass_tail_coefficient_uppers: tuple[float, ...]
    maximum_finite_normalized_c3_upper: float
    maximum_finite_normalized_c4_upper: float
    p122_tail_normalized_c2_upper: float
    p122_tail_normalized_c3_upper: float
    p122_tail_normalized_c4_upper: float
    finite_plus_tail_normalized_c4_upper: float
    generator_coefficient_norm_uppers: tuple[float, ...]
    scalar_length_moment_gap_lower: float
    third_length_moment_global_upper: float
    base_multiplier_shift_upper: float
    endpoint_mass_susceptibility_lower: float
    schur_multiplier_displacement_coefficient_uppers: tuple[float, ...]
    schur_legendre_correction_coefficient_uppers: tuple[float, ...]
    schur_normalized_c2_correction_upper: float
    schur_normalized_c3_correction_upper: float
    schur_normalized_c4_correction_upper: float
    p122_tail_fixed_mass_c2_upper: float
    fixed_mass_total_normalized_c3_upper: float
    fixed_mass_total_normalized_c4_upper: float
    normalized_c2_target: float
    normalized_c3_target: float
    normalized_c4_target: float
    p122_tail_fixed_mass_c2_margin_factor: float
    fixed_mass_total_c3_margin_factor: float
    finite_plus_tail_margin_factor: float
    fixed_mass_total_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_c34_cover_enclosed: bool
    source_cross_support_exhausted: bool
    normalized_block_operator_envelope_enclosed: bool
    structured_p122_tail_enclosed: bool
    infinite_length_sum_certified: bool
    scalar_length_moment_majorant_enclosed: bool
    base_multiplier_shift_bracket_enclosed: bool
    fixed_mass_schur_correction_enclosed: bool
    p122_tail_fixed_mass_c2_enclosed: bool
    full_p2468_ball_fixed_mass_c3_enclosed: bool
    full_p2468_ball_projected_multiplier_c4_enclosed: bool
    full_fixed_mass_multiplier_matched: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--workers",
        type=int,
        default=cover_checker.CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=cover_checker.CHAPTER6_ALL_DEGREE_C34_COVER_DEFAULT_CHECKPOINT,
    )
    return parser.parse_args(argv)


def _evaluate_full_row(
    *,
    worker_count: int,
    checkpoint_path: str,
) -> Chapter6WLCAllDegreeC4P2468TailRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    cover = cover_checker._evaluate_full_row(
        worker_count=worker_count,
        checkpoint_path=checkpoint_path,
    )
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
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
        projected_spectral_gap_lower=cover.minimum_spectral_gap_lower,
        generator_displacement_upper=(
            cover.maximum_generator_displacement_upper
        ),
        lambda_displacement_upper=cover.maximum_lambda_displacement_upper,
    )
    operator_envelope = (
        evaluate_chapter6_normalized_high_block_operator_envelope(
            high_multiplicity=CHAPTER6_C4_P2468_TAIL_HIGH_MULTIPLICITY,
            block_count=3,
        )
    )
    tail = evaluate_chapter6_arb_marked_tail_aggregate_mass_jet(
        base_comparison_matrix=base_comparison,
        direction_block_norm_matrix=(
            operator_envelope.block_operator_norm_upper
        ),
        multiplier_coefficient_absolute_uppers=(
            cover.maximum_c4_multiplier_coefficient_uppers
        ),
        endpoint_block_index=0,
        activity_prefactor=context.activity_prefactor,
        precision_bits=CHAPTER6_C4_P2468_TAIL_PRECISION_BITS,
    )
    density_lower = math.nextafter(
        float(context.target_molecular_density),
        0.0,
    )
    tail_c4 = math.nextafter(
        math.factorial(4)
        * tail.aggregate_coefficient_upper_bounds[4]
        / density_lower,
        math.inf,
    )
    tail_c2 = math.nextafter(
        math.factorial(2)
        * tail.aggregate_coefficient_upper_bounds[2]
        / density_lower,
        math.inf,
    )
    tail_c3 = math.nextafter(
        math.factorial(3)
        * tail.aggregate_coefficient_upper_bounds[3]
        / density_lower,
        math.inf,
    )
    combined_c4 = math.nextafter(
        cover.maximum_normalized_c4_upper + tail_c4,
        math.inf,
    )
    generator_norm_uppers = (
        math.nextafter(
            operator_envelope.signed_sum_operator_norm_upper
            + cover.maximum_c4_multiplier_coefficient_uppers[0],
            math.inf,
        ),
        *cover.maximum_c4_multiplier_coefficient_uppers[1:],
    )
    scalar_gap = min(
        cover.minimum_fixed_mass_spectral_gap_lower,
        tail.marked_majorant_gap_lower,
    )
    moments = evaluate_chapter6_arb_scalar_length_moment_majorant(
        spectral_gap_lower=scalar_gap,
        activity_prefactor=context.activity_prefactor,
        generator_coefficient_norm_uppers=generator_norm_uppers,
        maximum_length_moment=5,
        precision_bits=CHAPTER6_C4_P2468_TAIL_PRECISION_BITS,
    )
    base_shift = evaluate_chapter6_base_multiplier_shift_bracket(
        base_mass_residual_upper=tail.mass_coefficient_upper_bounds[0],
        mass_susceptibility_lower=(
            cover.minimum_mass_susceptibility_lower
        ),
        third_length_moment_upper=(
            moments.length_moment_coefficient_upper_bounds[3][0]
        ),
    )
    schur = evaluate_chapter6_fixed_mass_multiplier_schur_majorant(
        mass_residual_coefficient_uppers=(
            0.0,
            *tail.mass_coefficient_upper_bounds[1:],
        ),
        length_moment_coefficient_absolute_uppers=tuple(
            moments.length_moment_coefficient_upper_bounds[order]
            for order in range(2, 6)
        ),
        mass_susceptibility_lower=(
            base_shift.endpoint_susceptibility_lower
        ),
        molecular_density=density_lower,
    )
    schur_c2 = math.nextafter(
        math.factorial(2)
        * schur.legendre_correction_coefficient_uppers[2]
        / density_lower,
        math.inf,
    )
    schur_c3 = math.nextafter(
        math.factorial(3)
        * schur.legendre_correction_coefficient_uppers[3]
        / density_lower,
        math.inf,
    )
    fixed_mass_c2_tail = math.nextafter(
        tail_c2 + schur_c2,
        math.inf,
    )
    fixed_mass_c3_total = math.nextafter(
        cover.maximum_normalized_c3_upper + tail_c3 + schur_c3,
        math.inf,
    )
    fixed_mass_total = math.nextafter(
        combined_c4 + schur.normalized_c4_correction_upper,
        math.inf,
    )
    target_c2 = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    target_c3 = cover.normalized_c3_target
    target = cover.normalized_c4_target
    projected_enclosed = bool(
        cover.full_p2468_ball_all_degree_c34_enclosed
        and source_cross_closed
        and source_support_exhausted
        and operator_envelope.closed
        and tail.closed
        and combined_c4 < target
    )
    fixed_mass_enclosed = bool(
        projected_enclosed
        and moments.closed
        and base_shift.closed
        and schur.closed
        and fixed_mass_total < target
    )
    c2_tail_enclosed = bool(
        projected_enclosed
        and schur.closed
        and fixed_mass_c2_tail < target_c2
    )
    c3_enclosed = bool(
        projected_enclosed
        and schur.closed
        and fixed_mass_c3_total < target_c3
    )
    return Chapter6WLCAllDegreeC4P2468TailRow(
        precision_bits=CHAPTER6_C4_P2468_TAIL_PRECISION_BITS,
        source_leaf_count=cover.source_leaf_count,
        enclosed_leaf_count=cover.enclosed_leaf_count,
        minimum_spectral_gap_lower=cover.minimum_spectral_gap_lower,
        minimum_fixed_mass_spectral_gap_lower=(
            cover.minimum_fixed_mass_spectral_gap_lower
        ),
        minimum_mass_susceptibility_lower=(
            cover.minimum_mass_susceptibility_lower
        ),
        maximum_generator_displacement_upper=(
            cover.maximum_generator_displacement_upper
        ),
        maximum_lambda_displacement_upper=(
            cover.maximum_lambda_displacement_upper
        ),
        multiplier_coefficient_absolute_uppers=(
            cover.maximum_c4_multiplier_coefficient_uppers
        ),
        normalized_block_operator_upper=(
            operator_envelope.signed_sum_operator_norm_upper
        ),
        aggregate_tail_coefficient_uppers=(
            tail.aggregate_coefficient_upper_bounds
        ),
        mass_tail_coefficient_uppers=tail.mass_coefficient_upper_bounds,
        maximum_finite_normalized_c3_upper=(
            cover.maximum_normalized_c3_upper
        ),
        maximum_finite_normalized_c4_upper=(
            cover.maximum_normalized_c4_upper
        ),
        p122_tail_normalized_c2_upper=tail_c2,
        p122_tail_normalized_c3_upper=tail_c3,
        p122_tail_normalized_c4_upper=tail_c4,
        finite_plus_tail_normalized_c4_upper=combined_c4,
        generator_coefficient_norm_uppers=generator_norm_uppers,
        scalar_length_moment_gap_lower=scalar_gap,
        third_length_moment_global_upper=(
            moments.length_moment_coefficient_upper_bounds[3][0]
        ),
        base_multiplier_shift_upper=base_shift.multiplier_shift_upper,
        endpoint_mass_susceptibility_lower=(
            base_shift.endpoint_susceptibility_lower
        ),
        schur_multiplier_displacement_coefficient_uppers=(
            schur.multiplier_displacement_coefficient_uppers
        ),
        schur_legendre_correction_coefficient_uppers=(
            schur.legendre_correction_coefficient_uppers
        ),
        schur_normalized_c2_correction_upper=schur_c2,
        schur_normalized_c3_correction_upper=schur_c3,
        schur_normalized_c4_correction_upper=(
            schur.normalized_c4_correction_upper
        ),
        p122_tail_fixed_mass_c2_upper=fixed_mass_c2_tail,
        fixed_mass_total_normalized_c3_upper=fixed_mass_c3_total,
        fixed_mass_total_normalized_c4_upper=fixed_mass_total,
        normalized_c2_target=target_c2,
        normalized_c3_target=target_c3,
        normalized_c4_target=target,
        p122_tail_fixed_mass_c2_margin_factor=(
            target_c2 / fixed_mass_c2_tail
        ),
        fixed_mass_total_c3_margin_factor=target_c3 / fixed_mass_c3_total,
        finite_plus_tail_margin_factor=target / combined_c4,
        fixed_mass_total_margin_factor=target / fixed_mass_total,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        p2468_c34_cover_enclosed=(
            cover.full_p2468_ball_all_degree_c34_enclosed
        ),
        source_cross_support_exhausted=(
            source_cross_closed and source_support_exhausted
        ),
        normalized_block_operator_envelope_enclosed=(
            operator_envelope.closed
        ),
        structured_p122_tail_enclosed=tail.closed,
        infinite_length_sum_certified=tail.infinite_length_sum_certified,
        scalar_length_moment_majorant_enclosed=moments.closed,
        base_multiplier_shift_bracket_enclosed=base_shift.closed,
        fixed_mass_schur_correction_enclosed=schur.closed,
        p122_tail_fixed_mass_c2_enclosed=c2_tail_enclosed,
        full_p2468_ball_fixed_mass_c3_enclosed=c3_enclosed,
        full_p2468_ball_projected_multiplier_c4_enclosed=(
            projected_enclosed
        ),
        full_fixed_mass_multiplier_matched=fixed_mass_enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "p2468_fixed_mass_c4_tail_closed"
            if fixed_mass_enclosed
            else "p2468_fixed_mass_c4_tail_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC4P2468TailRow:
    finite_c3 = 160.0
    finite_c4 = 207.0
    tail_c2 = 0.5
    tail_c3 = 60.0
    tail_c4 = 8122.0
    combined = math.nextafter(finite_c4 + tail_c4, math.inf)
    schur_correction = 12000.0
    schur_c2 = 0.2
    schur_c3 = 100.0
    fixed_mass_c2_tail = tail_c2 + schur_c2
    fixed_mass_c3_total = finite_c3 + tail_c3 + schur_c3
    fixed_mass_total = math.nextafter(
        combined + schur_correction,
        math.inf,
    )
    target = 43782.0
    return Chapter6WLCAllDegreeC4P2468TailRow(
        precision_bits=CHAPTER6_C4_P2468_TAIL_PRECISION_BITS,
        source_leaf_count=478,
        enclosed_leaf_count=478,
        minimum_spectral_gap_lower=0.17,
        minimum_fixed_mass_spectral_gap_lower=0.16,
        minimum_mass_susceptibility_lower=1.0,
        maximum_generator_displacement_upper=0.04,
        maximum_lambda_displacement_upper=0.011,
        multiplier_coefficient_absolute_uppers=(0.1, 1.5, 8.0, 90.0),
        normalized_block_operator_upper=4.0,
        aggregate_tail_coefficient_uppers=(
            1.0e-6,
            0.002,
            0.6,
            27.0,
            930.0,
        ),
        mass_tail_coefficient_uppers=(1.0e-5, 0.02, 7.0, 470.0, 22000.0),
        maximum_finite_normalized_c3_upper=finite_c3,
        maximum_finite_normalized_c4_upper=finite_c4,
        p122_tail_normalized_c2_upper=tail_c2,
        p122_tail_normalized_c3_upper=tail_c3,
        p122_tail_normalized_c4_upper=tail_c4,
        finite_plus_tail_normalized_c4_upper=combined,
        generator_coefficient_norm_uppers=(4.1, 1.5, 8.0, 90.0),
        scalar_length_moment_gap_lower=0.14,
        third_length_moment_global_upper=5000.0,
        base_multiplier_shift_upper=6.0e-7,
        endpoint_mass_susceptibility_lower=0.99,
        schur_multiplier_displacement_coefficient_uppers=(
            0.0,
            0.002,
            2.0,
            2700.0,
            4.0e6,
        ),
        schur_legendre_correction_coefficient_uppers=(
            0.0,
            0.0,
            0.3,
            40.0,
            1400.0,
        ),
        schur_normalized_c2_correction_upper=schur_c2,
        schur_normalized_c3_correction_upper=schur_c3,
        schur_normalized_c4_correction_upper=schur_correction,
        p122_tail_fixed_mass_c2_upper=fixed_mass_c2_tail,
        fixed_mass_total_normalized_c3_upper=fixed_mass_c3_total,
        fixed_mass_total_normalized_c4_upper=fixed_mass_total,
        normalized_c2_target=4440.0,
        normalized_c3_target=10910.0,
        normalized_c4_target=target,
        p122_tail_fixed_mass_c2_margin_factor=4440.0 / fixed_mass_c2_tail,
        fixed_mass_total_c3_margin_factor=10910.0 / fixed_mass_c3_total,
        finite_plus_tail_margin_factor=target / combined,
        fixed_mass_total_margin_factor=target / fixed_mass_total,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p2468_c34_cover_enclosed=True,
        source_cross_support_exhausted=True,
        normalized_block_operator_envelope_enclosed=True,
        structured_p122_tail_enclosed=True,
        infinite_length_sum_certified=True,
        scalar_length_moment_majorant_enclosed=True,
        base_multiplier_shift_bracket_enclosed=True,
        fixed_mass_schur_correction_enclosed=True,
        p122_tail_fixed_mass_c2_enclosed=True,
        full_p2468_ball_fixed_mass_c3_enclosed=True,
        full_p2468_ball_projected_multiplier_c4_enclosed=True,
        full_fixed_mass_multiplier_matched=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="p2468_fixed_mass_c4_tail_closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC4P2468TailRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_C4_P2468_TAIL_PRECISION_BITS
        and row.source_leaf_count == row.enclosed_leaf_count == 478
        and len(row.multiplier_coefficient_absolute_uppers) == 4
        and len(row.aggregate_tail_coefficient_uppers) == 5
        and len(row.mass_tail_coefficient_uppers) == 5
        and row.normalized_block_operator_upper == 4.0
    ):
        return "configuration"
    diagnostics = (
        row.minimum_spectral_gap_lower,
        row.minimum_fixed_mass_spectral_gap_lower,
        row.minimum_mass_susceptibility_lower,
        row.maximum_generator_displacement_upper,
        row.maximum_lambda_displacement_upper,
        *row.multiplier_coefficient_absolute_uppers,
        *row.aggregate_tail_coefficient_uppers,
        *row.mass_tail_coefficient_uppers,
        *row.generator_coefficient_norm_uppers,
        row.maximum_finite_normalized_c3_upper,
        row.maximum_finite_normalized_c4_upper,
        row.p122_tail_normalized_c2_upper,
        row.p122_tail_normalized_c3_upper,
        row.p122_tail_normalized_c4_upper,
        row.finite_plus_tail_normalized_c4_upper,
        row.scalar_length_moment_gap_lower,
        row.third_length_moment_global_upper,
        row.base_multiplier_shift_upper,
        row.endpoint_mass_susceptibility_lower,
        *row.schur_multiplier_displacement_coefficient_uppers,
        *row.schur_legendre_correction_coefficient_uppers,
        row.schur_normalized_c2_correction_upper,
        row.schur_normalized_c3_correction_upper,
        row.schur_normalized_c4_correction_upper,
        row.p122_tail_fixed_mass_c2_upper,
        row.fixed_mass_total_normalized_c3_upper,
        row.fixed_mass_total_normalized_c4_upper,
        row.normalized_c2_target,
        row.normalized_c3_target,
        row.normalized_c4_target,
        row.p122_tail_fixed_mass_c2_margin_factor,
        row.fixed_mass_total_c3_margin_factor,
        row.finite_plus_tail_margin_factor,
        row.fixed_mass_total_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.minimum_spectral_gap_lower > 0.0
        and row.minimum_fixed_mass_spectral_gap_lower > 0.0
        and row.minimum_mass_susceptibility_lower > 0.0
        and len(row.generator_coefficient_norm_uppers) == 4
        and row.scalar_length_moment_gap_lower > 0.0
        and row.endpoint_mass_susceptibility_lower > 0.0
        and len(row.schur_multiplier_displacement_coefficient_uppers) == 5
        and len(row.schur_legendre_correction_coefficient_uppers) == 5
        and row.p122_tail_fixed_mass_c2_upper < row.normalized_c2_target
        and row.fixed_mass_total_normalized_c3_upper
        < row.normalized_c3_target
        and row.finite_plus_tail_normalized_c4_upper
        < row.normalized_c4_target
        and row.fixed_mass_total_normalized_c4_upper
        < row.normalized_c4_target
        and row.finite_plus_tail_margin_factor > 1.0
        and row.fixed_mass_total_margin_factor > 1.0
        and row.p2468_c34_cover_enclosed
        and row.source_cross_support_exhausted
        and row.normalized_block_operator_envelope_enclosed
        and row.structured_p122_tail_enclosed
        and row.infinite_length_sum_certified
        and row.scalar_length_moment_majorant_enclosed
        and row.base_multiplier_shift_bracket_enclosed
        and row.fixed_mass_schur_correction_enclosed
        and row.p122_tail_fixed_mass_c2_enclosed
        and row.full_p2468_ball_fixed_mass_c3_enclosed
        and row.full_p2468_ball_projected_multiplier_c4_enclosed
        and row.full_fixed_mass_multiplier_matched
        and row.status == "p2468_fixed_mass_c4_tail_closed"
    ):
        return "tail_budget"
    if not (
        not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCAllDegreeC4P2468TailRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(
        "minimum_spectral_gap_lower="
        f"{row.minimum_spectral_gap_lower:.15g}"
    )
    print(
        "minimum_mass_susceptibility_lower="
        f"{row.minimum_mass_susceptibility_lower:.15g}"
    )
    print(
        "multiplier_coefficient_absolute_uppers="
        f"{row.multiplier_coefficient_absolute_uppers}"
    )
    print(
        "p122_tail_fixed_mass_c2_upper="
        f"{row.p122_tail_fixed_mass_c2_upper:.15g}"
    )
    print(
        "fixed_mass_total_normalized_c3_upper="
        f"{row.fixed_mass_total_normalized_c3_upper:.15g}"
    )
    print(
        "maximum_finite_normalized_c4_upper="
        f"{row.maximum_finite_normalized_c4_upper:.15g}"
    )
    print(
        "p122_tail_normalized_c4_upper="
        f"{row.p122_tail_normalized_c4_upper:.15g}"
    )
    print(
        "finite_plus_tail_normalized_c4_upper="
        f"{row.finite_plus_tail_normalized_c4_upper:.15g}"
    )
    print(
        "base_multiplier_shift_upper="
        f"{row.base_multiplier_shift_upper:.15g}"
    )
    print(
        "schur_normalized_c4_correction_upper="
        f"{row.schur_normalized_c4_correction_upper:.15g}"
    )
    print(
        "fixed_mass_total_normalized_c4_upper="
        f"{row.fixed_mass_total_normalized_c4_upper:.15g}"
    )
    print(
        "fixed_mass_total_margin_factor="
        f"{row.fixed_mass_total_margin_factor:.15g}"
    )
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(
        "finite_plus_tail_margin_factor="
        f"{row.finite_plus_tail_margin_factor:.15g}"
    )
    print(
        "full_p2468_ball_projected_multiplier_c4_enclosed="
        f"{int(row.full_p2468_ball_projected_multiplier_c4_enclosed)}"
    )
    print(
        "p122_tail_fixed_mass_c2_enclosed="
        f"{int(row.p122_tail_fixed_mass_c2_enclosed)}"
    )
    print(
        "full_p2468_ball_fixed_mass_c3_enclosed="
        f"{int(row.full_p2468_ball_fixed_mass_c3_enclosed)}"
    )
    print(
        "full_fixed_mass_multiplier_matched="
        f"{int(row.full_fixed_mass_multiplier_matched)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P2468 fixed-mass C4 tail enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
