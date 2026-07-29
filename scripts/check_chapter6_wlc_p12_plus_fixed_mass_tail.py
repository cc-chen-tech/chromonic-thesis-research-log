#!/usr/bin/env python3
"""Transport the length tail for the Chapter 6 angular P12+ sector."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import (
        check_chapter6_wlc_all_degree_c4_p2468_tail as base_tail,
    )
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import check_chapter6_wlc_p12_plus_c34_cover as cover_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_all_degree_c4_p2468_tail as base_tail
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p12_plus_c34_cover as cover_checker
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


CHAPTER6_P12_PLUS_TAIL_PRECISION_BITS = 128
CHAPTER6_P12_PLUS_TAIL_MINIMUM_HIGH_DEGREE = 12
CHAPTER6_P12_PLUS_TAIL_FINITE_ANGULAR_MAXIMUM_DEGREE = 120
CHAPTER6_P12_PLUS_TAIL_EXTERIOR_ANGULAR_MINIMUM_DEGREE = 122


@dataclass(frozen=True)
class Chapter6WLCP12PlusFixedMassTailRow:
    precision_bits: int
    minimum_high_degree: int
    finite_angular_maximum_degree: int
    exterior_angular_minimum_degree: int
    source_leaf_count: int
    enclosed_leaf_count: int
    high_generator_square_sum_upper: float
    minimum_spectral_gap_lower: float
    minimum_fixed_mass_spectral_gap_lower: float
    minimum_mass_susceptibility_lower: float
    multiplier_coefficient_absolute_uppers: tuple[float, ...]
    maximum_finite_normalized_c3_upper: float
    maximum_finite_normalized_c4_upper: float
    p122_tail_normalized_c2_upper: float
    p122_tail_normalized_c3_upper: float
    p122_tail_normalized_c4_upper: float
    schur_normalized_c2_correction_upper: float
    schur_normalized_c3_correction_upper: float
    schur_normalized_c4_correction_upper: float
    p122_tail_fixed_mass_c2_upper: float
    fixed_mass_total_normalized_c3_upper: float
    fixed_mass_total_normalized_c4_upper: float
    normalized_c2_target: float
    normalized_c3_target: float
    normalized_c4_target: float
    fixed_mass_c2_tail_margin_factor: float
    fixed_mass_total_c3_margin_factor: float
    fixed_mass_total_c4_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p12_plus_c34_cover_enclosed: bool
    source_cross_support_exhausted: bool
    normalized_block_operator_envelope_enclosed: bool
    structured_p122_tail_enclosed: bool
    infinite_chain_length_sum_certified: bool
    scalar_length_moment_majorant_enclosed: bool
    base_multiplier_shift_bracket_enclosed: bool
    fixed_mass_schur_correction_enclosed: bool
    p122_tail_fixed_mass_c2_enclosed: bool
    p12_plus_fixed_mass_c3_enclosed: bool
    p12_plus_fixed_mass_c4_enclosed: bool
    p12_plus_fixed_mass_tail_enclosed: bool
    p12_plus_full_c2_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--workers",
        type=int,
        default=cover_checker.CHAPTER6_P12_PLUS_C34_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=cover_checker.CHAPTER6_P12_PLUS_C34_DEFAULT_CHECKPOINT,
    )
    return parser.parse_args(argv)


def _evaluate_full_row(
    *,
    worker_count: int,
    checkpoint_path: str,
) -> Chapter6WLCP12PlusFixedMassTailRow:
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
        generator_displacement_upper=cover.maximum_generator_displacement_upper,
        lambda_displacement_upper=cover.maximum_lambda_displacement_upper,
    )
    operator_envelope = (
        evaluate_chapter6_normalized_high_block_operator_envelope(
            high_multiplicity=4,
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
        precision_bits=CHAPTER6_P12_PLUS_TAIL_PRECISION_BITS,
    )
    density_lower = math.nextafter(
        float(context.target_molecular_density),
        0.0,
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
    tail_c4 = math.nextafter(
        math.factorial(4)
        * tail.aggregate_coefficient_upper_bounds[4]
        / density_lower,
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
        precision_bits=CHAPTER6_P12_PLUS_TAIL_PRECISION_BITS,
    )
    base_shift = evaluate_chapter6_base_multiplier_shift_bracket(
        base_mass_residual_upper=tail.mass_coefficient_upper_bounds[0],
        mass_susceptibility_lower=cover.minimum_mass_susceptibility_lower,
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
        mass_susceptibility_lower=base_shift.endpoint_susceptibility_lower,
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
    fixed_mass_c2_tail = math.nextafter(tail_c2 + schur_c2, math.inf)
    fixed_mass_c3_total = math.nextafter(
        cover.maximum_normalized_c3_upper + tail_c3 + schur_c3,
        math.inf,
    )
    fixed_mass_c4_total = math.nextafter(
        cover.maximum_normalized_c4_upper
        + tail_c4
        + schur.normalized_c4_correction_upper,
        math.inf,
    )
    target_c2 = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=(
            cover.high_generator_square_sum_upper
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    supporting = bool(
        cover.full_p2468_ball_p12_plus_c34_enclosed
        and source_cross_closed
        and source_support_exhausted
        and operator_envelope.closed
        and tail.closed
        and moments.closed
        and base_shift.closed
        and schur.closed
    )
    c2_tail_closed = bool(supporting and fixed_mass_c2_tail < target_c2)
    c3_closed = bool(
        supporting and fixed_mass_c3_total < cover.normalized_c3_target
    )
    c4_closed = bool(
        supporting and fixed_mass_c4_total < cover.normalized_c4_target
    )
    enclosed = bool(c2_tail_closed and c3_closed and c4_closed)
    return Chapter6WLCP12PlusFixedMassTailRow(
        precision_bits=CHAPTER6_P12_PLUS_TAIL_PRECISION_BITS,
        minimum_high_degree=CHAPTER6_P12_PLUS_TAIL_MINIMUM_HIGH_DEGREE,
        finite_angular_maximum_degree=(
            CHAPTER6_P12_PLUS_TAIL_FINITE_ANGULAR_MAXIMUM_DEGREE
        ),
        exterior_angular_minimum_degree=(
            CHAPTER6_P12_PLUS_TAIL_EXTERIOR_ANGULAR_MINIMUM_DEGREE
        ),
        source_leaf_count=cover.source_leaf_count,
        enclosed_leaf_count=cover.enclosed_leaf_count,
        high_generator_square_sum_upper=(
            cover.high_generator_square_sum_upper
        ),
        minimum_spectral_gap_lower=cover.minimum_spectral_gap_lower,
        minimum_fixed_mass_spectral_gap_lower=(
            cover.minimum_fixed_mass_spectral_gap_lower
        ),
        minimum_mass_susceptibility_lower=(
            cover.minimum_mass_susceptibility_lower
        ),
        multiplier_coefficient_absolute_uppers=(
            cover.maximum_c4_multiplier_coefficient_uppers
        ),
        maximum_finite_normalized_c3_upper=(
            cover.maximum_normalized_c3_upper
        ),
        maximum_finite_normalized_c4_upper=(
            cover.maximum_normalized_c4_upper
        ),
        p122_tail_normalized_c2_upper=tail_c2,
        p122_tail_normalized_c3_upper=tail_c3,
        p122_tail_normalized_c4_upper=tail_c4,
        schur_normalized_c2_correction_upper=schur_c2,
        schur_normalized_c3_correction_upper=schur_c3,
        schur_normalized_c4_correction_upper=(
            schur.normalized_c4_correction_upper
        ),
        p122_tail_fixed_mass_c2_upper=fixed_mass_c2_tail,
        fixed_mass_total_normalized_c3_upper=fixed_mass_c3_total,
        fixed_mass_total_normalized_c4_upper=fixed_mass_c4_total,
        normalized_c2_target=target_c2,
        normalized_c3_target=cover.normalized_c3_target,
        normalized_c4_target=cover.normalized_c4_target,
        fixed_mass_c2_tail_margin_factor=target_c2 / fixed_mass_c2_tail,
        fixed_mass_total_c3_margin_factor=(
            cover.normalized_c3_target / fixed_mass_c3_total
        ),
        fixed_mass_total_c4_margin_factor=(
            cover.normalized_c4_target / fixed_mass_c4_total
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        p12_plus_c34_cover_enclosed=(
            cover.full_p2468_ball_p12_plus_c34_enclosed
        ),
        source_cross_support_exhausted=(
            source_cross_closed and source_support_exhausted
        ),
        normalized_block_operator_envelope_enclosed=operator_envelope.closed,
        structured_p122_tail_enclosed=tail.closed,
        infinite_chain_length_sum_certified=(
            tail.infinite_length_sum_certified
        ),
        scalar_length_moment_majorant_enclosed=moments.closed,
        base_multiplier_shift_bracket_enclosed=base_shift.closed,
        fixed_mass_schur_correction_enclosed=schur.closed,
        p122_tail_fixed_mass_c2_enclosed=c2_tail_closed,
        p12_plus_fixed_mass_c3_enclosed=c3_closed,
        p12_plus_fixed_mass_c4_enclosed=c4_closed,
        p12_plus_fixed_mass_tail_enclosed=enclosed,
        p12_plus_full_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_p12_plus_fixed_mass_tail_closed"
            if enclosed
            else "chapter6_p12_plus_fixed_mass_tail_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCP12PlusFixedMassTailRow:
    target_c2 = 3290.0
    target_c3 = 6959.0
    target_c4 = 24039.0
    c2_tail = 0.5
    c3_total = 1600.0
    c4_total = 22300.0
    return Chapter6WLCP12PlusFixedMassTailRow(
        precision_bits=CHAPTER6_P12_PLUS_TAIL_PRECISION_BITS,
        minimum_high_degree=CHAPTER6_P12_PLUS_TAIL_MINIMUM_HIGH_DEGREE,
        finite_angular_maximum_degree=(
            CHAPTER6_P12_PLUS_TAIL_FINITE_ANGULAR_MAXIMUM_DEGREE
        ),
        exterior_angular_minimum_degree=(
            CHAPTER6_P12_PLUS_TAIL_EXTERIOR_ANGULAR_MINIMUM_DEGREE
        ),
        source_leaf_count=478,
        enclosed_leaf_count=478,
        high_generator_square_sum_upper=0.335,
        minimum_spectral_gap_lower=0.17,
        minimum_fixed_mass_spectral_gap_lower=0.16,
        minimum_mass_susceptibility_lower=1.0,
        multiplier_coefficient_absolute_uppers=(0.3, 5.0, 60.0, 1200.0),
        maximum_finite_normalized_c3_upper=1300.0,
        maximum_finite_normalized_c4_upper=3000.0,
        p122_tail_normalized_c2_upper=0.3,
        p122_tail_normalized_c3_upper=100.0,
        p122_tail_normalized_c4_upper=9000.0,
        schur_normalized_c2_correction_upper=0.2,
        schur_normalized_c3_correction_upper=200.0,
        schur_normalized_c4_correction_upper=10300.0,
        p122_tail_fixed_mass_c2_upper=c2_tail,
        fixed_mass_total_normalized_c3_upper=c3_total,
        fixed_mass_total_normalized_c4_upper=c4_total,
        normalized_c2_target=target_c2,
        normalized_c3_target=target_c3,
        normalized_c4_target=target_c4,
        fixed_mass_c2_tail_margin_factor=target_c2 / c2_tail,
        fixed_mass_total_c3_margin_factor=target_c3 / c3_total,
        fixed_mass_total_c4_margin_factor=target_c4 / c4_total,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p12_plus_c34_cover_enclosed=True,
        source_cross_support_exhausted=True,
        normalized_block_operator_envelope_enclosed=True,
        structured_p122_tail_enclosed=True,
        infinite_chain_length_sum_certified=True,
        scalar_length_moment_majorant_enclosed=True,
        base_multiplier_shift_bracket_enclosed=True,
        fixed_mass_schur_correction_enclosed=True,
        p122_tail_fixed_mass_c2_enclosed=True,
        p12_plus_fixed_mass_c3_enclosed=True,
        p12_plus_fixed_mass_c4_enclosed=True,
        p12_plus_fixed_mass_tail_enclosed=True,
        p12_plus_full_c2_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter6_p12_plus_fixed_mass_tail_closed",
    )


def _failed_gate(
    row: Chapter6WLCP12PlusFixedMassTailRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_P12_PLUS_TAIL_PRECISION_BITS
        and row.minimum_high_degree == 12
        and row.finite_angular_maximum_degree == 120
        and row.exterior_angular_minimum_degree == 122
        and row.source_leaf_count == row.enclosed_leaf_count == 478
        and len(row.multiplier_coefficient_absolute_uppers) == 4
    ):
        return "configuration"
    diagnostics = (
        row.high_generator_square_sum_upper,
        row.minimum_spectral_gap_lower,
        row.minimum_fixed_mass_spectral_gap_lower,
        row.minimum_mass_susceptibility_lower,
        *row.multiplier_coefficient_absolute_uppers,
        row.maximum_finite_normalized_c3_upper,
        row.maximum_finite_normalized_c4_upper,
        row.p122_tail_normalized_c2_upper,
        row.p122_tail_normalized_c3_upper,
        row.p122_tail_normalized_c4_upper,
        row.schur_normalized_c2_correction_upper,
        row.schur_normalized_c3_correction_upper,
        row.schur_normalized_c4_correction_upper,
        row.p122_tail_fixed_mass_c2_upper,
        row.fixed_mass_total_normalized_c3_upper,
        row.fixed_mass_total_normalized_c4_upper,
        row.normalized_c2_target,
        row.normalized_c3_target,
        row.normalized_c4_target,
        row.fixed_mass_c2_tail_margin_factor,
        row.fixed_mass_total_c3_margin_factor,
        row.fixed_mass_total_c4_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.high_generator_square_sum_upper > 0.0
        and row.minimum_spectral_gap_lower > 0.0
        and row.minimum_fixed_mass_spectral_gap_lower > 0.0
        and row.minimum_mass_susceptibility_lower > 0.0
        and row.p122_tail_fixed_mass_c2_upper < row.normalized_c2_target
        and row.fixed_mass_total_normalized_c3_upper
        < row.normalized_c3_target
        and row.fixed_mass_total_normalized_c4_upper
        < row.normalized_c4_target
        and row.fixed_mass_c2_tail_margin_factor > 1.0
        and row.fixed_mass_total_c3_margin_factor > 1.0
        and row.fixed_mass_total_c4_margin_factor > 1.0
        and row.p12_plus_c34_cover_enclosed
        and row.source_cross_support_exhausted
        and row.normalized_block_operator_envelope_enclosed
        and row.structured_p122_tail_enclosed
        and row.infinite_chain_length_sum_certified
        and row.scalar_length_moment_majorant_enclosed
        and row.base_multiplier_shift_bracket_enclosed
        and row.fixed_mass_schur_correction_enclosed
        and row.p122_tail_fixed_mass_c2_enclosed
        and row.p12_plus_fixed_mass_c3_enclosed
        and row.p12_plus_fixed_mass_c4_enclosed
        and row.p12_plus_fixed_mass_tail_enclosed
        and row.status == "chapter6_p12_plus_fixed_mass_tail_closed"
    ):
        return "tail_budget"
    if not (
        not row.p12_plus_full_c2_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP12PlusFixedMassTailRow] | None = None,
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
    print(f"minimum_high_degree={row.minimum_high_degree}")
    print(
        "finite_angular_maximum_degree="
        f"{row.finite_angular_maximum_degree}"
    )
    print(
        "exterior_angular_minimum_degree="
        f"{row.exterior_angular_minimum_degree}"
    )
    print(
        "infinite_chain_length_sum_certified="
        f"{int(row.infinite_chain_length_sum_certified)}"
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
        "fixed_mass_total_normalized_c4_upper="
        f"{row.fixed_mass_total_normalized_c4_upper:.15g}"
    )
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(
        "fixed_mass_total_c4_margin_factor="
        f"{row.fixed_mass_total_c4_margin_factor:.15g}"
    )
    print(
        "p12_plus_fixed_mass_tail_enclosed="
        f"{int(row.p12_plus_fixed_mass_tail_enclosed)}"
    )
    print(f"p12_plus_full_c2_enclosed={int(row.p12_plus_full_c2_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P12+ fixed-mass length tail enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
