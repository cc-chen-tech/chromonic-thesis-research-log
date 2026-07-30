#!/usr/bin/env python3
"""Bound the P122+ C4 tail along the projected Chapter 6 multiplier path."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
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
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_marked_tail_aggregate_mass_jet,
)


CHAPTER6_C4_P122_PROJECTED_MAXIMUM_DEGREE = 60
CHAPTER6_C4_P122_BUFFER_MAXIMUM_DEGREE = 120
CHAPTER6_C4_P122_EXTERIOR_MINIMUM_DEGREE = 122
CHAPTER6_C4_P122_MINIMUM_HIGH_DEGREE = 16
CHAPTER6_C4_P122_HIGH_MULTIPLICITY = 4
CHAPTER6_C4_P122_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC4P122TailRow:
    precision_bits: int
    projected_maximum_degree: int
    buffer_maximum_degree: int
    exterior_minimum_degree: int
    high_multiplicity: int
    high_degrees: tuple[int, ...]
    multiplier_coefficient_absolute_uppers: tuple[float, ...]
    normalized_block_operator_upper: float
    aggregate_coefficient_uppers: tuple[float, ...]
    mass_coefficient_uppers: tuple[float, ...]
    projected_normalized_c4_upper: float
    p122_tail_normalized_c4_upper: float
    normalized_c4_target: float
    p122_tail_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    finite_high_hull_enclosed: bool
    projected_fixed_mass_c4_path_enclosed: bool
    normalized_block_operator_envelope_enclosed: bool
    p122_tail_paths_enclosed: bool
    infinite_length_sum_certified: bool
    projected_multiplier_path_tail_enclosed: bool
    matched_l120_fixed_mass_c4_enclosed: bool
    full_fixed_mass_multiplier_matched: bool
    full_p2468_ball_enclosed: bool
    full_p16_plus_multihigh_sector_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _arb_abs_upper(value: object) -> float:
    return math.nextafter(float(abs(value).upper()), math.inf)


def _evaluate_full_row() -> Chapter6WLCAllDegreeC4P122TailRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    high_degrees = tuple(
        range(
            CHAPTER6_C4_P122_MINIMUM_HIGH_DEGREE,
            2 * CHAPTER6_C4_P122_PROJECTED_MAXIMUM_DEGREE + 1,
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
        basis_maximum_degree=CHAPTER6_C4_P122_PROJECTED_MAXIMUM_DEGREE,
        precision_bits=CHAPTER6_C4_P122_PRECISION_BITS,
    )
    quadruple_sum = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        finite_hull,
        multiplicity=CHAPTER6_C4_P122_HIGH_MULTIPLICITY,
    )
    projected_path = evaluate_chapter6_arb_fixed_mass_matrix_direction_jet(
        generator=context.generator,
        direction_matrix_ball=quadruple_sum.signed_sum_direction_ball,
        lambda_effective=context.source_lambda,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        spectral_gap_lower=context.reference_spectral_gap,
        length_cutoff=200,
        precision_bits=CHAPTER6_C4_P122_PRECISION_BITS,
        exact_infinite_length=True,
    )
    multiplier_uppers = tuple(
        _arb_abs_upper(coefficient)
        for coefficient in projected_path.multiplier_coefficient_balls[1:5]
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
            high_multiplicity=CHAPTER6_C4_P122_HIGH_MULTIPLICITY,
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
        precision_bits=CHAPTER6_C4_P122_PRECISION_BITS,
    )
    density_lower = math.nextafter(
        float(context.target_molecular_density),
        0.0,
    )
    projected_normalized_c4 = math.nextafter(
        _outward_float_upper(
            abs(projected_path.normalized_fourth_derivative_ball)
        )
        / math.factorial(4),
        math.inf,
    )
    tail_normalized_c4 = math.nextafter(
        math.factorial(4)
        * tail.aggregate_coefficient_upper_bounds[4]
        / density_lower,
        math.inf,
    )
    normalized_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=CHAPTER6_C4_P122_HIGH_MULTIPLICITY,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    tail_enclosed = bool(
        finite_hull.closed
        and quadruple_sum.closed
        and projected_path.closed
        and source_cross_closed
        and source_support_exhausted
        and operator_envelope.closed
        and tail.closed
        and tail_normalized_c4 < normalized_target
    )
    return Chapter6WLCAllDegreeC4P122TailRow(
        precision_bits=CHAPTER6_C4_P122_PRECISION_BITS,
        projected_maximum_degree=CHAPTER6_C4_P122_PROJECTED_MAXIMUM_DEGREE,
        buffer_maximum_degree=CHAPTER6_C4_P122_BUFFER_MAXIMUM_DEGREE,
        exterior_minimum_degree=CHAPTER6_C4_P122_EXTERIOR_MINIMUM_DEGREE,
        high_multiplicity=CHAPTER6_C4_P122_HIGH_MULTIPLICITY,
        high_degrees=high_degrees,
        multiplier_coefficient_absolute_uppers=multiplier_uppers,
        normalized_block_operator_upper=(
            operator_envelope.signed_sum_operator_norm_upper
        ),
        aggregate_coefficient_uppers=(
            tail.aggregate_coefficient_upper_bounds
        ),
        mass_coefficient_uppers=tail.mass_coefficient_upper_bounds,
        projected_normalized_c4_upper=projected_normalized_c4,
        p122_tail_normalized_c4_upper=tail_normalized_c4,
        normalized_c4_target=normalized_target,
        p122_tail_margin_factor=normalized_target / tail_normalized_c4,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        finite_high_hull_enclosed=finite_hull.closed,
        projected_fixed_mass_c4_path_enclosed=projected_path.closed,
        normalized_block_operator_envelope_enclosed=operator_envelope.closed,
        p122_tail_paths_enclosed=tail.closed,
        infinite_length_sum_certified=tail.infinite_length_sum_certified,
        projected_multiplier_path_tail_enclosed=tail_enclosed,
        matched_l120_fixed_mass_c4_enclosed=False,
        full_fixed_mass_multiplier_matched=False,
        full_p2468_ball_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="projected_multiplier_path_tail_closed",
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC4P122TailRow:
    tail_upper = 3082.8427574977472
    target = 43782.209596007604
    return Chapter6WLCAllDegreeC4P122TailRow(
        precision_bits=CHAPTER6_C4_P122_PRECISION_BITS,
        projected_maximum_degree=CHAPTER6_C4_P122_PROJECTED_MAXIMUM_DEGREE,
        buffer_maximum_degree=CHAPTER6_C4_P122_BUFFER_MAXIMUM_DEGREE,
        exterior_minimum_degree=CHAPTER6_C4_P122_EXTERIOR_MINIMUM_DEGREE,
        high_multiplicity=CHAPTER6_C4_P122_HIGH_MULTIPLICITY,
        high_degrees=tuple(range(16, 121, 2)),
        multiplier_coefficient_absolute_uppers=(
            0.0030091539847489916,
            0.519483406096697,
            0.23771948949433866,
            6.564106702804566,
        ),
        normalized_block_operator_upper=4.0,
        aggregate_coefficient_uppers=(
            3.486292620917013e-7,
            0.0006908714767073439,
            0.35501457603246195,
            12.83990385630479,
            352.7265787488441,
        ),
        mass_coefficient_uppers=(
            3.177168477721832e-6,
            0.006351418995362233,
            3.3481363858541404,
            177.78626434065703,
            6464.328818631524,
        ),
        projected_normalized_c4_upper=17.5,
        p122_tail_normalized_c4_upper=tail_upper,
        normalized_c4_target=target,
        p122_tail_margin_factor=target / tail_upper,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        finite_high_hull_enclosed=True,
        projected_fixed_mass_c4_path_enclosed=True,
        normalized_block_operator_envelope_enclosed=True,
        p122_tail_paths_enclosed=True,
        infinite_length_sum_certified=True,
        projected_multiplier_path_tail_enclosed=True,
        matched_l120_fixed_mass_c4_enclosed=False,
        full_fixed_mass_multiplier_matched=False,
        full_p2468_ball_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="projected_multiplier_path_tail_closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC4P122TailRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_C4_P122_PRECISION_BITS
        and row.projected_maximum_degree == 60
        and row.buffer_maximum_degree == 120
        and row.exterior_minimum_degree == 122
        and row.high_multiplicity == 4
        and row.high_degrees == tuple(range(16, 121, 2))
        and row.normalized_block_operator_upper == 4.0
        and len(row.multiplier_coefficient_absolute_uppers) == 4
        and len(row.aggregate_coefficient_uppers) == 5
        and len(row.mass_coefficient_uppers) == 5
    ):
        return "configuration"
    diagnostics = (
        *row.multiplier_coefficient_absolute_uppers,
        *row.aggregate_coefficient_uppers,
        *row.mass_coefficient_uppers,
        row.projected_normalized_c4_upper,
        row.p122_tail_normalized_c4_upper,
        row.normalized_c4_target,
        row.p122_tail_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.p122_tail_normalized_c4_upper < row.normalized_c4_target
        and row.p122_tail_margin_factor > 1.0
        and row.finite_high_hull_enclosed
        and row.projected_fixed_mass_c4_path_enclosed
        and row.normalized_block_operator_envelope_enclosed
        and row.p122_tail_paths_enclosed
        and row.infinite_length_sum_certified
        and row.projected_multiplier_path_tail_enclosed
        and row.status == "projected_multiplier_path_tail_closed"
    ):
        return "tail_budget"
    if not (
        not row.matched_l120_fixed_mass_c4_enclosed
        and not row.full_fixed_mass_multiplier_matched
        and not row.full_p2468_ball_enclosed
        and not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCAllDegreeC4P122TailRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(
        "multiplier_coefficient_absolute_uppers="
        f"{row.multiplier_coefficient_absolute_uppers}"
    )
    print(
        "aggregate_coefficient_uppers="
        f"{row.aggregate_coefficient_uppers}"
    )
    print(f"mass_coefficient_uppers={row.mass_coefficient_uppers}")
    print(
        "p122_tail_normalized_c4_upper="
        f"{row.p122_tail_normalized_c4_upper:.15g}"
    )
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(f"p122_tail_margin_factor={row.p122_tail_margin_factor:.15g}")
    print(
        "projected_multiplier_path_tail_enclosed="
        f"{int(row.projected_multiplier_path_tail_enclosed)}"
    )
    print(
        "full_fixed_mass_multiplier_matched="
        f"{int(row.full_fixed_mass_multiplier_matched)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(
        "full_p16_plus_multihigh_sector_enclosed="
        f"{int(row.full_p16_plus_multihigh_sector_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P122+ tail closed along projected multiplier path")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
