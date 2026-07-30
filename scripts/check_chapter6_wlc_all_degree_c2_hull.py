#!/usr/bin/env python3
"""Test one finite all-high-degree C2 hull on a P2468 cell."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_two_high_cell,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_ALL_DEGREE_C2_MINIMUM_HIGH_DEGREE = 16
CHAPTER6_ALL_DEGREE_C2_LENGTH_PREFIX = 200
CHAPTER6_ALL_DEGREE_C2_PRECISION_BITS = 128
CHAPTER6_ALL_DEGREE_C2_CELL_BOUNDS = (
    (-0.012319963762320953, -0.010779968292030834),
    (-0.006159981881160476, -0.003079990940580238),
    (-0.006159981881160476, 0.0),
    (0.0, 0.006159981881160476),
)


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC2HullRow:
    precision_bits: int
    high_degrees: tuple[int, ...]
    minimum_high_degree: int
    maximum_explicit_degree: int
    gaunt_selection_limit: int
    angular_dimension: int
    direction_count: int
    spectral_gap_lower: float
    generator_displacement_upper: float
    maximum_hull_entry_radius: float
    fixed_slot_low_pair_frobenius_upper: float
    normalized_c2_upper: float
    normalized_c2_target: float
    normalized_target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    gaunt_selection_tail_zero: bool
    every_normalized_direction_enclosed: bool
    normalized_direction_hull_enclosed: bool
    p2468_base_cell_enclosed: bool
    correlated_common_paths_enclosed: bool
    two_high_quadratic_tensor_enclosed: bool
    finite_all_degree_c2_cell_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCAllDegreeC2HullRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=CHAPTER6_ALL_DEGREE_C2_CELL_BOUNDS,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=CHAPTER6_ALL_DEGREE_C2_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER6_ALL_DEGREE_C2_PRECISION_BITS,
        common_derivative_order=2,
    )

    maximum_degree = int(root.result.state.basis.maximum_degree)
    high_degrees = tuple(
        range(
            CHAPTER6_ALL_DEGREE_C2_MINIMUM_HIGH_DEGREE,
            2 * maximum_degree + 1,
            2,
        )
    )
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        high_degrees,
    )
    hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=high_gaunts,
        high_degrees=high_degrees,
        basis_maximum_degree=maximum_degree,
        precision_bits=CHAPTER6_ALL_DEGREE_C2_PRECISION_BITS,
    )
    _, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = CHAPTER6_ALL_DEGREE_C2_PRECISION_BITS
        tensor = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
            cell,
            first_high_direction_ball=hull.normalized_direction_ball,
            second_high_direction_ball=hull.normalized_direction_ball,
        )
    finally:
        ctx.prec = previous

    target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    normalized = math.nextafter(
        tensor.fixed_slot_low_pair_frobenius_upper,
        math.inf,
    )
    enclosed = bool(
        hull.closed
        and cell.closed
        and cell.correlated_common_paths_enclosed
        and tensor.closed
        and normalized < target
    )
    return Chapter6WLCAllDegreeC2HullRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C2_PRECISION_BITS,
        high_degrees=high_degrees,
        minimum_high_degree=hull.minimum_high_degree,
        maximum_explicit_degree=hull.maximum_explicit_degree,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        angular_dimension=hull.angular_dimension,
        direction_count=tensor.direction_count,
        spectral_gap_lower=cell.spectral_gap_lower,
        generator_displacement_upper=cell.generator_displacement_upper_bound,
        maximum_hull_entry_radius=hull.maximum_entry_radius,
        fixed_slot_low_pair_frobenius_upper=(
            tensor.fixed_slot_low_pair_frobenius_upper
        ),
        normalized_c2_upper=normalized,
        normalized_c2_target=target,
        normalized_target_margin_factor=target / normalized,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        gaunt_selection_tail_zero=hull.gaunt_selection_tail_zero,
        every_normalized_direction_enclosed=(
            hull.every_normalized_direction_enclosed
        ),
        normalized_direction_hull_enclosed=(
            hull.normalized_direction_hull_enclosed
        ),
        p2468_base_cell_enclosed=cell.closed,
        correlated_common_paths_enclosed=(
            cell.correlated_common_paths_enclosed
        ),
        two_high_quadratic_tensor_enclosed=tensor.closed,
        finite_all_degree_c2_cell_enclosed=enclosed,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC2HullRow:
    degrees = tuple(range(16, 121, 2))
    return Chapter6WLCAllDegreeC2HullRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C2_PRECISION_BITS,
        high_degrees=degrees,
        minimum_high_degree=degrees[0],
        maximum_explicit_degree=degrees[-1],
        gaunt_selection_limit=120,
        angular_dimension=31,
        direction_count=10,
        spectral_gap_lower=0.178,
        generator_displacement_upper=0.037,
        maximum_hull_entry_radius=0.12,
        fixed_slot_low_pair_frobenius_upper=1.0,
        normalized_c2_upper=1.0,
        normalized_c2_target=4440.119656846766,
        normalized_target_margin_factor=4440.119656846766,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        gaunt_selection_tail_zero=True,
        every_normalized_direction_enclosed=True,
        normalized_direction_hull_enclosed=True,
        p2468_base_cell_enclosed=True,
        correlated_common_paths_enclosed=True,
        two_high_quadratic_tensor_enclosed=True,
        finite_all_degree_c2_cell_enclosed=True,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC2HullRow,
    *,
    expected_full: bool,
) -> str | None:
    expected_degrees = tuple(
        range(
            CHAPTER6_ALL_DEGREE_C2_MINIMUM_HIGH_DEGREE,
            row.gaunt_selection_limit + 1,
            2,
        )
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_ALL_DEGREE_C2_PRECISION_BITS
        and row.high_degrees == expected_degrees
        and row.minimum_high_degree
        == CHAPTER6_ALL_DEGREE_C2_MINIMUM_HIGH_DEGREE
        and row.maximum_explicit_degree == row.gaunt_selection_limit
        and row.gaunt_selection_limit == 120
        and row.angular_dimension == 31
        and row.gaunt_selection_tail_zero
        and row.every_normalized_direction_enclosed
        and row.normalized_direction_hull_enclosed
    ):
        return "hull"
    finite = (
        row.spectral_gap_lower,
        row.generator_displacement_upper,
        row.maximum_hull_entry_radius,
        row.fixed_slot_low_pair_frobenius_upper,
        row.normalized_c2_upper,
        row.normalized_c2_target,
        row.normalized_target_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        row.direction_count == 10
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
        and row.spectral_gap_lower > 0.0
        and row.normalized_c2_target > 0.0
        and row.p2468_base_cell_enclosed
        and row.correlated_common_paths_enclosed
        and row.two_high_quadratic_tensor_enclosed
        and row.finite_all_degree_c2_cell_enclosed
        and row.normalized_c2_upper < row.normalized_c2_target
        and row.normalized_target_margin_factor > 1.0
        and row.status == "closed"
    ):
        return "c2_budget"
    if not (
        not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCAllDegreeC2HullRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degrees={row.high_degrees}")
    print(f"gaunt_selection_limit={row.gaunt_selection_limit}")
    print(f"maximum_hull_entry_radius={row.maximum_hull_entry_radius:.15g}")
    print(f"normalized_c2_upper={row.normalized_c2_upper:.15g}")
    print(f"normalized_c2_target={row.normalized_c2_target:.15g}")
    print(
        "normalized_target_margin_factor="
        f"{row.normalized_target_margin_factor:.15g}"
    )
    print(
        "finite_all_degree_c2_cell_enclosed="
        f"{int(row.finite_all_degree_c2_cell_enclosed)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite all-degree C2 hull cell enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
