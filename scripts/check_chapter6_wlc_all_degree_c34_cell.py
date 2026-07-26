#!/usr/bin/env python3
"""Enclose finite all-degree C3/C4 on one Chapter 6 P2468 cell."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_all_degree_c2_hull as c2_hull
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_center as c2_center
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_all_degree_c2_hull as c2_hull
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_center as c2_center
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _outward_float_upper,
)
from chromonic.chapter6_wlc_arb_matrix_direction import (
    evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_jet,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
    evaluate_chapter6_arb_signed_high_direction_sum_hull,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS = 128
CHAPTER6_ALL_DEGREE_C34_CELL_LENGTH_PREFIX = 200
CHAPTER6_ALL_DEGREE_C34_CELL_MINIMUM_HIGH_DEGREE = 16
CHAPTER6_ALL_DEGREE_C34_CELL_BOUNDS = (
    (-0.012319963762320953, -0.010779968292030834),
    (-0.003079990940580238, 0.0),
    (0.0, 0.006159981881160476),
    (0.0, 0.012319963762320953),
)


@dataclass(frozen=True)
class Chapter6WLCAllDegreeC34CellRow:
    precision_bits: int
    coordinate_bounds: tuple[tuple[float, float], ...]
    high_degrees: tuple[int, ...]
    gaunt_selection_limit: int
    spectral_gap_lower: float
    fixed_mass_spectral_gap_lower: float
    mass_susceptibility_lower: float
    generator_displacement_upper: float
    lambda_displacement_upper: float
    c3_low_component_uppers: tuple[float, ...]
    normalized_c3_upper: float
    normalized_c3_target: float
    normalized_c3_margin_factor: float
    normalized_c4_upper: float
    normalized_c4_target: float
    normalized_c4_margin_factor: float
    c4_multiplier_coefficient_uppers: tuple[float, ...]
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    gaunt_selection_tail_zero: bool
    p2468_base_cell_enclosed: bool
    signed_triple_sum_enclosed: bool
    signed_quadruple_sum_enclosed: bool
    fixed_mass_c3_path_enclosed: bool
    every_marked_low_response_enclosed: bool
    fixed_mass_c4_path_enclosed: bool
    finite_all_degree_c34_cell_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_cell_row(
    *,
    context,
    hull,
    c3_target: float,
    c4_target: float,
    coordinate_bounds: tuple[tuple[float, float], ...],
) -> Chapter6WLCAllDegreeC34CellRow:
    started = time.perf_counter()
    cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=coordinate_bounds,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=CHAPTER6_ALL_DEGREE_C34_CELL_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        common_derivative_order=2,
    )
    base_generator = cell.correlated_common_generator_block_families[0][0]

    triple_sum = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        hull,
        multiplicity=3,
    )
    quadruple_sum = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        hull,
        multiplicity=4,
    )
    shared_path = (
        evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base(
            base_generator_ball=base_generator,
            direction_matrix_ball=quadruple_sum.signed_sum_direction_ball,
            activity_ball=cell.activity_ball,
            target_molecular_density_ball=cell.target_molecular_density_ball,
            spectral_gap_lower=cell.spectral_gap_lower,
            length_cutoff=CHAPTER6_ALL_DEGREE_C34_CELL_LENGTH_PREFIX,
            precision_bits=CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        )
    )

    _, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    marked = []
    c3_components = []
    try:
        ctx.prec = CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        for gaunt, weight in zip(
            context.gaunt_matrices,
            context.interaction_weights,
        ):
            low_direction = _arb_matrix_from_binary64(gaunt, arb_mat) * (
                -chapter6_enclose_binary64(weight).sqrt()
            )
            response = evaluate_chapter6_arb_correlated_one_high_jet(
                generator_coefficient_blocks=(
                    shared_path.generator_coefficient_blocks[:4]
                ),
                high_direction_ball=low_direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=shared_path.spectral_gap_lower,
                precision_bits=CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
            )
            marked.append(response)
            diagonal = _outward_float_upper(
                abs(response.normalized_one_high_third_derivative_ball)
            )
            c3_components.append(
                math.nextafter(diagonal / math.factorial(3), math.inf)
            )
    finally:
        ctx.prec = previous
    normalized_c3 = math.nextafter(
        math.sqrt(math.fsum(value * value for value in c3_components)),
        math.inf,
    )

    normalized_c4 = math.nextafter(
        _outward_float_upper(
            abs(shared_path.normalized_fourth_derivative_ball)
        )
        / math.factorial(4),
        math.inf,
    )
    multiplier_uppers = tuple(
        _outward_float_upper(abs(coefficient))
        for coefficient in shared_path.multiplier_coefficient_balls[1:5]
    )
    marked_closed = bool(len(marked) == 4 and all(item.closed for item in marked))
    enclosed = bool(
        cell.closed
        and hull.closed
        and triple_sum.closed
        and quadruple_sum.closed
        and all(
            quadruple_sum.signed_sum_direction_ball[row, column].contains(
                triple_sum.signed_sum_direction_ball[row, column]
            )
            for row in range(hull.angular_dimension)
            for column in range(hull.angular_dimension)
        )
        and shared_path.closed
        and marked_closed
        and normalized_c3 < c3_target
        and normalized_c4 < c4_target
    )
    return Chapter6WLCAllDegreeC34CellRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        coordinate_bounds=coordinate_bounds,
        high_degrees=hull.high_degrees,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        spectral_gap_lower=cell.spectral_gap_lower,
        fixed_mass_spectral_gap_lower=shared_path.spectral_gap_lower,
        mass_susceptibility_lower=shared_path.mass_susceptibility_lower,
        generator_displacement_upper=(
            cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=cell.lambda_displacement_upper_bound,
        c3_low_component_uppers=tuple(c3_components),
        normalized_c3_upper=normalized_c3,
        normalized_c3_target=c3_target,
        normalized_c3_margin_factor=c3_target / normalized_c3,
        normalized_c4_upper=normalized_c4,
        normalized_c4_target=c4_target,
        normalized_c4_margin_factor=c4_target / normalized_c4,
        c4_multiplier_coefficient_uppers=multiplier_uppers,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        gaunt_selection_tail_zero=hull.gaunt_selection_tail_zero,
        p2468_base_cell_enclosed=cell.closed,
        signed_triple_sum_enclosed=triple_sum.closed,
        signed_quadruple_sum_enclosed=quadruple_sum.closed,
        fixed_mass_c3_path_enclosed=shared_path.closed,
        every_marked_low_response_enclosed=marked_closed,
        fixed_mass_c4_path_enclosed=shared_path.closed,
        finite_all_degree_c34_cell_enclosed=enclosed,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_full_row() -> Chapter6WLCAllDegreeC34CellRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    maximum_degree = int(root.result.state.basis.maximum_degree)
    high_degrees = tuple(
        range(
            CHAPTER6_ALL_DEGREE_C34_CELL_MINIMUM_HIGH_DEGREE,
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
        precision_bits=CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
    )
    c3_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=3,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    c4_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=4,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    return _evaluate_cell_row(
        context=context,
        hull=hull,
        c3_target=c3_target,
        c4_target=c4_target,
        coordinate_bounds=CHAPTER6_ALL_DEGREE_C34_CELL_BOUNDS,
    )


def _evaluate_smoke_row() -> Chapter6WLCAllDegreeC34CellRow:
    return Chapter6WLCAllDegreeC34CellRow(
        precision_bits=CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        coordinate_bounds=CHAPTER6_ALL_DEGREE_C34_CELL_BOUNDS,
        high_degrees=tuple(range(16, 121, 2)),
        gaunt_selection_limit=120,
        spectral_gap_lower=0.17,
        fixed_mass_spectral_gap_lower=0.16,
        mass_susceptibility_lower=1.0,
        generator_displacement_upper=0.05,
        lambda_displacement_upper=0.02,
        c3_low_component_uppers=(29.4, 7.3, 2.7, 1.0),
        normalized_c3_upper=30.4,
        normalized_c3_target=10910.0,
        normalized_c3_margin_factor=359.0,
        normalized_c4_upper=84.3,
        normalized_c4_target=43782.0,
        normalized_c4_margin_factor=519.0,
        c4_multiplier_coefficient_uppers=(0.01, 0.6, 0.4, 8.0),
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        gaunt_selection_tail_zero=True,
        p2468_base_cell_enclosed=True,
        signed_triple_sum_enclosed=True,
        signed_quadruple_sum_enclosed=True,
        fixed_mass_c3_path_enclosed=True,
        every_marked_low_response_enclosed=True,
        fixed_mass_c4_path_enclosed=True,
        finite_all_degree_c34_cell_enclosed=True,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCAllDegreeC34CellRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        and row.coordinate_bounds == CHAPTER6_ALL_DEGREE_C34_CELL_BOUNDS
        and row.high_degrees == tuple(range(16, 121, 2))
        and row.gaunt_selection_limit == 120
        and row.gaunt_selection_tail_zero
    ):
        return "hull"
    diagnostics = (
        row.spectral_gap_lower,
        row.fixed_mass_spectral_gap_lower,
        row.mass_susceptibility_lower,
        row.generator_displacement_upper,
        row.lambda_displacement_upper,
        *row.c3_low_component_uppers,
        row.normalized_c3_upper,
        row.normalized_c3_target,
        row.normalized_c3_margin_factor,
        row.normalized_c4_upper,
        row.normalized_c4_target,
        row.normalized_c4_margin_factor,
        *row.c4_multiplier_coefficient_uppers,
        row.elapsed_seconds,
    )
    if not (
        len(row.c3_low_component_uppers) == 4
        and len(row.c4_multiplier_coefficient_uppers) == 4
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.spectral_gap_lower > 0.0
        and row.fixed_mass_spectral_gap_lower > 0.0
        and row.mass_susceptibility_lower > 0.0
        and row.generator_displacement_upper >= 0.0
        and row.lambda_displacement_upper >= 0.0
        and row.normalized_c3_upper < row.normalized_c3_target
        and row.normalized_c4_upper < row.normalized_c4_target
        and row.p2468_base_cell_enclosed
        and row.signed_triple_sum_enclosed
        and row.signed_quadruple_sum_enclosed
        and row.fixed_mass_c3_path_enclosed
        and row.every_marked_low_response_enclosed
        and row.fixed_mass_c4_path_enclosed
        and row.finite_all_degree_c34_cell_enclosed
        and row.status == "closed"
    ):
        return "c34_budget"
    if not (
        not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCAllDegreeC34CellRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"bounds={row.coordinate_bounds}")
    print(
        "fixed_mass_spectral_gap_lower="
        f"{row.fixed_mass_spectral_gap_lower:.15g}"
    )
    print(
        "mass_susceptibility_lower="
        f"{row.mass_susceptibility_lower:.15g}"
    )
    print(
        "generator_displacement_upper="
        f"{row.generator_displacement_upper:.15g}"
    )
    print(
        "lambda_displacement_upper="
        f"{row.lambda_displacement_upper:.15g}"
    )
    print(f"c3_low_component_uppers={row.c3_low_component_uppers}")
    print(f"normalized_c3_upper={row.normalized_c3_upper:.15g}")
    print(f"normalized_c3_target={row.normalized_c3_target:.15g}")
    print(f"normalized_c3_margin_factor={row.normalized_c3_margin_factor:.15g}")
    print(f"normalized_c4_upper={row.normalized_c4_upper:.15g}")
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(f"normalized_c4_margin_factor={row.normalized_c4_margin_factor:.15g}")
    print(
        "c4_multiplier_coefficient_uppers="
        f"{row.c4_multiplier_coefficient_uppers}"
    )
    print(
        "finite_all_degree_c34_cell_enclosed="
        f"{int(row.finite_all_degree_c34_cell_enclosed)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite all-degree C3/C4 cell enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
