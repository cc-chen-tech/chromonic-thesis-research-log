#!/usr/bin/env python3
"""Enclose P16/P18 C2 on one source-adjacent P2468 base cell."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

import numpy as np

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

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _lower_triangle_symmetric_projection,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_two_high_cell,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_C2_BOX_HIGH_DEGREES = (16, 18)


@dataclass(frozen=True)
class Chapter6WLCP16P18C2BoxRow:
    precision_bits: int
    high_degrees: tuple[int, int]
    direction_count: int
    root_max_abs_residual: float
    spectral_gap_lower: float
    generator_displacement_upper: float
    lambda_displacement_upper: float
    fixed_slot_low_pair_frobenius_upper: float
    p16_generator_square_upper: float
    p18_generator_square_upper: float
    normalized_c2_upper: float
    normalized_c2_target: float
    normalized_target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_base_cell_enclosed: bool
    correlated_common_paths_enclosed: bool
    high_direction_inputs_enclosed: bool
    two_high_quadratic_tensor_enclosed: bool
    source_adjacent_c2_box_enclosed: bool
    full_p2468_ball_enclosed: bool
    uniform_all_degree_c2_enclosed: bool
    full_p16_plus_multihigh_sector_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCP16P18C2BoxRow:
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
        coordinate_bounds=box_checker._box_bounds(
            context.physical_energy_radius
        ),
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=200,
        exact_infinite_length=False,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    state = root.result.state
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        state.basis,
        CHAPTER6_C2_BOX_HIGH_DEGREES,
    )
    density = float(state.target_molecular_density)
    excluded = float(center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        high_directions = tuple(
            _arb_matrix_from_binary64(
                _lower_triangle_symmetric_projection(
                    gaunt,
                    f"P{degree} Gaunt direction",
                ),
                arb_mat,
            )
            * (
                -chapter6_enclose_binary64(
                    2.0
                    * excluded
                    * density
                    * (
                        -chapter6_onsager_even_eigenvalue_closed_form(
                            degree
                        )
                    )
                ).sqrt()
            )
            for degree, gaunt in zip(
                CHAPTER6_C2_BOX_HIGH_DEGREES,
                high_gaunts,
            )
        )
        high_inputs = bool(
            all(
                value.is_finite()
                for direction in high_directions
                for row in range(direction.nrows())
                for column in range(direction.ncols())
                for value in (direction[row, column],)
            )
        )
        tensor = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
            cell,
            first_high_direction_ball=high_directions[0],
            second_high_direction_ball=high_directions[1],
        )
    finally:
        ctx.prec = previous

    p16_square = c2_center._generator_square_upper(16, density)
    p18_square = c2_center._generator_square_upper(18, density)
    normalized_c2 = math.nextafter(
        tensor.fixed_slot_low_pair_frobenius_upper
        / math.sqrt(p16_square * p18_square),
        math.inf,
    )
    normalized_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=2,
        high_generator_square_sum_upper=(
            c2_center.CHAPTER6_HIGH_GENERATOR_SQUARE_SUM_UPPER
        ),
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=True,
    ).maximum_normalized_response_constant
    enclosed = bool(
        cell.closed
        and cell.correlated_common_paths_enclosed
        and high_inputs
        and tensor.closed
        and normalized_c2 < normalized_target
    )
    return Chapter6WLCP16P18C2BoxRow(
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        high_degrees=CHAPTER6_C2_BOX_HIGH_DEGREES,
        direction_count=tensor.direction_count,
        root_max_abs_residual=float(root.result.max_abs_residual),
        spectral_gap_lower=cell.spectral_gap_lower,
        generator_displacement_upper=(
            cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=cell.lambda_displacement_upper_bound,
        fixed_slot_low_pair_frobenius_upper=(
            tensor.fixed_slot_low_pair_frobenius_upper
        ),
        p16_generator_square_upper=p16_square,
        p18_generator_square_upper=p18_square,
        normalized_c2_upper=normalized_c2,
        normalized_c2_target=normalized_target,
        normalized_target_margin_factor=normalized_target / normalized_c2,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        p2468_base_cell_enclosed=cell.closed,
        correlated_common_paths_enclosed=(
            cell.correlated_common_paths_enclosed
        ),
        high_direction_inputs_enclosed=high_inputs,
        two_high_quadratic_tensor_enclosed=tensor.closed,
        source_adjacent_c2_box_enclosed=enclosed,
        full_p2468_ball_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP16P18C2BoxRow:
    return Chapter6WLCP16P18C2BoxRow(
        precision_bits=128,
        high_degrees=CHAPTER6_C2_BOX_HIGH_DEGREES,
        direction_count=10,
        root_max_abs_residual=4.1e-13,
        spectral_gap_lower=0.19,
        generator_displacement_upper=0.03,
        lambda_displacement_upper=0.01,
        fixed_slot_low_pair_frobenius_upper=1.0,
        p16_generator_square_upper=0.0285,
        p18_generator_square_upper=0.0227,
        normalized_c2_upper=40.0,
        normalized_c2_target=4440.1,
        normalized_target_margin_factor=111.0,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p2468_base_cell_enclosed=True,
        correlated_common_paths_enclosed=True,
        high_direction_inputs_enclosed=True,
        two_high_quadratic_tensor_enclosed=True,
        source_adjacent_c2_box_enclosed=True,
        full_p2468_ball_enclosed=False,
        uniform_all_degree_c2_enclosed=False,
        full_p16_plus_multihigh_sector_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP16P18C2BoxRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.root_max_abs_residual,
        row.spectral_gap_lower,
        row.generator_displacement_upper,
        row.lambda_displacement_upper,
        row.fixed_slot_low_pair_frobenius_upper,
        row.p16_generator_square_upper,
        row.p18_generator_square_upper,
        row.normalized_c2_upper,
        row.normalized_c2_target,
        row.normalized_target_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.high_degrees == CHAPTER6_C2_BOX_HIGH_DEGREES
        and row.direction_count == 10
        and row.root_max_abs_residual < 1e-10
        and row.spectral_gap_lower > 0.0
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
    ):
        return "source"
    if not (
        row.p2468_base_cell_enclosed
        and row.correlated_common_paths_enclosed
        and row.high_direction_inputs_enclosed
        and row.two_high_quadratic_tensor_enclosed
        and row.source_adjacent_c2_box_enclosed
        and row.normalized_c2_upper < row.normalized_c2_target
        and row.normalized_target_margin_factor > 1.0
        and row.status == "closed"
    ):
        return "c2_box"
    if not (
        not row.full_p2468_ball_enclosed
        and not row.uniform_all_degree_c2_enclosed
        and not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP16P18C2BoxRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degrees={row.high_degrees}")
    print(f"direction_count={row.direction_count}")
    print(f"spectral_gap_lower={row.spectral_gap_lower:.15g}")
    print(
        "generator_displacement_upper="
        f"{row.generator_displacement_upper:.15g}"
    )
    print(
        "fixed_slot_low_pair_frobenius_upper="
        f"{row.fixed_slot_low_pair_frobenius_upper:.15g}"
    )
    print(f"normalized_c2_upper={row.normalized_c2_upper:.15g}")
    print(f"normalized_c2_target={row.normalized_c2_target:.15g}")
    print(
        "normalized_target_margin_factor="
        f"{row.normalized_target_margin_factor:.15g}"
    )
    print(
        "source_adjacent_c2_box_enclosed="
        f"{int(row.source_adjacent_c2_box_enclosed)}"
    )
    print(
        "full_p2468_ball_enclosed="
        f"{int(row.full_p2468_ball_enclosed)}"
    )
    print(
        "uniform_all_degree_c2_enclosed="
        f"{int(row.uniform_all_degree_c2_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: source-adjacent P16/P18 C2 box enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
