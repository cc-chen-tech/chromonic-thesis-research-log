#!/usr/bin/env python3
"""Enclose finite P10-count C3/C4 blocks on one Chapter 6 P2468 cell."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time
from typing import Any

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p12_plus_c34_cover as p12_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p12_plus_c34_cover as p12_checker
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
    evaluate_chapter6_arb_correlated_two_high_second_jet,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    Chapter6ArbNormalizedHighDirectionHull,
    evaluate_chapter6_arb_signed_high_direction_sum_hull,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    Chapter6P10SplitMultiHighBudget,
    evaluate_chapter6_p10_split_multihigh_budget,
)


CHAPTER6_P10_SPLIT_C34_PRECISION_BITS = 128
CHAPTER6_P10_SPLIT_C34_LENGTH_PREFIX = 200
CHAPTER6_P10_SPLIT_C34_BOUNDS = (
    (-0.006159981881160476, -0.004619986410870357),
    (-0.012319963762320953, -0.006159981881160476),
    (-0.012319963762320953, -0.006159981881160476),
    (-0.012319963762320953, 0.0),
)


@dataclass(frozen=True)
class Chapter6WLCP10SplitC34CellRow:
    precision_bits: int
    coordinate_bounds: tuple[tuple[float, float], ...]
    p10_block_counts: tuple[int, ...]
    c4_p10_block_counts: tuple[int, ...]
    p10_generator_square_upper: float
    p12_plus_generator_square_sum_upper: float
    c3_p10_block_normalized_uppers: tuple[float, ...]
    c4_p10_block_normalized_uppers: tuple[float, ...]
    c3_split_budget: Chapter6P10SplitMultiHighBudget
    c4_split_budget: Chapter6P10SplitMultiHighBudget
    spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_base_cell_enclosed: bool
    every_fixed_mass_path_enclosed: bool
    every_correlated_response_enclosed: bool
    finite_p10_split_c34_cell_enclosed: bool
    p122_mixed_exterior_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _p10_generator_square_upper(root: Any, context: Any) -> float:
    eigenvalue = chapter6_onsager_even_eigenvalue_closed_form(10)
    weighted = math.nextafter(21.0 * (-float(eigenvalue)), math.inf)
    prefactor = math.nextafter(
        2.0
        * float(context.target_molecular_density)
        * float(center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE),
        math.inf,
    )
    return math.nextafter(prefactor * weighted, math.inf)


def _normalized_p10_direction(root: Any) -> Any:
    gaunt = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        (10,),
    )[0]
    arb, arb_mat, _ = _load_flint()
    denominator = chapter6_enclose_binary64(21.0).sqrt()
    return _arb_matrix_from_binary64(gaunt, arb_mat) * (
        -arb(1) / denominator
    )


def _absolute_upper(ball: Any, divisor: int = 1) -> float:
    return math.nextafter(
        _outward_float_upper(abs(ball)) / float(divisor),
        math.inf,
    )


def _euclidean_upper(values: Sequence[float]) -> float:
    return math.nextafter(
        math.sqrt(math.fsum(value * value for value in values)),
        math.inf,
    )


def _evaluate_cell_row(
    *,
    root: Any,
    context: Any,
    tail_hull: Chapter6ArbNormalizedHighDirectionHull,
    p10_generator_square_upper: float,
    p12_plus_generator_square_sum_upper: float,
    tail_c3_normalized_upper: float,
    tail_c4_normalized_upper: float,
    coordinate_bounds: tuple[tuple[float, float], ...],
) -> Chapter6WLCP10SplitC34CellRow:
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
        length_cutoff=CHAPTER6_P10_SPLIT_C34_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        common_derivative_order=2,
    )
    base_generator = cell.correlated_common_generator_block_families[0][0]
    p10_direction = _normalized_p10_direction(root)
    tail_sums = {
        multiplicity: evaluate_chapter6_arb_signed_high_direction_sum_hull(
            tail_hull,
            multiplicity=multiplicity,
        )
        for multiplicity in (1, 2, 3)
    }

    def fixed_path(direction: Any) -> Any:
        return evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base(
            base_generator_ball=base_generator,
            direction_matrix_ball=direction,
            activity_ball=cell.activity_ball,
            target_molecular_density_ball=cell.target_molecular_density_ball,
            spectral_gap_lower=cell.spectral_gap_lower,
            length_cutoff=CHAPTER6_P10_SPLIT_C34_LENGTH_PREFIX,
            precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        )

    tail2_path = fixed_path(tail_sums[2].signed_sum_direction_ball)
    tail3_path = fixed_path(tail_sums[3].signed_sum_direction_ball)
    p10_path = fixed_path(p10_direction)
    p10_tail_path = fixed_path(
        p10_direction + tail_sums[1].signed_sum_direction_ball
    )
    paths = (tail2_path, tail3_path, p10_path, p10_tail_path)

    _, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    c3_r1 = []
    c3_r2 = []
    c3_r3 = []
    correlated = []
    try:
        ctx.prec = CHAPTER6_P10_SPLIT_C34_PRECISION_BITS
        low_directions = tuple(
            _arb_matrix_from_binary64(gaunt, arb_mat)
            * (-chapter6_enclose_binary64(weight).sqrt())
            for gaunt, weight in zip(
                context.gaunt_matrices,
                context.interaction_weights,
            )
        )
        for low_direction in low_directions:
            r1 = evaluate_chapter6_arb_correlated_two_high_second_jet(
                common_generator_coefficient_blocks=(
                    tail2_path.generator_coefficient_blocks[:3]
                ),
                first_high_direction_ball=p10_direction,
                second_high_direction_ball=low_direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=tail2_path.spectral_gap_lower,
                precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
            )
            r2 = evaluate_chapter6_arb_correlated_two_high_second_jet(
                common_generator_coefficient_blocks=(
                    p10_tail_path.generator_coefficient_blocks[:3]
                ),
                first_high_direction_ball=p10_direction,
                second_high_direction_ball=low_direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=p10_tail_path.spectral_gap_lower,
                precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
            )
            r3 = evaluate_chapter6_arb_correlated_one_high_jet(
                generator_coefficient_blocks=(
                    p10_path.generator_coefficient_blocks[:4]
                ),
                high_direction_ball=low_direction,
                activity_ball=cell.activity_ball,
                molecular_density_ball=cell.target_molecular_density_ball,
                spectral_gap_lower=p10_path.spectral_gap_lower,
                precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
            )
            correlated.extend((r1, r2, r3))
            c3_r1.append(
                _absolute_upper(
                    r1.fixed_mass_second_common_derivative_ball,
                    2,
                )
            )
            c3_r2.append(
                _absolute_upper(
                    r2.fixed_mass_second_common_derivative_ball,
                    2,
                )
            )
            c3_r3.append(
                _absolute_upper(
                    r3.normalized_one_high_third_derivative_ball
                )
            )

        c4_r1 = evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=(
                tail3_path.generator_coefficient_blocks[:4]
            ),
            high_direction_ball=p10_direction,
            activity_ball=cell.activity_ball,
            molecular_density_ball=cell.target_molecular_density_ball,
            spectral_gap_lower=tail3_path.spectral_gap_lower,
            precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        )
        c4_r2 = evaluate_chapter6_arb_correlated_two_high_second_jet(
            common_generator_coefficient_blocks=(
                tail2_path.generator_coefficient_blocks[:3]
            ),
            first_high_direction_ball=p10_direction,
            second_high_direction_ball=p10_direction,
            activity_ball=cell.activity_ball,
            molecular_density_ball=cell.target_molecular_density_ball,
            spectral_gap_lower=tail2_path.spectral_gap_lower,
            precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        )
        c4_r3 = evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=(
                p10_path.generator_coefficient_blocks[:4]
            ),
            high_direction_ball=tail_hull.normalized_direction_ball,
            activity_ball=cell.activity_ball,
            molecular_density_ball=cell.target_molecular_density_ball,
            spectral_gap_lower=p10_path.spectral_gap_lower,
            precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        )
        correlated.extend((c4_r1, c4_r2, c4_r3))
    finally:
        ctx.prec = previous

    c3_blocks = (
        _euclidean_upper(c3_r1),
        _euclidean_upper(c3_r2),
        _euclidean_upper(c3_r3),
    )
    c4_blocks = (
        _absolute_upper(
            c4_r1.normalized_one_high_third_derivative_ball,
            math.factorial(3),
        ),
        _absolute_upper(
            c4_r2.fixed_mass_second_common_derivative_ball,
            math.factorial(2),
        ),
        _absolute_upper(c4_r3.normalized_one_high_third_derivative_ball),
        _absolute_upper(p10_path.normalized_fourth_derivative_ball),
    )
    c3_budget = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=3,
        p10_generator_square=p10_generator_square_upper,
        tail_generator_square_sum_upper=(
            p12_plus_generator_square_sum_upper
        ),
        tail_normalized_response_constant=tail_c3_normalized_upper,
        p10_block_normalized_response_constants=c3_blocks,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=all(item.closed for item in correlated),
    )
    c4_budget = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=4,
        p10_generator_square=p10_generator_square_upper,
        tail_generator_square_sum_upper=(
            p12_plus_generator_square_sum_upper
        ),
        tail_normalized_response_constant=tail_c4_normalized_upper,
        p10_block_normalized_response_constants=c4_blocks,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=all(item.closed for item in correlated),
    )
    enclosed = bool(
        cell.closed
        and tail_hull.closed
        and all(item.closed for item in tail_sums.values())
        and all(item.closed for item in paths)
        and all(item.closed for item in correlated)
        and c3_budget.closed
        and c4_budget.closed
    )
    return Chapter6WLCP10SplitC34CellRow(
        precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        coordinate_bounds=coordinate_bounds,
        p10_block_counts=(1, 2, 3),
        c4_p10_block_counts=(1, 2, 3, 4),
        p10_generator_square_upper=p10_generator_square_upper,
        p12_plus_generator_square_sum_upper=(
            p12_plus_generator_square_sum_upper
        ),
        c3_p10_block_normalized_uppers=c3_blocks,
        c4_p10_block_normalized_uppers=c4_blocks,
        c3_split_budget=c3_budget,
        c4_split_budget=c4_budget,
        spectral_gap_lower=cell.spectral_gap_lower,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        p2468_base_cell_enclosed=cell.closed,
        every_fixed_mass_path_enclosed=all(item.closed for item in paths),
        every_correlated_response_enclosed=all(
            item.closed for item in correlated
        ),
        finite_p10_split_c34_cell_enclosed=enclosed,
        p122_mixed_exterior_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_full_row() -> Chapter6WLCP10SplitC34CellRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    tail_hull, tail_square, _, _ = p12_checker._hull_targets(root, context)
    return _evaluate_cell_row(
        root=root,
        context=context,
        tail_hull=tail_hull,
        p10_generator_square_upper=_p10_generator_square_upper(root, context),
        p12_plus_generator_square_sum_upper=tail_square,
        tail_c3_normalized_upper=1316.63624752229,
        tail_c4_normalized_upper=23159.9846443977,
        coordinate_bounds=CHAPTER6_P10_SPLIT_C34_BOUNDS,
    )


def _evaluate_smoke_row() -> Chapter6WLCP10SplitC34CellRow:
    c3 = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=3,
        p10_generator_square=0.071,
        tail_generator_square_sum_upper=0.335,
        tail_normalized_response_constant=1000.0,
        p10_block_normalized_response_constants=(100.0, 200.0, 300.0),
        mixed_fourth_target=2701.0,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=True,
    )
    c4 = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=4,
        p10_generator_square=0.071,
        tail_generator_square_sum_upper=0.335,
        tail_normalized_response_constant=1000.0,
        p10_block_normalized_response_constants=(
            400.0,
            500.0,
            600.0,
            700.0,
        ),
        mixed_fourth_target=2701.0,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=True,
    )
    return Chapter6WLCP10SplitC34CellRow(
        precision_bits=CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        coordinate_bounds=CHAPTER6_P10_SPLIT_C34_BOUNDS,
        p10_block_counts=(1, 2, 3),
        c4_p10_block_counts=(1, 2, 3, 4),
        p10_generator_square_upper=0.071,
        p12_plus_generator_square_sum_upper=0.335,
        c3_p10_block_normalized_uppers=(100.0, 200.0, 300.0),
        c4_p10_block_normalized_uppers=(400.0, 500.0, 600.0, 700.0),
        c3_split_budget=c3,
        c4_split_budget=c4,
        spectral_gap_lower=0.17,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p2468_base_cell_enclosed=True,
        every_fixed_mass_path_enclosed=True,
        every_correlated_response_enclosed=True,
        finite_p10_split_c34_cell_enclosed=True,
        p122_mixed_exterior_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10SplitC34CellRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == CHAPTER6_P10_SPLIT_C34_PRECISION_BITS
        and row.p10_block_counts == (1, 2, 3)
        and row.c4_p10_block_counts == (1, 2, 3, 4)
    ):
        return "setup"
    diagnostics = (
        row.p10_generator_square_upper,
        row.p12_plus_generator_square_sum_upper,
        *row.c3_p10_block_normalized_uppers,
        *row.c4_p10_block_normalized_uppers,
        row.spectral_gap_lower,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.p10_generator_square_upper > 0.0
        and row.p12_plus_generator_square_sum_upper > 0.0
        and row.spectral_gap_lower > 0.0
        and row.p2468_base_cell_enclosed
        and row.every_fixed_mass_path_enclosed
        and row.every_correlated_response_enclosed
        and row.c3_split_budget.closed
        and row.c4_split_budget.closed
        and row.finite_p10_split_c34_cell_enclosed
        and row.status == "closed"
    ):
        return "split_budget"
    if not (
        not row.p122_mixed_exterior_enclosed
        and not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP10SplitC34CellRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"c3_p10_block_normalized_uppers={row.c3_p10_block_normalized_uppers}")
    print(f"c4_p10_block_normalized_uppers={row.c4_p10_block_normalized_uppers}")
    print(
        "c3_combined_sector_frobenius_upper="
        f"{row.c3_split_budget.combined_sector_frobenius_upper:.15g}"
    )
    print(
        "c4_combined_sector_frobenius_upper="
        f"{row.c4_split_budget.combined_sector_frobenius_upper:.15g}"
    )
    print(
        "finite_p10_split_c34_cell_enclosed="
        f"{int(row.finite_p10_split_c34_cell_enclosed)}"
    )
    print(
        "p122_mixed_exterior_enclosed="
        f"{int(row.p122_mixed_exterior_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite P10 split C3/C4 cell enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
