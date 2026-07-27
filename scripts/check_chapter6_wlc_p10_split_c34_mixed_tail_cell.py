#!/usr/bin/env python3
"""Close one P10-count C3/C4 cell through the P122+ angular tail."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import check_chapter6_wlc_p10_split_c34_cell as cell_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p10_split_c34_cell as cell_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_fixed_mass_p2 import _outward_float_upper
from chromonic.chapter6_wlc_arb_matrix_direction import (
    evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
    evaluate_chapter6_arb_signed_high_direction_sum_hull,
    evaluate_chapter6_normalized_high_block_operator_envelope,
)
from chromonic.chapter6_wlc_length_moment_majorant import (
    evaluate_chapter6_arb_bivariate_scalar_length_moment_majorant,
)
from chromonic.chapter6_wlc_multiplier_schur import (
    evaluate_chapter6_base_multiplier_shift_bracket,
    evaluate_chapter6_bivariate_fixed_mass_multiplier_schur_majorant,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    Chapter6P10SplitMultiHighBudget,
    evaluate_chapter6_p10_split_multihigh_budget,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_bivariate_marked_tail_aggregate_mass_jet,
)


CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS = 128
CHAPTER6_P10_MIXED_TAIL_FINITE_MAXIMUM_DEGREE = 120
CHAPTER6_P10_MIXED_TAIL_EXTERIOR_MINIMUM_DEGREE = 122
CHAPTER6_P10_MIXED_TAIL_DEFAULT_SOURCE = (
    "data/processed/chapter6-p10-split-c34/"
    "chapter6_p10_split_c34_cover_v1.jsonl.gz"
)
CHAPTER6_P10_MIXED_TAIL_DEFAULT_LEAF_ID = "4.0.0.0"
CHAPTER6_P12_EXTERIOR_C2_UPPER = 0.438334344202105
CHAPTER6_P12_COMPLETE_C3_UPPER = 1316.63624752229
CHAPTER6_P12_COMPLETE_C4_UPPER = 23159.9846443977


@dataclass(frozen=True)
class Chapter6WLCP10SplitC34MixedTailCellRow:
    precision_bits: int
    leaf_id: str
    coordinate_bounds: tuple[tuple[float, float], ...]
    multiplier_coefficient_absolute_uppers: tuple[float, ...]
    exterior_c2_p10_block_uppers: tuple[float, ...]
    finite_c3_p10_block_uppers: tuple[float, ...]
    exterior_c3_p10_block_uppers: tuple[float, ...]
    complete_c3_p10_block_uppers: tuple[float, ...]
    finite_c4_p10_block_uppers: tuple[float, ...]
    exterior_c4_p10_block_uppers: tuple[float, ...]
    complete_c4_p10_block_uppers: tuple[float, ...]
    c2_exterior_budget: Chapter6P10SplitMultiHighBudget
    c3_complete_budget: Chapter6P10SplitMultiHighBudget
    c4_complete_budget: Chapter6P10SplitMultiHighBudget
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    finite_source_cell_enclosed: bool
    p10_plus_hull_enclosed: bool
    p10_plus_multiplier_path_enclosed: bool
    source_cross_block_enclosed: bool
    every_bivariate_tail_enclosed: bool
    every_bivariate_schur_enclosed: bool
    p122_mixed_exterior_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


@dataclass(frozen=True)
class Chapter6WLCP10SplitC34MixedTailContext:
    root: Any
    context: Any
    high_hull: Any
    quadruple_hull: Any
    p10_block_norms: np.ndarray
    p10_block_norms_enclosed: bool


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--source",
        default=CHAPTER6_P10_MIXED_TAIL_DEFAULT_SOURCE,
    )
    parser.add_argument(
        "--leaf-id",
        default=CHAPTER6_P10_MIXED_TAIL_DEFAULT_LEAF_ID,
    )
    return parser.parse_args(argv)


def _source_record(path: str, leaf_id: str) -> dict[str, Any]:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("leaf_id") == leaf_id:
            return record
    raise ValueError(f"leaf {leaf_id!r} is absent from {path}")


def _abs_upper(value: Any) -> float:
    return math.nextafter(_outward_float_upper(abs(value)), math.inf)


def _setup_context() -> Chapter6WLCP10SplitC34MixedTailContext:
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    high_degrees = tuple(
        range(
            10,
            CHAPTER6_P10_MIXED_TAIL_FINITE_MAXIMUM_DEGREE + 1,
            2,
        )
    )
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        high_degrees,
    )
    high_hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=high_gaunts,
        high_degrees=high_degrees,
        basis_maximum_degree=(
            CHAPTER6_P10_MIXED_TAIL_FINITE_MAXIMUM_DEGREE // 2
        ),
        precision_bits=CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
    )
    quadruple_hull = evaluate_chapter6_arb_signed_high_direction_sum_hull(
        high_hull,
        multiplicity=4,
    )
    extended_basis, *_ = matched_checker._source_cross_data(
        root,
        projected_spectral_gap_lower=context.reference_spectral_gap,
        generator_displacement_upper=0.0,
        lambda_displacement_upper=0.0,
    )
    p10_blocks, p10_blocks_closed = matched_checker._high_block_norms(
        high_degree=10,
        high_weight=1.0 / 21.0,
        basis=extended_basis,
    )
    return Chapter6WLCP10SplitC34MixedTailContext(
        root=root,
        context=context,
        high_hull=high_hull,
        quadruple_hull=quadruple_hull,
        p10_block_norms=p10_blocks,
        p10_block_norms_enclosed=p10_blocks_closed,
    )


def _evaluate_record(
    record: dict[str, Any],
    setup: Chapter6WLCP10SplitC34MixedTailContext | None = None,
) -> Chapter6WLCP10SplitC34MixedTailCellRow:
    started = time.perf_counter()
    shared = setup if setup is not None else _setup_context()
    root = shared.root
    context = shared.context
    high_hull = shared.high_hull
    quadruple_hull = shared.quadruple_hull
    p10_blocks = shared.p10_block_norms
    p10_blocks_closed = shared.p10_block_norms_enclosed
    bounds = tuple(
        (float(lower), float(upper))
        for lower, upper in record["bounds"]
    )
    cell = evaluate_chapter6_arb_p2468_correlated_box_cell(
        generator=context.generator,
        gaunt_matrices=context.gaunt_matrices,
        interaction_weights=context.interaction_weights,
        activity_prefactor=context.activity_prefactor,
        target_molecular_density=context.target_molecular_density,
        coordinate_bounds=bounds,
        lambda_predictor=context.source_lambda,
        lambda_domain_radius=box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS,
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=cell_checker.CHAPTER6_P10_SPLIT_C34_LENGTH_PREFIX,
        exact_infinite_length=False,
        precision_bits=CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
        common_derivative_order=2,
    )
    multiplier_path = (
        evaluate_chapter6_arb_fixed_mass_matrix_direction_jet_from_base(
            base_generator_ball=(
                cell.correlated_common_generator_block_families[0][0]
            ),
            direction_matrix_ball=quadruple_hull.signed_sum_direction_ball,
            activity_ball=cell.activity_ball,
            target_molecular_density_ball=cell.target_molecular_density_ball,
            spectral_gap_lower=cell.spectral_gap_lower,
            length_cutoff=cell_checker.CHAPTER6_P10_SPLIT_C34_LENGTH_PREFIX,
            precision_bits=CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
        )
    )
    multipliers = tuple(
        _abs_upper(value)
        for value in multiplier_path.multiplier_coefficient_balls[1:5]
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
        projected_spectral_gap_lower=cell.spectral_gap_lower,
        generator_displacement_upper=(
            cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=cell.lambda_displacement_upper_bound,
    )
    density_lower = math.nextafter(
        float(cell.target_molecular_density_ball.lower()),
        0.0,
    )

    exterior_by_total: dict[tuple[int, int], float] = {}
    tail_closed = True
    schur_closed = True
    for second_count in range(4):
        second_blocks = (
            np.zeros_like(p10_blocks)
            if second_count == 0
            else evaluate_chapter6_normalized_high_block_operator_envelope(
                high_multiplicity=second_count,
                block_count=3,
            ).block_operator_norm_upper
        )
        tail = evaluate_chapter6_arb_bivariate_marked_tail_aggregate_mass_jet(
            base_comparison_matrix=base_comparison,
            first_direction_block_norm_matrix=p10_blocks,
            second_direction_block_norm_matrix=second_blocks,
            multiplier_coefficient_absolute_uppers=multipliers,
            endpoint_block_index=0,
            activity_prefactor=float(cell.activity_ball.upper()),
            precision_bits=CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
        )
        moments = (
            evaluate_chapter6_arb_bivariate_scalar_length_moment_majorant(
                spectral_gap_lower=min(
                    multiplier_path.spectral_gap_lower,
                    tail.marked_majorant_gap_lower,
                ),
                activity_prefactor=float(cell.activity_ball.upper()),
                first_direction_operator_norm_upper=1.0,
                second_direction_operator_norm_upper=float(second_count),
                multiplier_coefficient_absolute_uppers=multipliers,
                maximum_length_moment=5,
                precision_bits=CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
            )
        )
        base_shift = evaluate_chapter6_base_multiplier_shift_bracket(
            base_mass_residual_upper=tail.mass_coefficient_upper_bounds[0],
            mass_susceptibility_lower=(
                multiplier_path.mass_susceptibility_lower
            ),
            third_length_moment_upper=(
                moments.length_moment_coefficient_upper_bounds[3][0]
            ),
        )
        residual = list(tail.mass_coefficient_upper_bounds)
        residual[0] = 0.0
        schur = (
            evaluate_chapter6_bivariate_fixed_mass_multiplier_schur_majorant(
                monomials=tail.monomials,
                mass_residual_coefficient_uppers=residual,
                length_moment_coefficient_absolute_uppers=tuple(
                    moments.length_moment_coefficient_upper_bounds[order]
                    for order in range(2, 6)
                ),
                mass_susceptibility_lower=(
                    base_shift.endpoint_susceptibility_lower
                ),
            )
        )
        for total_order in (2, 3, 4):
            first_count = total_order - second_count
            if first_count <= 0:
                continue
            index = tail.monomials.index((first_count, second_count))
            exterior_by_total[(total_order, first_count)] = math.nextafter(
                math.factorial(first_count)
                * (
                    tail.aggregate_coefficient_upper_bounds[index]
                    + schur.legendre_correction_coefficient_uppers[index]
                )
                / density_lower,
                math.inf,
            )
        tail_closed = bool(tail_closed and tail.closed and moments.closed)
        schur_closed = bool(
            schur_closed and base_shift.closed and schur.closed
        )

    finite_c3 = tuple(
        float(value) for value in record["c3_p10_block_normalized_uppers"]
    )
    finite_c4 = tuple(
        float(value) for value in record["c4_p10_block_normalized_uppers"]
    )
    exterior_c2 = tuple(
        exterior_by_total[(2, first_count)]
        for first_count in range(1, 3)
    )
    exterior_c3 = tuple(
        exterior_by_total[(3, first_count)]
        for first_count in range(1, 4)
    )
    exterior_c4 = tuple(
        exterior_by_total[(4, first_count)]
        for first_count in range(1, 5)
    )
    complete_c3 = tuple(
        math.nextafter(finite + exterior, math.inf)
        for finite, exterior in zip(finite_c3, exterior_c3)
    )
    complete_c4 = tuple(
        math.nextafter(finite + exterior, math.inf)
        for finite, exterior in zip(finite_c4, exterior_c4)
    )
    p10_square = float(record["p10_generator_square_upper"])
    tail_square = float(record["p12_plus_generator_square_sum_upper"])
    target = float(record["mixed_fourth_target"])
    path_enclosed = bool(
        high_hull.closed and quadruple_hull.closed and multiplier_path.closed
    )
    every_tail = bool(
        source_cross_closed
        and source_support_exhausted
        and p10_blocks_closed
        and tail_closed
    )
    every_schur = bool(schur_closed)
    c2_exterior_budget = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=2,
        p10_generator_square=p10_square,
        tail_generator_square_sum_upper=tail_square,
        tail_normalized_response_constant=CHAPTER6_P12_EXTERIOR_C2_UPPER,
        p10_block_normalized_response_constants=exterior_c2,
        mixed_fourth_target=target,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=bool(every_tail and every_schur),
    )
    c3_budget = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=3,
        p10_generator_square=p10_square,
        tail_generator_square_sum_upper=tail_square,
        tail_normalized_response_constant=CHAPTER6_P12_COMPLETE_C3_UPPER,
        p10_block_normalized_response_constants=complete_c3,
        mixed_fourth_target=target,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=bool(every_tail and every_schur),
    )
    c4_budget = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=4,
        p10_generator_square=p10_square,
        tail_generator_square_sum_upper=tail_square,
        tail_normalized_response_constant=CHAPTER6_P12_COMPLETE_C4_UPPER,
        p10_block_normalized_response_constants=complete_c4,
        mixed_fourth_target=target,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=bool(every_tail and every_schur),
    )
    finite_source_closed = bool(
        record.get("ok")
        and record.get("finite_p10_split_c34_cell_enclosed")
        and not record.get("p122_mixed_exterior_enclosed")
        and cell.closed
    )
    mixed_closed = bool(
        finite_source_closed
        and path_enclosed
        and every_tail
        and every_schur
        and c2_exterior_budget.closed
        and c3_budget.closed
        and c4_budget.closed
    )
    return Chapter6WLCP10SplitC34MixedTailCellRow(
        precision_bits=CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
        leaf_id=str(record["leaf_id"]),
        coordinate_bounds=bounds,
        multiplier_coefficient_absolute_uppers=multipliers,
        exterior_c2_p10_block_uppers=exterior_c2,
        finite_c3_p10_block_uppers=finite_c3,
        exterior_c3_p10_block_uppers=exterior_c3,
        complete_c3_p10_block_uppers=complete_c3,
        finite_c4_p10_block_uppers=finite_c4,
        exterior_c4_p10_block_uppers=exterior_c4,
        complete_c4_p10_block_uppers=complete_c4,
        c2_exterior_budget=c2_exterior_budget,
        c3_complete_budget=c3_budget,
        c4_complete_budget=c4_budget,
        elapsed_seconds=time.perf_counter() - started,
        authoritative_source_evaluated=True,
        finite_source_cell_enclosed=finite_source_closed,
        p10_plus_hull_enclosed=high_hull.closed,
        p10_plus_multiplier_path_enclosed=path_enclosed,
        source_cross_block_enclosed=bool(
            source_cross_closed
            and source_support_exhausted
            and p10_blocks_closed
        ),
        every_bivariate_tail_enclosed=every_tail,
        every_bivariate_schur_enclosed=every_schur,
        p122_mixed_exterior_enclosed=mixed_closed,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if mixed_closed else "open",
    )


def _evaluate_full_row(
    source_path: str = CHAPTER6_P10_MIXED_TAIL_DEFAULT_SOURCE,
    leaf_id: str = CHAPTER6_P10_MIXED_TAIL_DEFAULT_LEAF_ID,
) -> Chapter6WLCP10SplitC34MixedTailCellRow:
    return _evaluate_record(_source_record(source_path, leaf_id))


def _evaluate_smoke_row() -> Chapter6WLCP10SplitC34MixedTailCellRow:
    exterior_c2 = (0.05, 0.01)
    finite_c3 = (224.69075520615183, 172.86068233178898, 50.09500846537814)
    exterior_c3 = (
        1.5864760682977412,
        0.1671341143721941,
        0.02783377919853442,
    )
    finite_c4 = (
        25.95348990652319,
        10.954723639349481,
        1.8243738571640633,
        90.13876960869815,
    )
    exterior_c4 = (
        369.06635260065786,
        118.04769882972639,
        18.101272925047336,
        4.015982916222543,
    )
    complete_c3 = tuple(
        finite + exterior
        for finite, exterior in zip(finite_c3, exterior_c3)
    )
    complete_c4 = tuple(
        finite + exterior
        for finite, exterior in zip(finite_c4, exterior_c4)
    )
    common = dict(
        p10_generator_square=0.07111196412923963,
        tail_generator_square_sum_upper=0.33524251746237227,
        mixed_fourth_target=2701.73608171408,
        tail_sector_enclosed=True,
        every_p10_block_enclosed=True,
    )
    c2 = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=2,
        tail_normalized_response_constant=0.5,
        p10_block_normalized_response_constants=exterior_c2,
        **common,
    )
    c3 = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=3,
        tail_normalized_response_constant=CHAPTER6_P12_COMPLETE_C3_UPPER,
        p10_block_normalized_response_constants=complete_c3,
        **common,
    )
    c4 = evaluate_chapter6_p10_split_multihigh_budget(
        high_multiplicity=4,
        tail_normalized_response_constant=CHAPTER6_P12_COMPLETE_C4_UPPER,
        p10_block_normalized_response_constants=complete_c4,
        **common,
    )
    return Chapter6WLCP10SplitC34MixedTailCellRow(
        precision_bits=CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
        leaf_id=CHAPTER6_P10_MIXED_TAIL_DEFAULT_LEAF_ID,
        coordinate_bounds=cell_checker.CHAPTER6_P10_SPLIT_C34_BOUNDS,
        multiplier_coefficient_absolute_uppers=(
            0.5421984912827612,
            12.161420822143556,
            334.9920535087586,
            11647.474166870119,
        ),
        exterior_c2_p10_block_uppers=exterior_c2,
        finite_c3_p10_block_uppers=finite_c3,
        exterior_c3_p10_block_uppers=exterior_c3,
        complete_c3_p10_block_uppers=complete_c3,
        finite_c4_p10_block_uppers=finite_c4,
        exterior_c4_p10_block_uppers=exterior_c4,
        complete_c4_p10_block_uppers=complete_c4,
        c2_exterior_budget=c2,
        c3_complete_budget=c3,
        c4_complete_budget=c4,
        elapsed_seconds=0.0,
        authoritative_source_evaluated=False,
        finite_source_cell_enclosed=True,
        p10_plus_hull_enclosed=True,
        p10_plus_multiplier_path_enclosed=True,
        source_cross_block_enclosed=True,
        every_bivariate_tail_enclosed=True,
        every_bivariate_schur_enclosed=True,
        p122_mixed_exterior_enclosed=True,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10SplitC34MixedTailCellRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.precision_bits == CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS
        and len(row.multiplier_coefficient_absolute_uppers) == 4
        and len(row.exterior_c2_p10_block_uppers) == 2
        and len(row.finite_c3_p10_block_uppers) == 3
        and len(row.exterior_c3_p10_block_uppers) == 3
        and len(row.complete_c3_p10_block_uppers) == 3
        and len(row.finite_c4_p10_block_uppers) == 4
        and len(row.exterior_c4_p10_block_uppers) == 4
        and len(row.complete_c4_p10_block_uppers) == 4
    ):
        return "configuration"
    diagnostics = (
        *row.multiplier_coefficient_absolute_uppers,
        *row.exterior_c2_p10_block_uppers,
        *row.finite_c3_p10_block_uppers,
        *row.exterior_c3_p10_block_uppers,
        *row.complete_c3_p10_block_uppers,
        *row.finite_c4_p10_block_uppers,
        *row.exterior_c4_p10_block_uppers,
        *row.complete_c4_p10_block_uppers,
        row.c2_exterior_budget.combined_sector_frobenius_upper,
        row.c3_complete_budget.combined_sector_frobenius_upper,
        row.c4_complete_budget.combined_sector_frobenius_upper,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.finite_source_cell_enclosed
        and row.p10_plus_hull_enclosed
        and row.p10_plus_multiplier_path_enclosed
        and row.source_cross_block_enclosed
        and row.every_bivariate_tail_enclosed
        and row.every_bivariate_schur_enclosed
        and row.p122_mixed_exterior_enclosed
        and row.c2_exterior_budget.closed
        and row.c3_complete_budget.closed
        and row.c4_complete_budget.closed
        and row.status == "closed"
    ):
        return "mixed_tail_budget"
    if not (
        not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[
        [], Chapter6WLCP10SplitC34MixedTailCellRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(arguments.source, arguments.leaf_id)
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"leaf_id={row.leaf_id}")
    print(
        "multiplier_coefficient_absolute_uppers="
        f"{row.multiplier_coefficient_absolute_uppers}"
    )
    print(
        "exterior_c2_p10_block_uppers="
        f"{row.exterior_c2_p10_block_uppers}"
    )
    print(
        "exterior_c3_p10_block_uppers="
        f"{row.exterior_c3_p10_block_uppers}"
    )
    print(
        "exterior_c4_p10_block_uppers="
        f"{row.exterior_c4_p10_block_uppers}"
    )
    print(
        "c2_exterior_combined_upper="
        f"{row.c2_exterior_budget.combined_sector_frobenius_upper:.15g}"
    )
    print(
        "c3_complete_combined_upper="
        f"{row.c3_complete_budget.combined_sector_frobenius_upper:.15g}"
    )
    print(
        "c4_complete_combined_upper="
        f"{row.c4_complete_budget.combined_sector_frobenius_upper:.15g}"
    )
    print(
        "p122_mixed_exterior_enclosed="
        f"{int(row.p122_mixed_exterior_enclosed)}"
    )
    print(
        "full_p2468_ball_enclosed="
        f"{int(row.full_p2468_ball_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P10-count mixed P122+ tail cell enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
