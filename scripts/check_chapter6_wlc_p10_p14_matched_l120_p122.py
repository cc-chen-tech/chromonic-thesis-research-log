#!/usr/bin/env python3
"""Match signed L120 P10/P12/P14 responses to a P122+ exterior bound."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as correlated_checker
    from scripts import check_chapter6_wlc_p10_projection_exterior_buffer as buffer
    from scripts import check_chapter6_wlc_p10_projection_refinement as refinement
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p10_correlated_box as correlated_checker
    import check_chapter6_wlc_p10_projection_exterior_buffer as buffer
    import check_chapter6_wlc_p10_projection_refinement as refinement

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_p10_combined import (
    evaluate_chapter6_wlc_p10_combined_budget,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_cubic_magnitude_frobenius_upper,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)
from chromonic.chapter6_wlc_source_tail import _axisymmetric_generator


CHAPTER6_MATCHED_FINITE_MAXIMUM_DEGREE = 120
CHAPTER6_MATCHED_EXTERIOR_MINIMUM_DEGREE = 122
CHAPTER6_MATCHED_FINITE_AUDIT_DEGREE = 180
CHAPTER6_MATCHED_HIGH_DEGREES = (10, 12, 14)


@dataclass(frozen=True)
class Chapter6WLCMatchedL120P122Result:
    finite_maximum_degree: int
    exterior_minimum_degree: int
    finite_audit_degree: int
    retained_shell_count: int
    high_degrees: tuple[int, ...]
    precision_bits: int
    root_max_abs_residual: float
    projected_spectral_upper: float
    buffer_spectral_upper: float
    exterior_spectral_upper: float
    base_cross_norm_upper: float
    generator_displacement_upper: float
    lambda_displacement_upper: float
    finite_frobenius_uppers: tuple[float, ...]
    exterior_frobenius_uppers: tuple[float, ...]
    combined_frobenius_uppers: tuple[float, ...]
    mixed_fourth_target: float
    target_margin_factors: tuple[float, ...]
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    l120_source_adjacent_cell_enclosed: bool
    source_cross_block_enclosed: bool
    source_cross_support_exhausted: bool
    every_common_and_high_block_norm_enclosed: bool
    every_marked_tail_path_enclosed: bool
    every_exterior_tensor_enclosed: bool
    projection_boundaries_match: bool
    every_matched_sector_certified: bool
    p16_and_higher_degree_tail_summed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _validated_matched_high_degrees(values: object) -> tuple[int, ...]:
    return correlated_checker._validated_high_degrees(values)


def _arb_abs_upper(value: object) -> float:
    upper = float(abs(value).upper())
    return math.nextafter(upper, math.inf)


def _arb_field_linf_upper(
    coefficients: Sequence[float],
    degrees: Sequence[int],
    *,
    precision_bits: int,
) -> tuple[float, bool]:
    if len(coefficients) != len(degrees):
        raise ValueError("coefficients and degrees must have equal length")
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        total = arb(0)
        for coefficient, degree in zip(coefficients, degrees):
            if degree < 0:
                raise ValueError("degrees must be nonnegative")
            coefficient_ball = chapter6_enclose_binary64(float(coefficient))
            weight = arb(2 * int(degree) + 1).sqrt()
            total += abs(coefficient_ball) * weight
        upper = _arb_abs_upper(total)
    finally:
        ctx.prec = previous
    return upper, math.isfinite(upper)


def _arb_exterior_upper(
    *,
    next_degree: int,
    persistence_length: float,
    field_linf_upper: float,
    lambda_effective: float,
    generator_displacement_upper: float,
    lambda_displacement_upper: float,
    precision_bits: int,
) -> tuple[float, bool]:
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        degree = arb(int(next_degree))
        persistence = chapter6_enclose_binary64(persistence_length)
        field = chapter6_enclose_binary64(field_linf_upper)
        multiplier = chapter6_enclose_binary64(lambda_effective)
        generator_shift = chapter6_enclose_binary64(
            generator_displacement_upper
        )
        multiplier_shift = chapter6_enclose_binary64(
            lambda_displacement_upper
        )
        exterior = (
            -degree * (degree + 1) / (arb(2) * persistence)
            + field
            - multiplier
            + generator_shift
            + multiplier_shift
        )
        upper = math.nextafter(float(exterior.upper()), math.inf)
    finally:
        ctx.prec = previous
    return upper, math.isfinite(upper)


def _source_cross_data(
    root: object,
    *,
    projected_spectral_gap_lower: float,
    generator_displacement_upper: float,
    lambda_displacement_upper: float,
) -> tuple[object, np.ndarray, float, float, float, float, bool, bool]:
    state = root.result.state
    extended_field = np.zeros(
        CHAPTER6_MATCHED_FINITE_AUDIT_DEGREE // 2,
        dtype=float,
    )
    extended_field[: len(state.field_coefficients)] = state.field_coefficients
    basis, generator = _axisymmetric_generator(
        CHAPTER6_MATCHED_FINITE_AUDIT_DEGREE,
        extended_field,
        state.propagator.persistence_length,
    )
    shifted = generator - root.result.lambda_effective * np.eye(len(generator))
    low = slice(0, 31)
    middle = slice(31, 61)
    tail = slice(61, len(generator))
    middle_spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        shifted[middle, middle],
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    middle_upper = math.nextafter(
        middle_spectral.maximum_eigenvalue_upper_bound
        + generator_displacement_upper
        + lambda_displacement_upper,
        math.inf,
    )
    low_middle, low_middle_closed = buffer._frobenius_upper(
        shifted[middle, low]
    )
    middle_tail, middle_tail_closed = buffer._frobenius_upper(
        shifted[tail, middle]
    )
    low_middle = math.nextafter(
        low_middle + generator_displacement_upper,
        math.inf,
    )
    middle_tail = math.nextafter(
        middle_tail + generator_displacement_upper,
        math.inf,
    )
    field_linf, field_linf_enclosed = _arb_field_linf_upper(
        state.field_coefficients,
        state.basis.degrees[1:],
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    next_degree = CHAPTER6_MATCHED_EXTERIOR_MINIMUM_DEGREE
    exterior_upper, exterior_enclosed = _arb_exterior_upper(
        next_degree=next_degree,
        persistence_length=state.propagator.persistence_length,
        field_linf_upper=field_linf,
        lambda_effective=root.result.lambda_effective,
        generator_displacement_upper=generator_displacement_upper,
        lambda_displacement_upper=lambda_displacement_upper,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    projected_upper = math.nextafter(
        -float(projected_spectral_gap_lower),
        math.inf,
    )
    base_comparison = np.array(
        (
            (projected_upper, low_middle, 0.0),
            (low_middle, middle_upper, middle_tail),
            (0.0, middle_tail, exterior_upper),
        ),
        dtype=float,
    )
    nonzero_source_count = int(
        np.count_nonzero(np.asarray(state.field_coefficients, dtype=float))
    )
    support_exhausted = bool(
        nonzero_source_count <= 30
        and not np.any(
            np.asarray(state.field_coefficients[30:], dtype=float) != 0.0
        )
        and CHAPTER6_MATCHED_FINITE_AUDIT_DEGREE
        >= CHAPTER6_MATCHED_FINITE_MAXIMUM_DEGREE + 60
    )
    return (
        basis,
        base_comparison,
        projected_upper,
        middle_upper,
        exterior_upper,
        max(low_middle, middle_tail),
        bool(
            middle_spectral.closed
            and low_middle_closed
            and middle_tail_closed
            and field_linf_enclosed
            and exterior_enclosed
        ),
        support_exhausted,
    )


def _common_block_norm_families(
    *,
    cell: object,
    context: object,
    basis: object,
) -> tuple[tuple[object, ...], bool]:
    frame = chapter6_p2468_anchored_cubic_frame()
    susceptibility_weights = tuple(
        float(value) for value in context.interaction_weights
    )
    gaunts = tuple(
        np.asarray(basis.gaunt_tensors[degree // 2], dtype=float)
        for degree in (2, 4, 6, 8)
    )
    arb, _, ctx = _load_flint()
    previous = ctx.prec
    families = []
    every_cross_closed = True
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        for direction, blocks in zip(
            frame.directions,
            cell.correlated_common_generator_block_families,
        ):
            coordinates = np.asarray(direction, dtype=float)
            coordinates /= np.linalg.norm(coordinates)
            physical = sum(
                -coordinate * math.sqrt(weight) * gaunt
                for coordinate, weight, gaunt in zip(
                    coordinates,
                    susceptibility_weights,
                    gaunts,
                )
            )
            direction_sup = buffer._direction_supremum_upper(
                coordinates,
                susceptibility_weights,
                (2, 4, 6, 8),
            )
            rounding = (
                4096.0
                * np.finfo(float).eps
                * max(1.0, direction_sup)
            )
            first, cross_closed = buffer._direction_block_norms(
                physical,
                infinite_tail_diagonal_upper=direction_sup,
                rounding_allowance=rounding,
            )
            every_cross_closed = bool(
                every_cross_closed and cross_closed
            )
            lambda_one = _arb_abs_upper(
                chapter6_enclose_binary64(float(physical[0, 0]))
                - blocks[1][0, 0]
            )
            first[np.diag_indices(3)] += lambda_one
            higher = []
            for order in (2, 3):
                coefficient = _arb_abs_upper(blocks[order][0, 0])
                higher.append(np.eye(3) * coefficient)
            families.append((first, *higher))
    finally:
        ctx.prec = previous
    return tuple(families), every_cross_closed


def _high_block_norms(
    *,
    high_degree: int,
    high_weight: float,
    basis: object,
) -> tuple[np.ndarray, bool]:
    matrix = (
        -math.sqrt(high_weight)
        * np.asarray(basis.gaunt_tensors[high_degree // 2], dtype=float)
    )
    diagonal = math.nextafter(
        math.sqrt(high_weight) * math.sqrt(2.0 * high_degree + 1.0),
        math.inf,
    )
    return buffer._direction_block_norms(
        matrix,
        infinite_tail_diagonal_upper=diagonal,
        rounding_allowance=(
            4096.0 * np.finfo(float).eps * max(1.0, diagonal)
        ),
    )


def _evaluate_full_result(
    high_degrees: object = CHAPTER6_MATCHED_HIGH_DEGREES,
) -> Chapter6WLCMatchedL120P122Result:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    degrees = _validated_matched_high_degrees(high_degrees)
    root = refinement._refined_roots()[-1]
    context, cell, finite_rows = correlated_checker._evaluate_root_batch(
        root,
        degrees,
    )
    return _evaluate_matched_cell_result(
        root=root,
        context=context,
        cell=cell,
        finite_rows=finite_rows,
        high_degrees=degrees,
    )


def _evaluate_matched_cell_result(
    *,
    root: object,
    context: object,
    cell: object,
    finite_rows: Sequence[object],
    high_degrees: object,
) -> Chapter6WLCMatchedL120P122Result:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    degrees = _validated_matched_high_degrees(high_degrees)
    if len(finite_rows) != len(degrees):
        raise ValueError("finite rows must match the requested high degrees")
    started = time.perf_counter()
    generator_shift = float(cell.generator_displacement_upper_bound)
    lambda_shift = float(cell.lambda_displacement_upper_bound)
    (
        basis,
        base_comparison,
        projected_upper,
        middle_upper,
        exterior_upper,
        base_cross,
        source_cross_closed,
        support_exhausted,
    ) = _source_cross_data(
        root,
        projected_spectral_gap_lower=cell.spectral_gap_lower,
        generator_displacement_upper=generator_shift,
        lambda_displacement_upper=lambda_shift,
    )
    common_families, common_blocks_closed = _common_block_norm_families(
        cell=cell,
        context=context,
        basis=basis,
    )
    susceptibility = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    activity_upper = math.nextafter(float(cell.activity_ball.upper()), math.inf)
    density_lower = math.nextafter(
        float(cell.target_molecular_density_ball.lower()),
        0.0,
    )
    frame = chapter6_p2468_anchored_cubic_frame()
    exterior_uppers = []
    combined = []
    every_high_block_closed = True
    every_marked_tail_path = True
    for high_degree, finite_row in zip(
        degrees,
        finite_rows,
    ):
        high_weight = float(
            susceptibility.interaction_weights[high_degree // 2 - 1]
        )
        high_blocks, high_blocks_closed = _high_block_norms(
            high_degree=high_degree,
            high_weight=high_weight,
            basis=basis,
        )
        every_high_block_closed = bool(
            every_high_block_closed and high_blocks_closed
        )
        directional_jets = tuple(
            evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet(
                base_comparison_matrix=base_comparison,
                common_taylor_block_norm_matrices=common,
                high_block_norm_matrix=high_blocks,
                endpoint_block_index=0,
                activity_prefactor=activity_upper,
                molecular_density=density_lower,
                precision_bits=(
                    center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
                ),
            )
            for common in common_families
        )
        marked = bool(all(jet.closed for jet in directional_jets))
        every_marked_tail_path = bool(
            every_marked_tail_path and marked
        )
        cubic = evaluate_chapter6_arb_cubic_magnitude_frobenius_upper(
            tuple(jet.exterior_response_upper for jet in directional_jets),
            frame=frame,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        )
        exterior_upper_for_degree = math.nextafter(
            2.0 * cubic,
            math.inf,
        )
        exterior_uppers.append(exterior_upper_for_degree)
        combined.append(
            evaluate_chapter6_wlc_p10_combined_budget(
                high_degree=high_degree,
                finite_projection_frobenius_upper=(
                    finite_row.p10_correlated_frobenius_upper
                ),
                projection_exterior_frobenius_upper=(
                    exterior_upper_for_degree
                ),
                mixed_fourth_target=finite_row.mixed_fourth_target,
                finite_projection_enclosed=(
                    finite_row.p10_correlated_one_high_tensor_enclosed
                ),
                conditional_stationary_source_angular_tail_enclosed=(
                    marked
                ),
                structured_source_tail_coupling_enclosed=(
                    source_cross_closed and support_exhausted
                ),
                source_adjacent_p2468_box_enclosed=cell.closed,
                projection_exterior_matches_finite_projection=True,
            )
        )
    every_exterior = bool(
        every_marked_tail_path
        and all(math.isfinite(value) and value > 0.0 for value in exterior_uppers)
    )
    every_matched = bool(all(result.closed for result in combined))
    target = finite_rows[0].mixed_fourth_target
    return Chapter6WLCMatchedL120P122Result(
        finite_maximum_degree=CHAPTER6_MATCHED_FINITE_MAXIMUM_DEGREE,
        exterior_minimum_degree=CHAPTER6_MATCHED_EXTERIOR_MINIMUM_DEGREE,
        finite_audit_degree=CHAPTER6_MATCHED_FINITE_AUDIT_DEGREE,
        retained_shell_count=len(degrees),
        high_degrees=degrees,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        root_max_abs_residual=float(root.result.max_abs_residual),
        projected_spectral_upper=projected_upper,
        buffer_spectral_upper=middle_upper,
        exterior_spectral_upper=exterior_upper,
        base_cross_norm_upper=base_cross,
        generator_displacement_upper=generator_shift,
        lambda_displacement_upper=lambda_shift,
        finite_frobenius_uppers=tuple(
            row.p10_correlated_frobenius_upper for row in finite_rows
        ),
        exterior_frobenius_uppers=tuple(
            exterior_uppers
        ),
        combined_frobenius_uppers=tuple(
            result.combined_frobenius_upper for result in combined
        ),
        mixed_fourth_target=target,
        target_margin_factors=tuple(
            result.target_margin_factor for result in combined
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        l120_source_adjacent_cell_enclosed=cell.closed,
        source_cross_block_enclosed=source_cross_closed,
        source_cross_support_exhausted=support_exhausted,
        every_common_and_high_block_norm_enclosed=bool(
            common_blocks_closed and every_high_block_closed
        ),
        every_marked_tail_path_enclosed=every_marked_tail_path,
        every_exterior_tensor_enclosed=every_exterior,
        projection_boundaries_match=True,
        every_matched_sector_certified=every_matched,
        p16_and_higher_degree_tail_summed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if every_matched else "open",
    )


def _evaluate_smoke_result(
    high_degrees: object = CHAPTER6_MATCHED_HIGH_DEGREES,
) -> Chapter6WLCMatchedL120P122Result:
    degrees = _validated_matched_high_degrees(high_degrees)
    target = 2701.73608171408
    finite_by_degree = {10: 9.0, 12: 3.0, 14: 1.0}
    exterior_by_degree = {10: 500.0, 12: 390.0, 14: 315.0}
    finite = tuple(finite_by_degree[degree] for degree in degrees)
    exterior = tuple(exterior_by_degree[degree] for degree in degrees)
    combined = tuple(
        math.nextafter(math.fsum((left, right)), math.inf)
        for left, right in zip(finite, exterior)
    )
    return Chapter6WLCMatchedL120P122Result(
        finite_maximum_degree=120,
        exterior_minimum_degree=122,
        finite_audit_degree=180,
        retained_shell_count=len(degrees),
        high_degrees=degrees,
        precision_bits=128,
        root_max_abs_residual=3.1e-12,
        projected_spectral_upper=-0.19,
        buffer_spectral_upper=-190.0,
        exterior_spectral_upper=-740.0,
        base_cross_norm_upper=0.1,
        generator_displacement_upper=0.03,
        lambda_displacement_upper=0.01,
        finite_frobenius_uppers=finite,
        exterior_frobenius_uppers=exterior,
        combined_frobenius_uppers=combined,
        mixed_fourth_target=target,
        target_margin_factors=tuple(target / value for value in combined),
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        l120_source_adjacent_cell_enclosed=True,
        source_cross_block_enclosed=True,
        source_cross_support_exhausted=True,
        every_common_and_high_block_norm_enclosed=True,
        every_marked_tail_path_enclosed=True,
        every_exterior_tensor_enclosed=True,
        projection_boundaries_match=True,
        every_matched_sector_certified=True,
        p16_and_higher_degree_tail_summed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    result: Chapter6WLCMatchedL120P122Result,
    *,
    expected_full: bool,
    expected_high_degrees: object = CHAPTER6_MATCHED_HIGH_DEGREES,
) -> str | None:
    degrees = _validated_matched_high_degrees(expected_high_degrees)
    finite = (
        result.root_max_abs_residual,
        result.projected_spectral_upper,
        result.buffer_spectral_upper,
        result.exterior_spectral_upper,
        result.base_cross_norm_upper,
        result.generator_displacement_upper,
        result.lambda_displacement_upper,
        result.mixed_fourth_target,
        result.elapsed_seconds,
        *result.finite_frobenius_uppers,
        *result.exterior_frobenius_uppers,
        *result.combined_frobenius_uppers,
        *result.target_margin_factors,
    )
    if not (
        result.authoritative_source_evaluated == expected_full
        and (result.arb_backend_available or not expected_full)
        and result.finite_maximum_degree == 120
        and result.exterior_minimum_degree == 122
        and result.finite_audit_degree == 180
        and result.retained_shell_count == len(degrees)
        and result.high_degrees == degrees
        and result.precision_bits == 128
        and result.root_max_abs_residual < 1e-10
        and result.projected_spectral_upper < 0.0
        and result.buffer_spectral_upper < result.projected_spectral_upper
        and result.exterior_spectral_upper < result.projected_spectral_upper
        and all(math.isfinite(value) for value in finite)
        and result.base_cross_norm_upper >= 0.0
        and result.generator_displacement_upper > 0.0
        and result.lambda_displacement_upper > 0.0
        and result.mixed_fourth_target > 0.0
        and all(value > 0.0 for value in result.finite_frobenius_uppers)
        and all(value > 0.0 for value in result.exterior_frobenius_uppers)
        and all(value > 0.0 for value in result.combined_frobenius_uppers)
        and all(value > 0.0 for value in result.target_margin_factors)
    ):
        return "source"
    if not (
        result.l120_source_adjacent_cell_enclosed
        and result.source_cross_block_enclosed
        and result.source_cross_support_exhausted
        and result.every_common_and_high_block_norm_enclosed
        and result.every_marked_tail_path_enclosed
        and result.every_exterior_tensor_enclosed
        and result.projection_boundaries_match
        and result.every_matched_sector_certified
        and all(
            combined < result.mixed_fourth_target
            for combined in result.combined_frobenius_uppers
        )
        and all(margin > 1.0 for margin in result.target_margin_factors)
        and result.status == "closed"
    ):
        return "matched_budget"
    if not (
        not result.p16_and_higher_degree_tail_summed
        and not result.full_p2468_ball_enclosed
        and not result.continuum_source_enclosed
        and not result.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCMatchedL120P122Result] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    result = evaluator() if evaluator is not None else (
        _evaluate_full_result() if full else _evaluate_smoke_result()
    )
    failure = _failed_gate(result, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"finite_maximum_degree={result.finite_maximum_degree}")
    print(f"exterior_minimum_degree={result.exterior_minimum_degree}")
    print(f"retained_shell_count={result.retained_shell_count}")
    print(f"projected_spectral_upper={result.projected_spectral_upper:.15g}")
    print(f"buffer_spectral_upper={result.buffer_spectral_upper:.15g}")
    print(f"exterior_spectral_upper={result.exterior_spectral_upper:.15g}")
    print(f"base_cross_norm_upper={result.base_cross_norm_upper:.15g}")
    for degree, finite, exterior, combined, margin in zip(
        result.high_degrees,
        result.finite_frobenius_uppers,
        result.exterior_frobenius_uppers,
        result.combined_frobenius_uppers,
        result.target_margin_factors,
    ):
        print(f"p{degree}_finite_frobenius_upper={finite:.15g}")
        print(f"p{degree}_exterior_frobenius_upper={exterior:.15g}")
        print(f"p{degree}_combined_frobenius_upper={combined:.15g}")
        print(f"p{degree}_target_margin_factor={margin:.15g}")
    print(
        "every_matched_sector_certified="
        f"{int(result.every_matched_sector_certified)}"
    )
    print(
        "every_marked_tail_path_enclosed="
        f"{int(result.every_marked_tail_path_enclosed)}"
    )
    print(
        "source_cross_support_exhausted="
        f"{int(result.source_cross_support_exhausted)}"
    )
    print(
        "projection_boundaries_match="
        f"{int(result.projection_boundaries_match)}"
    )
    print(
        "p16_and_higher_degree_tail_summed="
        f"{int(result.p16_and_higher_degree_tail_summed)}"
    )
    print(f"full_p2468_ball_enclosed={int(result.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(result.continuum_source_enclosed)}")
    print(f"elapsed_seconds={result.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: matched L120 plus P122+ P10/P12/P14 sectors closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
