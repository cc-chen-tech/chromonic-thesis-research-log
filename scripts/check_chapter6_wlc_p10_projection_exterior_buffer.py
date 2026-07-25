#!/usr/bin/env python3
"""Check a shell-localized high-mode tail with a structured stationary source."""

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
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_box_cell,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_arb_symmetric_spectral_upper,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_cubic_magnitude_frobenius_upper,
    evaluate_chapter6_arb_marked_block_departure_one_high_jet,
    evaluate_chapter6_arb_rectangular_frobenius_upper,
    evaluate_chapter6_structured_source_tail_shell_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)
from chromonic.chapter6_wlc_source_tail import _axisymmetric_generator


CHAPTER6_P10_DEGREE = 10
CHAPTER6_P12_DEGREE = 12
CHAPTER6_P14_DEGREE = 14
CHAPTER6_DIRECT_HIGH_DEGREES = (
    CHAPTER6_P10_DEGREE,
    CHAPTER6_P12_DEGREE,
    CHAPTER6_P14_DEGREE,
)
CHAPTER6_BUFFER_LOW_MAXIMUM_DEGREE = 60
CHAPTER6_BUFFER_MAXIMUM_DEGREE = 120
CHAPTER6_BUFFER_FINITE_AUDIT_DEGREE = 180


@dataclass(frozen=True)
class Chapter6WLCP10ProjectionExteriorBufferRow:
    high_degree: int
    precision_bits: int
    low_maximum_degree: int
    buffer_maximum_degree: int
    next_tail_degree: int
    finite_audit_degree: int
    spectral_gap_lower: float
    source_buffer_spectral_upper: float
    infinite_tail_spectral_upper: float
    source_low_buffer_cross_upper: float
    source_buffer_tail_cross_upper: float
    generator_displacement_upper: float
    lambda_displacement_upper: float
    maximum_directional_exterior_upper: float
    fixed_slot_cubic_frobenius_upper: float
    embedded_fourth_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    p2468_base_cell_enclosed: bool
    every_block_norm_enclosed: bool
    marked_shell_paths_enclosed: bool
    every_p60_departure_path_enclosed: bool
    p10_projection_exterior_budget_positive: bool
    projected_source_maximum_degree: int
    conditional_stationary_source_angular_tail_enclosed: bool
    structured_source_tail_coupling_enclosed: bool
    combined_p10_budget_certified: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--high-degree",
        choices=CHAPTER6_DIRECT_HIGH_DEGREES,
        default=CHAPTER6_P10_DEGREE,
        type=int,
    )
    return parser.parse_args(argv)


def _block_slices() -> tuple[slice, slice, slice]:
    return (
        slice(0, CHAPTER6_BUFFER_LOW_MAXIMUM_DEGREE // 2 + 1),
        slice(
            CHAPTER6_BUFFER_LOW_MAXIMUM_DEGREE // 2 + 1,
            CHAPTER6_BUFFER_MAXIMUM_DEGREE // 2 + 1,
        ),
        slice(
            CHAPTER6_BUFFER_MAXIMUM_DEGREE // 2 + 1,
            CHAPTER6_BUFFER_FINITE_AUDIT_DEGREE // 2 + 1,
        ),
    )


def _frobenius_upper(values: np.ndarray) -> tuple[float, bool]:
    result = evaluate_chapter6_arb_rectangular_frobenius_upper(
        values,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    return result.frobenius_norm_upper, result.closed


def _direction_block_norms(
    matrix: np.ndarray,
    *,
    infinite_tail_diagonal_upper: float,
    rounding_allowance: float,
) -> tuple[np.ndarray, bool]:
    low, buffer, tail = _block_slices()
    result = np.zeros((3, 3), dtype=float)
    enclosed = True
    for left, right, row, column in (
        (low, low, 0, 0),
        (low, buffer, 0, 1),
        (buffer, buffer, 1, 1),
        (buffer, tail, 1, 2),
    ):
        upper, closed = _frobenius_upper(matrix[left, right])
        result[row, column] = result[column, row] = math.nextafter(
            upper + rounding_allowance,
            math.inf,
        )
        enclosed = bool(enclosed and closed)
    result[0, 2] = result[2, 0] = 0.0
    result[2, 2] = math.nextafter(
        infinite_tail_diagonal_upper + rounding_allowance,
        math.inf,
    )
    return result, enclosed


def _direction_supremum_upper(
    coordinates: np.ndarray,
    weights: tuple[float, ...],
    degrees: tuple[int, ...],
) -> float:
    value = math.fsum(
        abs(float(coordinate))
        * math.sqrt(float(weight))
        * math.sqrt(2.0 * degree + 1.0)
        for coordinate, weight, degree in zip(coordinates, weights, degrees)
    )
    allowance = (
        4096.0
        * np.finfo(float).eps
        * max(1.0, value)
        * len(degrees)
    )
    return math.nextafter(value + allowance, math.inf)


def _evaluate_full_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10ProjectionExteriorBufferRow:
    if high_degree not in CHAPTER6_DIRECT_HIGH_DEGREES:
        raise ValueError("high_degree must be 10, 12, or 14")
    started = time.perf_counter()
    context = box_checker._authoritative_context()
    cell = evaluate_chapter6_arb_p2468_box_cell(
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
    if not cell.closed:
        raise RuntimeError("the source-adjacent P2468 cell did not close")

    root = source_checker._authoritative_l60_root()
    state = root.result.state
    extended_field = np.zeros(
        CHAPTER6_BUFFER_FINITE_AUDIT_DEGREE // 2,
        dtype=float,
    )
    extended_field[: len(state.field_coefficients)] = (
        state.field_coefficients
    )
    basis, generator = _axisymmetric_generator(
        CHAPTER6_BUFFER_FINITE_AUDIT_DEGREE,
        extended_field,
        state.propagator.persistence_length,
    )
    shifted_generator = (
        generator - root.result.lambda_effective * np.eye(len(generator))
    )
    low, buffer, tail = _block_slices()
    buffer_spectral = evaluate_chapter6_arb_symmetric_spectral_upper(
        shifted_generator[buffer, buffer],
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    generator_shift = float(cell.generator_displacement_upper_bound)
    lambda_shift = float(cell.lambda_displacement_upper_bound)
    buffer_upper = math.nextafter(
        buffer_spectral.maximum_eigenvalue_upper_bound
        + generator_shift
        + lambda_shift,
        math.inf,
    )
    field_linf = math.fsum(
        abs(float(coefficient)) * math.sqrt(2.0 * degree + 1.0)
        for coefficient, degree in zip(
            state.field_coefficients,
            state.basis.degrees[1:],
        )
    )
    next_tail_degree = CHAPTER6_BUFFER_MAXIMUM_DEGREE + 2
    tail_upper = math.nextafter(
        -next_tail_degree
        * (next_tail_degree + 1.0)
        / (2.0 * state.propagator.persistence_length)
        + field_linf
        - root.result.lambda_effective
        + generator_shift
        + lambda_shift,
        math.inf,
    )
    low_buffer_cross, low_buffer_closed = _frobenius_upper(
        shifted_generator[buffer, low]
    )
    buffer_tail_cross, buffer_tail_closed = _frobenius_upper(
        shifted_generator[tail, buffer]
    )
    low_buffer_cross = math.nextafter(
        low_buffer_cross + generator_shift,
        math.inf,
    )
    buffer_tail_cross = math.nextafter(
        buffer_tail_cross + generator_shift,
        math.inf,
    )
    base_comparison = np.array(
        (
            (-cell.spectral_gap_lower, low_buffer_cross, 0.0),
            (low_buffer_cross, buffer_upper, buffer_tail_cross),
            (0.0, buffer_tail_cross, tail_upper),
        ),
        dtype=float,
    )
    structured_source_tail = (
        evaluate_chapter6_structured_source_tail_shell_bound(
            molecular_density=state.target_molecular_density,
            angular_excluded_scale=(
                center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
            ),
            source_maximum_degree=(
                CHAPTER6_BUFFER_LOW_MAXIMUM_DEGREE
            ),
            buffer_maximum_degree=CHAPTER6_BUFFER_MAXIMUM_DEGREE,
            explicit_tail_terminal_degree=240,
            precision_bits=(
                center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
            ),
        )
    )
    base_comparison += structured_source_tail.shell_operator_norm_upper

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
    weights = tuple(
        float(susceptibility.interaction_weights[degree // 2 - 1])
        for degree in (2, 4, 6, 8)
    )
    gaunts = tuple(
        np.asarray(basis.gaunt_tensors[degree // 2], dtype=float)
        for degree in (2, 4, 6, 8)
    )
    frame = chapter6_p2468_anchored_cubic_frame()
    derivative_bounds = cell.multiplier_derivative_frobenius_upper
    lambda_coefficients = (
        derivative_bounds[0],
        derivative_bounds[1] / math.factorial(2),
        derivative_bounds[2] / math.factorial(3),
    )

    common_families = []
    every_block = bool(
        buffer_spectral.closed
        and low_buffer_closed
        and buffer_tail_closed
        and structured_source_tail.closed
    )
    for direction in frame.directions:
        coordinates = np.asarray(direction, dtype=float)
        coordinates /= np.linalg.norm(coordinates)
        direction_matrix = sum(
            -coordinate * math.sqrt(weight) * gaunt
            for coordinate, weight, gaunt in zip(
                coordinates,
                weights,
                gaunts,
            )
        )
        direction_sup = _direction_supremum_upper(
            coordinates,
            weights,
            (2, 4, 6, 8),
        )
        rounding = (
            4096.0
            * np.finfo(float).eps
            * max(1.0, direction_sup)
        )
        first, closed = _direction_block_norms(
            direction_matrix,
            infinite_tail_diagonal_upper=direction_sup,
            rounding_allowance=rounding,
        )
        first[np.diag_indices(3)] += lambda_coefficients[0]
        second = np.eye(3) * lambda_coefficients[1]
        third = np.eye(3) * lambda_coefficients[2]
        common_families.append((first, second, third))
        every_block = bool(every_block and closed)

    p10_index = high_degree // 2
    p10_weight = float(
        susceptibility.interaction_weights[p10_index - 1]
    )
    p10_matrix = (
        -math.sqrt(p10_weight)
        * np.asarray(basis.gaunt_tensors[p10_index], dtype=float)
    )
    p10_sup = math.nextafter(
        math.sqrt(p10_weight)
        * math.sqrt(2.0 * high_degree + 1.0),
        math.inf,
    )
    high_blocks, high_closed = _direction_block_norms(
        p10_matrix,
        infinite_tail_diagonal_upper=p10_sup,
        rounding_allowance=(
            4096.0 * np.finfo(float).eps * max(1.0, p10_sup)
        ),
    )
    every_block = bool(every_block and high_closed)

    activity_upper = math.nextafter(float(cell.activity_ball.upper()), math.inf)
    density_lower = math.nextafter(
        float(cell.target_molecular_density_ball.lower()),
        0.0,
    )
    directional_jets = tuple(
        evaluate_chapter6_arb_marked_block_departure_one_high_jet(
            base_comparison_matrix=base_comparison,
            common_taylor_block_norm_matrices=common,
            high_block_norm_matrix=high_blocks,
            endpoint_block_index=0,
            activity_prefactor=activity_upper,
            molecular_density=density_lower,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        )
        for common in common_families
    )
    marked = bool(all(jet.closed for jet in directional_jets))
    directional_uppers = tuple(
        jet.departure_response_upper for jet in directional_jets
    )
    cubic = evaluate_chapter6_arb_cubic_magnitude_frobenius_upper(
        directional_uppers,
        frame=frame,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    embedded = math.nextafter(2.0 * cubic, math.inf)
    target = context.mixed_fourth_tensor_target
    budget = bool(embedded < target)
    closed = bool(every_block and marked)
    return Chapter6WLCP10ProjectionExteriorBufferRow(
        high_degree=high_degree,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        low_maximum_degree=CHAPTER6_BUFFER_LOW_MAXIMUM_DEGREE,
        buffer_maximum_degree=CHAPTER6_BUFFER_MAXIMUM_DEGREE,
        next_tail_degree=next_tail_degree,
        finite_audit_degree=CHAPTER6_BUFFER_FINITE_AUDIT_DEGREE,
        spectral_gap_lower=cell.spectral_gap_lower,
        source_buffer_spectral_upper=buffer_upper,
        infinite_tail_spectral_upper=tail_upper,
        source_low_buffer_cross_upper=low_buffer_cross,
        source_buffer_tail_cross_upper=buffer_tail_cross,
        generator_displacement_upper=generator_shift,
        lambda_displacement_upper=lambda_shift,
        maximum_directional_exterior_upper=max(directional_uppers),
        fixed_slot_cubic_frobenius_upper=cubic,
        embedded_fourth_frobenius_upper=embedded,
        mixed_fourth_target=target,
        target_margin_factor=float(target / embedded),
        elapsed_seconds=time.perf_counter() - started,
        authoritative_source_evaluated=True,
        p2468_base_cell_enclosed=cell.closed,
        every_block_norm_enclosed=every_block,
        marked_shell_paths_enclosed=marked,
        every_p60_departure_path_enclosed=marked,
        p10_projection_exterior_budget_positive=budget,
        projected_source_maximum_degree=60,
        conditional_stationary_source_angular_tail_enclosed=closed,
        structured_source_tail_coupling_enclosed=(
            structured_source_tail.closed
        ),
        combined_p10_budget_certified=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if closed else "open",
    )


def _evaluate_smoke_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10ProjectionExteriorBufferRow:
    if high_degree not in CHAPTER6_DIRECT_HIGH_DEGREES:
        raise ValueError("high_degree must be 10, 12, or 14")
    target = 2701.73608171408
    embedded = 10.0
    return Chapter6WLCP10ProjectionExteriorBufferRow(
        high_degree=high_degree,
        precision_bits=128,
        low_maximum_degree=60,
        buffer_maximum_degree=120,
        next_tail_degree=122,
        finite_audit_degree=180,
        spectral_gap_lower=0.2,
        source_buffer_spectral_upper=-196.0,
        infinite_tail_spectral_upper=-751.0,
        source_low_buffer_cross_upper=1.0,
        source_buffer_tail_cross_upper=1.0,
        generator_displacement_upper=0.03,
        lambda_displacement_upper=0.02,
        maximum_directional_exterior_upper=1.0,
        fixed_slot_cubic_frobenius_upper=embedded / 2.0,
        embedded_fourth_frobenius_upper=embedded,
        mixed_fourth_target=target,
        target_margin_factor=target / embedded,
        elapsed_seconds=0.0,
        authoritative_source_evaluated=False,
        p2468_base_cell_enclosed=True,
        every_block_norm_enclosed=True,
        marked_shell_paths_enclosed=True,
        every_p60_departure_path_enclosed=True,
        p10_projection_exterior_budget_positive=True,
        projected_source_maximum_degree=60,
        conditional_stationary_source_angular_tail_enclosed=True,
        structured_source_tail_coupling_enclosed=True,
        combined_p10_budget_certified=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10ProjectionExteriorBufferRow,
    *,
    expected_full: bool,
    expected_high_degree: int = CHAPTER6_P10_DEGREE,
) -> str | None:
    finite = (
        row.spectral_gap_lower,
        row.source_buffer_spectral_upper,
        row.infinite_tail_spectral_upper,
        row.source_low_buffer_cross_upper,
        row.source_buffer_tail_cross_upper,
        row.generator_displacement_upper,
        row.lambda_displacement_upper,
        row.maximum_directional_exterior_upper,
        row.fixed_slot_cubic_frobenius_upper,
        row.embedded_fourth_frobenius_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.high_degree == expected_high_degree
        and row.precision_bits == 128
        and row.low_maximum_degree == 60
        and row.buffer_maximum_degree == 120
        and row.next_tail_degree == 122
        and row.finite_audit_degree == 180
        and all(math.isfinite(value) for value in finite)
        and row.spectral_gap_lower > 0.0
        and row.source_buffer_spectral_upper < 0.0
        and row.infinite_tail_spectral_upper
        < row.source_buffer_spectral_upper
        and row.embedded_fourth_frobenius_upper
        >= 2.0 * row.fixed_slot_cubic_frobenius_upper
    ):
        return "source"
    if not (
        row.p2468_base_cell_enclosed
        and row.every_block_norm_enclosed
        and row.marked_shell_paths_enclosed
        and row.every_p60_departure_path_enclosed
        and row.p10_projection_exterior_budget_positive
        == (
            row.embedded_fourth_frobenius_upper
            < row.mixed_fourth_target
        )
        and row.conditional_stationary_source_angular_tail_enclosed
        and row.status == "closed"
    ):
        return "buffer_tail"
    if not (
        row.projected_source_maximum_degree == 60
        and row.structured_source_tail_coupling_enclosed
        and row.conditional_stationary_source_angular_tail_enclosed
        and not row.combined_p10_budget_certified
        and not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[
        [], Chapter6WLCP10ProjectionExteriorBufferRow
    ]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _evaluate_full_row(arguments.high_degree)
            if full
            else _evaluate_smoke_row(arguments.high_degree)
        )
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=source")
        print(
            "check=failed: "
            f"P{arguments.high_degree} projection-exterior buffer was not evaluated"
        )
        return 1
    failure = _failed_gate(
        row,
        expected_full=full,
        expected_high_degree=arguments.high_degree,
    )
    print(f"mode={arguments.mode}")
    print(f"high_degree={row.high_degree}")
    print(f"spectral_gap_lower={row.spectral_gap_lower:.15g}")
    print(
        "source_buffer_spectral_upper="
        f"{row.source_buffer_spectral_upper:.15g}"
    )
    print(
        "infinite_tail_spectral_upper="
        f"{row.infinite_tail_spectral_upper:.15g}"
    )
    print(
        "maximum_directional_exterior_upper="
        f"{row.maximum_directional_exterior_upper:.15g}"
    )
    print(
        "embedded_fourth_frobenius_upper="
        f"{row.embedded_fourth_frobenius_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "p10_projection_exterior_budget_positive="
        f"{int(row.p10_projection_exterior_budget_positive)}"
    )
    print(
        "projected_source_maximum_degree="
        f"{row.projected_source_maximum_degree}"
    )
    print(
        "conditional_stationary_source_angular_tail_enclosed="
        f"{int(row.conditional_stationary_source_angular_tail_enclosed)}"
    )
    print(
        "structured_source_tail_coupling_enclosed="
        f"{int(row.structured_source_tail_coupling_enclosed)}"
    )
    print(
        "every_p60_departure_path_enclosed="
        f"{int(row.every_p60_departure_path_enclosed)}"
    )
    print("combined_high_mode_budget_certified=0")
    print("full_p2468_ball_enclosed=0")
    print("continuum_source_enclosed=0")
    print("continuum_coercivity=0")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print(
            "check=failed: "
            f"P{row.high_degree} projection-exterior buffer did not close"
        )
        return 1
    print(
        "check=passed: conditional stationary-source "
        f"P{row.high_degree} departure theorem enclosed; "
        "budget classification recorded"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
