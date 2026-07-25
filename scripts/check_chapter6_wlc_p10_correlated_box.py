#!/usr/bin/env python3
"""Check a correlated high-mode response on one source-adjacent P2468 box."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from numbers import Integral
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

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_correlated_box_cell,
    evaluate_chapter6_arb_p2468_correlated_high_cell,
)
from chromonic.odf import axisymmetric_grid
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


CHAPTER6_P10_DEGREE = 10
CHAPTER6_P12_DEGREE = 12
CHAPTER6_P14_DEGREE = 14
CHAPTER6_DIRECT_HIGH_MAXIMUM_DEGREE = 240
CHAPTER6_DIRECT_HIGH_DEGREES = tuple(
    range(CHAPTER6_P10_DEGREE, CHAPTER6_DIRECT_HIGH_MAXIMUM_DEGREE + 1, 2)
)


@dataclass(frozen=True)
class Chapter6WLCP10CorrelatedBoxRow:
    high_degree: int
    precision_bits: int
    base_direction_count: int
    correlated_direction_count: int
    spectral_gap_lower: float
    p10_correlated_frobenius_upper: float
    maximum_directional_response_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_base_cell_enclosed: bool
    correlated_common_paths_enclosed: bool
    p10_direction_input_enclosed: bool
    p10_correlated_one_high_tensor_enclosed: bool
    p10_source_adjacent_budget_positive: bool
    finite_angular_projection_only: bool
    omitted_high_coupling_enclosed: bool
    p10_full_p2468_ball_enclosed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _validated_high_degrees(values: object) -> tuple[int, ...]:
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("high degrees must be a sequence") from error
    if not raw:
        raise ValueError("high degrees must not be empty")
    degrees = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("each high degree must be an even integer")
        degree = int(value)
        if degree not in CHAPTER6_DIRECT_HIGH_DEGREES:
            raise ValueError("each high degree must be even and between 10 and 240")
        degrees.append(degree)
    result = tuple(degrees)
    if tuple(sorted(set(result))) != result:
        raise ValueError("high degrees must be strictly increasing")
    return result


def _restricted_high_gaunt_matrices(
    source_basis: object,
    high_degrees: object,
) -> tuple[np.ndarray, ...]:
    """Build only the high-by-source-by-source Gaunt slices that are used."""

    degrees = _validated_high_degrees(high_degrees)
    source_degrees = np.asarray(source_basis.degrees, dtype=int)
    source_dimension = len(source_degrees)
    source_maximum = int(source_basis.maximum_degree)
    matrices: list[np.ndarray | None] = [None] * len(degrees)
    unresolved = []
    for position, degree in enumerate(degrees):
        if degree <= source_maximum:
            matrices[position] = np.asarray(
                source_basis.gaunt_tensors[
                    degree // 2,
                    :source_dimension,
                    :source_dimension,
                ],
                dtype=float,
            )
        else:
            unresolved.append((position, degree))
    if unresolved:
        maximum_degree = max(degree for _, degree in unresolved)
        quadrature_points = max(512, 8 * maximum_degree + 8)
        grid = axisymmetric_grid(quadrature_points)
        source_vander = np.polynomial.legendre.legvander(
            grid.nodes,
            source_maximum,
        )
        source_values = (
            source_vander[:, source_degrees]
            * np.sqrt(2.0 * source_degrees + 1.0)
        ).T
        unresolved_degrees = np.asarray(
            [degree for _, degree in unresolved],
            dtype=int,
        )
        high_vander = np.polynomial.legendre.legvander(
            grid.nodes,
            maximum_degree,
        )
        high_values = (
            high_vander[:, unresolved_degrees]
            * np.sqrt(2.0 * unresolved_degrees + 1.0)
        ).T
        restricted = np.einsum(
            "kx,ix,jx,x->kij",
            high_values,
            source_values,
            source_values,
            grid.weights,
            optimize=True,
        )
        for (position, _), matrix in zip(unresolved, restricted):
            matrices[position] = matrix
    if any(matrix is None for matrix in matrices):
        raise RuntimeError("every restricted high Gaunt matrix must be built")
    return tuple(np.asarray(matrix, dtype=float) for matrix in matrices)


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


def _evaluate_full_rows(
    high_degrees: object,
) -> tuple[Chapter6WLCP10CorrelatedBoxRow, ...]:
    return _evaluate_root_rows(
        source_checker._authoritative_l60_root(),
        high_degrees,
    )


def _evaluate_root_rows(
    root: object,
    high_degrees: object,
) -> tuple[Chapter6WLCP10CorrelatedBoxRow, ...]:
    _, _, rows = _evaluate_root_batch(root, high_degrees)
    return rows


def _evaluate_root_batch(
    root: object,
    high_degrees: object,
) -> tuple[object, object, tuple[Chapter6WLCP10CorrelatedBoxRow, ...]]:
    degrees = _validated_high_degrees(high_degrees)
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if not getattr(root, "converged", False):
        raise ValueError("the source root must be converged")
    started = time.perf_counter()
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
        lambda_domain_radius=(
            box_checker.CHAPTER6_P2468_BOX_LAMBDA_RADIUS
        ),
        reference_spectral_gap=context.reference_spectral_gap,
        source_lambda=context.source_lambda,
        affine_multiplier_slopes=context.affine_multiplier_slopes,
        multiplier_taylor=context.multiplier_taylor,
        frame=context.frame,
        length_cutoff=200,
        exact_infinite_length=False,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )

    source_basis = root.result.state.basis
    high_gaunt_matrices = _restricted_high_gaunt_matrices(
        source_basis,
        degrees,
    )
    density = float(root.result.state.target_molecular_density)
    excluded = float(center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE)
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    rows = []
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        for high_degree, gaunt in zip(degrees, high_gaunt_matrices):
            weight = float(
                2.0
                * excluded
                * density
                * (
                    -chapter6_onsager_even_eigenvalue_closed_form(
                        high_degree
                    )
                )
            )
            high_direction = (
                _arb_matrix_from_binary64(gaunt, arb_mat)
                * (-chapter6_enclose_binary64(weight).sqrt())
            )
            high_input = bool(
                all(
                    high_direction[row, column].is_finite()
                    for row in range(high_direction.nrows())
                    for column in range(high_direction.ncols())
                )
            )
            correlated = evaluate_chapter6_arb_p2468_correlated_high_cell(
                cell,
                high_direction_ball=high_direction,
            )
            upper = correlated.embedded_fourth_frobenius_upper
            target = context.mixed_fourth_tensor_target
            budget = bool(upper < target)
            rows.append(
                Chapter6WLCP10CorrelatedBoxRow(
                    high_degree=high_degree,
                    precision_bits=(
                        center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
                    ),
                    base_direction_count=context.frame.component_count,
                    correlated_direction_count=correlated.direction_count,
                    spectral_gap_lower=cell.spectral_gap_lower,
                    p10_correlated_frobenius_upper=upper,
                    maximum_directional_response_upper=(
                        correlated.maximum_directional_response_upper
                    ),
                    mixed_fourth_target=target,
                    target_margin_factor=float(target / upper),
                    elapsed_seconds=time.perf_counter() - started,
                    arb_backend_available=True,
                    authoritative_source_evaluated=True,
                    p2468_base_cell_enclosed=cell.closed,
                    correlated_common_paths_enclosed=(
                        cell.correlated_common_paths_enclosed
                    ),
                    p10_direction_input_enclosed=high_input,
                    p10_correlated_one_high_tensor_enclosed=correlated.closed,
                    p10_source_adjacent_budget_positive=budget,
                    finite_angular_projection_only=True,
                    omitted_high_coupling_enclosed=False,
                    p10_full_p2468_ball_enclosed=False,
                    fixed_mass_tensor_certified=False,
                    continuum_source_enclosed=False,
                    continuum_coercivity=False,
                    status=(
                        "closed" if correlated.closed and budget else "open"
                    ),
                )
            )
    finally:
        ctx.prec = previous
    return context, cell, tuple(rows)


def _evaluate_full_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10CorrelatedBoxRow:
    return _evaluate_full_rows((high_degree,))[0]


def _evaluate_smoke_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10CorrelatedBoxRow:
    high_degree = _validated_high_degrees((high_degree,))[0]
    upper = 1200.0
    target = 2701.73608171408
    return Chapter6WLCP10CorrelatedBoxRow(
        high_degree=high_degree,
        precision_bits=128,
        base_direction_count=35,
        correlated_direction_count=20,
        spectral_gap_lower=0.199941992450403,
        p10_correlated_frobenius_upper=upper,
        maximum_directional_response_upper=800.0,
        mixed_fourth_target=target,
        target_margin_factor=target / upper,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p2468_base_cell_enclosed=True,
        correlated_common_paths_enclosed=True,
        p10_direction_input_enclosed=True,
        p10_correlated_one_high_tensor_enclosed=True,
        p10_source_adjacent_budget_positive=True,
        finite_angular_projection_only=True,
        omitted_high_coupling_enclosed=False,
        p10_full_p2468_ball_enclosed=False,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10CorrelatedBoxRow,
    *,
    expected_full: bool,
    expected_high_degree: int = CHAPTER6_P10_DEGREE,
) -> str | None:
    finite = (
        row.spectral_gap_lower,
        row.p10_correlated_frobenius_upper,
        row.maximum_directional_response_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.high_degree == expected_high_degree
        and row.precision_bits == 128
        and row.base_direction_count == 35
        and row.correlated_direction_count == 20
        and all(math.isfinite(value) and value > 0.0 for value in finite)
    ):
        return "source"
    if not (
        row.p2468_base_cell_enclosed
        and row.correlated_common_paths_enclosed
        and row.p10_direction_input_enclosed
        and row.p10_correlated_one_high_tensor_enclosed
    ):
        return "correlated_tensor"
    if not (
        row.p10_correlated_frobenius_upper < row.mixed_fourth_target
        and row.target_margin_factor > 1.0
        and row.p10_source_adjacent_budget_positive
        and row.status == "closed"
    ):
        return "budget"
    if not (
        row.finite_angular_projection_only
        and not row.omitted_high_coupling_enclosed
        and not row.p10_full_p2468_ball_enclosed
        and not row.fixed_mass_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP10CorrelatedBoxRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(arguments.high_degree)
        if full
        else _evaluate_smoke_row(arguments.high_degree)
    )
    failure = _failed_gate(
        row,
        expected_full=full,
        expected_high_degree=arguments.high_degree,
    )
    print(f"mode={arguments.mode}")
    print(f"high_degree={row.high_degree}")
    print(
        "correlated_high_frobenius_upper="
        f"{row.p10_correlated_frobenius_upper:.15g}"
    )
    print(
        "maximum_directional_response_upper="
        f"{row.maximum_directional_response_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "source_adjacent_high_budget_positive="
        f"{int(row.p10_source_adjacent_budget_positive)}"
    )
    print(
        "p10_full_p2468_ball_enclosed="
        f"{int(row.p10_full_p2468_ball_enclosed)}"
    )
    print(
        "omitted_high_coupling_enclosed="
        f"{int(row.omitted_high_coupling_enclosed)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print(
        "check=passed: source-adjacent correlated "
        f"P{row.high_degree} box enclosed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
