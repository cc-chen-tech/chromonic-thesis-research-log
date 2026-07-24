#!/usr/bin/env python3
"""Check the quadratic block-minmax gap for the Chapter 6 WLC source."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_high_resolvent import (
    evaluate_chapter6_wlc_sharp_source_gap,
)
from chromonic.chapter6_wlc_source_tail import (
    evaluate_chapter6_projected_generator_isolation,
)


CHAPTER6_SHARP_GAP_TAIL_SPLIT_DEGREE = 120
CHAPTER6_SHARP_GAP_OPERATOR_BALL_RADIUS = 0.025


@dataclass(frozen=True)
class Chapter6WLCSharpSourceGapRow:
    source_maximum_degree: int
    tail_split_degree: int
    finite_dimension: int
    root_max_abs_residual: float
    finite_principal_eigenvalue_lower_bound: float
    finite_second_eigenvalue_upper_bound: float
    tail_block_spectral_upper_bound: float
    finite_tail_cross_norm_upper: float
    known_source_second_eigenvalue_upper_bound: float
    quadratic_cross_penalty: float
    known_source_gap_lower_bound: float
    source_potential_uncertainty: float
    exact_source_gap_lower_bound: float
    operator_ball_radius: float
    old_uniform_ball_gap_lower: float
    uniform_ball_gap_lower: float
    gap_improvement_factor: float
    authoritative_source_evaluated: bool
    finite_spectrum_certified: bool
    tail_block_enclosed: bool
    quadratic_cross_penalty_used: bool
    conditional_only: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCSharpSourceGapRow:
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    isolation = evaluate_chapter6_projected_generator_isolation(
        maximum_degree=int(state.basis.maximum_degree),
        field_coefficients=state.field_coefficients,
        molecular_density=state.target_molecular_density,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        persistence_length=state.propagator.persistence_length,
        lambda_effective=root.result.lambda_effective,
    )
    sharp = evaluate_chapter6_wlc_sharp_source_gap(
        isolation,
        field_coefficients=state.field_coefficients,
        tail_split_degree=CHAPTER6_SHARP_GAP_TAIL_SPLIT_DEGREE,
        operator_ball_radius=CHAPTER6_SHARP_GAP_OPERATOR_BALL_RADIUS,
    )
    old_uniform = float(
        isolation.conditional_exact_gap_lower_bound
        - 2.0 * CHAPTER6_SHARP_GAP_OPERATOR_BALL_RADIUS
    )
    return Chapter6WLCSharpSourceGapRow(
        source_maximum_degree=sharp.source_maximum_degree,
        tail_split_degree=sharp.tail_split_degree,
        finite_dimension=sharp.finite_dimension,
        root_max_abs_residual=float(root.result.max_abs_residual),
        finite_principal_eigenvalue_lower_bound=(
            sharp.finite_principal_eigenvalue_lower_bound
        ),
        finite_second_eigenvalue_upper_bound=(
            sharp.finite_second_eigenvalue_upper_bound
        ),
        tail_block_spectral_upper_bound=(
            sharp.tail_block_spectral_upper_bound
        ),
        finite_tail_cross_norm_upper=(
            sharp.finite_tail_cross_norm_upper
        ),
        known_source_second_eigenvalue_upper_bound=(
            sharp.known_source_second_eigenvalue_upper_bound
        ),
        quadratic_cross_penalty=float(
            sharp.known_source_second_eigenvalue_upper_bound
            - sharp.finite_second_eigenvalue_upper_bound
        ),
        known_source_gap_lower_bound=sharp.known_source_gap_lower_bound,
        source_potential_uncertainty=sharp.source_potential_uncertainty,
        exact_source_gap_lower_bound=sharp.exact_source_gap_lower_bound,
        operator_ball_radius=sharp.operator_ball_radius,
        old_uniform_ball_gap_lower=old_uniform,
        uniform_ball_gap_lower=sharp.uniform_ball_gap_lower_bound,
        gap_improvement_factor=float(
            sharp.uniform_ball_gap_lower_bound / old_uniform
        ),
        authoritative_source_evaluated=True,
        finite_spectrum_certified=sharp.finite_spectrum_certified,
        tail_block_enclosed=sharp.tail_block_enclosed,
        quadratic_cross_penalty_used=sharp.quadratic_cross_penalty_used,
        conditional_only=sharp.conditional_only,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if sharp.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCSharpSourceGapRow:
    return Chapter6WLCSharpSourceGapRow(
        source_maximum_degree=60,
        tail_split_degree=120,
        finite_dimension=61,
        root_max_abs_residual=4.013968355991562e-13,
        finite_principal_eigenvalue_lower_bound=1.6400724307796002,
        finite_second_eigenvalue_upper_bound=0.09476542768026115,
        tail_block_spectral_upper_bound=-747.7492957348687,
        finite_tail_cross_norm_upper=0.9714224860241314,
        known_source_second_eigenvalue_upper_bound=0.09602726835419163,
        quadratic_cross_penalty=0.00126184067393048,
        known_source_gap_lower_bound=1.5440451624254083,
        source_potential_uncertainty=0.06251809076568367,
        exact_source_gap_lower_bound=1.4190089808940407,
        operator_ball_radius=0.025,
        old_uniform_ball_gap_lower=0.4671265456753268,
        uniform_ball_gap_lower=1.3690089808940404,
        gap_improvement_factor=2.930702615775895,
        authoritative_source_evaluated=False,
        finite_spectrum_certified=True,
        tail_block_enclosed=True,
        quadratic_cross_penalty_used=True,
        conditional_only=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCSharpSourceGapRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.finite_principal_eigenvalue_lower_bound,
        row.finite_second_eigenvalue_upper_bound,
        row.tail_block_spectral_upper_bound,
        row.finite_tail_cross_norm_upper,
        row.known_source_second_eigenvalue_upper_bound,
        row.quadratic_cross_penalty,
        row.known_source_gap_lower_bound,
        row.source_potential_uncertainty,
        row.exact_source_gap_lower_bound,
        row.operator_ball_radius,
        row.old_uniform_ball_gap_lower,
        row.uniform_ball_gap_lower,
        row.gap_improvement_factor,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.source_maximum_degree == 60
        and row.tail_split_degree == CHAPTER6_SHARP_GAP_TAIL_SPLIT_DEGREE
        and row.finite_dimension == 61
        and row.root_max_abs_residual < 1e-10
        and all(math.isfinite(value) for value in scalars)
    ):
        return "source"
    if not (
        row.finite_spectrum_certified
        and row.tail_block_enclosed
        and row.quadratic_cross_penalty_used
        and row.finite_principal_eigenvalue_lower_bound
        > row.known_source_second_eigenvalue_upper_bound
        > row.finite_second_eigenvalue_upper_bound
        > row.tail_block_spectral_upper_bound
        and 0.0
        < row.quadratic_cross_penalty
        < row.finite_tail_cross_norm_upper
    ):
        return "block_minmax"
    if not (
        math.isclose(
            row.known_source_gap_lower_bound,
            row.finite_principal_eigenvalue_lower_bound
            - row.known_source_second_eigenvalue_upper_bound,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.exact_source_gap_lower_bound,
            row.known_source_gap_lower_bound
            - 2.0 * row.source_potential_uncertainty,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.uniform_ball_gap_lower,
            row.exact_source_gap_lower_bound
            - 2.0 * row.operator_ball_radius,
            rel_tol=2e-15,
        )
        and row.uniform_ball_gap_lower > row.old_uniform_ball_gap_lower > 0.0
        and row.gap_improvement_factor > 2.0
    ):
        return "gap"
    if not (
        row.conditional_only
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCSharpSourceGapRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(
        "finite_principal_eigenvalue_lower_bound="
        f"{row.finite_principal_eigenvalue_lower_bound:.12g}"
    )
    print(
        "finite_second_eigenvalue_upper_bound="
        f"{row.finite_second_eigenvalue_upper_bound:.12g}"
    )
    print(
        "finite_tail_cross_norm_upper="
        f"{row.finite_tail_cross_norm_upper:.12g}"
    )
    print(
        "quadratic_cross_penalty="
        f"{row.quadratic_cross_penalty:.12g}"
    )
    print(
        "known_source_gap_lower_bound="
        f"{row.known_source_gap_lower_bound:.12g}"
    )
    print(
        "exact_source_gap_lower_bound="
        f"{row.exact_source_gap_lower_bound:.12g}"
    )
    print(
        "old_uniform_ball_gap_lower="
        f"{row.old_uniform_ball_gap_lower:.12g}"
    )
    print(
        "uniform_ball_gap_lower="
        f"{row.uniform_ball_gap_lower:.12g}"
    )
    print(
        "gap_improvement_factor="
        f"{row.gap_improvement_factor:.12g}"
    )
    print(
        "quadratic_cross_penalty_used="
        f"{int(row.quadratic_cross_penalty_used)}"
    )
    print(
        "continuum_source_enclosed="
        f"{int(row.continuum_source_enclosed)}"
    )
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: sharp Chapter 6 source gap closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
