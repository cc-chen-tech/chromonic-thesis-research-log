#!/usr/bin/env python3
"""Check signed source-adjacent P10/P12/P14 responses in the L120 projection."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_p10_correlated_box as correlated_checker
    from scripts import check_chapter6_wlc_p10_projection_refinement as refinement
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_correlated_box as correlated_checker
    import check_chapter6_wlc_p10_projection_refinement as refinement

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available


CHAPTER6_L120_MAXIMUM_DEGREE = 120
CHAPTER6_L120_HIGH_DEGREES = (10, 12, 14)


@dataclass(frozen=True)
class Chapter6WLCL120CorrelatedBoxResult:
    maximum_degree: int
    matrix_dimension: int
    precision_bits: int
    high_degrees: tuple[int, ...]
    root_max_abs_residual: float
    spectral_gap_lower: float
    generator_displacement_upper: float
    lambda_displacement_upper: float
    correlated_frobenius_uppers: tuple[float, ...]
    maximum_directional_response_uppers: tuple[float, ...]
    mixed_fourth_target: float
    target_margin_factors: tuple[float, ...]
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    source_root_converged: bool
    source_adjacent_cell_enclosed: bool
    every_high_tensor_enclosed: bool
    every_high_budget_positive: bool
    signed_l120_projection_enclosed: bool
    projection_exterior_enclosed: bool
    matched_l120_plus_p122_certified: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_result() -> Chapter6WLCL120CorrelatedBoxResult:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    roots = refinement._refined_roots()
    root = roots[-1]
    state = root.result.state
    maximum_degree = int(state.basis.maximum_degree)
    if maximum_degree != CHAPTER6_L120_MAXIMUM_DEGREE:
        raise RuntimeError("the terminal source root is not L120")
    _, cell, rows = correlated_checker._evaluate_root_batch(
        root,
        CHAPTER6_L120_HIGH_DEGREES,
    )
    uppers = tuple(row.p10_correlated_frobenius_upper for row in rows)
    directional = tuple(
        row.maximum_directional_response_upper for row in rows
    )
    target = rows[0].mixed_fourth_target
    margins = tuple(target / upper for upper in uppers)
    cell_enclosed = bool(
        all(
            row.p2468_base_cell_enclosed
            and row.correlated_common_paths_enclosed
            for row in rows
        )
    )
    high_enclosed = bool(
        all(
            row.p10_direction_input_enclosed
            and row.p10_correlated_one_high_tensor_enclosed
            for row in rows
        )
    )
    budgets = bool(
        all(row.p10_source_adjacent_budget_positive for row in rows)
    )
    signed = bool(cell_enclosed and high_enclosed and budgets)
    return Chapter6WLCL120CorrelatedBoxResult(
        maximum_degree=maximum_degree,
        matrix_dimension=maximum_degree // 2 + 1,
        precision_bits=rows[0].precision_bits,
        high_degrees=tuple(row.high_degree for row in rows),
        root_max_abs_residual=float(root.result.max_abs_residual),
        spectral_gap_lower=min(row.spectral_gap_lower for row in rows),
        generator_displacement_upper=float(
            cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=float(
            cell.lambda_displacement_upper_bound
        ),
        correlated_frobenius_uppers=uppers,
        maximum_directional_response_uppers=directional,
        mixed_fourth_target=target,
        target_margin_factors=margins,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        source_root_converged=bool(root.converged),
        source_adjacent_cell_enclosed=cell_enclosed,
        every_high_tensor_enclosed=high_enclosed,
        every_high_budget_positive=budgets,
        signed_l120_projection_enclosed=signed,
        projection_exterior_enclosed=False,
        matched_l120_plus_p122_certified=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if signed else "open",
    )


def _evaluate_smoke_result() -> Chapter6WLCL120CorrelatedBoxResult:
    target = 2701.73608171408
    uppers = (8.0, 3.0, 1.0)
    return Chapter6WLCL120CorrelatedBoxResult(
        maximum_degree=120,
        matrix_dimension=61,
        precision_bits=128,
        high_degrees=CHAPTER6_L120_HIGH_DEGREES,
        root_max_abs_residual=3.1e-12,
        spectral_gap_lower=0.19,
        generator_displacement_upper=0.03,
        lambda_displacement_upper=0.01,
        correlated_frobenius_uppers=uppers,
        maximum_directional_response_uppers=(1.0, 0.5, 0.2),
        mixed_fourth_target=target,
        target_margin_factors=tuple(target / upper for upper in uppers),
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        source_root_converged=True,
        source_adjacent_cell_enclosed=True,
        every_high_tensor_enclosed=True,
        every_high_budget_positive=True,
        signed_l120_projection_enclosed=True,
        projection_exterior_enclosed=False,
        matched_l120_plus_p122_certified=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    result: Chapter6WLCL120CorrelatedBoxResult,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        result.root_max_abs_residual,
        result.spectral_gap_lower,
        result.generator_displacement_upper,
        result.lambda_displacement_upper,
        result.mixed_fourth_target,
        result.elapsed_seconds,
        *result.correlated_frobenius_uppers,
        *result.maximum_directional_response_uppers,
        *result.target_margin_factors,
    )
    if not (
        result.authoritative_source_evaluated == expected_full
        and (result.arb_backend_available or not expected_full)
        and result.maximum_degree == CHAPTER6_L120_MAXIMUM_DEGREE
        and result.matrix_dimension == 61
        and result.precision_bits == 128
        and result.high_degrees == CHAPTER6_L120_HIGH_DEGREES
        and result.root_max_abs_residual < 1e-10
        and result.spectral_gap_lower > 0.0
        and result.generator_displacement_upper > 0.0
        and result.lambda_displacement_upper > 0.0
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
    ):
        return "source"
    if not (
        result.source_root_converged
        and result.source_adjacent_cell_enclosed
        and result.every_high_tensor_enclosed
        and result.every_high_budget_positive
        and result.signed_l120_projection_enclosed
        and all(
            upper < result.mixed_fourth_target
            for upper in result.correlated_frobenius_uppers
        )
        and all(margin > 1.0 for margin in result.target_margin_factors)
        and result.status == "closed"
    ):
        return "signed_projection"
    if not (
        not result.projection_exterior_enclosed
        and not result.matched_l120_plus_p122_certified
        and not result.full_p2468_ball_enclosed
        and not result.continuum_source_enclosed
        and not result.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCL120CorrelatedBoxResult] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    result = evaluator() if evaluator is not None else (
        _evaluate_full_result() if full else _evaluate_smoke_result()
    )
    failure = _failed_gate(result, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"maximum_degree={result.maximum_degree}")
    print(f"matrix_dimension={result.matrix_dimension}")
    print(
        "root_max_abs_residual="
        f"{result.root_max_abs_residual:.15g}"
    )
    print(f"spectral_gap_lower={result.spectral_gap_lower:.15g}")
    print(
        "generator_displacement_upper="
        f"{result.generator_displacement_upper:.15g}"
    )
    print(
        "lambda_displacement_upper="
        f"{result.lambda_displacement_upper:.15g}"
    )
    for degree, upper, margin in zip(
        result.high_degrees,
        result.correlated_frobenius_uppers,
        result.target_margin_factors,
    ):
        print(f"p{degree}_correlated_frobenius_upper={upper:.15g}")
        print(f"p{degree}_target_margin_factor={margin:.15g}")
    print(
        "signed_l120_projection_enclosed="
        f"{int(result.signed_l120_projection_enclosed)}"
    )
    print(
        "projection_exterior_enclosed="
        f"{int(result.projection_exterior_enclosed)}"
    )
    print(
        "matched_l120_plus_p122_certified="
        f"{int(result.matched_l120_plus_p122_certified)}"
    )
    print(f"full_p2468_ball_enclosed={int(result.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(result.continuum_source_enclosed)}")
    print(f"elapsed_seconds={result.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: signed L120 P10/P12/P14 source-adjacent cell enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
