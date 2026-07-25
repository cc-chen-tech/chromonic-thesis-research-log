#!/usr/bin/env python3
"""Check a correlated high-mode response on one source-adjacent P2468 box."""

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

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
)
from chromonic.chapter6_wlc_arb_p2468_box import (
    evaluate_chapter6_arb_p2468_box_cell,
    evaluate_chapter6_arb_p2468_correlated_high_cell,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_P10_DEGREE = 10
CHAPTER6_P12_DEGREE = 12
CHAPTER6_P14_DEGREE = 14
CHAPTER6_DIRECT_HIGH_DEGREES = (
    CHAPTER6_P10_DEGREE,
    CHAPTER6_P12_DEGREE,
    CHAPTER6_P14_DEGREE,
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


def _evaluate_full_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10CorrelatedBoxRow:
    if high_degree not in CHAPTER6_DIRECT_HIGH_DEGREES:
        raise ValueError("high_degree must be 10, 12, or 14")
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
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

    root = source_checker._authoritative_l60_root()
    block = evaluate_chapter6_fixed_density_susceptibility_block(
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
    p10_index = high_degree // 2
    gaunt = np.asarray(
        root.result.state.basis.gaunt_tensors[p10_index],
        dtype=float,
    )
    weight = float(block.interaction_weights[p10_index - 1])
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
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
    finally:
        ctx.prec = previous

    upper = correlated.embedded_fourth_frobenius_upper
    target = context.mixed_fourth_tensor_target
    budget = bool(upper < target)
    return Chapter6WLCP10CorrelatedBoxRow(
        high_degree=high_degree,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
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
        status="closed" if correlated.closed and budget else "open",
    )


def _evaluate_smoke_row(
    high_degree: int = CHAPTER6_P10_DEGREE,
) -> Chapter6WLCP10CorrelatedBoxRow:
    if high_degree not in CHAPTER6_DIRECT_HIGH_DEGREES:
        raise ValueError("high_degree must be 10, 12, or 14")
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
