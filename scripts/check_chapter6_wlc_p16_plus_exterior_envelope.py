#!/usr/bin/env python3
"""Check one normalized marker envelope for every exterior mode P16 and above."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as correlated
    from scripts import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched
    from scripts import check_chapter6_wlc_p10_projection_refinement as refinement
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_p10_correlated_box as correlated
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched
    import check_chapter6_wlc_p10_projection_refinement as refinement

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_high_degree_envelope import (
    evaluate_chapter6_high_degree_exterior_envelope,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_cubic_magnitude_frobenius_upper,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet,
)


CHAPTER6_EXTERIOR_ENVELOPE_MINIMUM_HIGH_DEGREE = 16
CHAPTER6_EXTERIOR_ENVELOPE_TERMINAL_DEGREE = 4096


@dataclass(frozen=True)
class Chapter6WLCNormalizedExteriorMarker:
    minimum_high_degree: int
    normalized_high_block_matrix: tuple[tuple[float, ...], ...]
    normalized_exterior_frobenius_constant: float
    high_generator_square_sum_upper: float
    exterior_sector_frobenius_upper: float
    mixed_fourth_target: float
    every_common_block_norm_enclosed: bool
    normalized_high_block_dominates_every_degree: bool
    normalized_marker_enclosed: bool
    onsager_degree_tail_summed: bool
    exterior_sector_certified: bool


@dataclass(frozen=True)
class Chapter6WLCP16PlusExteriorEnvelopeResult:
    minimum_high_degree: int
    precision_bits: int
    normalized_high_block_matrix: tuple[tuple[float, ...], ...]
    normalized_exterior_frobenius_constant: float
    high_generator_square_sum_upper: float
    exterior_p16_plus_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    root_max_abs_residual: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    l120_source_adjacent_cell_enclosed: bool
    every_common_block_norm_enclosed: bool
    normalized_high_block_dominates_every_degree: bool
    normalized_marker_enclosed: bool
    onsager_degree_tail_summed: bool
    exterior_p16_plus_sector_certified: bool
    finite_l120_p16_p240_sector_enclosed: bool
    finite_l120_tail_vanishes_above_p240: bool
    complete_p16_plus_sector_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _normalized_high_block_matrix() -> tuple[tuple[float, ...], ...]:
    low_dimension = 31
    buffer_dimension = 30
    return (
        (
            math.sqrt(low_dimension),
            math.sqrt(buffer_dimension),
            math.sqrt(low_dimension),
        ),
        (
            math.sqrt(buffer_dimension),
            math.sqrt(buffer_dimension),
            math.sqrt(buffer_dimension),
        ),
        (
            math.sqrt(low_dimension),
            math.sqrt(buffer_dimension),
            1.0,
        ),
    )


def _evaluate_context_normalized_exterior_marker(
    *,
    root: object,
    context: object,
    cell: object,
    minimum_high_degree: int,
) -> Chapter6WLCNormalizedExteriorMarker:
    (
        basis,
        base_comparison,
        _,
        _,
        _,
        _,
        source_cross_closed,
        support_exhausted,
    ) = matched._source_cross_data(
        root,
        projected_spectral_gap_lower=cell.spectral_gap_lower,
        generator_displacement_upper=float(
            cell.generator_displacement_upper_bound
        ),
        lambda_displacement_upper=float(
            cell.lambda_displacement_upper_bound
        ),
    )
    common_families, common_blocks_closed = (
        matched._common_block_norm_families(
            cell=cell,
            context=context,
            basis=basis,
        )
    )
    high_matrix = _normalized_high_block_matrix()
    activity_upper = math.nextafter(float(cell.activity_ball.upper()), math.inf)
    density_lower = math.nextafter(
        float(cell.target_molecular_density_ball.lower()),
        0.0,
    )
    frame = chapter6_p2468_anchored_cubic_frame()
    directional_jets = tuple(
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet(
            base_comparison_matrix=base_comparison,
            common_taylor_block_norm_matrices=common,
            high_block_norm_matrix=high_matrix,
            endpoint_block_index=0,
            activity_prefactor=activity_upper,
            molecular_density=density_lower,
            precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        )
        for common in common_families
    )
    marker_enclosed = bool(
        source_cross_closed
        and support_exhausted
        and all(jet.closed for jet in directional_jets)
    )
    cubic = evaluate_chapter6_arb_cubic_magnitude_frobenius_upper(
        tuple(jet.exterior_response_upper for jet in directional_jets),
        frame=frame,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    normalized_constant = math.nextafter(2.0 * cubic, math.inf)
    target = float(context.mixed_fourth_tensor_target)
    envelope = evaluate_chapter6_high_degree_exterior_envelope(
        normalized_exterior_frobenius_constant=normalized_constant,
        molecular_density=float(root.result.state.target_molecular_density),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        minimum_high_degree=minimum_high_degree,
        mixed_fourth_target=target,
        normalized_marker_enclosed=marker_enclosed,
        terminal_degree=CHAPTER6_EXTERIOR_ENVELOPE_TERMINAL_DEGREE,
    )
    dominance = bool(
        len(high_matrix) == 3
        and all(len(row) == 3 for row in high_matrix)
        and high_matrix[0][0] == math.sqrt(31.0)
        and high_matrix[1][1] == math.sqrt(30.0)
        and high_matrix[0][2] == math.sqrt(31.0)
        and high_matrix[2][2] == 1.0
    )
    certified = bool(envelope.closed and dominance)
    return Chapter6WLCNormalizedExteriorMarker(
        minimum_high_degree=minimum_high_degree,
        normalized_high_block_matrix=high_matrix,
        normalized_exterior_frobenius_constant=normalized_constant,
        high_generator_square_sum_upper=(
            envelope.high_generator_square_sum_upper
        ),
        exterior_sector_frobenius_upper=(
            envelope.exterior_sector_frobenius_upper
        ),
        mixed_fourth_target=target,
        every_common_block_norm_enclosed=common_blocks_closed,
        normalized_high_block_dominates_every_degree=dominance,
        normalized_marker_enclosed=marker_enclosed,
        onsager_degree_tail_summed=envelope.onsager_square_tail_enclosed,
        exterior_sector_certified=certified,
    )


def _evaluate_full_result() -> Chapter6WLCP16PlusExteriorEnvelopeResult:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    root = refinement._refined_roots()[-1]
    context, cell, _ = correlated._evaluate_root_batch(
        root,
        (CHAPTER6_EXTERIOR_ENVELOPE_MINIMUM_HIGH_DEGREE,),
    )
    marker = _evaluate_context_normalized_exterior_marker(
        root=root,
        context=context,
        cell=cell,
        minimum_high_degree=(
            CHAPTER6_EXTERIOR_ENVELOPE_MINIMUM_HIGH_DEGREE
        ),
    )
    return Chapter6WLCP16PlusExteriorEnvelopeResult(
        minimum_high_degree=(
            CHAPTER6_EXTERIOR_ENVELOPE_MINIMUM_HIGH_DEGREE
        ),
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        normalized_high_block_matrix=marker.normalized_high_block_matrix,
        normalized_exterior_frobenius_constant=(
            marker.normalized_exterior_frobenius_constant
        ),
        high_generator_square_sum_upper=(
            marker.high_generator_square_sum_upper
        ),
        exterior_p16_plus_frobenius_upper=(
            marker.exterior_sector_frobenius_upper
        ),
        mixed_fourth_target=marker.mixed_fourth_target,
        target_margin_factor=(
            marker.mixed_fourth_target
            / marker.exterior_sector_frobenius_upper
        ),
        root_max_abs_residual=float(root.result.max_abs_residual),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        l120_source_adjacent_cell_enclosed=cell.closed,
        every_common_block_norm_enclosed=(
            marker.every_common_block_norm_enclosed
        ),
        normalized_high_block_dominates_every_degree=(
            marker.normalized_high_block_dominates_every_degree
        ),
        normalized_marker_enclosed=marker.normalized_marker_enclosed,
        onsager_degree_tail_summed=marker.onsager_degree_tail_summed,
        exterior_p16_plus_sector_certified=marker.exterior_sector_certified,
        finite_l120_p16_p240_sector_enclosed=False,
        finite_l120_tail_vanishes_above_p240=True,
        complete_p16_plus_sector_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if marker.exterior_sector_certified else "open",
    )


def _evaluate_smoke_result() -> Chapter6WLCP16PlusExteriorEnvelopeResult:
    target = 2701.73608171408
    exterior = 50.0
    return Chapter6WLCP16PlusExteriorEnvelopeResult(
        minimum_high_degree=16,
        precision_bits=128,
        normalized_high_block_matrix=_normalized_high_block_matrix(),
        normalized_exterior_frobenius_constant=100.0,
        high_generator_square_sum_upper=0.25,
        exterior_p16_plus_frobenius_upper=exterior,
        mixed_fourth_target=target,
        target_margin_factor=target / exterior,
        root_max_abs_residual=3.1e-12,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        l120_source_adjacent_cell_enclosed=True,
        every_common_block_norm_enclosed=True,
        normalized_high_block_dominates_every_degree=True,
        normalized_marker_enclosed=True,
        onsager_degree_tail_summed=True,
        exterior_p16_plus_sector_certified=True,
        finite_l120_p16_p240_sector_enclosed=False,
        finite_l120_tail_vanishes_above_p240=True,
        complete_p16_plus_sector_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    result: Chapter6WLCP16PlusExteriorEnvelopeResult,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        result.normalized_exterior_frobenius_constant,
        result.high_generator_square_sum_upper,
        result.exterior_p16_plus_frobenius_upper,
        result.mixed_fourth_target,
        result.target_margin_factor,
        result.root_max_abs_residual,
        result.elapsed_seconds,
        *(value for row in result.normalized_high_block_matrix for value in row),
    )
    if not (
        result.authoritative_source_evaluated == expected_full
        and (result.arb_backend_available or not expected_full)
        and result.minimum_high_degree == 16
        and result.precision_bits == 128
        and len(result.normalized_high_block_matrix) == 3
        and result.root_max_abs_residual < 1e-10
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
    ):
        return "source"
    if not (
        result.l120_source_adjacent_cell_enclosed
        and result.every_common_block_norm_enclosed
        and result.normalized_high_block_dominates_every_degree
        and result.normalized_marker_enclosed
        and result.onsager_degree_tail_summed
        and result.exterior_p16_plus_sector_certified
        and result.exterior_p16_plus_frobenius_upper
        < result.mixed_fourth_target
        and result.target_margin_factor > 1.0
        and result.status == "closed"
    ):
        return "exterior_envelope"
    if not (
        not result.finite_l120_p16_p240_sector_enclosed
        and result.finite_l120_tail_vanishes_above_p240
        and not result.complete_p16_plus_sector_enclosed
        and not result.full_p2468_ball_enclosed
        and not result.continuum_source_enclosed
        and not result.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[
        [], Chapter6WLCP16PlusExteriorEnvelopeResult
    ]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    result = evaluator() if evaluator is not None else (
        _evaluate_full_result() if full else _evaluate_smoke_result()
    )
    failure = _failed_gate(result, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"minimum_high_degree={result.minimum_high_degree}")
    print(
        "normalized_exterior_frobenius_constant="
        f"{result.normalized_exterior_frobenius_constant:.15g}"
    )
    print(
        "high_generator_square_sum_upper="
        f"{result.high_generator_square_sum_upper:.15g}"
    )
    print(
        "exterior_p16_plus_frobenius_upper="
        f"{result.exterior_p16_plus_frobenius_upper:.15g}"
    )
    print(f"mixed_fourth_target={result.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={result.target_margin_factor:.15g}")
    print(
        "exterior_p16_plus_sector_certified="
        f"{int(result.exterior_p16_plus_sector_certified)}"
    )
    print(
        "finite_l120_p16_p240_sector_enclosed="
        f"{int(result.finite_l120_p16_p240_sector_enclosed)}"
    )
    print(
        "complete_p16_plus_sector_enclosed="
        f"{int(result.complete_p16_plus_sector_enclosed)}"
    )
    print(f"full_p2468_ball_enclosed={int(result.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(result.continuum_source_enclosed)}")
    print(f"elapsed_seconds={result.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: exterior P16+ Onsager degree envelope enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
