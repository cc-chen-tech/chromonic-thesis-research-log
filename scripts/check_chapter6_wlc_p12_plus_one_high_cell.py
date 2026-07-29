#!/usr/bin/env python3
"""Enclose the Chapter 6 P12+ exactly-one-high sector on one P2468 leaf."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_p10_correlated_box as finite_checker
    from scripts import check_chapter6_wlc_p10_leafwise_cover as source_checker
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import (
        check_chapter6_wlc_p16_plus_exterior_envelope as exterior_checker,
    )
    from scripts import (
        check_chapter6_wlc_p10_projection_refinement as refinement_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_correlated_box as finite_checker
    import check_chapter6_wlc_p10_leafwise_cover as source_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p16_plus_exterior_envelope as exterior_checker
    import check_chapter6_wlc_p10_projection_refinement as refinement_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_one_high_envelope import (
    CHAPTER6_P12_PLUS_FINITE_DEGREES,
    evaluate_chapter6_p12_plus_one_high_sector,
)


CHAPTER6_P12_PLUS_ONE_HIGH_TAIL_MINIMUM_DEGREE = 122
CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_LEAF_ID = "4.0.0.0"
CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY = "legacy-2"
CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY = "support-6"
CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES = {
    CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY: (10, 10),
    CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY: (3, 6, 1, 1, 6, 3),
}


@dataclass(frozen=True)
class Chapter6WLCP12PlusOneHighCellRow:
    leaf_id: str
    precision_bits: int
    finite_hull_strategy: str
    finite_hull_group_count: int
    finite_hull_group_sizes: tuple[int, ...]
    finite_minimum_degree: int
    finite_maximum_degree: int
    finite_degree_count: int
    tail_minimum_degree: int
    maximum_matched_degree_upper: float
    maximum_matched_degree: int
    finite_band_frobenius_upper: float
    insertion_degree_tail_frobenius_upper: float
    complete_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    minimum_projected_spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_leaf_enclosed: bool
    every_finite_degree_enclosed: bool
    insertion_degree_tail_enclosed: bool
    p12_plus_one_high_sector_enclosed: bool
    nonzero_high_base_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    full_sphere_enclosed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--leaf-id",
        default=CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_LEAF_ID,
    )
    parser.add_argument(
        "--finite-hull-strategy",
        choices=tuple(CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES),
        default=CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY,
    )
    return parser.parse_args(argv)


def _evaluate_leaf(
    *,
    root: object,
    context: object,
    leaf_id: str,
    coordinate_bounds: tuple[tuple[float, float], ...],
    finite_hull_strategy: str = CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY,
) -> Chapter6WLCP12PlusOneHighCellRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if finite_hull_strategy not in (
        CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES
    ):
        raise ValueError("finite_hull_strategy must be legacy-2 or support-6")
    group_sizes = CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES[
        finite_hull_strategy
    ]
    evaluator = (
        finite_checker._evaluate_context_support_hull_batch
        if finite_hull_strategy == CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY
        else finite_checker._evaluate_context_hull_batch
    )
    started = time.perf_counter()
    _, cell, finite_rows = evaluator(
        root,
        context,
        CHAPTER6_P12_PLUS_FINITE_DEGREES,
        coordinate_bounds,
    )
    matched = matched_checker._evaluate_matched_cell_result(
        root=root,
        context=context,
        cell=cell,
        finite_rows=finite_rows,
        high_degrees=CHAPTER6_P12_PLUS_FINITE_DEGREES,
    )
    marker = exterior_checker._evaluate_context_normalized_exterior_marker(
        root=root,
        context=context,
        cell=cell,
        minimum_high_degree=(
            CHAPTER6_P12_PLUS_ONE_HIGH_TAIL_MINIMUM_DEGREE
        ),
    )
    every_finite = bool(
        matched.l120_source_adjacent_cell_enclosed
        and matched.source_cross_block_enclosed
        and matched.source_cross_support_exhausted
        and matched.every_common_and_high_block_norm_enclosed
        and matched.every_marked_tail_path_enclosed
        and matched.every_exterior_tensor_enclosed
        and matched.projection_boundaries_match
        and matched.every_matched_sector_certified
        and matched.high_degrees == CHAPTER6_P12_PLUS_FINITE_DEGREES
    )
    tail_enclosed = bool(
        marker.minimum_high_degree
        == CHAPTER6_P12_PLUS_ONE_HIGH_TAIL_MINIMUM_DEGREE
        and marker.every_common_block_norm_enclosed
        and marker.normalized_high_block_dominates_every_degree
        and marker.normalized_marker_enclosed
        and marker.onsager_degree_tail_summed
        and marker.exterior_sector_certified
    )
    sector = evaluate_chapter6_p12_plus_one_high_sector(
        finite_degrees=matched.high_degrees,
        matched_finite_band_frobenius_uppers=(
            matched.combined_frobenius_uppers
        ),
        insertion_degree_tail_frobenius_upper=(
            marker.exterior_sector_frobenius_upper
        ),
        mixed_fourth_target=matched.mixed_fourth_target,
        every_finite_degree_enclosed=every_finite,
        insertion_degree_tail_enclosed=tail_enclosed,
    )
    maximum_position = max(
        range(len(matched.high_degrees)),
        key=lambda index: matched.combined_frobenius_uppers[index],
    )
    return Chapter6WLCP12PlusOneHighCellRow(
        leaf_id=leaf_id,
        precision_bits=128,
        finite_hull_strategy=finite_hull_strategy,
        finite_hull_group_count=len(group_sizes),
        finite_hull_group_sizes=group_sizes,
        finite_minimum_degree=matched.high_degrees[0],
        finite_maximum_degree=matched.high_degrees[-1],
        finite_degree_count=len(matched.high_degrees),
        tail_minimum_degree=marker.minimum_high_degree,
        maximum_matched_degree_upper=(
            matched.combined_frobenius_uppers[maximum_position]
        ),
        maximum_matched_degree=matched.high_degrees[maximum_position],
        finite_band_frobenius_upper=sector.finite_band_frobenius_upper,
        insertion_degree_tail_frobenius_upper=(
            sector.insertion_degree_tail_frobenius_upper
        ),
        complete_frobenius_upper=sector.complete_frobenius_upper,
        mixed_fourth_target=sector.mixed_fourth_target,
        target_margin_factor=sector.target_margin_factor,
        minimum_projected_spectral_gap_lower=(
            -matched.projected_spectral_upper
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        p2468_leaf_enclosed=cell.closed,
        every_finite_degree_enclosed=sector.finite_degree_band_enclosed,
        insertion_degree_tail_enclosed=(
            sector.insertion_degree_tail_enclosed
        ),
        p12_plus_one_high_sector_enclosed=(
            sector.p12_plus_one_high_sector_enclosed
        ),
        nonzero_high_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status=(
            "chapter6_p12_plus_one_high_cell_closed"
            if sector.p12_plus_one_high_sector_enclosed
            else "chapter6_p12_plus_one_high_cell_open"
        ),
    )


def _evaluate_full_row(
    leaf_id: str = CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_LEAF_ID,
    finite_hull_strategy: str = CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY,
) -> Chapter6WLCP12PlusOneHighCellRow:
    root = refinement_checker._refined_roots()[-1]
    context = finite_checker.box_checker._authoritative_context_from_root(root)
    source_tasks, artifact_closed = source_checker._verified_source_tasks(
        source_checker.CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_ARTIFACT
    )
    if not artifact_closed:
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    matches = [
        bounds
        for candidate, _, bounds in source_tasks
        if candidate == leaf_id
    ]
    if len(matches) != 1:
        raise ValueError("leaf_id must identify exactly one P2468 leaf")
    return _evaluate_leaf(
        root=root,
        context=context,
        leaf_id=leaf_id,
        coordinate_bounds=matches[0],
        finite_hull_strategy=finite_hull_strategy,
    )


def _evaluate_smoke_row(
    finite_hull_strategy: str = CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY,
) -> Chapter6WLCP12PlusOneHighCellRow:
    if finite_hull_strategy not in (
        CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES
    ):
        raise ValueError("finite_hull_strategy must be legacy-2 or support-6")
    group_sizes = CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES[
        finite_hull_strategy
    ]
    finite = 100.0
    tail = 50.0
    complete = math.nextafter(math.hypot(finite, tail), math.inf)
    target = 2701.73608171408
    return Chapter6WLCP12PlusOneHighCellRow(
        leaf_id=CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_LEAF_ID,
        precision_bits=128,
        finite_hull_strategy=finite_hull_strategy,
        finite_hull_group_count=len(group_sizes),
        finite_hull_group_sizes=group_sizes,
        finite_minimum_degree=12,
        finite_maximum_degree=120,
        finite_degree_count=55,
        tail_minimum_degree=122,
        maximum_matched_degree_upper=80.0,
        maximum_matched_degree=12,
        finite_band_frobenius_upper=finite,
        insertion_degree_tail_frobenius_upper=tail,
        complete_frobenius_upper=complete,
        mixed_fourth_target=target,
        target_margin_factor=target / complete,
        minimum_projected_spectral_gap_lower=0.18,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p2468_leaf_enclosed=True,
        every_finite_degree_enclosed=True,
        insertion_degree_tail_enclosed=True,
        p12_plus_one_high_sector_enclosed=True,
        nonzero_high_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status="chapter6_p12_plus_one_high_cell_closed",
    )


def _failed_gate(
    row: Chapter6WLCP12PlusOneHighCellRow,
    *,
    expected_full: bool,
) -> str | None:
    diagnostics = (
        row.maximum_matched_degree_upper,
        row.finite_band_frobenius_upper,
        row.insertion_degree_tail_frobenius_upper,
        row.complete_frobenius_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
        row.minimum_projected_spectral_gap_lower,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.finite_hull_strategy
        in CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES
        and row.finite_hull_group_sizes
        == CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES[
            row.finite_hull_strategy
        ]
        and row.finite_hull_group_count == len(row.finite_hull_group_sizes)
        and row.finite_minimum_degree == 12
        and row.finite_maximum_degree == 120
        and row.finite_degree_count == 55
        and row.tail_minimum_degree == 122
        and row.maximum_matched_degree in CHAPTER6_P12_PLUS_FINITE_DEGREES
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
    ):
        return "source"
    if not (
        row.p2468_leaf_enclosed
        and row.every_finite_degree_enclosed
        and row.insertion_degree_tail_enclosed
        and row.p12_plus_one_high_sector_enclosed
        and row.complete_frobenius_upper < row.mixed_fourth_target
        and row.target_margin_factor > 1.0
        and row.status == "chapter6_p12_plus_one_high_cell_closed"
    ):
        return "one_high_sector"
    if not (
        not row.nonzero_high_base_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and not row.full_sphere_enclosed
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP12PlusOneHighCellRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            arguments.leaf_id,
            arguments.finite_hull_strategy,
        )
        if full
        else _evaluate_smoke_row(arguments.finite_hull_strategy)
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"leaf_id={row.leaf_id}")
    print(f"finite_hull_strategy={row.finite_hull_strategy}")
    print(f"finite_hull_group_count={row.finite_hull_group_count}")
    print(f"finite_degree_count={row.finite_degree_count}")
    print(
        "maximum_matched_degree_upper="
        f"{row.maximum_matched_degree_upper:.15g}"
    )
    print(f"maximum_matched_degree=P{row.maximum_matched_degree}")
    print(
        "finite_band_frobenius_upper="
        f"{row.finite_band_frobenius_upper:.15g}"
    )
    print(
        "insertion_degree_tail_frobenius_upper="
        f"{row.insertion_degree_tail_frobenius_upper:.15g}"
    )
    print(f"complete_frobenius_upper={row.complete_frobenius_upper:.15g}")
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "p12_plus_one_high_sector_enclosed="
        f"{int(row.p12_plus_one_high_sector_enclosed)}"
    )
    print(f"nonzero_high_base_enclosed={int(row.nonzero_high_base_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere_enclosed={int(row.full_sphere_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P12+ exactly-one-high leaf sector enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
