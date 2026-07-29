#!/usr/bin/env python3
"""Sharpen the Chapter 6 P10 one-high bound with six structural hulls."""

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
        check_chapter6_wlc_p10_projection_refinement as refinement_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_correlated_box as finite_checker
    import check_chapter6_wlc_p10_leafwise_cover as source_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p10_projection_refinement as refinement_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)


CHAPTER6_P10_SUPPORT_HULL_DEFAULT_LEAF_ID = "4.0.0.0"
CHAPTER6_P10_SUPPORT_HULL_P12_COMPANION_UPPER = 1650.34941556587


@dataclass(frozen=True)
class Chapter6WLCP10SupportHullPrimitiveRow:
    """Leaf-local P10 data that is independent of the P12 pilot companion."""

    leaf_id: str
    precision_bits: int
    support_group_count: int
    support_group_sizes: tuple[int, ...]
    finite_p10_frobenius_upper: float
    exterior_p10_frobenius_upper: float
    complete_p10_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    minimum_projected_spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_leaf_enclosed: bool
    support_hulls_enclosed: bool
    matched_exterior_enclosed: bool
    p10_support_hull_primitive_enclosed: bool


@dataclass(frozen=True)
class Chapter6WLCP10SupportHullCellRow:
    leaf_id: str
    precision_bits: int
    support_group_count: int
    support_group_sizes: tuple[int, ...]
    finite_p10_frobenius_upper: float
    exterior_p10_frobenius_upper: float
    complete_p10_frobenius_upper: float
    p12_plus_companion_frobenius_upper: float
    p10_acceptance_ceiling: float
    complete_p10_plus_p12_diagnostic_upper: float
    mixed_fourth_target: float
    p10_ceiling_margin_factor: float
    complete_c1_target_margin_factor: float
    minimum_projected_spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    p2468_leaf_enclosed: bool
    support_hulls_enclosed: bool
    matched_exterior_enclosed: bool
    p10_acceptance_ceiling_met: bool
    p10_support_hull_leaf_enclosed: bool
    complete_p10_plus_c1_enclosed: bool
    nonzero_p10_base_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    full_sphere_enclosed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--leaf-id",
        default=CHAPTER6_P10_SUPPORT_HULL_DEFAULT_LEAF_ID,
    )
    return parser.parse_args(argv)


def _outward_l2(left: float, right: float) -> float:
    squares = (
        math.nextafter(left * left, math.inf),
        math.nextafter(right * right, math.inf),
    )
    total = math.nextafter(math.fsum(squares), math.inf)
    return math.nextafter(math.sqrt(total), math.inf)


def _p10_acceptance_ceiling(target: float, companion: float) -> float:
    target_square = math.nextafter(target * target, 0.0)
    companion_square = math.nextafter(companion * companion, math.inf)
    remainder = math.nextafter(
        target_square - companion_square,
        0.0,
    )
    if remainder <= 0.0:
        raise ValueError("the companion bound must lie below the target")
    return math.nextafter(math.sqrt(remainder), 0.0)


def _evaluate_p10_only_leaf(
    *,
    root: object,
    context: object,
    leaf_id: str,
    coordinate_bounds: tuple[tuple[float, float], ...],
) -> Chapter6WLCP10SupportHullPrimitiveRow:
    """Evaluate the P10 support-hull and matched exterior on one P2468 leaf."""
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    started = time.perf_counter()
    _, cell, finite_rows = (
        finite_checker._evaluate_context_support_hull_batch(
            root,
            context,
            (finite_checker.CHAPTER6_P10_DEGREE,),
            coordinate_bounds,
        )
    )
    matched = matched_checker._evaluate_matched_cell_result(
        root=root,
        context=context,
        cell=cell,
        finite_rows=finite_rows,
        high_degrees=(finite_checker.CHAPTER6_P10_DEGREE,),
    )
    frame = chapter6_p2468_anchored_cubic_frame()
    groups = finite_checker._p2468_cubic_support_direction_groups(frame)
    finite = matched.finite_frobenius_uppers[0]
    exterior = matched.exterior_frobenius_uppers[0]
    complete_p10 = matched.combined_frobenius_uppers[0]
    target = matched.mixed_fourth_target
    support_hulls_enclosed = bool(
        finite_rows[0].p10_correlated_one_high_tensor_enclosed
        and finite_rows[0].correlated_common_paths_enclosed
        and finite_rows[0].p10_direction_input_enclosed
    )
    matched_exterior_enclosed = bool(
        matched.l120_source_adjacent_cell_enclosed
        and matched.source_cross_block_enclosed
        and matched.source_cross_support_exhausted
        and matched.every_common_and_high_block_norm_enclosed
        and matched.every_marked_tail_path_enclosed
        and matched.every_exterior_tensor_enclosed
        and matched.projection_boundaries_match
        and matched.every_matched_sector_certified
    )
    primitive_enclosed = bool(
        cell.closed
        and support_hulls_enclosed
        and matched_exterior_enclosed
    )
    return Chapter6WLCP10SupportHullPrimitiveRow(
        leaf_id=leaf_id,
        precision_bits=(
            finite_checker.center_checker.CHAPTER6_ARB_P246_PRECISION_BITS
        ),
        support_group_count=len(groups),
        support_group_sizes=tuple(len(group) for group in groups),
        finite_p10_frobenius_upper=finite,
        exterior_p10_frobenius_upper=exterior,
        complete_p10_frobenius_upper=complete_p10,
        mixed_fourth_target=target,
        target_margin_factor=target / complete_p10,
        minimum_projected_spectral_gap_lower=(
            -matched.projected_spectral_upper
        ),
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        p2468_leaf_enclosed=cell.closed,
        support_hulls_enclosed=support_hulls_enclosed,
        matched_exterior_enclosed=matched_exterior_enclosed,
        p10_support_hull_primitive_enclosed=primitive_enclosed,
    )


def _evaluate_leaf(
    *,
    root: object,
    context: object,
    leaf_id: str,
    coordinate_bounds: tuple[tuple[float, float], ...],
    p12_plus_companion_upper: float,
) -> Chapter6WLCP10SupportHullCellRow:
    """Evaluate the leaf-local P10 pilot diagnostic with its fixed P12 companion."""
    primitive = _evaluate_p10_only_leaf(
        root=root,
        context=context,
        leaf_id=leaf_id,
        coordinate_bounds=coordinate_bounds,
    )
    companion = float(p12_plus_companion_upper)
    acceptance = _p10_acceptance_ceiling(
        primitive.mixed_fourth_target,
        companion,
    )
    complete_c1 = _outward_l2(
        primitive.complete_p10_frobenius_upper,
        companion,
    )
    acceptance_met = bool(
        primitive.complete_p10_frobenius_upper < acceptance
        and complete_c1 < primitive.mixed_fourth_target
    )
    enclosed = bool(
        primitive.p10_support_hull_primitive_enclosed and acceptance_met
    )
    return Chapter6WLCP10SupportHullCellRow(
        leaf_id=primitive.leaf_id,
        precision_bits=primitive.precision_bits,
        support_group_count=primitive.support_group_count,
        support_group_sizes=primitive.support_group_sizes,
        finite_p10_frobenius_upper=primitive.finite_p10_frobenius_upper,
        exterior_p10_frobenius_upper=primitive.exterior_p10_frobenius_upper,
        complete_p10_frobenius_upper=primitive.complete_p10_frobenius_upper,
        p12_plus_companion_frobenius_upper=companion,
        p10_acceptance_ceiling=acceptance,
        complete_p10_plus_p12_diagnostic_upper=complete_c1,
        mixed_fourth_target=primitive.mixed_fourth_target,
        p10_ceiling_margin_factor=(
            acceptance / primitive.complete_p10_frobenius_upper
        ),
        complete_c1_target_margin_factor=(
            primitive.mixed_fourth_target / complete_c1
        ),
        minimum_projected_spectral_gap_lower=(
            primitive.minimum_projected_spectral_gap_lower
        ),
        elapsed_seconds=primitive.elapsed_seconds,
        arb_backend_available=primitive.arb_backend_available,
        authoritative_source_evaluated=primitive.authoritative_source_evaluated,
        p2468_leaf_enclosed=primitive.p2468_leaf_enclosed,
        support_hulls_enclosed=primitive.support_hulls_enclosed,
        matched_exterior_enclosed=primitive.matched_exterior_enclosed,
        p10_acceptance_ceiling_met=acceptance_met,
        p10_support_hull_leaf_enclosed=enclosed,
        complete_p10_plus_c1_enclosed=False,
        nonzero_p10_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status=(
            "chapter6_p10_support_hull_cell_closed"
            if enclosed
            else "chapter6_p10_support_hull_cell_open"
        ),
    )


def _evaluate_full_row(
    leaf_id: str = CHAPTER6_P10_SUPPORT_HULL_DEFAULT_LEAF_ID,
) -> Chapter6WLCP10SupportHullCellRow:
    if leaf_id != CHAPTER6_P10_SUPPORT_HULL_DEFAULT_LEAF_ID:
        raise ValueError(
            "the fixed P12+ companion is certified only on leaf 4.0.0.0"
        )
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
        p12_plus_companion_upper=(
            CHAPTER6_P10_SUPPORT_HULL_P12_COMPANION_UPPER
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCP10SupportHullCellRow:
    finite = 100.0
    exterior = 50.0
    complete_p10 = math.nextafter(
        math.fsum((finite, exterior)),
        math.inf,
    )
    companion = 1000.0
    target = 2701.73608171408
    acceptance = _p10_acceptance_ceiling(target, companion)
    complete_c1 = _outward_l2(complete_p10, companion)
    return Chapter6WLCP10SupportHullCellRow(
        leaf_id=CHAPTER6_P10_SUPPORT_HULL_DEFAULT_LEAF_ID,
        precision_bits=128,
        support_group_count=6,
        support_group_sizes=(3, 6, 1, 1, 6, 3),
        finite_p10_frobenius_upper=finite,
        exterior_p10_frobenius_upper=exterior,
        complete_p10_frobenius_upper=complete_p10,
        p12_plus_companion_frobenius_upper=companion,
        p10_acceptance_ceiling=acceptance,
        complete_p10_plus_p12_diagnostic_upper=complete_c1,
        mixed_fourth_target=target,
        p10_ceiling_margin_factor=acceptance / complete_p10,
        complete_c1_target_margin_factor=target / complete_c1,
        minimum_projected_spectral_gap_lower=0.18,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        p2468_leaf_enclosed=True,
        support_hulls_enclosed=True,
        matched_exterior_enclosed=True,
        p10_acceptance_ceiling_met=True,
        p10_support_hull_leaf_enclosed=True,
        complete_p10_plus_c1_enclosed=False,
        nonzero_p10_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status="chapter6_p10_support_hull_cell_closed",
    )


def _failed_gate(
    row: Chapter6WLCP10SupportHullCellRow,
    *,
    expected_full: bool,
) -> str | None:
    diagnostics = (
        row.finite_p10_frobenius_upper,
        row.exterior_p10_frobenius_upper,
        row.complete_p10_frobenius_upper,
        row.p12_plus_companion_frobenius_upper,
        row.p10_acceptance_ceiling,
        row.complete_p10_plus_p12_diagnostic_upper,
        row.mixed_fourth_target,
        row.p10_ceiling_margin_factor,
        row.complete_c1_target_margin_factor,
        row.minimum_projected_spectral_gap_lower,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.support_group_count == 6
        and row.support_group_sizes == (3, 6, 1, 1, 6, 3)
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
    ):
        return "source"
    expected_complete_p10 = math.nextafter(
        math.fsum(
            (
                row.finite_p10_frobenius_upper,
                row.exterior_p10_frobenius_upper,
            )
        ),
        math.inf,
    )
    expected_acceptance = _p10_acceptance_ceiling(
        row.mixed_fourth_target,
        row.p12_plus_companion_frobenius_upper,
    )
    expected_complete_c1 = _outward_l2(
        row.complete_p10_frobenius_upper,
        row.p12_plus_companion_frobenius_upper,
    )
    if not (
        row.complete_p10_frobenius_upper == expected_complete_p10
        and row.p10_acceptance_ceiling == expected_acceptance
        and row.complete_p10_plus_p12_diagnostic_upper
        == expected_complete_c1
    ):
        return "derived_bounds"
    if not (
        row.p2468_leaf_enclosed
        and row.support_hulls_enclosed
        and row.matched_exterior_enclosed
        and row.p10_acceptance_ceiling_met
        and row.p10_support_hull_leaf_enclosed
        and row.complete_p10_frobenius_upper < row.p10_acceptance_ceiling
        and row.complete_p10_plus_p12_diagnostic_upper
        < row.mixed_fourth_target
        and row.p10_ceiling_margin_factor > 1.0
        and row.complete_c1_target_margin_factor > 1.0
        and row.status == "chapter6_p10_support_hull_cell_closed"
    ):
        return "support_hull_budget"
    if not (
        not row.complete_p10_plus_c1_enclosed
        and not row.nonzero_p10_base_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and not row.full_sphere_enclosed
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP10SupportHullCellRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(arguments.leaf_id)
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"leaf_id={row.leaf_id}")
    print(f"support_group_count={row.support_group_count}")
    print(
        "support_group_sizes="
        + ",".join(str(value) for value in row.support_group_sizes)
    )
    print(
        "finite_p10_frobenius_upper="
        f"{row.finite_p10_frobenius_upper:.15g}"
    )
    print(
        "exterior_p10_frobenius_upper="
        f"{row.exterior_p10_frobenius_upper:.15g}"
    )
    print(
        "complete_p10_frobenius_upper="
        f"{row.complete_p10_frobenius_upper:.15g}"
    )
    print(f"p10_acceptance_ceiling={row.p10_acceptance_ceiling:.15g}")
    print(
        "complete_p10_plus_p12_diagnostic_upper="
        f"{row.complete_p10_plus_p12_diagnostic_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(
        "p10_support_hull_leaf_enclosed="
        f"{int(row.p10_support_hull_leaf_enclosed)}"
    )
    print(
        "complete_p10_plus_c1_enclosed="
        f"{int(row.complete_p10_plus_c1_enclosed)}"
    )
    print(f"nonzero_p10_base_enclosed={int(row.nonzero_p10_base_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere_enclosed={int(row.full_sphere_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P10 support-hull leaf budget enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
