#!/usr/bin/env python3
"""Combine the complete Chapter 6 angular P10+ C2/C3/C4 bounds."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_p10_plus_c2_cover as c2_checker
    from scripts import (
        check_chapter6_wlc_p10_split_c34_mixed_tail_cover as tail_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_plus_c2_cover as c2_checker
    import check_chapter6_wlc_p10_split_c34_mixed_tail_cover as tail_checker

from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_factorized_sector,
)


@dataclass(frozen=True)
class Chapter6WLCP10PlusMultihighLedgerRow:
    source_leaf_count: int
    finite_c2_retained_leaf_count: int
    finite_c2_failed_leaf_count: int
    finite_normalized_c2_upper: float
    finite_c2_sector_upper: float
    p122_c2_exterior_sector_upper: float
    complete_c2_sector_upper: float
    complete_c3_sector_upper: float
    complete_c4_sector_upper: float
    mixed_fourth_target: float
    c2_margin_factor: float
    c3_margin_factor: float
    c4_margin_factor: float
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    finite_p10_plus_c2_enclosed: bool
    p122_p10_count_c2_exterior_enclosed: bool
    p122_p10_count_c3_enclosed: bool
    p122_p10_count_c4_enclosed: bool
    full_p10_plus_multihigh_sector_enclosed: bool
    nonzero_p10_base_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--c2-workers",
        type=int,
        default=(
            c2_checker.base_checker
            .CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_WORKERS
        ),
    )
    parser.add_argument(
        "--c2-checkpoint",
        default=c2_checker.CHAPTER6_P10_PLUS_C2_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--tail-workers",
        type=int,
        default=tail_checker.CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--tail-checkpoint",
        default=tail_checker.CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_CHECKPOINT,
    )
    return parser.parse_args(argv)


def _combine_rows(
    c2: c2_checker.Chapter6WLCP10PlusC2CoverRow,
    tail: tail_checker.Chapter6WLCP10SplitC34MixedTailCoverRow,
    *,
    authoritative: bool,
    elapsed_seconds: float,
) -> Chapter6WLCP10PlusMultihighLedgerRow:
    target = tail.mixed_fourth_target
    finite_sector = evaluate_chapter6_multihigh_factorized_sector(
        high_multiplicity=2,
        normalized_fixed_slot_response_constant=c2.maximum_normalized_c2_upper,
        high_generator_square_sum_upper=(
            c2.high_generator_square_sum_upper
        ),
        mixed_fourth_target=target,
        normalized_comparison_enclosed=c2.p10_plus_full_c2_enclosed,
        onsager_high_square_tail_enclosed=True,
    )
    complete_c2 = math.nextafter(
        finite_sector.sector_frobenius_upper
        + tail.maximum_c2_exterior_combined_upper,
        math.inf,
    )
    c2_closed = bool(
        c2.p10_plus_full_c2_enclosed
        and finite_sector.closed
        and tail.p122_mixed_exterior_enclosed
        and complete_c2 < target
    )
    c3_closed = bool(
        tail.p122_mixed_exterior_enclosed
        and tail.maximum_c3_complete_combined_upper < target
    )
    c4_closed = bool(
        tail.p122_mixed_exterior_enclosed
        and tail.maximum_c4_complete_combined_upper < target
    )
    sector_closed = bool(c2_closed and c3_closed and c4_closed)
    return Chapter6WLCP10PlusMultihighLedgerRow(
        source_leaf_count=tail.source_leaf_count,
        finite_c2_retained_leaf_count=c2.retained_leaf_count,
        finite_c2_failed_leaf_count=c2.failed_leaf_count,
        finite_normalized_c2_upper=c2.maximum_normalized_c2_upper,
        finite_c2_sector_upper=finite_sector.sector_frobenius_upper,
        p122_c2_exterior_sector_upper=(
            tail.maximum_c2_exterior_combined_upper
        ),
        complete_c2_sector_upper=complete_c2,
        complete_c3_sector_upper=tail.maximum_c3_complete_combined_upper,
        complete_c4_sector_upper=tail.maximum_c4_complete_combined_upper,
        mixed_fourth_target=target,
        c2_margin_factor=target / complete_c2,
        c3_margin_factor=target / tail.maximum_c3_complete_combined_upper,
        c4_margin_factor=target / tail.maximum_c4_complete_combined_upper,
        elapsed_seconds=elapsed_seconds,
        authoritative_source_evaluated=authoritative,
        finite_p10_plus_c2_enclosed=finite_sector.closed,
        p122_p10_count_c2_exterior_enclosed=(
            tail.p122_mixed_exterior_enclosed
        ),
        p122_p10_count_c3_enclosed=c3_closed,
        p122_p10_count_c4_enclosed=c4_closed,
        full_p10_plus_multihigh_sector_enclosed=sector_closed,
        nonzero_p10_base_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_p10_plus_multihigh_ledger_closed"
            if sector_closed
            else "chapter6_p10_plus_multihigh_ledger_open"
        ),
    )


def _evaluate_full_row(
    *,
    c2_worker_count: int,
    c2_checkpoint_path: str,
    tail_worker_count: int,
    tail_checkpoint_path: str,
) -> Chapter6WLCP10PlusMultihighLedgerRow:
    started = time.perf_counter()
    c2 = c2_checker._evaluate_full_row(
        worker_count=c2_worker_count,
        checkpoint_path=c2_checkpoint_path,
        depth5_artifact_path=(
            c2_checker.base_checker
            .CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT
        ),
        maximum_refinement_depth=(
            c2_checker.base_checker
            .CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH
        ),
    )
    tail = tail_checker._evaluate_full_row(
        source_path=tail_checker.CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_SOURCE,
        checkpoint_path=tail_checkpoint_path,
        worker_count=tail_worker_count,
    )
    return _combine_rows(
        c2,
        tail,
        authoritative=True,
        elapsed_seconds=time.perf_counter() - started,
    )


def _evaluate_smoke_row() -> Chapter6WLCP10PlusMultihighLedgerRow:
    return _combine_rows(
        c2_checker._evaluate_smoke_row(),
        tail_checker._evaluate_smoke_row(),
        authoritative=False,
        elapsed_seconds=0.0,
    )


def _failed_gate(
    row: Chapter6WLCP10PlusMultihighLedgerRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.source_leaf_count == 478
        and row.finite_c2_retained_leaf_count == 478
        and row.finite_c2_failed_leaf_count == 0
    ):
        return "cover"
    diagnostics = (
        row.finite_normalized_c2_upper,
        row.finite_c2_sector_upper,
        row.p122_c2_exterior_sector_upper,
        row.complete_c2_sector_upper,
        row.complete_c3_sector_upper,
        row.complete_c4_sector_upper,
        row.mixed_fourth_target,
        row.c2_margin_factor,
        row.c3_margin_factor,
        row.c4_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.complete_c2_sector_upper < row.mixed_fourth_target
        and row.complete_c3_sector_upper < row.mixed_fourth_target
        and row.complete_c4_sector_upper < row.mixed_fourth_target
        and row.c2_margin_factor > 1.0
        and row.c3_margin_factor > 1.0
        and row.c4_margin_factor > 1.0
        and row.finite_p10_plus_c2_enclosed
        and row.p122_p10_count_c2_exterior_enclosed
        and row.p122_p10_count_c3_enclosed
        and row.p122_p10_count_c4_enclosed
        and row.full_p10_plus_multihigh_sector_enclosed
        and row.status == "chapter6_p10_plus_multihigh_ledger_closed"
    ):
        return "multihigh_budget"
    if not (
        not row.nonzero_p10_base_enclosed
        and not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[
        [], Chapter6WLCP10PlusMultihighLedgerRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            c2_worker_count=arguments.c2_workers,
            c2_checkpoint_path=arguments.c2_checkpoint,
            tail_worker_count=arguments.tail_workers,
            tail_checkpoint_path=arguments.tail_checkpoint,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"finite_c2_sector_upper={row.finite_c2_sector_upper:.15g}")
    print(
        "p122_c2_exterior_sector_upper="
        f"{row.p122_c2_exterior_sector_upper:.15g}"
    )
    print(f"complete_c2_sector_upper={row.complete_c2_sector_upper:.15g}")
    print(f"complete_c3_sector_upper={row.complete_c3_sector_upper:.15g}")
    print(f"complete_c4_sector_upper={row.complete_c4_sector_upper:.15g}")
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(
        "full_p10_plus_multihigh_sector_enclosed="
        f"{int(row.full_p10_plus_multihigh_sector_enclosed)}"
    )
    print(
        "nonzero_p10_base_enclosed="
        f"{int(row.nonzero_p10_base_enclosed)}"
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
    print("check=passed: angular P10+ fixed-mass multihigh sector enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
