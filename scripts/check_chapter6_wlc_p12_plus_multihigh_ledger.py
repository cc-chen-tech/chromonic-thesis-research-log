#!/usr/bin/env python3
"""Combine the Chapter 6 angular P12+ fixed-mass C2/C3/C4 bounds."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_p12_plus_c2_cover as c2_checker
    from scripts import (
        check_chapter6_wlc_p12_plus_leafwise_tail as tail_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_p12_plus_c2_cover as c2_checker
    import check_chapter6_wlc_p12_plus_leafwise_tail as tail_checker


@dataclass(frozen=True)
class Chapter6WLCP12PlusMultihighLedgerRow:
    minimum_high_degree: int
    source_leaf_count: int
    c2_retained_leaf_count: int
    c2_failed_leaf_count: int
    finite_normalized_c2_upper: float
    p122_tail_fixed_mass_c2_upper: float
    fixed_mass_total_normalized_c2_upper: float
    normalized_c2_target: float
    fixed_mass_total_c2_margin_factor: float
    fixed_mass_total_normalized_c3_upper: float
    normalized_c3_target: float
    fixed_mass_total_c3_margin_factor: float
    fixed_mass_total_normalized_c4_upper: float
    normalized_c4_target: float
    fixed_mass_total_c4_margin_factor: float
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    p12_plus_full_finite_c2_enclosed: bool
    p122_tail_fixed_mass_c2_enclosed: bool
    p12_plus_fixed_mass_c3_enclosed: bool
    p12_plus_fixed_mass_c4_enclosed: bool
    full_p12_plus_multihigh_sector_enclosed: bool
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
        default=c2_checker.CHAPTER6_P12_PLUS_C2_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--tail-workers",
        type=int,
        default=tail_checker.CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--tail-source",
        default=tail_checker.CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_SOURCE,
    )
    parser.add_argument(
        "--tail-checkpoint",
        default=tail_checker.CHAPTER6_P12_LEAFWISE_TAIL_DEFAULT_CHECKPOINT,
    )
    return parser.parse_args(argv)


def _combine_rows(
    c2: c2_checker.Chapter6WLCP12PlusC2CoverRow,
    tail: tail_checker.Chapter6WLCP12PlusFixedMassTailRow,
    *,
    authoritative: bool,
    elapsed_seconds: float,
) -> Chapter6WLCP12PlusMultihighLedgerRow:
    fixed_mass_c2 = math.nextafter(
        c2.maximum_normalized_c2_upper
        + tail.maximum_p122_tail_fixed_mass_c2_upper,
        math.inf,
    )
    target_c2 = min(c2.normalized_c2_target, tail.normalized_c2_target)
    c2_closed = bool(
        c2.p12_plus_full_c2_enclosed
        and tail.p12_plus_leafwise_fixed_mass_tail_enclosed
        and fixed_mass_c2 < target_c2
    )
    c3_closed = bool(
        tail.p12_plus_leafwise_fixed_mass_tail_enclosed
        and tail.maximum_fixed_mass_total_normalized_c3_upper
        < tail.normalized_c3_target
    )
    c4_closed = bool(
        tail.p12_plus_leafwise_fixed_mass_tail_enclosed
        and tail.maximum_fixed_mass_total_normalized_c4_upper
        < tail.normalized_c4_target
    )
    sector_closed = bool(c2_closed and c3_closed and c4_closed)
    return Chapter6WLCP12PlusMultihighLedgerRow(
        minimum_high_degree=12,
        source_leaf_count=c2.source_leaf_count,
        c2_retained_leaf_count=c2.retained_leaf_count,
        c2_failed_leaf_count=c2.failed_leaf_count,
        finite_normalized_c2_upper=c2.maximum_normalized_c2_upper,
        p122_tail_fixed_mass_c2_upper=(
            tail.maximum_p122_tail_fixed_mass_c2_upper
        ),
        fixed_mass_total_normalized_c2_upper=fixed_mass_c2,
        normalized_c2_target=target_c2,
        fixed_mass_total_c2_margin_factor=target_c2 / fixed_mass_c2,
        fixed_mass_total_normalized_c3_upper=(
            tail.maximum_fixed_mass_total_normalized_c3_upper
        ),
        normalized_c3_target=tail.normalized_c3_target,
        fixed_mass_total_c3_margin_factor=(
            tail.fixed_mass_total_c3_margin_factor
        ),
        fixed_mass_total_normalized_c4_upper=(
            tail.maximum_fixed_mass_total_normalized_c4_upper
        ),
        normalized_c4_target=tail.normalized_c4_target,
        fixed_mass_total_c4_margin_factor=(
            tail.fixed_mass_total_c4_margin_factor
        ),
        elapsed_seconds=elapsed_seconds,
        authoritative_source_evaluated=authoritative,
        p12_plus_full_finite_c2_enclosed=(
            c2.p12_plus_full_c2_enclosed
        ),
        p122_tail_fixed_mass_c2_enclosed=(
            tail.p12_plus_leafwise_fixed_mass_tail_enclosed
        ),
        p12_plus_fixed_mass_c3_enclosed=c3_closed,
        p12_plus_fixed_mass_c4_enclosed=c4_closed,
        full_p12_plus_multihigh_sector_enclosed=sector_closed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_p12_plus_multihigh_ledger_closed"
            if sector_closed
            else "chapter6_p12_plus_multihigh_ledger_open"
        ),
    )


def _evaluate_full_row(
    *,
    c2_worker_count: int,
    c2_checkpoint_path: str,
    tail_worker_count: int,
    tail_source_path: str,
    tail_checkpoint_path: str,
) -> Chapter6WLCP12PlusMultihighLedgerRow:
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
        worker_count=tail_worker_count,
        source_path=tail_source_path,
        checkpoint_path=tail_checkpoint_path,
    )
    return _combine_rows(
        c2,
        tail,
        authoritative=True,
        elapsed_seconds=time.perf_counter() - started,
    )


def _evaluate_smoke_row() -> Chapter6WLCP12PlusMultihighLedgerRow:
    return _combine_rows(
        c2_checker._evaluate_smoke_row(),
        tail_checker._evaluate_smoke_row(),
        authoritative=False,
        elapsed_seconds=0.0,
    )


def _failed_gate(
    row: Chapter6WLCP12PlusMultihighLedgerRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.minimum_high_degree == 12
        and row.source_leaf_count == 478
        and row.c2_retained_leaf_count >= 478
        and row.c2_failed_leaf_count == 0
    ):
        return "cover"
    diagnostics = (
        row.finite_normalized_c2_upper,
        row.p122_tail_fixed_mass_c2_upper,
        row.fixed_mass_total_normalized_c2_upper,
        row.normalized_c2_target,
        row.fixed_mass_total_c2_margin_factor,
        row.fixed_mass_total_normalized_c3_upper,
        row.normalized_c3_target,
        row.fixed_mass_total_c3_margin_factor,
        row.fixed_mass_total_normalized_c4_upper,
        row.normalized_c4_target,
        row.fixed_mass_total_c4_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.fixed_mass_total_normalized_c2_upper
        < row.normalized_c2_target
        and row.fixed_mass_total_normalized_c3_upper
        < row.normalized_c3_target
        and row.fixed_mass_total_normalized_c4_upper
        < row.normalized_c4_target
        and row.fixed_mass_total_c2_margin_factor > 1.0
        and row.fixed_mass_total_c3_margin_factor > 1.0
        and row.fixed_mass_total_c4_margin_factor > 1.0
        and row.p12_plus_full_finite_c2_enclosed
        and row.p122_tail_fixed_mass_c2_enclosed
        and row.p12_plus_fixed_mass_c3_enclosed
        and row.p12_plus_fixed_mass_c4_enclosed
        and row.full_p12_plus_multihigh_sector_enclosed
        and row.status == "chapter6_p12_plus_multihigh_ledger_closed"
    ):
        return "multihigh_budget"
    if not (
        not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP12PlusMultihighLedgerRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            c2_worker_count=arguments.c2_workers,
            c2_checkpoint_path=arguments.c2_checkpoint,
            tail_worker_count=arguments.tail_workers,
            tail_source_path=arguments.tail_source,
            tail_checkpoint_path=arguments.tail_checkpoint,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"minimum_high_degree={row.minimum_high_degree}")
    print(
        "finite_normalized_c2_upper="
        f"{row.finite_normalized_c2_upper:.15g}"
    )
    print(
        "p122_tail_fixed_mass_c2_upper="
        f"{row.p122_tail_fixed_mass_c2_upper:.15g}"
    )
    print(
        "fixed_mass_total_normalized_c2_upper="
        f"{row.fixed_mass_total_normalized_c2_upper:.15g}"
    )
    print(
        "fixed_mass_total_normalized_c3_upper="
        f"{row.fixed_mass_total_normalized_c3_upper:.15g}"
    )
    print(
        "fixed_mass_total_normalized_c4_upper="
        f"{row.fixed_mass_total_normalized_c4_upper:.15g}"
    )
    print(
        "full_p12_plus_multihigh_sector_enclosed="
        f"{int(row.full_p12_plus_multihigh_sector_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: angular P12+ fixed-mass multihigh sector enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
