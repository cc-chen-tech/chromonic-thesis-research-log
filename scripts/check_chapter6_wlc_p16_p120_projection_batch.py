#!/usr/bin/env python3
"""Check the signed finite projection for every even mode P16 through P120."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

try:
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_correlated_box as mode_checker

from chromonic.chapter6_wlc_high_mode_tail import (
    evaluate_chapter6_finite_high_projection_sector,
)


CHAPTER6_FINITE_PROJECTION_HIGH_DEGREES = tuple(range(16, 122, 2))


@dataclass(frozen=True)
class Chapter6WLCP16P120ProjectionBatchRow:
    high_degree_minimum: int
    high_degree_maximum: int
    high_degree_count: int
    finite_projection_sector_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    elapsed_seconds: float
    mode_rows: tuple[mode_checker.Chapter6WLCP10CorrelatedBoxRow, ...]
    authoritative_source_evaluated: bool
    every_mode_enclosed: bool
    finite_projection_sector_budget_positive: bool
    finite_projection_sector_certified: bool
    projection_exterior_enclosed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _assemble_row(
    mode_rows: tuple[mode_checker.Chapter6WLCP10CorrelatedBoxRow, ...],
    *,
    authoritative_source_evaluated: bool,
) -> Chapter6WLCP16P120ProjectionBatchRow:
    every_mode = bool(
        all(
            mode_checker._failed_gate(
                row,
                expected_full=authoritative_source_evaluated,
                expected_high_degree=row.high_degree,
            )
            is None
            for row in mode_rows
        )
    )
    target = mode_rows[0].mixed_fourth_target
    sector = evaluate_chapter6_finite_high_projection_sector(
        high_degrees=tuple(row.high_degree for row in mode_rows),
        embedded_fourth_frobenius_uppers=tuple(
            row.p10_correlated_frobenius_upper for row in mode_rows
        ),
        every_mode_enclosed=every_mode,
        mixed_fourth_target=target,
    )
    return Chapter6WLCP16P120ProjectionBatchRow(
        high_degree_minimum=sector.high_degree_minimum,
        high_degree_maximum=sector.high_degree_maximum,
        high_degree_count=sector.high_degree_count,
        finite_projection_sector_frobenius_upper=(
            sector.finite_projection_sector_frobenius_upper
        ),
        mixed_fourth_target=sector.mixed_fourth_target,
        target_margin_factor=sector.target_margin_factor,
        elapsed_seconds=max(row.elapsed_seconds for row in mode_rows),
        mode_rows=mode_rows,
        authoritative_source_evaluated=authoritative_source_evaluated,
        every_mode_enclosed=sector.every_mode_enclosed,
        finite_projection_sector_budget_positive=(
            sector.finite_projection_sector_budget_positive
        ),
        finite_projection_sector_certified=(
            sector.finite_projection_sector_certified
        ),
        projection_exterior_enclosed=sector.projection_exterior_enclosed,
        full_p2468_ball_enclosed=sector.full_p2468_ball_enclosed,
        continuum_source_enclosed=sector.continuum_source_enclosed,
        continuum_coercivity=sector.continuum_coercivity,
        status="closed" if sector.closed else "open",
    )


def _evaluate_full_row() -> Chapter6WLCP16P120ProjectionBatchRow:
    rows = mode_checker._evaluate_full_rows(
        CHAPTER6_FINITE_PROJECTION_HIGH_DEGREES
    )
    return _assemble_row(rows, authoritative_source_evaluated=True)


def _evaluate_smoke_row() -> Chapter6WLCP16P120ProjectionBatchRow:
    target = 2701.73608171408
    rows = tuple(
        replace(
            mode_checker._evaluate_smoke_row(degree),
            p10_correlated_frobenius_upper=1.0,
            maximum_directional_response_upper=1.0,
            mixed_fourth_target=target,
            target_margin_factor=target,
            elapsed_seconds=0.0,
        )
        for degree in CHAPTER6_FINITE_PROJECTION_HIGH_DEGREES
    )
    return _assemble_row(rows, authoritative_source_evaluated=False)


def _failed_gate(
    row: Chapter6WLCP16P120ProjectionBatchRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.finite_projection_sector_frobenius_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.high_degree_minimum == 16
        and row.high_degree_maximum == 120
        and row.high_degree_count
        == len(CHAPTER6_FINITE_PROJECTION_HIGH_DEGREES)
        and len(row.mode_rows) == row.high_degree_count
        and tuple(item.high_degree for item in row.mode_rows)
        == CHAPTER6_FINITE_PROJECTION_HIGH_DEGREES
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
    ):
        return "source"
    if not (
        row.every_mode_enclosed
        and row.finite_projection_sector_frobenius_upper
        < row.mixed_fourth_target
        and row.target_margin_factor > 1.0
        and row.finite_projection_sector_budget_positive
        and row.finite_projection_sector_certified
        and row.status == "closed"
    ):
        return "finite_projection"
    if not (
        not row.projection_exterior_enclosed
        and not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP16P120ProjectionBatchRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degree_minimum={row.high_degree_minimum}")
    print(f"high_degree_maximum={row.high_degree_maximum}")
    print(f"high_degree_count={row.high_degree_count}")
    print(
        "finite_projection_sector_frobenius_upper="
        f"{row.finite_projection_sector_frobenius_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "finite_projection_sector_certified="
        f"{int(row.finite_projection_sector_certified)}"
    )
    print(
        "projection_exterior_enclosed="
        f"{int(row.projection_exterior_enclosed)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if full:
        print("degree,embedded_fourth_frobenius_upper")
        for item in row.mode_rows:
            print(
                f"{item.high_degree},"
                f"{item.p10_correlated_frobenius_upper:.15g}"
            )
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: P16--P120 finite projection did not close")
        return 1
    print("check=passed: P16--P120 signed finite projection enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
