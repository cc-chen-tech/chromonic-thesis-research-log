#!/usr/bin/env python3
"""Check every signed L120 finite one-high sector from P16 through P240."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

try:
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p10_projection_refinement as refinement
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p10_projection_refinement as refinement

from chromonic.chapter6_wlc_high_mode_tail import (
    evaluate_chapter6_finite_high_projection_sector,
)


CHAPTER6_L120_PROJECTION_MAXIMUM_DEGREE = 120
CHAPTER6_L120_FINITE_HIGH_DEGREES = tuple(range(16, 242, 2))


@dataclass(frozen=True)
class Chapter6WLCP16P240L120ProjectionBatchRow:
    projection_maximum_degree: int
    high_degree_minimum: int
    high_degree_maximum: int
    high_degree_count: int
    finite_l120_p16_p240_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    elapsed_seconds: float
    mode_rows: tuple[mode_checker.Chapter6WLCP10CorrelatedBoxRow, ...]
    authoritative_source_evaluated: bool
    every_mode_enclosed: bool
    gaunt_selection_limit_certified: bool
    finite_l120_p16_p240_sector_certified: bool
    finite_l120_tail_vanishes_above_p240: bool
    exterior_p16_plus_sector_enclosed: bool
    complete_p16_plus_sector_enclosed: bool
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
) -> Chapter6WLCP16P240L120ProjectionBatchRow:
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
    selection = bool(
        sector.high_degree_maximum
        == 2 * CHAPTER6_L120_PROJECTION_MAXIMUM_DEGREE
    )
    certified = bool(sector.closed and selection)
    return Chapter6WLCP16P240L120ProjectionBatchRow(
        projection_maximum_degree=CHAPTER6_L120_PROJECTION_MAXIMUM_DEGREE,
        high_degree_minimum=sector.high_degree_minimum,
        high_degree_maximum=sector.high_degree_maximum,
        high_degree_count=sector.high_degree_count,
        finite_l120_p16_p240_frobenius_upper=(
            sector.finite_projection_sector_frobenius_upper
        ),
        mixed_fourth_target=target,
        target_margin_factor=sector.target_margin_factor,
        elapsed_seconds=max(row.elapsed_seconds for row in mode_rows),
        mode_rows=mode_rows,
        authoritative_source_evaluated=authoritative_source_evaluated,
        every_mode_enclosed=every_mode,
        gaunt_selection_limit_certified=selection,
        finite_l120_p16_p240_sector_certified=certified,
        finite_l120_tail_vanishes_above_p240=selection,
        exterior_p16_plus_sector_enclosed=False,
        complete_p16_plus_sector_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if certified else "open",
    )


def _evaluate_full_row() -> Chapter6WLCP16P240L120ProjectionBatchRow:
    root = refinement._refined_roots()[-1]
    rows = mode_checker._evaluate_root_rows(
        root,
        CHAPTER6_L120_FINITE_HIGH_DEGREES,
    )
    return _assemble_row(rows, authoritative_source_evaluated=True)


def _evaluate_smoke_row() -> Chapter6WLCP16P240L120ProjectionBatchRow:
    target = 2701.73608171408
    rows = tuple(
        replace(
            mode_checker._evaluate_smoke_row(degree),
            p10_correlated_frobenius_upper=0.1,
            maximum_directional_response_upper=0.1,
            mixed_fourth_target=target,
            target_margin_factor=target / 0.1,
            elapsed_seconds=0.0,
        )
        for degree in CHAPTER6_L120_FINITE_HIGH_DEGREES
    )
    return _assemble_row(rows, authoritative_source_evaluated=False)


def _failed_gate(
    row: Chapter6WLCP16P240L120ProjectionBatchRow,
    *,
    expected_full: bool,
) -> str | None:
    finite = (
        row.finite_l120_p16_p240_frobenius_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.projection_maximum_degree == 120
        and row.high_degree_minimum == 16
        and row.high_degree_maximum == 240
        and row.high_degree_count == 113
        and len(row.mode_rows) == row.high_degree_count
        and tuple(item.high_degree for item in row.mode_rows)
        == CHAPTER6_L120_FINITE_HIGH_DEGREES
        and all(math.isfinite(value) and value >= 0.0 for value in finite)
    ):
        return "source"
    if not (
        row.every_mode_enclosed
        and row.gaunt_selection_limit_certified
        and row.finite_l120_p16_p240_sector_certified
        and row.finite_l120_tail_vanishes_above_p240
        and row.finite_l120_p16_p240_frobenius_upper
        < row.mixed_fourth_target
        and row.target_margin_factor > 1.0
        and row.status == "closed"
    ):
        return "finite_l120_sector"
    if not (
        not row.exterior_p16_plus_sector_enclosed
        and not row.complete_p16_plus_sector_enclosed
        and not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[
        [], Chapter6WLCP16P240L120ProjectionBatchRow
    ]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"projection_maximum_degree={row.projection_maximum_degree}")
    print(f"high_degree_minimum={row.high_degree_minimum}")
    print(f"high_degree_maximum={row.high_degree_maximum}")
    print(f"high_degree_count={row.high_degree_count}")
    print(
        "finite_l120_p16_p240_frobenius_upper="
        f"{row.finite_l120_p16_p240_frobenius_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "finite_l120_p16_p240_sector_certified="
        f"{int(row.finite_l120_p16_p240_sector_certified)}"
    )
    print(
        "finite_l120_tail_vanishes_above_p240="
        f"{int(row.finite_l120_tail_vanishes_above_p240)}"
    )
    print(
        "exterior_p16_plus_sector_enclosed="
        f"{int(row.exterior_p16_plus_sector_enclosed)}"
    )
    print(
        "complete_p16_plus_sector_enclosed="
        f"{int(row.complete_p16_plus_sector_enclosed)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if full:
        print("degree,embedded_fourth_frobenius_upper")
        for item in row.mode_rows:
            print(
                f"{item.high_degree},"
                f"{item.p10_correlated_frobenius_upper:.15g}"
            )
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: signed finite L120 P16--P240 sector enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
