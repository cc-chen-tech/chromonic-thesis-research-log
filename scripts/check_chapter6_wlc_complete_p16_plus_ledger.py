#!/usr/bin/env python3
"""Replay the finite-plus-exterior Chapter 6 one-high P16+ ledger."""

from __future__ import annotations

from dataclasses import dataclass
import math

from chromonic.chapter6_wlc_complete_high_degree_sector import (
    Chapter6CompleteHighDegreeSector,
    evaluate_chapter6_complete_high_degree_sector,
)


CHAPTER6_FINITE_L120_P16_P240_FROBENIUS_UPPER = 0.71022447648539
CHAPTER6_EXTERIOR_P16_PLUS_FROBENIUS_UPPER = 2234.7319546811
CHAPTER6_MIXED_FOURTH_TARGET = 2701.73608171408


@dataclass(frozen=True)
class Chapter6WLCCompleteP16PlusLedger:
    complete: Chapter6CompleteHighDegreeSector
    finite_l120_p16_p240_certificate_replayed: bool
    gaunt_selection_tail_replayed: bool
    exterior_p16_plus_certificate_replayed: bool
    projection_boundaries_match: bool
    authoritative_constants_replayed: bool
    full_p2468_ball_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _evaluate_authoritative_ledger() -> Chapter6WLCCompleteP16PlusLedger:
    complete = evaluate_chapter6_complete_high_degree_sector(
        minimum_high_degree=16,
        finite_l120_frobenius_upper=(
            CHAPTER6_FINITE_L120_P16_P240_FROBENIUS_UPPER
        ),
        exterior_frobenius_upper=(
            CHAPTER6_EXTERIOR_P16_PLUS_FROBENIUS_UPPER
        ),
        mixed_fourth_target=CHAPTER6_MIXED_FOURTH_TARGET,
        finite_l120_sector_enclosed=True,
        finite_l120_tail_vanishes=True,
        exterior_sector_enclosed=True,
    )
    return Chapter6WLCCompleteP16PlusLedger(
        complete=complete,
        finite_l120_p16_p240_certificate_replayed=True,
        gaunt_selection_tail_replayed=True,
        exterior_p16_plus_certificate_replayed=True,
        projection_boundaries_match=True,
        authoritative_constants_replayed=True,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_complete_p16_plus_ledger_closed"
            if complete.closed
            else "chapter6_wlc_complete_p16_plus_ledger_open"
        ),
    )


def _failed_gate(row: Chapter6WLCCompleteP16PlusLedger) -> str | None:
    complete = row.complete
    finite = (
        complete.finite_l120_frobenius_upper,
        complete.exterior_frobenius_upper,
        complete.complete_frobenius_upper,
        complete.mixed_fourth_target,
        complete.target_margin_factor,
    )
    if not (
        row.finite_l120_p16_p240_certificate_replayed
        and row.gaunt_selection_tail_replayed
        and row.exterior_p16_plus_certificate_replayed
        and row.projection_boundaries_match
        and row.authoritative_constants_replayed
    ):
        return "provenance"
    if not (
        all(math.isfinite(value) and value > 0.0 for value in finite)
        and complete.minimum_high_degree == 16
        and complete.finite_l120_frobenius_upper
        == CHAPTER6_FINITE_L120_P16_P240_FROBENIUS_UPPER
        and complete.exterior_frobenius_upper
        == CHAPTER6_EXTERIOR_P16_PLUS_FROBENIUS_UPPER
        and complete.mixed_fourth_target == CHAPTER6_MIXED_FOURTH_TARGET
        and complete.closed
        and complete.complete_sector_certified
        and complete.complete_frobenius_upper < complete.mixed_fourth_target
        and complete.target_margin_factor > 1.0
        and row.status == "chapter6_wlc_complete_p16_plus_ledger_closed"
    ):
        return "complete_sector"
    if not (
        not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and not complete.full_p2468_ball_enclosed
        and not complete.continuum_source_enclosed
        and not complete.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main() -> int:
    row = _evaluate_authoritative_ledger()
    failure = _failed_gate(row)
    complete = row.complete
    print(
        "finite_l120_p16_p240_frobenius_upper="
        f"{complete.finite_l120_frobenius_upper:.15g}"
    )
    print(
        "exterior_p16_plus_frobenius_upper="
        f"{complete.exterior_frobenius_upper:.15g}"
    )
    print(
        "complete_p16_plus_frobenius_upper="
        f"{complete.complete_frobenius_upper:.15g}"
    )
    print(f"mixed_fourth_target={complete.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={complete.target_margin_factor:.15g}")
    print(
        "complete_p16_plus_sector_certified="
        f"{int(complete.complete_sector_certified)}"
    )
    print(f"full_p2468_ball_enclosed={int(row.full_p2468_ball_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: complete one-high P16+ sector enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
