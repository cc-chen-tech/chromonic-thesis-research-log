#!/usr/bin/env python3
"""Verify one nonzero persistence interval of continuum stationary sources."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

from scripts.check_chapter5_wlc_high_cubic_pilot import (
    evaluate_chapter5_wlc_persistence_source_rectangle_evidence,
)


TARGET_BASELINE_PERSISTENCE = 10.0
TARGET_LOG_PERSISTENCE_HALF_WIDTH = 1e-5
TARGET_DENSITY_RADIUS = 5e-6


@dataclass(frozen=True)
class Chapter5WLCPersistenceSourceRectangleRow:
    baseline_persistence_length: float
    log_persistence_half_width: float
    persistence_length_lower: float
    persistence_length_upper: float
    target_density_radius: float
    low_response_upper: float
    high_response_upper: float
    low_residual_upper: float
    high_residual_upper: float
    source_locally_unique: bool
    source_rectangle_transferred: bool
    thermodynamic_transfer_enclosed: bool
    continuum_branch_tube_certified: bool
    authoritative_evidence_evaluated: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter5WLCPersistenceSourceRectangleRow:
    certificate = evaluate_chapter5_wlc_persistence_source_rectangle_evidence(
        target_density_radius=TARGET_DENSITY_RADIUS,
        log_persistence_half_width=TARGET_LOG_PERSISTENCE_HALF_WIDTH,
    )
    radii = certificate.source_completion.radii_certificate
    lower, upper = certificate.persistence_length_interval
    return Chapter5WLCPersistenceSourceRectangleRow(
        baseline_persistence_length=certificate.baseline_persistence_length,
        log_persistence_half_width=certificate.log_persistence_half_width,
        persistence_length_lower=lower,
        persistence_length_upper=upper,
        target_density_radius=TARGET_DENSITY_RADIUS,
        low_response_upper=radii.center_low_response_bound,
        high_response_upper=radii.high_response_on_ball,
        low_residual_upper=radii.low_residual_bound,
        high_residual_upper=radii.high_residual_bound,
        source_locally_unique=certificate.source_completion.locally_unique,
        source_rectangle_transferred=certificate.source_rectangle_transferred,
        thermodynamic_transfer_enclosed=(
            certificate.thermodynamic_transfer_enclosed
        ),
        continuum_branch_tube_certified=(
            certificate.continuum_branch_tube_certified
        ),
        authoritative_evidence_evaluated=True,
        status=certificate.status,
    )


def _evaluate_smoke_row() -> Chapter5WLCPersistenceSourceRectangleRow:
    lower = math.nextafter(
        TARGET_BASELINE_PERSISTENCE
        * math.exp(-TARGET_LOG_PERSISTENCE_HALF_WIDTH),
        -math.inf,
    )
    upper = math.nextafter(
        TARGET_BASELINE_PERSISTENCE
        * math.exp(TARGET_LOG_PERSISTENCE_HALF_WIDTH),
        math.inf,
    )
    return Chapter5WLCPersistenceSourceRectangleRow(
        baseline_persistence_length=TARGET_BASELINE_PERSISTENCE,
        log_persistence_half_width=TARGET_LOG_PERSISTENCE_HALF_WIDTH,
        persistence_length_lower=lower,
        persistence_length_upper=upper,
        target_density_radius=TARGET_DENSITY_RADIUS,
        low_response_upper=0.0,
        high_response_upper=0.0,
        low_residual_upper=0.0,
        high_residual_upper=0.0,
        source_locally_unique=False,
        source_rectangle_transferred=False,
        thermodynamic_transfer_enclosed=False,
        continuum_branch_tube_certified=False,
        authoritative_evidence_evaluated=False,
        status="chapter5_wlc_persistence_source_rectangle_smoke",
    )


def _failed_gate(
    row: Chapter5WLCPersistenceSourceRectangleRow,
    *,
    expected_full: bool,
) -> str | None:
    expected_lower = TARGET_BASELINE_PERSISTENCE * math.exp(
        -TARGET_LOG_PERSISTENCE_HALF_WIDTH
    )
    expected_upper = TARGET_BASELINE_PERSISTENCE * math.exp(
        TARGET_LOG_PERSISTENCE_HALF_WIDTH
    )
    if not (
        row.authoritative_evidence_evaluated == expected_full
        and row.baseline_persistence_length == TARGET_BASELINE_PERSISTENCE
        and row.log_persistence_half_width
        == TARGET_LOG_PERSISTENCE_HALF_WIDTH
        and row.target_density_radius == TARGET_DENSITY_RADIUS
        and row.persistence_length_lower <= expected_lower
        < TARGET_BASELINE_PERSISTENCE
        < expected_upper <= row.persistence_length_upper
    ):
        return "configuration"
    if row.thermodynamic_transfer_enclosed or row.continuum_branch_tube_certified:
        return "claim_boundary"
    if not expected_full:
        return None
    diagnostics = (
        row.low_response_upper,
        row.high_response_upper,
        row.low_residual_upper,
        row.high_residual_upper,
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in diagnostics):
        return "diagnostics"
    if not (
        row.low_response_upper < 1.0
        and row.high_response_upper < 0.1
        and row.source_locally_unique
        and row.source_rectangle_transferred
        and row.status
        == "chapter5_wlc_persistence_source_rectangle_transferred"
    ):
        return "source_rectangle"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter5WLCPersistenceSourceRectangleRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"log_persistence_half_width={row.log_persistence_half_width:.15g}")
    print(f"persistence_length_lower={row.persistence_length_lower:.15g}")
    print(f"persistence_length_upper={row.persistence_length_upper:.15g}")
    print(f"low_response_upper={row.low_response_upper:.15g}")
    print(f"high_response_upper={row.high_response_upper:.15g}")
    print(f"low_residual_upper={row.low_residual_upper:.15g}")
    print(f"high_residual_upper={row.high_residual_upper:.15g}")
    print(
        "source_rectangle_transferred="
        f"{str(row.source_rectangle_transferred).lower()}"
    )
    print(
        "thermodynamic_transfer_enclosed="
        f"{str(row.thermodynamic_transfer_enclosed).lower()}"
    )
    print(
        "continuum_branch_tube_certified="
        f"{str(row.continuum_branch_tube_certified).lower()}"
    )
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    if full:
        print(
            "check=passed: nonzero Chapter 5 persistence source rectangle "
            "transferred; thermodynamic branch remains open"
        )
    else:
        print("check=passed: persistence source-rectangle wiring smoke")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
