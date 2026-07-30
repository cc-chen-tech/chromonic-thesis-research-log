#!/usr/bin/env python3
"""Audit the first density-interval pieces of the Chapter 5 source tube."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

from chromonic.chapter5_wlc_source_density_tube import (
    certify_chapter5_wlc_density_low_response_transfer,
)

try:
    from scripts import check_chapter5_wlc_high_cubic_pilot as source_checker
except ModuleNotFoundError:
    import check_chapter5_wlc_high_cubic_pilot as source_checker


TARGET_DENSITY_RADIUS = 1e-6


@dataclass(frozen=True)
class Chapter5WLCSourceDensityIntervalRow:
    center_molecular_density: float
    density_half_width: float
    density_interval: tuple[float, float]
    center_low_response_operator_upper: float
    spectral_gap_lower: float
    authoritative_source_evaluated: bool
    density_interval_mass_newton_enclosed: bool
    center_low_response_enclosed: bool
    correlated_high_comparison_enclosed: bool
    source_cross_enclosed: bool
    source_support_exhausted: bool
    combined_low_response_uniform: bool
    complete_high_response_uniform: bool
    density_parameterized_source_tube: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_smoke_row() -> Chapter5WLCSourceDensityIntervalRow:
    center = 2.365513476625477
    return Chapter5WLCSourceDensityIntervalRow(
        center_molecular_density=center,
        density_half_width=TARGET_DENSITY_RADIUS,
        density_interval=(
            math.nextafter(center - TARGET_DENSITY_RADIUS, -math.inf),
            math.nextafter(center + TARGET_DENSITY_RADIUS, math.inf),
        ),
        center_low_response_operator_upper=0.575496103243,
        spectral_gap_lower=0.14099675601345532,
        authoritative_source_evaluated=False,
        density_interval_mass_newton_enclosed=True,
        center_low_response_enclosed=True,
        correlated_high_comparison_enclosed=True,
        source_cross_enclosed=True,
        source_support_exhausted=True,
        combined_low_response_uniform=False,
        complete_high_response_uniform=False,
        density_parameterized_source_tube=False,
        continuum_coercivity=False,
        status="chapter5_wlc_source_density_interval_partial",
    )


def _evaluate_full_row() -> Chapter5WLCSourceDensityIntervalRow:
    comparison = (
        source_checker.evaluate_chapter5_wlc_source_rectangle_comparison_evidence(
            TARGET_DENSITY_RADIUS
        )
    )
    low_upper, low_closed = source_checker._certified_center_low_response(
        comparison.source,
        target_density_radius=TARGET_DENSITY_RADIUS,
    )
    source_completion_row = source_checker._evaluate_full_row()
    low_transfer = certify_chapter5_wlc_density_low_response_transfer(
        source_completion=source_completion_row.source_completion,
        center_molecular_density=comparison.molecular_density,
        density_half_width=TARGET_DENSITY_RADIUS,
    )
    cell = comparison.correlated_cell
    return Chapter5WLCSourceDensityIntervalRow(
        center_molecular_density=comparison.molecular_density,
        density_half_width=comparison.target_density_radius,
        density_interval=comparison.target_density_interval,
        center_low_response_operator_upper=low_upper,
        spectral_gap_lower=cell.spectral_gap_lower,
        authoritative_source_evaluated=True,
        density_interval_mass_newton_enclosed=(
            cell.lambda_interval_newton_enclosed
        ),
        center_low_response_enclosed=low_closed,
        correlated_high_comparison_enclosed=comparison.closed,
        source_cross_enclosed=comparison.source_cross_enclosed,
        source_support_exhausted=comparison.source_support_exhausted,
        combined_low_response_uniform=low_transfer.closed,
        complete_high_response_uniform=False,
        density_parameterized_source_tube=False,
        continuum_coercivity=False,
        status="chapter5_wlc_source_density_interval_low_product_enclosed",
    )


def _failed_gate(
    row: Chapter5WLCSourceDensityIntervalRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.center_molecular_density,
        row.density_half_width,
        *row.density_interval,
        row.center_low_response_operator_upper,
        row.spectral_gap_lower,
    )
    if not all(math.isfinite(value) for value in scalars):
        return "finite"
    flags = (
        row.authoritative_source_evaluated,
        row.density_interval_mass_newton_enclosed,
        row.center_low_response_enclosed,
        row.correlated_high_comparison_enclosed,
        row.source_cross_enclosed,
        row.source_support_exhausted,
        row.combined_low_response_uniform,
        row.complete_high_response_uniform,
        row.density_parameterized_source_tube,
        row.continuum_coercivity,
    )
    if not all(isinstance(flag, bool) for flag in flags):
        return "evidence_types"
    if row.authoritative_source_evaluated != expected_full:
        return "provenance"
    if not (
        row.center_molecular_density > 0.0
        and row.density_half_width == TARGET_DENSITY_RADIUS
        and row.density_interval[0]
        < row.center_molecular_density
        < row.density_interval[1]
        and row.center_low_response_operator_upper < 1.0
        and row.spectral_gap_lower > 0.0
        and row.density_interval_mass_newton_enclosed
        and row.center_low_response_enclosed
        and row.correlated_high_comparison_enclosed
        and row.source_cross_enclosed
        and row.source_support_exhausted
    ):
        return "partial_interval_evidence"
    if not (
        row.combined_low_response_uniform == expected_full
        and not row.complete_high_response_uniform
        and not row.density_parameterized_source_tube
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    expected_status = (
        "chapter5_wlc_source_density_interval_low_product_enclosed"
        if expected_full
        else "chapter5_wlc_source_density_interval_partial"
    )
    if row.status != expected_status:
        return "status"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCSourceDensityIntervalRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _evaluate_full_row() if full else _evaluate_smoke_row()
        )
    except (ArithmeticError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"density_interval_lower={row.density_interval[0]:.15g}")
    print(f"density_interval_upper={row.density_interval[1]:.15g}")
    print(
        "center_low_response_operator_upper="
        f"{row.center_low_response_operator_upper:.15g}"
    )
    print(f"spectral_gap_lower={row.spectral_gap_lower:.15g}")
    for name in (
        "density_interval_mass_newton_enclosed",
        "center_low_response_enclosed",
        "correlated_high_comparison_enclosed",
        "source_cross_enclosed",
        "source_support_exhausted",
        "combined_low_response_uniform",
        "complete_high_response_uniform",
        "density_parameterized_source_tube",
        "continuum_coercivity",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: density-interval source evidence is inconsistent")
        return 1
    print(
        "check=passed: density-low product and correlated comparison close; "
        "the complete high response and source tube remain open"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
