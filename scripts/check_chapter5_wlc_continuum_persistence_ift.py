#!/usr/bin/env python3
"""Check the qualitative continuous coexistence branch near ``l_p=10``."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

from chromonic.chapter5_wlc_continuum_persistence_ift import (
    certify_chapter5_wlc_continuum_persistence_ift,
)

try:
    from scripts import (
        check_chapter5_wlc_continuum_common_tangent_root as root_checker,
    )
except ModuleNotFoundError:
    import check_chapter5_wlc_continuum_common_tangent_root as root_checker


@dataclass(frozen=True)
class Chapter5WLCContinuumPersistenceIFTRow:
    baseline_persistence_length: float
    source_invariance_slack_lower: float
    source_contraction_margin_lower: float
    root_krawczyk_margin_lower: float
    tail_gap_lower: float
    authoritative_root_evaluated: bool
    stationary_source_locally_analytic: bool
    reduced_common_tangent_locally_analytic: bool
    nonzero_persistence_neighborhood_exists: bool
    quantitative_half_width_certified: bool
    continuum_branch_tube_certified: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _smoke_row() -> Chapter5WLCContinuumPersistenceIFTRow:
    return Chapter5WLCContinuumPersistenceIFTRow(
        baseline_persistence_length=10.0,
        source_invariance_slack_lower=3e-4,
        source_contraction_margin_lower=0.2,
        root_krawczyk_margin_lower=1e-7,
        tail_gap_lower=0.1,
        authoritative_root_evaluated=False,
        stationary_source_locally_analytic=False,
        reduced_common_tangent_locally_analytic=False,
        nonzero_persistence_neighborhood_exists=False,
        quantitative_half_width_certified=False,
        continuum_branch_tube_certified=False,
        status="chapter5_wlc_continuum_persistence_ift_open",
    )


def _full_row() -> Chapter5WLCContinuumPersistenceIFTRow:
    _, root, source_completion = root_checker._evaluate_full_evidence()
    result = certify_chapter5_wlc_continuum_persistence_ift(
        baseline_persistence_length=10.0,
        source_completion=source_completion,
        common_tangent_root=root,
    )
    return Chapter5WLCContinuumPersistenceIFTRow(
        baseline_persistence_length=result.baseline_persistence_length,
        source_invariance_slack_lower=result.source_invariance_slack_lower,
        source_contraction_margin_lower=(
            result.source_contraction_margin_lower
        ),
        root_krawczyk_margin_lower=result.root_krawczyk_margin_lower,
        tail_gap_lower=result.tail_gap_lower,
        authoritative_root_evaluated=True,
        stationary_source_locally_analytic=(
            result.stationary_source_locally_analytic
        ),
        reduced_common_tangent_locally_analytic=(
            result.reduced_common_tangent_locally_analytic
        ),
        nonzero_persistence_neighborhood_exists=(
            result.nonzero_persistence_neighborhood_exists
        ),
        quantitative_half_width_certified=(
            result.quantitative_half_width_certified
        ),
        continuum_branch_tube_certified=(
            result.continuum_branch_tube_certified
        ),
        status=result.status,
    )


def _failed_gate(
    row: Chapter5WLCContinuumPersistenceIFTRow,
    *,
    expected_full: bool,
) -> str | None:
    if not all(
        math.isfinite(value) and value > 0.0
        for value in (
            row.baseline_persistence_length,
            row.source_invariance_slack_lower,
            row.source_contraction_margin_lower,
            row.root_krawczyk_margin_lower,
            row.tail_gap_lower,
        )
    ):
        return "positive_margins"
    if row.authoritative_root_evaluated != expected_full:
        return "provenance"
    if expected_full:
        if not (
            row.stationary_source_locally_analytic
            and row.reduced_common_tangent_locally_analytic
            and row.nonzero_persistence_neighborhood_exists
            and not row.quantitative_half_width_certified
            and not row.continuum_branch_tube_certified
            and row.status
            == "chapter5_wlc_continuum_persistence_ift_neighborhood_exists"
        ):
            return "qualitative_implicit_function_theorem"
    elif not (
        not row.stationary_source_locally_analytic
        and not row.reduced_common_tangent_locally_analytic
        and not row.nonzero_persistence_neighborhood_exists
        and not row.quantitative_half_width_certified
        and not row.continuum_branch_tube_certified
        and row.status == "chapter5_wlc_continuum_persistence_ift_open"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    *,
    evaluator: Callable[[], Chapter5WLCContinuumPersistenceIFTRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    try:
        row = evaluator() if evaluator is not None else (
            _full_row() if full else _smoke_row()
        )
    except (ArithmeticError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print(f"source_error_detail={error!r}")
        print("first_failed_gate=source_evaluation")
        print("check=failed: persistence IFT evidence unavailable")
        return 1
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    for name in (
        "baseline_persistence_length",
        "source_invariance_slack_lower",
        "source_contraction_margin_lower",
        "root_krawczyk_margin_lower",
        "tail_gap_lower",
    ):
        print(f"{name}={getattr(row, name):.15g}")
    for name in (
        "stationary_source_locally_analytic",
        "reduced_common_tangent_locally_analytic",
        "nonzero_persistence_neighborhood_exists",
        "quantitative_half_width_certified",
        "continuum_branch_tube_certified",
    ):
        print(f"{name}={str(bool(getattr(row, name))).lower()}")
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: persistence IFT gate is open")
        return 1
    if full:
        print(
            "check=passed: a locally unique continuous coexistence branch "
            "exists on some nonzero log-persistence neighborhood; its "
            "numerical half-width remains open"
        )
    else:
        print(
            "check=passed: smoke path preserves the qualitative and "
            "quantitative claim boundaries"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
