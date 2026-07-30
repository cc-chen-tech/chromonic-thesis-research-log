#!/usr/bin/env python3
"""Check the conditional Chapter 6 WLC Schur source-slaving bound."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_source_sobolev as sobolev_checker

from chromonic.chapter6_wlc_schur_slaving import (
    evaluate_chapter6_wlc_psd_working_ball_target,
    evaluate_chapter6_wlc_schur_slaving_bound,
)


CHAPTER6_SCHUR_SOURCE_MAXIMUM_DEGREE = 200
CHAPTER6_SCHUR_SOURCE_ENERGY_RESIDUAL = 0.0039611299337343588
CHAPTER6_SCHUR_CENTER_LOW_RESPONSE = 0.31694369524587468
CHAPTER6_SCHUR_CENTER_HIGH_RESPONSE = 0.003327502334483437
CHAPTER6_SCHUR_TOTAL_INTERACTION_EMBEDDING = 2.0292267479275656
CHAPTER6_SCHUR_WORKING_FIELD_RADIUS = 0.07
CHAPTER6_SCHUR_HIGH_RESPONSE_ON_BALL = 0.07142457545


@dataclass(frozen=True)
class Chapter6WLCSchurSourceSlavingRow:
    source_maximum_degree: int
    source_energy_residual_bound: float
    center_low_response_bound: float
    center_high_response_bound: float
    center_cross_response_bound: float
    center_schur_determinant: float
    center_spectral_radius: float
    center_low_correction_bound: float
    center_high_correction_bound: float
    center_schur_energy_correction_bound: float
    center_one_block_energy_correction_bound: float
    center_improvement_factor: float
    total_interaction_embedding: float
    working_field_radius: float
    working_energy_radius: float
    high_response_on_ball: float
    maximum_uniform_low_response_bound: float
    one_block_maximum_uniform_low_response_bound: float
    allowable_low_response_improvement: float
    center_low_response_within_target: bool
    projected_high_residual_closed: bool
    high_ball_response_enclosed: bool
    conditional_schur_slaving_closed: bool
    uniform_low_block_certified: bool
    nonzero_p10_base: bool
    nonzero_p12_plus_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=2e-10, atol=2e-12))


def _build_row(
    *,
    source_maximum_degree: int,
    source_energy_residual_bound: float,
    center_low_response_bound: float,
    center_high_response_bound: float,
    total_interaction_embedding: float,
    working_field_radius: float,
    high_response_on_ball: float,
    projected_high_residual_closed: bool,
    high_ball_response_enclosed: bool,
) -> Chapter6WLCSchurSourceSlavingRow:
    cross = float(
        math.sqrt(center_low_response_bound * center_high_response_bound)
    )
    center = evaluate_chapter6_wlc_schur_slaving_bound(
        low_response_bound=center_low_response_bound,
        high_response_bound=center_high_response_bound,
        cross_response_bound=cross,
        low_residual_bound=0.0,
        high_residual_bound=source_energy_residual_bound,
    )
    working_energy_radius = float(
        working_field_radius / total_interaction_embedding
    )
    target = evaluate_chapter6_wlc_psd_working_ball_target(
        high_response_bound=high_response_on_ball,
        high_residual_bound=source_energy_residual_bound,
        working_radius=working_energy_radius,
    )
    provisional = Chapter6WLCSchurSourceSlavingRow(
        source_maximum_degree=int(source_maximum_degree),
        source_energy_residual_bound=float(source_energy_residual_bound),
        center_low_response_bound=float(center_low_response_bound),
        center_high_response_bound=float(center_high_response_bound),
        center_cross_response_bound=cross,
        center_schur_determinant=float(center.schur_determinant),
        center_spectral_radius=float(center.spectral_radius),
        center_low_correction_bound=float(center.low_correction_bound),
        center_high_correction_bound=float(center.high_correction_bound),
        center_schur_energy_correction_bound=float(
            center.euclidean_correction_bound
        ),
        center_one_block_energy_correction_bound=float(
            center.one_block_correction_bound
        ),
        center_improvement_factor=float(center.improvement_factor),
        total_interaction_embedding=float(total_interaction_embedding),
        working_field_radius=float(working_field_radius),
        working_energy_radius=working_energy_radius,
        high_response_on_ball=float(high_response_on_ball),
        maximum_uniform_low_response_bound=float(
            target.maximum_low_response_bound
        ),
        one_block_maximum_uniform_low_response_bound=float(
            target.one_block_maximum_low_response_bound
        ),
        allowable_low_response_improvement=float(
            target.allowable_low_response_improvement
        ),
        center_low_response_within_target=bool(
            center_low_response_bound < target.maximum_low_response_bound
        ),
        projected_high_residual_closed=bool(
            projected_high_residual_closed
        ),
        high_ball_response_enclosed=bool(high_ball_response_enclosed),
        conditional_schur_slaving_closed=bool(center.closed and target.closed),
        uniform_low_block_certified=False,
        nonzero_p10_base=False,
        nonzero_p12_plus_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status="not_closed",
    )
    status = "closed" if _failed_gate(
        replace(provisional, status="closed")
    ) is None else "not_closed"
    return replace(provisional, status=status)


def _smoke_row() -> Chapter6WLCSchurSourceSlavingRow:
    return _build_row(
        source_maximum_degree=CHAPTER6_SCHUR_SOURCE_MAXIMUM_DEGREE,
        source_energy_residual_bound=CHAPTER6_SCHUR_SOURCE_ENERGY_RESIDUAL,
        center_low_response_bound=CHAPTER6_SCHUR_CENTER_LOW_RESPONSE,
        center_high_response_bound=CHAPTER6_SCHUR_CENTER_HIGH_RESPONSE,
        total_interaction_embedding=(
            CHAPTER6_SCHUR_TOTAL_INTERACTION_EMBEDDING
        ),
        working_field_radius=CHAPTER6_SCHUR_WORKING_FIELD_RADIUS,
        high_response_on_ball=CHAPTER6_SCHUR_HIGH_RESPONSE_ON_BALL,
        projected_high_residual_closed=True,
        high_ball_response_enclosed=True,
    )


def _evaluate_authoritative_row() -> Chapter6WLCSchurSourceSlavingRow:
    source, _ = sobolev_checker._evaluate_authoritative_row(
        CHAPTER6_SCHUR_SOURCE_MAXIMUM_DEGREE,
        None,
    )
    failure = sobolev_checker._failed_gate(
        source,
        expected_maximum_degree=CHAPTER6_SCHUR_SOURCE_MAXIMUM_DEGREE,
    )
    if failure is not None:
        raise RuntimeError(f"source Sobolev gate failed: {failure}")
    return _build_row(
        source_maximum_degree=source.maximum_degree,
        source_energy_residual_bound=source.energy_residual_bound,
        center_low_response_bound=source.low_response_bound,
        center_high_response_bound=source.high_response_bound,
        total_interaction_embedding=source.total_interaction_embedding,
        working_field_radius=source.working_radius,
        high_response_on_ball=source.high_response_on_ball,
        projected_high_residual_closed=(
            source.source_specific_residual_closed
        ),
        high_ball_response_enclosed=source.finite_target_open,
    )


def _failed_gate(row: Chapter6WLCSchurSourceSlavingRow) -> str | None:
    if not isinstance(row, Chapter6WLCSchurSourceSlavingRow):
        return "row_type"
    finite = np.asarray(
        [
            row.source_energy_residual_bound,
            row.center_low_response_bound,
            row.center_high_response_bound,
            row.center_cross_response_bound,
            row.center_schur_determinant,
            row.center_spectral_radius,
            row.center_low_correction_bound,
            row.center_high_correction_bound,
            row.center_schur_energy_correction_bound,
            row.center_one_block_energy_correction_bound,
            row.center_improvement_factor,
            row.total_interaction_embedding,
            row.working_field_radius,
            row.working_energy_radius,
            row.high_response_on_ball,
            row.maximum_uniform_low_response_bound,
            row.one_block_maximum_uniform_low_response_bound,
            row.allowable_low_response_improvement,
        ],
        dtype=float,
    )
    if not bool(np.all(np.isfinite(finite))):
        return "row_finite"
    if not (
        row.source_maximum_degree == CHAPTER6_SCHUR_SOURCE_MAXIMUM_DEGREE
        and row.source_energy_residual_bound > 0.0
        and 0.0 < row.center_low_response_bound < 1.0
        and 0.0 < row.center_high_response_bound < 1.0
        and row.total_interaction_embedding > 0.0
        and row.working_field_radius > 0.0
        and 0.0 < row.high_response_on_ball < 1.0
    ):
        return "source_inputs"
    try:
        center = evaluate_chapter6_wlc_schur_slaving_bound(
            low_response_bound=row.center_low_response_bound,
            high_response_bound=row.center_high_response_bound,
            cross_response_bound=row.center_cross_response_bound,
            low_residual_bound=0.0,
            high_residual_bound=row.source_energy_residual_bound,
        )
        target = evaluate_chapter6_wlc_psd_working_ball_target(
            high_response_bound=row.high_response_on_ball,
            high_residual_bound=row.source_energy_residual_bound,
            working_radius=row.working_energy_radius,
        )
    except (TypeError, ValueError):
        return "schur_algebra"
    center_fields = (
        (row.center_cross_response_bound, center.cross_response_bound),
        (row.center_schur_determinant, center.schur_determinant),
        (row.center_spectral_radius, center.spectral_radius),
        (row.center_low_correction_bound, center.low_correction_bound),
        (row.center_high_correction_bound, center.high_correction_bound),
        (
            row.center_schur_energy_correction_bound,
            center.euclidean_correction_bound,
        ),
        (
            row.center_one_block_energy_correction_bound,
            center.one_block_correction_bound,
        ),
        (row.center_improvement_factor, center.improvement_factor),
    )
    if not (
        all(_close(actual, expected) for actual, expected in center_fields)
        and _close(
            row.working_energy_radius,
            row.working_field_radius / row.total_interaction_embedding,
        )
        and row.center_schur_energy_correction_bound
        < row.center_one_block_energy_correction_bound
        and row.center_improvement_factor > 1.0
    ):
        return "center_schur_identity"
    target_fields = (
        (
            row.maximum_uniform_low_response_bound,
            target.maximum_low_response_bound,
        ),
        (
            row.one_block_maximum_uniform_low_response_bound,
            target.one_block_maximum_low_response_bound,
        ),
        (
            row.allowable_low_response_improvement,
            target.allowable_low_response_improvement,
        ),
    )
    if not (
        all(_close(actual, expected) for actual, expected in target_fields)
        and row.maximum_uniform_low_response_bound
        > row.one_block_maximum_uniform_low_response_bound
        and row.center_low_response_within_target
        == (
            row.center_low_response_bound
            < row.maximum_uniform_low_response_bound
        )
    ):
        return "working_ball_target"
    if not (
        row.projected_high_residual_closed
        and row.high_ball_response_enclosed
        and row.conditional_schur_slaving_closed
        and row.center_low_response_within_target
    ):
        return "conditional_closure"
    if any(
        (
            row.uniform_low_block_certified,
            row.nonzero_p10_base,
            row.nonzero_p12_plus_base,
            row.continuum_source,
            row.continuum_coercivity,
            row.full_sphere,
        )
    ):
        return "claim_boundary"
    if row.status != "closed":
        return "status"
    return None


def _print_row(row: Chapter6WLCSchurSourceSlavingRow) -> None:
    print(
        "center_schur_correction="
        f"{row.center_schur_energy_correction_bound:.12g}"
    )
    print(
        "center_one_block_correction="
        f"{row.center_one_block_energy_correction_bound:.12g}"
    )
    print(f"center_improvement_factor={row.center_improvement_factor:.12g}")
    print(f"working_energy_radius={row.working_energy_radius:.12g}")
    print(f"high_response_on_ball={row.high_response_on_ball:.12g}")
    print(
        "maximum_uniform_low_response_bound="
        f"{row.maximum_uniform_low_response_bound:.12g}"
    )
    print(
        "one_block_maximum_uniform_low_response_bound="
        f"{row.one_block_maximum_uniform_low_response_bound:.12g}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    row_evaluator: Callable[[], Chapter6WLCSchurSourceSlavingRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    evaluator = row_evaluator
    if evaluator is None:
        evaluator = (
            _smoke_row
            if arguments.mode == "smoke"
            else _evaluate_authoritative_row
        )
    print(f"mode={arguments.mode}")
    try:
        row = evaluator()
    except (
        ArithmeticError,
        RuntimeError,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
    ) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=authoritative_source")
        print("check=failed: Schur source row could not be generated")
        return 1
    failure = _failed_gate(row)
    if failure is not None:
        print(f"first_failed_gate={failure}")
        print("check=failed: Schur source-slaving row did not close")
        return 1

    _print_row(row)
    print("projected_high_residual_closed=1")
    print("high_ball_response_enclosed=1")
    print("conditional_schur_slaving=CLOSED")
    print("uniform_low_block_certified=0")
    print("nonzero_p10_base=0")
    print("nonzero_p12_plus_base=0")
    print("continuum_source=0")
    print("continuum_coercivity=0")
    print("full_sphere=0")
    print(
        "check=passed: conditional Chapter 6 WLC Schur source slaving is "
        "consistent"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
