#!/usr/bin/env python3
"""Check the aggregate P8-and-higher principal response on the working ball."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_modal_perturbation as modal_checker
    from scripts import check_chapter6_wlc_sharp_source_gap as gap_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_modal_perturbation as modal_checker
    import check_chapter6_wlc_sharp_source_gap as gap_checker

from chromonic.chapter6_wlc_low_tensor import (
    evaluate_chapter6_wlc_mixed_fourth_response_target,
)
from chromonic.chapter6_wlc_principal_gauge import (
    evaluate_chapter6_wlc_one_high_principal_response,
)


@dataclass(frozen=True)
class Chapter6WLCOneHighPrincipalResponseRow:
    high_minimum_degree: int
    finite_high_maximum_degree: int
    high_interaction_embedding: float
    full_interaction_embedding: float
    uniform_spectral_gap_lower: float
    mixed_fourth_response_target: float
    projector_derivative_upper_bounds: tuple[float, ...]
    principal_derivative_upper_bounds: tuple[float, ...]
    projector_fourth_upper: float
    principal_fourth_upper: float
    projector_target_margin_factor: float
    principal_target_margin_factor: float
    authoritative_source_evaluated: bool
    sharp_source_gap_certified: bool
    complete_high_embedding_certified: bool
    projector_fourth_budget_positive: bool
    principal_fourth_budget_positive: bool
    aggregate_high_response_certified: bool
    conditional_only: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _target() -> float:
    return evaluate_chapter6_wlc_mixed_fourth_response_target(
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        pure_low_fourth_tensor_upper=754.80607229,
    ).mixed_fourth_tensor_target


def _make_row(
    *,
    high_embedding: float,
    full_embedding: float,
    gap: float,
    authoritative: bool,
    gap_certified: bool,
    embedding_certified: bool,
) -> Chapter6WLCOneHighPrincipalResponseRow:
    target = _target()
    response = evaluate_chapter6_wlc_one_high_principal_response(
        high_interaction_embedding=high_embedding,
        full_interaction_embedding=full_embedding,
        uniform_spectral_gap_lower=gap,
        mixed_fourth_response_target=target,
    )
    projector_fourth = response.projector_derivative_upper_bounds[3]
    principal_fourth = response.principal_derivative_upper_bounds[3]
    closed = bool(
        response.closed
        and gap_certified
        and embedding_certified
    )
    return Chapter6WLCOneHighPrincipalResponseRow(
        high_minimum_degree=8,
        finite_high_maximum_degree=60,
        high_interaction_embedding=high_embedding,
        full_interaction_embedding=full_embedding,
        uniform_spectral_gap_lower=gap,
        mixed_fourth_response_target=target,
        projector_derivative_upper_bounds=(
            response.projector_derivative_upper_bounds
        ),
        principal_derivative_upper_bounds=(
            response.principal_derivative_upper_bounds
        ),
        projector_fourth_upper=projector_fourth,
        principal_fourth_upper=principal_fourth,
        projector_target_margin_factor=float(target / projector_fourth),
        principal_target_margin_factor=float(target / principal_fourth),
        authoritative_source_evaluated=authoritative,
        sharp_source_gap_certified=gap_certified,
        complete_high_embedding_certified=embedding_certified,
        projector_fourth_budget_positive=(
            response.projector_fourth_budget_positive
        ),
        principal_fourth_budget_positive=(
            response.principal_fourth_budget_positive
        ),
        aggregate_high_response_certified=(
            response.aggregate_high_response_certified
        ),
        conditional_only=True,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if closed else "open",
    )


def _evaluate_full_row() -> Chapter6WLCOneHighPrincipalResponseRow:
    gap = gap_checker._evaluate_full_row()
    modal = modal_checker._evaluate_full_row()
    return _make_row(
        high_embedding=modal.total_high_embedding_upper,
        full_embedding=modal.full_interaction_embedding,
        gap=gap.uniform_ball_gap_lower,
        authoritative=True,
        gap_certified=(
            gap.finite_spectrum_certified
            and gap.tail_block_enclosed
            and gap.quadratic_cross_penalty_used
        ),
        embedding_certified=(
            modal.p8_l60_generator_embedding_certified
            and modal.larger_than_l60_generator_tail_certified
            and modal.orthogonal_high_mode_decomposition_closed
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCOneHighPrincipalResponseRow:
    return _make_row(
        high_embedding=0.718335285742859,
        full_embedding=2.0292267479275656,
        gap=1.3690089808940404,
        authoritative=False,
        gap_certified=True,
        embedding_certified=True,
    )


def _failed_gate(
    row: Chapter6WLCOneHighPrincipalResponseRow,
    *,
    expected_full: bool,
) -> str | None:
    scalars = (
        row.high_interaction_embedding,
        row.full_interaction_embedding,
        row.uniform_spectral_gap_lower,
        row.mixed_fourth_response_target,
        row.projector_fourth_upper,
        row.principal_fourth_upper,
        row.projector_target_margin_factor,
        row.principal_target_margin_factor,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.high_minimum_degree == 8
        and row.finite_high_maximum_degree == 60
        and all(math.isfinite(value) and value > 0.0 for value in scalars)
        and row.high_interaction_embedding < row.full_interaction_embedding
        and len(row.projector_derivative_upper_bounds) == 4
        and len(row.principal_derivative_upper_bounds) == 4
    ):
        return "source"
    if not (
        row.sharp_source_gap_certified
        and row.complete_high_embedding_certified
        and row.projector_fourth_budget_positive
        and row.principal_fourth_budget_positive
        and row.aggregate_high_response_certified
        and row.projector_fourth_upper < row.mixed_fourth_response_target
        and row.principal_fourth_upper < row.mixed_fourth_response_target
        and row.projector_target_margin_factor > 1.0
        and row.principal_target_margin_factor > 1.0
    ):
        return "response"
    if not (
        row.conditional_only
        and not row.fixed_mass_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCOneHighPrincipalResponseRow]
    | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(
        "high_interaction_embedding="
        f"{row.high_interaction_embedding:.12g}"
    )
    print(
        "uniform_spectral_gap_lower="
        f"{row.uniform_spectral_gap_lower:.12g}"
    )
    print(
        "projector_derivative_upper_bounds="
        + ",".join(
            f"{value:.12g}"
            for value in row.projector_derivative_upper_bounds
        )
    )
    print(
        "principal_derivative_upper_bounds="
        + ",".join(
            f"{value:.12g}"
            for value in row.principal_derivative_upper_bounds
        )
    )
    print(f"projector_fourth_upper={row.projector_fourth_upper:.12g}")
    print(f"principal_fourth_upper={row.principal_fourth_upper:.12g}")
    print(
        "mixed_fourth_response_target="
        f"{row.mixed_fourth_response_target:.12g}"
    )
    print(
        "aggregate_high_response_certified="
        f"{int(row.aggregate_high_response_certified)}"
    )
    print(
        "fixed_mass_tensor_certified="
        f"{int(row.fixed_mass_tensor_certified)}"
    )
    print(
        "continuum_source_enclosed="
        f"{int(row.continuum_source_enclosed)}"
    )
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: aggregate Chapter 6 high principal response closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
