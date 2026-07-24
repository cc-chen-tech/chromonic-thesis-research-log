#!/usr/bin/env python3
"""Check the Chapter 6 P8--L60 and continuum generator budget."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_interaction_tail import (
    evaluate_chapter6_high_mode_generator_embedding,
)
from chromonic.chapter6_wlc_principal_gauge import (
    evaluate_chapter6_wlc_modal_perturbation_budget,
)


CHAPTER6_MODAL_LOW_MAXIMUM_DEGREE = 6
CHAPTER6_MODAL_FINITE_MAXIMUM_DEGREE = 60
CHAPTER6_MODAL_TERMINAL_DEGREE = 4096


@dataclass(frozen=True)
class Chapter6WLCModalPerturbationRow:
    low_maximum_degree: int
    finite_maximum_degree: int
    terminal_degree: int
    molecular_density: float
    angular_excluded_scale: float
    source_angular_gap: float
    finite_weighted_sum: float
    continuum_weighted_tail_upper: float
    all_high_weighted_tail_upper: float
    finite_high_embedding_upper: float
    continuum_high_embedding_upper: float
    total_high_embedding_upper: float
    full_interaction_embedding: float
    energy_radius: float
    finite_high_field_radius_upper: float
    continuum_high_field_radius_upper: float
    total_high_field_radius_upper: float
    full_field_radius: float
    high_uniform_angular_gap_lower: float
    full_uniform_angular_gap_lower: float
    root_max_abs_residual: float
    authoritative_source_evaluated: bool
    orthogonal_high_mode_decomposition_closed: bool
    total_high_embedding_subordinate: bool
    p8_l60_generator_embedding_certified: bool
    larger_than_l60_generator_tail_certified: bool
    angular_analytic_domain_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_row(
    molecular_density: float,
    source_angular_gap: float,
    full_interaction_embedding: float,
    root_max_abs_residual: float,
    authoritative_source_evaluated: bool,
) -> Chapter6WLCModalPerturbationRow:
    high = evaluate_chapter6_high_mode_generator_embedding(
        molecular_density=molecular_density,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        low_maximum_degree=CHAPTER6_MODAL_LOW_MAXIMUM_DEGREE,
        finite_maximum_degree=CHAPTER6_MODAL_FINITE_MAXIMUM_DEGREE,
        terminal_degree=CHAPTER6_MODAL_TERMINAL_DEGREE,
    )
    budget = evaluate_chapter6_wlc_modal_perturbation_budget(
        high,
        source_angular_gap=source_angular_gap,
        full_interaction_embedding=full_interaction_embedding,
        energy_radius=center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS,
    )
    return Chapter6WLCModalPerturbationRow(
        low_maximum_degree=high.low_maximum_degree,
        finite_maximum_degree=high.finite_maximum_degree,
        terminal_degree=high.terminal_degree,
        molecular_density=high.molecular_density,
        angular_excluded_scale=high.angular_excluded_scale,
        source_angular_gap=budget.source_angular_gap,
        finite_weighted_sum=high.finite_weighted_sum,
        continuum_weighted_tail_upper=(
            high.continuum_tail.recurrence_tail_upper_bound
        ),
        all_high_weighted_tail_upper=(
            high.all_high_tail.recurrence_tail_upper_bound
        ),
        finite_high_embedding_upper=high.finite_embedding_upper,
        continuum_high_embedding_upper=high.continuum_embedding_upper,
        total_high_embedding_upper=high.total_embedding_upper,
        full_interaction_embedding=budget.full_interaction_embedding,
        energy_radius=budget.energy_radius,
        finite_high_field_radius_upper=(
            budget.finite_high_field_radius_upper
        ),
        continuum_high_field_radius_upper=(
            budget.continuum_high_field_radius_upper
        ),
        total_high_field_radius_upper=budget.total_high_field_radius_upper,
        full_field_radius=budget.full_field_radius,
        high_uniform_angular_gap_lower=(
            budget.high_uniform_angular_gap_lower
        ),
        full_uniform_angular_gap_lower=(
            budget.full_uniform_angular_gap_lower
        ),
        root_max_abs_residual=root_max_abs_residual,
        authoritative_source_evaluated=authoritative_source_evaluated,
        orthogonal_high_mode_decomposition_closed=(
            budget.orthogonal_high_mode_decomposition_closed
        ),
        total_high_embedding_subordinate=(
            budget.total_high_embedding_subordinate
        ),
        p8_l60_generator_embedding_certified=(
            budget.p8_l60_generator_embedding_certified
        ),
        larger_than_l60_generator_tail_certified=(
            budget.larger_than_l60_generator_tail_certified
        ),
        angular_analytic_domain_certified=(
            budget.angular_analytic_domain_certified
        ),
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if budget.closed else "open",
    )


def _evaluate_full_row() -> Chapter6WLCModalPerturbationRow:
    root = source_checker._authoritative_l60_root()
    state = root.result.state
    eigenvalues = np.linalg.eigvalsh(state.propagator.generator)
    source_gap = float(eigenvalues[-1] - eigenvalues[-2])
    density = float(state.target_molecular_density)
    full_embedding = math.sqrt(
        2.0
        * center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        * density
        * state.basis.onsager_eigenvalues[0]
        + center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        * density
    )
    return _evaluate_row(
        molecular_density=density,
        source_angular_gap=source_gap,
        full_interaction_embedding=full_embedding,
        root_max_abs_residual=float(root.result.max_abs_residual),
        authoritative_source_evaluated=True,
    )


def _evaluate_smoke_row() -> Chapter6WLCModalPerturbationRow:
    return _evaluate_row(
        molecular_density=2.74598432547,
        source_angular_gap=1.5453070030993445,
        full_interaction_embedding=2.0292267479275656,
        root_max_abs_residual=8.24788018354e-14,
        authoritative_source_evaluated=False,
    )


def _failed_gate(
    row: Chapter6WLCModalPerturbationRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.low_maximum_degree == CHAPTER6_MODAL_LOW_MAXIMUM_DEGREE
        and row.finite_maximum_degree == CHAPTER6_MODAL_FINITE_MAXIMUM_DEGREE
        and row.terminal_degree == CHAPTER6_MODAL_TERMINAL_DEGREE
        and row.root_max_abs_residual < 1e-10
        and row.molecular_density > 0.0
        and row.angular_excluded_scale > 0.0
    ):
        return "source"
    if not (
        row.finite_weighted_sum > 0.0
        and row.continuum_weighted_tail_upper > 0.0
        and row.all_high_weighted_tail_upper
        >= row.finite_weighted_sum + row.continuum_weighted_tail_upper
        and row.finite_high_embedding_upper > 0.0
        and row.continuum_high_embedding_upper > 0.0
        and row.total_high_embedding_upper
        <= row.full_interaction_embedding
        and row.orthogonal_high_mode_decomposition_closed
        and row.total_high_embedding_subordinate
    ):
        return "embedding"
    if not (
        math.isclose(
            row.total_high_field_radius_upper,
            row.energy_radius * row.total_high_embedding_upper,
            rel_tol=2e-15,
        )
        and math.isclose(
            row.full_field_radius,
            row.energy_radius * row.full_interaction_embedding,
            rel_tol=2e-15,
        )
        and row.source_angular_gap
        > row.high_uniform_angular_gap_lower
        >= row.full_uniform_angular_gap_lower
        > 0.0
        and row.p8_l60_generator_embedding_certified
        and row.larger_than_l60_generator_tail_certified
        and row.angular_analytic_domain_certified
        and row.status == "closed"
    ):
        return "angular_domain"
    if not (
        not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCModalPerturbationRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"finite_weighted_sum={row.finite_weighted_sum:.15g}")
    print(
        "continuum_weighted_tail_upper="
        f"{row.continuum_weighted_tail_upper:.15g}"
    )
    print(f"total_high_embedding_upper={row.total_high_embedding_upper:.15g}")
    print(f"total_high_field_radius_upper={row.total_high_field_radius_upper:.15g}")
    print(f"full_field_radius={row.full_field_radius:.15g}")
    print(
        "full_uniform_angular_gap_lower="
        f"{row.full_uniform_angular_gap_lower:.15g}"
    )
    print(
        "p8_l60_generator_embedding_certified="
        f"{int(row.p8_l60_generator_embedding_certified)}"
    )
    print(
        "larger_than_l60_generator_tail_certified="
        f"{int(row.larger_than_l60_generator_tail_certified)}"
    )
    print(
        "angular_analytic_domain_certified="
        f"{int(row.angular_analytic_domain_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"status={row.status}")
    if failed is not None:
        print(f"failed_gate={failed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
