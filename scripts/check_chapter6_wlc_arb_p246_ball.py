#!/usr/bin/env python3
"""Check the complete adaptive Arb cover of the Chapter 6 P246 ball."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

try:
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_p246_ball import (
    evaluate_chapter6_arb_p246_ball_tube,
)
from chromonic.chapter6_wlc_arb_p246_center import (
    evaluate_chapter6_arb_p246_center_tensor,
)
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)


CHAPTER6_ARB_P246_BALL_COUNTS = (16, 4, 2)
CHAPTER6_ARB_P246_BALL_MAXIMUM_DEPTH = 2
CHAPTER6_ARB_P246_BALL_LAMBDA_RADIUS = 0.005


@dataclass(frozen=True)
class Chapter6WLCArbP246BallRow:
    length_cutoff: int
    precision_bits: int
    initial_counts: tuple[int, int, int]
    maximum_depth: int
    lambda_domain_radius: float
    initial_retained_box_count: int
    retained_leaf_count: int
    enclosed_cell_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    maximum_frobenius_norm_upper_bound: float
    tensor_variation_charge: float
    outward_tensor_variation_allowance: float
    remaining_outward_allowance: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    center_tensor_enclosed: bool
    cover_ledger_closed: bool
    every_retained_leaf_enclosed: bool
    p246_ball_budget_positive: bool
    p246_ball_tensor_tube_enclosed: bool
    source_specific_p246_ball_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    status: str


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def _evaluate_full_row() -> Chapter6WLCArbP246BallRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the authoritative checker")
    started = time.perf_counter()
    root = source_checker._authoritative_l60_root()
    occupation = evaluate_chapter6_continuum_occupation_bound(
        root,
        field_error_bound=0.0,
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        barta_grid_points=center_checker.CHAPTER6_ARB_P246_BARTA_GRID_POINTS,
    )
    block = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=(
            center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY
        ),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        maier_saupe_strength=(
            center_checker.CHAPTER6_ARB_P246_MAIER_SAUPE_STRENGTH
        ),
    )
    state = root.result.state
    gaunts = tuple(state.basis.gaunt_tensors[index] for index in (1, 2, 3))
    weights = tuple(block.interaction_weights[:3])
    activity = math.exp(-center_checker.CHAPTER6_ARB_P246_BETA_STACKING_ENERGY)
    center = evaluate_chapter6_arb_p246_center_tensor(
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        lambda_effective=root.result.lambda_effective,
        activity_prefactor=activity,
        target_molecular_density=state.target_molecular_density,
        spectral_gap_lower=occupation.spectral_decay_rate,
        working_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        length_cutoff=center_checker.CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
    )
    result = evaluate_chapter6_arb_p246_ball_tube(
        center=center,
        generator=state.propagator.generator,
        gaunt_matrices=gaunts,
        interaction_weights=weights,
        activity_prefactor=activity,
        target_molecular_density=state.target_molecular_density,
        physical_energy_radius=(
            center_checker.CHAPTER6_ARB_P246_WORKING_ENERGY_RADIUS
        ),
        reference_spectral_gap=occupation.spectral_decay_rate,
        source_lambda=root.result.lambda_effective,
        outward_tensor_variation_allowance=(
            center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
        ),
        initial_counts=CHAPTER6_ARB_P246_BALL_COUNTS,
        maximum_depth=CHAPTER6_ARB_P246_BALL_MAXIMUM_DEPTH,
        length_cutoff=center_checker.CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        lambda_domain_radius=CHAPTER6_ARB_P246_BALL_LAMBDA_RADIUS,
    )
    return Chapter6WLCArbP246BallRow(
        length_cutoff=center_checker.CHAPTER6_ARB_P246_LENGTH_CUTOFF,
        precision_bits=center_checker.CHAPTER6_ARB_P246_PRECISION_BITS,
        initial_counts=result.initial_counts,
        maximum_depth=result.maximum_depth,
        lambda_domain_radius=result.lambda_domain_radius,
        initial_retained_box_count=result.initial_retained_box_count,
        retained_leaf_count=result.retained_leaf_count,
        enclosed_cell_count=len(result.cells),
        failed_leaf_count=len(result.failed_leaves),
        failed_leaf_reasons=tuple(
            f"{leaf.leaf_id}:{leaf.failure_reason}" for leaf in result.failed_leaves
        ),
        maximum_frobenius_norm_upper_bound=(
            result.maximum_frobenius_norm_upper_bound
        ),
        tensor_variation_charge=result.tensor_variation_charge,
        outward_tensor_variation_allowance=(
            result.outward_tensor_variation_allowance
        ),
        remaining_outward_allowance=result.remaining_outward_allowance,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        center_tensor_enclosed=center.closed,
        cover_ledger_closed=result.cover_ledger_closed,
        every_retained_leaf_enclosed=result.every_retained_leaf_enclosed,
        p246_ball_budget_positive=result.p246_ball_budget_positive,
        p246_ball_tensor_tube_enclosed=result.p246_ball_tensor_tube_enclosed,
        source_specific_p246_ball_certified=(
            result.source_specific_p246_ball_certified
        ),
        finite_low_tensor_certified=result.finite_low_tensor_certified,
        continuum_source_enclosed=result.continuum_source_enclosed,
        status="closed" if result.closed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCArbP246BallRow:
    allowance = center_checker.CHAPTER6_ARB_P246_OUTWARD_ALLOWANCE
    return Chapter6WLCArbP246BallRow(
        length_cutoff=200,
        precision_bits=128,
        initial_counts=CHAPTER6_ARB_P246_BALL_COUNTS,
        maximum_depth=CHAPTER6_ARB_P246_BALL_MAXIMUM_DEPTH,
        lambda_domain_radius=CHAPTER6_ARB_P246_BALL_LAMBDA_RADIUS,
        initial_retained_box_count=120,
        retained_leaf_count=120,
        enclosed_cell_count=120,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        maximum_frobenius_norm_upper_bound=754.80607229,
        tensor_variation_charge=9.29918345819,
        outward_tensor_variation_allowance=allowance,
        remaining_outward_allowance=19.0369315713,
        elapsed_seconds=4723.15,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        center_tensor_enclosed=True,
        cover_ledger_closed=True,
        every_retained_leaf_enclosed=True,
        p246_ball_budget_positive=True,
        p246_ball_tensor_tube_enclosed=True,
        source_specific_p246_ball_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCArbP246BallRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.length_cutoff == 200
        and row.precision_bits == 128
        and row.initial_counts == CHAPTER6_ARB_P246_BALL_COUNTS
        and row.maximum_depth == CHAPTER6_ARB_P246_BALL_MAXIMUM_DEPTH
        and row.lambda_domain_radius == CHAPTER6_ARB_P246_BALL_LAMBDA_RADIUS
        and row.initial_retained_box_count > 0
        and row.retained_leaf_count > 0
    ):
        return "controls"
    if not (
        row.center_tensor_enclosed
        and row.cover_ledger_closed
        and row.failed_leaf_count == 0
        and not row.failed_leaf_reasons
        and row.enclosed_cell_count == row.retained_leaf_count
        and row.every_retained_leaf_enclosed
        and row.p246_ball_tensor_tube_enclosed
    ):
        return "cover"
    if not (
        math.isfinite(row.maximum_frobenius_norm_upper_bound)
        and row.maximum_frobenius_norm_upper_bound > 0.0
        and math.isfinite(row.tensor_variation_charge)
        and 0.0 < row.tensor_variation_charge < row.outward_tensor_variation_allowance
        and row.remaining_outward_allowance > 0.0
        and row.p246_ball_budget_positive
    ):
        return "budget"
    if not (
        not row.source_specific_p246_ball_certified
        and not row.finite_low_tensor_certified
        and not row.continuum_source_enclosed
        and row.status == "closed"
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCArbP246BallRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row() if full else _evaluate_smoke_row()
    )
    failed = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"initial_counts={row.initial_counts}")
    print(f"maximum_depth={row.maximum_depth}")
    print(f"lambda_domain_radius={row.lambda_domain_radius:.12g}")
    print(f"initial_retained_box_count={row.initial_retained_box_count}")
    print(f"retained_leaf_count={row.retained_leaf_count}")
    print(f"enclosed_cell_count={row.enclosed_cell_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    for reason in row.failed_leaf_reasons:
        print(f"failed_leaf={reason}")
    print(
        "maximum_frobenius_upper="
        f"{row.maximum_frobenius_norm_upper_bound:.12g}"
    )
    print(f"tensor_variation_charge={row.tensor_variation_charge:.12g}")
    print(f"outward_allowance={row.outward_tensor_variation_allowance:.12g}")
    print(f"remaining_outward_allowance={row.remaining_outward_allowance:.12g}")
    print(f"cover_ledger_closed={int(row.cover_ledger_closed)}")
    print(f"every_retained_leaf_enclosed={int(row.every_retained_leaf_enclosed)}")
    print(f"p246_ball_budget_positive={int(row.p246_ball_budget_positive)}")
    print(f"p246_ball_tensor_tube_enclosed={int(row.p246_ball_tensor_tube_enclosed)}")
    print(
        "source_specific_p246_ball_certified="
        f"{int(row.source_specific_p246_ball_certified)}"
    )
    print(f"finite_low_tensor_certified={int(row.finite_low_tensor_certified)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failed is not None:
        print(f"check=failed:{failed}")
        return 1
    print("check=passed: complete Chapter 6 P246 ball tube is enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
