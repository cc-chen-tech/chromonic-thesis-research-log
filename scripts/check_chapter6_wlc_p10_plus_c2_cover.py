#!/usr/bin/env python3
"""Cover finite angular P10+ C2 over the Chapter 6 P2468 ball."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
import math

try:
    from scripts import check_chapter6_wlc_all_degree_c2_cover as base_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_all_degree_c2_cover as base_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_high_degree_envelope import (
    evaluate_chapter6_high_degree_exterior_envelope,
)


CHAPTER6_P10_PLUS_C2_MINIMUM_HIGH_DEGREE = 10
CHAPTER6_P10_PLUS_C2_CERTIFICATE_ID = (
    "chapter6-p10-plus-c2-cover-quadratic-v1-prefix200-depth5"
)
CHAPTER6_P10_PLUS_C2_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p10_plus_c2_cover_v1.jsonl"
)


@dataclass(frozen=True)
class Chapter6WLCP10PlusC2CoverRow(
    base_checker.Chapter6WLCAllDegreeC2CoverRow
):
    high_generator_square_sum_upper: float
    p10_plus_full_c2_enclosed: bool
    p10_plus_fixed_mass_tail_enclosed: bool


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--workers",
        type=int,
        default=base_checker.CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P10_PLUS_C2_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=base_checker.CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT,
    )
    parser.add_argument(
        "--maximum-refinement-depth",
        type=int,
        default=(
            base_checker
            .CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_MAXIMUM_REFINEMENT_DEPTH
        ),
    )
    return parser.parse_args(argv)


def _p10_plus_square_sum(root: object, context: object) -> float:
    envelope = evaluate_chapter6_high_degree_exterior_envelope(
        normalized_exterior_frobenius_constant=1.0,
        molecular_density=float(root.result.state.target_molecular_density),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        minimum_high_degree=CHAPTER6_P10_PLUS_C2_MINIMUM_HIGH_DEGREE,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        normalized_marker_enclosed=True,
    )
    if not envelope.closed:
        raise RuntimeError("the P10+ Onsager square-sum envelope did not close")
    return envelope.high_generator_square_sum_upper


def _wrap(
    row: base_checker.Chapter6WLCAllDegreeC2CoverRow,
    *,
    high_generator_square_sum_upper: float,
) -> Chapter6WLCP10PlusC2CoverRow:
    values = {
        field.name: getattr(row, field.name)
        for field in fields(base_checker.Chapter6WLCAllDegreeC2CoverRow)
    }
    enclosed = bool(
        row.minimum_high_degree
        == CHAPTER6_P10_PLUS_C2_MINIMUM_HIGH_DEGREE
        and row.full_p2468_ball_all_degree_c2_enclosed
    )
    return Chapter6WLCP10PlusC2CoverRow(
        **values,
        high_generator_square_sum_upper=high_generator_square_sum_upper,
        p10_plus_full_c2_enclosed=enclosed,
        p10_plus_fixed_mass_tail_enclosed=False,
    )


def _evaluate_full_row(
    *,
    worker_count: int,
    checkpoint_path: str,
    depth5_artifact_path: str,
    maximum_refinement_depth: int,
) -> Chapter6WLCP10PlusC2CoverRow:
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    square_sum = _p10_plus_square_sum(root, context)
    base = base_checker._evaluate_full_row(
        worker_count=worker_count,
        checkpoint_path=checkpoint_path,
        depth5_artifact_path=depth5_artifact_path,
        maximum_refinement_depth=maximum_refinement_depth,
        minimum_high_degree=CHAPTER6_P10_PLUS_C2_MINIMUM_HIGH_DEGREE,
        high_generator_square_sum_upper=square_sum,
        certificate_id=CHAPTER6_P10_PLUS_C2_CERTIFICATE_ID,
    )
    return _wrap(
        base,
        high_generator_square_sum_upper=square_sum,
    )


def _evaluate_smoke_row() -> Chapter6WLCP10PlusC2CoverRow:
    base = replace(
        base_checker._evaluate_smoke_row(),
        high_degrees=tuple(range(10, 121, 2)),
        minimum_high_degree=10,
        maximum_hull_entry_radius=0.110,
        maximum_fixed_slot_low_pair_frobenius_upper=40.0,
        maximum_normalized_c2_upper=40.0,
        normalized_c2_target=2714.0,
        normalized_target_margin_factor=2714.0 / 40.0,
    )
    return _wrap(
        base,
        high_generator_square_sum_upper=0.406,
    )


def _failed_gate(
    row: Chapter6WLCP10PlusC2CoverRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits
        == base_checker.CHAPTER6_ALL_DEGREE_C2_COVER_PRECISION_BITS
        and row.high_degrees == tuple(range(10, 121, 2))
        and row.minimum_high_degree == 10
        and row.maximum_explicit_degree == 120
        and row.gaunt_selection_limit == 120
        and row.source_leaf_count == row.initial_task_count == 478
        and row.ordered_exponential_backend
        == base_checker.CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        and row.gaunt_selection_tail_zero
        and row.every_normalized_direction_enclosed
        and row.normalized_direction_hull_enclosed
    ):
        return "hull"
    diagnostics = (
        row.high_generator_square_sum_upper,
        row.maximum_hull_entry_radius,
        row.maximum_fixed_slot_low_pair_frobenius_upper,
        row.maximum_normalized_c2_upper,
        row.normalized_c2_target,
        row.normalized_target_margin_factor,
        row.minimum_spectral_gap_lower,
        row.maximum_generator_displacement_upper,
        row.elapsed_seconds,
    )
    if not (
        row.retained_leaf_count > 0
        and row.enclosed_leaf_count == row.retained_leaf_count
        and row.failed_leaf_count == 0
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.high_generator_square_sum_upper > 0.0
        and row.minimum_spectral_gap_lower > 0.0
        and row.depth5_artifact_verified
        and row.every_retained_leaf_enclosed
        and row.full_p2468_ball_all_degree_c2_enclosed
        and row.maximum_normalized_c2_upper < row.normalized_c2_target
        and row.normalized_target_margin_factor > 1.0
        and row.p10_plus_full_c2_enclosed
        and row.status == "closed"
    ):
        return "c2_budget"
    if not (
        not row.p10_plus_fixed_mass_tail_enclosed
        and not row.full_p16_plus_multihigh_sector_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP10PlusC2CoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
            maximum_refinement_depth=arguments.maximum_refinement_depth,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"high_degrees={row.high_degrees}")
    print(
        "high_generator_square_sum_upper="
        f"{row.high_generator_square_sum_upper:.15g}"
    )
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"retained_leaf_count={row.retained_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(
        "maximum_normalized_c2_upper="
        f"{row.maximum_normalized_c2_upper:.15g}"
    )
    print(f"normalized_c2_target={row.normalized_c2_target:.15g}")
    print(
        "p10_plus_full_c2_enclosed="
        f"{int(row.p10_plus_full_c2_enclosed)}"
    )
    print(
        "p10_plus_fixed_mass_tail_enclosed="
        f"{int(row.p10_plus_fixed_mass_tail_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite angular P10+ C2 P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
