#!/usr/bin/env python3
"""Cover finite P12+ C3/C4 over the Chapter 6 P2468 ball."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import time
from typing import Any

try:
    from scripts import check_chapter6_wlc_all_degree_c34_cell as cell_checker
    from scripts import check_chapter6_wlc_all_degree_c34_cover as base_checker
    from scripts import check_chapter6_wlc_arb_p246_center as center_checker
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import check_chapter6_wlc_p10_correlated_box as mode_checker
    from scripts import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as artifact_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_all_degree_c34_cell as cell_checker
    import check_chapter6_wlc_all_degree_c34_cover as base_checker
    import check_chapter6_wlc_arb_p246_center as center_checker
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_correlated_box as mode_checker
    import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_high_degree_envelope import (
    evaluate_chapter6_high_degree_exterior_envelope,
)
from chromonic.chapter6_wlc_high_direction_hull import (
    evaluate_chapter6_arb_normalized_high_direction_hull,
)
from chromonic.chapter6_wlc_multihigh_envelope import (
    evaluate_chapter6_multihigh_normalized_target,
)


CHAPTER6_P12_PLUS_C34_MINIMUM_HIGH_DEGREE = 12
CHAPTER6_P12_PLUS_C34_DEFAULT_WORKERS = 8
CHAPTER6_P12_PLUS_C34_CERTIFICATE_ID = (
    "chapter6-p12-plus-c34-cover-v1-prefix200-shared4"
)
CHAPTER6_P12_PLUS_C34_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p12_plus_c34_cover_v1.jsonl"
)
CHAPTER6_P12_PLUS_C34_DEFAULT_ARTIFACT = str(
    artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT
)


@dataclass(frozen=True)
class Chapter6WLCP12PlusC34CoverRow:
    precision_bits: int
    minimum_high_degree: int
    high_degrees: tuple[int, ...]
    high_generator_square_sum_upper: float
    gaunt_selection_limit: int
    source_leaf_count: int
    retained_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    worker_count: int
    maximum_normalized_c3_upper: float
    normalized_c3_target: float
    normalized_c3_margin_factor: float
    maximum_normalized_c4_upper: float
    normalized_c4_target: float
    normalized_c4_margin_factor: float
    minimum_spectral_gap_lower: float
    minimum_fixed_mass_spectral_gap_lower: float
    minimum_mass_susceptibility_lower: float
    maximum_generator_displacement_upper: float
    maximum_lambda_displacement_upper: float
    maximum_c4_multiplier_coefficient_uppers: tuple[float, ...]
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    gaunt_selection_tail_zero: bool
    every_retained_leaf_enclosed: bool
    enriched_tail_transport_data_complete: bool
    full_p2468_ball_p12_plus_c34_enclosed: bool
    p12_plus_fixed_mass_tail_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


_WORKER_CONTEXT: Any = None


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--workers",
        type=int,
        default=CHAPTER6_P12_PLUS_C34_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P12_PLUS_C34_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=CHAPTER6_P12_PLUS_C34_DEFAULT_ARTIFACT,
    )
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return base_cover._bounds_key(bounds)


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    outcomes: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return outcomes
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if record.get("certificate_id") == CHAPTER6_P12_PLUS_C34_CERTIFICATE_ID:
                outcomes[str(record["bounds_key"])] = record
    return outcomes


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    if path.suffix == ".gz":
        raise ValueError("a compressed checkpoint is replay-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _hull_targets(root: Any, context: Any) -> tuple[Any, float, float, float]:
    maximum_degree = int(root.result.state.basis.maximum_degree)
    high_degrees = tuple(
        range(
            CHAPTER6_P12_PLUS_C34_MINIMUM_HIGH_DEGREE,
            2 * maximum_degree + 1,
            2,
        )
    )
    high_gaunts = mode_checker._restricted_high_gaunt_matrices(
        root.result.state.basis,
        high_degrees,
    )
    hull = evaluate_chapter6_arb_normalized_high_direction_hull(
        high_gaunt_matrices=high_gaunts,
        high_degrees=high_degrees,
        basis_maximum_degree=maximum_degree,
        precision_bits=cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
    )
    envelope = evaluate_chapter6_high_degree_exterior_envelope(
        normalized_exterior_frobenius_constant=1.0,
        molecular_density=float(root.result.state.target_molecular_density),
        angular_excluded_scale=(
            center_checker.CHAPTER6_ARB_P246_ANGULAR_EXCLUDED_SCALE
        ),
        minimum_high_degree=CHAPTER6_P12_PLUS_C34_MINIMUM_HIGH_DEGREE,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        normalized_marker_enclosed=True,
    )
    square_sum = envelope.high_generator_square_sum_upper
    c3_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=3,
        high_generator_square_sum_upper=square_sum,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=(
            envelope.onsager_square_tail_enclosed
        ),
    ).maximum_normalized_response_constant
    c4_target = evaluate_chapter6_multihigh_normalized_target(
        high_multiplicity=4,
        high_generator_square_sum_upper=square_sum,
        mixed_fourth_target=context.mixed_fourth_tensor_target,
        onsager_high_square_tail_enclosed=(
            envelope.onsager_square_tail_enclosed
        ),
    ).maximum_normalized_response_constant
    return hull, square_sum, c3_target, c4_target


def _setup_context() -> tuple[Any, Any, float, float]:
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    hull, _, c3_target, c4_target = _hull_targets(root, context)
    return context, hull, c3_target, c4_target


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = _setup_context()


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        context, hull, c3_target, c4_target = _WORKER_CONTEXT
        row = cell_checker._evaluate_cell_row(
            context=context,
            hull=hull,
            c3_target=c3_target,
            c4_target=c4_target,
            coordinate_bounds=bounds,
        )
        return {
            "certificate_id": CHAPTER6_P12_PLUS_C34_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "high_degrees": row.high_degrees,
            "gaunt_selection_limit": row.gaunt_selection_limit,
            "gaunt_selection_tail_zero": row.gaunt_selection_tail_zero,
            "spectral_gap_lower": row.spectral_gap_lower,
            "fixed_mass_spectral_gap_lower": row.fixed_mass_spectral_gap_lower,
            "mass_susceptibility_lower": row.mass_susceptibility_lower,
            "generator_displacement_upper": row.generator_displacement_upper,
            "lambda_displacement_upper": row.lambda_displacement_upper,
            "normalized_c3_upper": row.normalized_c3_upper,
            "normalized_c3_target": row.normalized_c3_target,
            "normalized_c4_upper": row.normalized_c4_upper,
            "normalized_c4_target": row.normalized_c4_target,
            "c4_multiplier_coefficient_uppers": (
                row.c4_multiplier_coefficient_uppers
            ),
            "p2468_base_cell_enclosed": row.p2468_base_cell_enclosed,
            "fixed_mass_c3_path_enclosed": row.fixed_mass_c3_path_enclosed,
            "every_marked_low_response_enclosed": (
                row.every_marked_low_response_enclosed
            ),
            "fixed_mass_c4_path_enclosed": row.fixed_mass_c4_path_enclosed,
            "finite_all_degree_c34_cell_enclosed": (
                row.finite_all_degree_c34_cell_enclosed
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_P12_PLUS_C34_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _outcome_passes(outcome: dict[str, Any]) -> bool:
    return base_checker._outcome_passes(outcome)


def _evaluate_full_row(
    *,
    worker_count: int = CHAPTER6_P12_PLUS_C34_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER6_P12_PLUS_C34_DEFAULT_CHECKPOINT,
    depth5_artifact_path: str = CHAPTER6_P12_PLUS_C34_DEFAULT_ARTIFACT,
) -> Chapter6WLCP12PlusC34CoverRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    started = time.perf_counter()
    artifact = artifact_checker._evaluate_artifact_row()
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    source_tasks = base_cover._load_depth5_leaf_tasks(
        Path(depth5_artifact_path),
        quadratic_tensor_ceiling=context.quadratic_tensor_ceiling,
    )
    if not (
        artifact.status == "closed"
        and artifact.p2468_ball_tensor_tube_enclosed
        and len(source_tasks) == artifact.retained_leaf_count == 478
    ):
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    hull, square_sum, c3_target, c4_target = _hull_targets(root, context)
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(checkpoint)
    pending = [
        task for task in source_tasks if _bounds_key(task[2]) not in outcomes
    ]
    completed_new = 0

    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_context,
    ) as executor:
        futures = {
            executor.submit(_evaluate_worker_task, task): task
            for task in pending
        }
        for future in as_completed(futures):
            outcome = future.result()
            outcomes[str(outcome["bounds_key"])] = outcome
            _append_checkpoint(checkpoint, outcome)
            completed_new += 1
            print(
                "cell_progress="
                f"{completed_new} "
                f"leaf={outcome['leaf_id']} "
                f"ok={int(bool(outcome['ok']))} "
                f"budget={int(_outcome_passes(outcome))} "
                f"remaining={len(futures) - completed_new} "
                f"elapsed={float(outcome['elapsed_seconds']):.2f}",
                flush=True,
            )

    retained = []
    failures = []
    for leaf_id, _, bounds in source_tasks:
        outcome = outcomes.get(_bounds_key(bounds))
        if outcome is None:
            failures.append(f"{leaf_id}:missing")
        elif _outcome_passes(outcome):
            retained.append(outcome)
        else:
            failures.append(
                f"{leaf_id}:{outcome.get('error') or 'c34_budget'}"
            )
    maximum_c3 = max(
        (float(outcome["normalized_c3_upper"]) for outcome in retained),
        default=math.inf,
    )
    maximum_c4 = max(
        (float(outcome["normalized_c4_upper"]) for outcome in retained),
        default=math.inf,
    )
    minimum_gap = min(
        (float(outcome["spectral_gap_lower"]) for outcome in retained),
        default=-math.inf,
    )
    minimum_fixed_mass_gap = min(
        (
            float(outcome["fixed_mass_spectral_gap_lower"])
            for outcome in retained
        ),
        default=-math.inf,
    )
    minimum_susceptibility = min(
        (
            float(outcome["mass_susceptibility_lower"])
            for outcome in retained
        ),
        default=-math.inf,
    )
    maximum_generator_shift = max(
        (
            float(outcome["generator_displacement_upper"])
            for outcome in retained
        ),
        default=math.inf,
    )
    maximum_lambda_shift = max(
        (
            float(outcome["lambda_displacement_upper"])
            for outcome in retained
        ),
        default=math.inf,
    )
    maximum_multiplier = (
        tuple(
            max(
                float(outcome["c4_multiplier_coefficient_uppers"][order])
                for outcome in retained
            )
            for order in range(4)
        )
        if retained
        else (math.inf,) * 4
    )
    enriched = bool(
        len(retained) == 478
        and all(
            len(outcome["c4_multiplier_coefficient_uppers"]) == 4
            for outcome in retained
        )
    )
    enclosed = bool(
        not failures
        and len(retained) == len(source_tasks) == 478
        and maximum_c3 < c3_target
        and maximum_c4 < c4_target
        and enriched
    )
    return Chapter6WLCP12PlusC34CoverRow(
        precision_bits=cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        minimum_high_degree=CHAPTER6_P12_PLUS_C34_MINIMUM_HIGH_DEGREE,
        high_degrees=hull.high_degrees,
        high_generator_square_sum_upper=square_sum,
        gaunt_selection_limit=hull.gaunt_selection_limit,
        source_leaf_count=len(source_tasks),
        retained_leaf_count=len(retained),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        worker_count=worker_count,
        maximum_normalized_c3_upper=maximum_c3,
        normalized_c3_target=c3_target,
        normalized_c3_margin_factor=c3_target / maximum_c3,
        maximum_normalized_c4_upper=maximum_c4,
        normalized_c4_target=c4_target,
        normalized_c4_margin_factor=c4_target / maximum_c4,
        minimum_spectral_gap_lower=minimum_gap,
        minimum_fixed_mass_spectral_gap_lower=minimum_fixed_mass_gap,
        minimum_mass_susceptibility_lower=minimum_susceptibility,
        maximum_generator_displacement_upper=maximum_generator_shift,
        maximum_lambda_displacement_upper=maximum_lambda_shift,
        maximum_c4_multiplier_coefficient_uppers=maximum_multiplier,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=True,
        gaunt_selection_tail_zero=hull.gaunt_selection_tail_zero,
        every_retained_leaf_enclosed=enclosed,
        enriched_tail_transport_data_complete=enriched,
        full_p2468_ball_p12_plus_c34_enclosed=enclosed,
        p12_plus_fixed_mass_tail_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP12PlusC34CoverRow:
    return Chapter6WLCP12PlusC34CoverRow(
        precision_bits=cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS,
        minimum_high_degree=CHAPTER6_P12_PLUS_C34_MINIMUM_HIGH_DEGREE,
        high_degrees=tuple(range(12, 121, 2)),
        high_generator_square_sum_upper=0.34,
        gaunt_selection_limit=120,
        source_leaf_count=478,
        retained_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        worker_count=CHAPTER6_P12_PLUS_C34_DEFAULT_WORKERS,
        maximum_normalized_c3_upper=1300.0,
        normalized_c3_target=6959.0,
        normalized_c3_margin_factor=6959.0 / 1300.0,
        maximum_normalized_c4_upper=3000.0,
        normalized_c4_target=24039.0,
        normalized_c4_margin_factor=24039.0 / 3000.0,
        minimum_spectral_gap_lower=0.15,
        minimum_fixed_mass_spectral_gap_lower=0.14,
        minimum_mass_susceptibility_lower=1.0,
        maximum_generator_displacement_upper=0.05,
        maximum_lambda_displacement_upper=0.02,
        maximum_c4_multiplier_coefficient_uppers=(0.3, 5.0, 60.0, 1200.0),
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        gaunt_selection_tail_zero=True,
        every_retained_leaf_enclosed=True,
        enriched_tail_transport_data_complete=True,
        full_p2468_ball_p12_plus_c34_enclosed=True,
        p12_plus_fixed_mass_tail_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP12PlusC34CoverRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits
        == cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        and row.minimum_high_degree
        == CHAPTER6_P12_PLUS_C34_MINIMUM_HIGH_DEGREE
        and row.high_degrees == tuple(range(12, 121, 2))
        and row.gaunt_selection_limit == 120
        and row.source_leaf_count == 478
        and row.gaunt_selection_tail_zero
        and row.depth5_artifact_verified
    ):
        return "hull"
    diagnostics = (
        row.high_generator_square_sum_upper,
        row.maximum_normalized_c3_upper,
        row.normalized_c3_target,
        row.normalized_c3_margin_factor,
        row.maximum_normalized_c4_upper,
        row.normalized_c4_target,
        row.normalized_c4_margin_factor,
        row.minimum_spectral_gap_lower,
        row.minimum_fixed_mass_spectral_gap_lower,
        row.minimum_mass_susceptibility_lower,
        row.maximum_generator_displacement_upper,
        row.maximum_lambda_displacement_upper,
        *row.maximum_c4_multiplier_coefficient_uppers,
        row.elapsed_seconds,
    )
    if not (
        row.retained_leaf_count == row.enclosed_leaf_count == 478
        and row.failed_leaf_count == 0
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.high_generator_square_sum_upper > 0.0
        and row.minimum_spectral_gap_lower > 0.0
        and row.minimum_fixed_mass_spectral_gap_lower > 0.0
        and row.minimum_mass_susceptibility_lower > 0.0
        and len(row.maximum_c4_multiplier_coefficient_uppers) == 4
        and row.maximum_normalized_c3_upper < row.normalized_c3_target
        and row.maximum_normalized_c4_upper < row.normalized_c4_target
        and row.every_retained_leaf_enclosed
        and row.enriched_tail_transport_data_complete
        and row.full_p2468_ball_p12_plus_c34_enclosed
        and row.status == "closed"
    ):
        return "c34_budget"
    if not (
        not row.p12_plus_fixed_mass_tail_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP12PlusC34CoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
        )
        if full
        else _evaluate_smoke_row()
    )
    failure = _failed_gate(row, expected_full=full)
    print(f"mode={arguments.mode}")
    print(f"minimum_high_degree={row.minimum_high_degree}")
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"retained_leaf_count={row.retained_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(
        "high_generator_square_sum_upper="
        f"{row.high_generator_square_sum_upper:.15g}"
    )
    print(
        "maximum_normalized_c3_upper="
        f"{row.maximum_normalized_c3_upper:.15g}"
    )
    print(f"normalized_c3_target={row.normalized_c3_target:.15g}")
    print(
        "maximum_normalized_c4_upper="
        f"{row.maximum_normalized_c4_upper:.15g}"
    )
    print(f"normalized_c4_target={row.normalized_c4_target:.15g}")
    print(
        "full_p2468_ball_p12_plus_c34_enclosed="
        f"{int(row.full_p2468_ball_p12_plus_c34_enclosed)}"
    )
    print(
        "p12_plus_fixed_mass_tail_enclosed="
        f"{int(row.p12_plus_fixed_mass_tail_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite P12+ C3/C4 P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
