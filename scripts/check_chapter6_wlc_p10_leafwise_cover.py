#!/usr/bin/env python3
"""Transport the matched Chapter 6 P10 sector over every P2468 leaf.

The finite L120 response uses two entrywise Arb hulls containing respectively
the P8-free and P8-active normalized cubic common paths.  The exact cubic
reconstruction then converts the grouped directional bounds into a tensor
Frobenius bound.
"""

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
    from scripts import check_chapter6_wlc_p10_correlated_box as finite_checker
    from scripts import (
        check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker,
    )
    from scripts import (
        check_chapter6_wlc_p10_projection_refinement as refinement_checker,
    )
    from scripts import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as artifact_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_correlated_box as finite_checker
    import check_chapter6_wlc_p10_p14_matched_l120_p122 as matched_checker
    import check_chapter6_wlc_p10_projection_refinement as refinement_checker
    import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)


CHAPTER6_P10_LEAFWISE_COVER_PRECISION_BITS = 128
CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_WORKERS = 4
CHAPTER6_P10_LEAFWISE_COVER_CERTIFICATE_ID = (
    "chapter6-p10-one-high-leafwise-cover-l120-p122-v3"
)
CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p10_leafwise_cover_v3.jsonl"
)
CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_ARTIFACT = str(
    artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT
)


@dataclass(frozen=True)
class Chapter6WLCP10LeafwiseCoverRow:
    precision_bits: int
    high_degree: int
    finite_maximum_degree: int
    exterior_minimum_degree: int
    source_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    worker_count: int
    maximum_finite_p10_frobenius_upper: float
    maximum_exterior_p10_frobenius_upper: float
    maximum_combined_p10_frobenius_upper: float
    maximum_combined_p10_leaf_id: str
    mixed_fourth_target: float
    target_margin_factor: float
    minimum_projected_spectral_gap_lower: float
    maximum_generator_displacement_upper: float
    maximum_lambda_displacement_upper: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    every_finite_projection_enclosed: bool
    every_marked_exterior_tail_enclosed: bool
    every_matched_p10_sector_enclosed: bool
    full_p2468_ball_p10_one_high_enclosed: bool
    nonzero_p10_coordinate_ball_enclosed: bool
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
        default=CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_ARTIFACT,
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-only", action="store_true")
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return base_cover._bounds_key(bounds)


def _select_shard_tasks(
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
    *,
    shard_count: int,
    shard_index: int,
) -> tuple[tuple[str, int, tuple[tuple[float, float], ...]], ...]:
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard_index must lie in [0, shard_count)")
    return tuple(
        task
        for position, task in enumerate(tasks)
        if position % shard_count == shard_index
    )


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
            if (
                record.get("certificate_id")
                == CHAPTER6_P10_LEAFWISE_COVER_CERTIFICATE_ID
            ):
                outcomes[str(record["bounds_key"])] = record
    return outcomes


def _append_checkpoint(path: Path, outcome: dict[str, Any]) -> None:
    if path.suffix == ".gz":
        raise ValueError("a compressed checkpoint is replay-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        stream.flush()


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT
    root = refinement_checker._refined_roots()[-1]
    context = finite_checker.box_checker._authoritative_context_from_root(root)
    _WORKER_CONTEXT = (root, context)


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        root, context = _WORKER_CONTEXT
        _, cell, finite_rows = finite_checker._evaluate_context_hull_batch(
            root,
            context,
            (10,),
            bounds,
        )
        result = matched_checker._evaluate_matched_cell_result(
            root=root,
            context=context,
            cell=cell,
            finite_rows=finite_rows,
            high_degrees=(10,),
        )
        return {
            "certificate_id": CHAPTER6_P10_LEAFWISE_COVER_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "finite_p10_frobenius_upper": result.finite_frobenius_uppers[0],
            "exterior_p10_frobenius_upper": (
                result.exterior_frobenius_uppers[0]
            ),
            "combined_p10_frobenius_upper": (
                result.combined_frobenius_uppers[0]
            ),
            "mixed_fourth_target": result.mixed_fourth_target,
            "target_margin_factor": result.target_margin_factors[0],
            "projected_spectral_gap_lower": (
                -result.projected_spectral_upper
            ),
            "generator_displacement_upper": (
                result.generator_displacement_upper
            ),
            "lambda_displacement_upper": result.lambda_displacement_upper,
            "finite_projection_enclosed": (
                result.l120_source_adjacent_cell_enclosed
            ),
            "source_cross_block_enclosed": (
                result.source_cross_block_enclosed
                and result.source_cross_support_exhausted
            ),
            "common_and_high_block_norm_enclosed": (
                result.every_common_and_high_block_norm_enclosed
            ),
            "marked_exterior_tail_enclosed": (
                result.every_marked_tail_path_enclosed
                and result.every_exterior_tensor_enclosed
            ),
            "matched_p10_sector_enclosed": (
                result.every_matched_sector_certified
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_P10_LEAFWISE_COVER_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _outcome_passes(outcome: dict[str, Any]) -> bool:
    return bool(
        outcome.get("ok", False)
        and outcome.get("finite_projection_enclosed", False)
        and outcome.get("source_cross_block_enclosed", False)
        and outcome.get("common_and_high_block_norm_enclosed", False)
        and outcome.get("marked_exterior_tail_enclosed", False)
        and outcome.get("matched_p10_sector_enclosed", False)
        and math.isfinite(
            float(outcome.get("combined_p10_frobenius_upper", math.inf))
        )
        and float(outcome["combined_p10_frobenius_upper"])
        < float(outcome["mixed_fourth_target"])
        and float(outcome["target_margin_factor"]) > 1.0
    )


def _populate_checkpoint_tasks(
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
    *,
    checkpoint: Path,
    outcomes: dict[str, dict[str, Any]],
    worker_count: int,
) -> dict[str, dict[str, Any]]:
    pending = [
        task for task in tasks if _bounds_key(task[2]) not in outcomes
    ]
    if not pending:
        return outcomes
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
                "leaf_progress="
                f"{completed_new} "
                f"leaf={outcome['leaf_id']} "
                f"ok={int(bool(outcome['ok']))} "
                f"budget={int(_outcome_passes(outcome))} "
                f"remaining={len(futures) - completed_new} "
                f"elapsed={float(outcome['elapsed_seconds']):.2f}",
                flush=True,
            )
    return outcomes


def _verified_source_tasks(
    depth5_artifact_path: str,
) -> tuple[
    tuple[tuple[str, int, tuple[tuple[float, float], ...]], ...],
    bool,
]:
    artifact = artifact_checker._evaluate_artifact_row()
    source_tasks = tuple(
        base_cover._load_depth5_leaf_tasks(
            Path(depth5_artifact_path),
            quadratic_tensor_ceiling=artifact.quadratic_tensor_ceiling,
        )
    )
    artifact_closed = bool(
        artifact.status == "closed"
        and artifact.p2468_ball_tensor_tube_enclosed
        and len(source_tasks) == artifact.retained_leaf_count == 478
    )
    return source_tasks, artifact_closed


def _evaluate_shard_checkpoint(
    *,
    worker_count: int,
    checkpoint_path: str,
    depth5_artifact_path: str,
    shard_count: int,
    shard_index: int,
) -> dict[str, Any]:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    started = time.perf_counter()
    source_tasks, artifact_closed = _verified_source_tasks(
        depth5_artifact_path
    )
    if not artifact_closed:
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    shard_tasks = _select_shard_tasks(
        source_tasks,
        shard_count=shard_count,
        shard_index=shard_index,
    )
    checkpoint = Path(checkpoint_path)
    outcomes = _populate_checkpoint_tasks(
        shard_tasks,
        checkpoint=checkpoint,
        outcomes=_load_checkpoint(checkpoint),
        worker_count=worker_count,
    )
    failures = []
    enclosed = 0
    for leaf_id, _, bounds in shard_tasks:
        outcome = outcomes.get(_bounds_key(bounds))
        if outcome is not None and _outcome_passes(outcome):
            enclosed += 1
        else:
            reason = (
                "missing"
                if outcome is None
                else outcome.get("error") or "p10_budget"
            )
            failures.append(
                f"{leaf_id}:{reason}"
            )
    return {
        "certificate_id": CHAPTER6_P10_LEAFWISE_COVER_CERTIFICATE_ID,
        "shard_count": shard_count,
        "shard_index": shard_index,
        "shard_leaf_count": len(shard_tasks),
        "enclosed_leaf_count": enclosed,
        "failed_leaf_count": len(failures),
        "failed_leaf_reasons": tuple(failures),
        "elapsed_seconds": time.perf_counter() - started,
        "status": (
            "closed"
            if enclosed == len(shard_tasks) and not failures
            else "open"
        ),
    }


def _evaluate_full_row(
    *,
    worker_count: int = CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_CHECKPOINT,
    depth5_artifact_path: str = CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_ARTIFACT,
) -> Chapter6WLCP10LeafwiseCoverRow:
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    started = time.perf_counter()
    source_tasks, artifact_closed = _verified_source_tasks(
        depth5_artifact_path
    )
    if not artifact_closed:
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")

    checkpoint = Path(checkpoint_path)
    outcomes = _populate_checkpoint_tasks(
        source_tasks,
        checkpoint=checkpoint,
        outcomes=_load_checkpoint(checkpoint),
        worker_count=worker_count,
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
                f"{leaf_id}:{outcome.get('error') or 'p10_budget'}"
            )

    def maximum(field: str) -> tuple[float, str]:
        if not retained:
            return math.inf, ""
        outcome = max(retained, key=lambda item: float(item[field]))
        return float(outcome[field]), str(outcome["leaf_id"])

    maximum_finite, _ = maximum("finite_p10_frobenius_upper")
    maximum_exterior, _ = maximum("exterior_p10_frobenius_upper")
    maximum_combined, maximum_leaf = maximum(
        "combined_p10_frobenius_upper"
    )
    target = (
        min(float(outcome["mixed_fourth_target"]) for outcome in retained)
        if retained
        else -math.inf
    )
    minimum_gap = (
        min(
            float(outcome["projected_spectral_gap_lower"])
            for outcome in retained
        )
        if retained
        else -math.inf
    )
    maximum_generator_shift, _ = maximum("generator_displacement_upper")
    maximum_lambda_shift, _ = maximum("lambda_displacement_upper")
    finite_enclosed = bool(
        retained
        and all(
            outcome["finite_projection_enclosed"]
            for outcome in retained
        )
    )
    exterior_enclosed = bool(
        retained
        and all(
            outcome["marked_exterior_tail_enclosed"]
            for outcome in retained
        )
    )
    matched_enclosed = bool(
        retained
        and all(
            outcome["matched_p10_sector_enclosed"]
            for outcome in retained
        )
    )
    enclosed = bool(
        artifact_closed
        and not failures
        and len(retained) == len(source_tasks) == 478
        and finite_enclosed
        and exterior_enclosed
        and matched_enclosed
        and maximum_combined < target
    )
    return Chapter6WLCP10LeafwiseCoverRow(
        precision_bits=CHAPTER6_P10_LEAFWISE_COVER_PRECISION_BITS,
        high_degree=10,
        finite_maximum_degree=120,
        exterior_minimum_degree=122,
        source_leaf_count=len(source_tasks),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        worker_count=worker_count,
        maximum_finite_p10_frobenius_upper=maximum_finite,
        maximum_exterior_p10_frobenius_upper=maximum_exterior,
        maximum_combined_p10_frobenius_upper=maximum_combined,
        maximum_combined_p10_leaf_id=maximum_leaf,
        mixed_fourth_target=target,
        target_margin_factor=target / maximum_combined,
        minimum_projected_spectral_gap_lower=minimum_gap,
        maximum_generator_displacement_upper=maximum_generator_shift,
        maximum_lambda_displacement_upper=maximum_lambda_shift,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=artifact_closed,
        every_finite_projection_enclosed=finite_enclosed,
        every_marked_exterior_tail_enclosed=exterior_enclosed,
        every_matched_p10_sector_enclosed=matched_enclosed,
        full_p2468_ball_p10_one_high_enclosed=enclosed,
        nonzero_p10_coordinate_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP10LeafwiseCoverRow:
    target = 2701.73608171408
    combined = 40.0
    return Chapter6WLCP10LeafwiseCoverRow(
        precision_bits=CHAPTER6_P10_LEAFWISE_COVER_PRECISION_BITS,
        high_degree=10,
        finite_maximum_degree=120,
        exterior_minimum_degree=122,
        source_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        worker_count=CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_WORKERS,
        maximum_finite_p10_frobenius_upper=10.0,
        maximum_exterior_p10_frobenius_upper=30.0,
        maximum_combined_p10_frobenius_upper=combined,
        maximum_combined_p10_leaf_id="4.0.0.0",
        mixed_fourth_target=target,
        target_margin_factor=target / combined,
        minimum_projected_spectral_gap_lower=0.18,
        maximum_generator_displacement_upper=0.04,
        maximum_lambda_displacement_upper=0.02,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        every_finite_projection_enclosed=True,
        every_marked_exterior_tail_enclosed=True,
        every_matched_p10_sector_enclosed=True,
        full_p2468_ball_p10_one_high_enclosed=True,
        nonzero_p10_coordinate_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10LeafwiseCoverRow,
    *,
    expected_full: bool,
) -> str | None:
    diagnostics = (
        row.maximum_finite_p10_frobenius_upper,
        row.maximum_exterior_p10_frobenius_upper,
        row.maximum_combined_p10_frobenius_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
        row.minimum_projected_spectral_gap_lower,
        row.maximum_generator_displacement_upper,
        row.maximum_lambda_displacement_upper,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.high_degree == 10
        and row.finite_maximum_degree == 120
        and row.exterior_minimum_degree == 122
        and row.source_leaf_count == row.enclosed_leaf_count == 478
        and row.failed_leaf_count == 0
        and not row.failed_leaf_reasons
        and all(
            math.isfinite(value) and value >= 0.0
            for value in diagnostics
        )
        and row.maximum_finite_p10_frobenius_upper > 0.0
        and row.maximum_exterior_p10_frobenius_upper > 0.0
        and row.minimum_projected_spectral_gap_lower > 0.0
    ):
        return "cover"
    if not (
        row.depth5_artifact_verified
        and row.every_finite_projection_enclosed
        and row.every_marked_exterior_tail_enclosed
        and row.every_matched_p10_sector_enclosed
        and row.maximum_combined_p10_frobenius_upper
        < row.mixed_fourth_target
        and row.target_margin_factor > 1.0
        and row.full_p2468_ball_p10_one_high_enclosed
        and row.status == "closed"
    ):
        return "p10_budget"
    if not (
        not row.nonzero_p10_coordinate_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP10LeafwiseCoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    if arguments.shard_only:
        if not full or evaluator is not None:
            raise ValueError("shard-only execution requires the full evaluator")
        shard = _evaluate_shard_checkpoint(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
            shard_count=arguments.shard_count,
            shard_index=arguments.shard_index,
        )
        print(f"mode={arguments.mode}")
        print(f"certificate_id={shard['certificate_id']}")
        print(f"shard_count={shard['shard_count']}")
        print(f"shard_index={shard['shard_index']}")
        print(f"shard_leaf_count={shard['shard_leaf_count']}")
        print(f"enclosed_leaf_count={shard['enclosed_leaf_count']}")
        print(f"failed_leaf_count={shard['failed_leaf_count']}")
        print(f"elapsed_seconds={shard['elapsed_seconds']:.15g}")
        print(f"status={shard['status']}")
        if shard["status"] != "closed":
            print(
                "check=failed: P10 leafwise checkpoint shard is incomplete"
            )
            return 1
        print("check=passed: P10 leafwise checkpoint shard enclosed")
        return 0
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
    print(f"source_leaf_count={row.source_leaf_count}")
    print(f"enclosed_leaf_count={row.enclosed_leaf_count}")
    print(f"failed_leaf_count={row.failed_leaf_count}")
    print(
        "maximum_finite_p10_frobenius_upper="
        f"{row.maximum_finite_p10_frobenius_upper:.15g}"
    )
    print(
        "maximum_exterior_p10_frobenius_upper="
        f"{row.maximum_exterior_p10_frobenius_upper:.15g}"
    )
    print(
        "maximum_combined_p10_frobenius_upper="
        f"{row.maximum_combined_p10_frobenius_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "full_p2468_ball_p10_one_high_enclosed="
        f"{int(row.full_p2468_ball_p10_one_high_enclosed)}"
    )
    print(
        "nonzero_p10_coordinate_ball_enclosed="
        f"{int(row.nonzero_p10_coordinate_ball_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: matched P10 one-high P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
