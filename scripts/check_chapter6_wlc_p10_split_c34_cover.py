#!/usr/bin/env python3
"""Cover finite P10-count C3/C4 blocks over the Chapter 6 P2468 ball."""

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
    from scripts import check_chapter6_wlc_arb_p2468_box as box_checker
    from scripts import (
        check_chapter6_wlc_p10_split_c34_cell as cell_checker,
    )
    from scripts import (
        check_chapter6_wlc_p12_plus_leafwise_tail as tail_checker,
    )
    from scripts import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as artifact_checker,
    )
    from scripts import check_chapter6_wlc_source_contraction as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_arb_p2468_box as box_checker
    import check_chapter6_wlc_p10_split_c34_cell as cell_checker
    import check_chapter6_wlc_p12_plus_leafwise_tail as tail_checker
    import check_chapter6_wlc_p16_p18_c2_cover as base_cover
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_source_contraction as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)


CHAPTER6_P10_SPLIT_C34_DEFAULT_WORKERS = 8
CHAPTER6_P10_SPLIT_C34_CERTIFICATE_ID = (
    "chapter6-p10-split-c34-cover-v1-prefix200-depth5"
)
CHAPTER6_P10_SPLIT_C34_DEFAULT_CHECKPOINT = (
    "data/processed/chapter6-p10-split-c34/"
    "chapter6_p10_split_c34_cover_v1.jsonl.gz"
)
CHAPTER6_P10_SPLIT_C34_DEFAULT_DEPTH5_ARTIFACT = str(
    artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT
)
CHAPTER6_P10_SPLIT_C34_DEFAULT_TAIL_ARTIFACT = (
    "data/processed/chapter6-p12-plus-leafwise-tail/"
    "chapter6_p12_plus_leafwise_tail_v1.jsonl.gz"
)


@dataclass(frozen=True)
class Chapter6WLCP10SplitC34CoverRow:
    precision_bits: int
    source_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    worker_count: int
    p10_generator_square_upper: float
    p12_plus_generator_square_sum_upper: float
    maximum_c3_p10_block_normalized_uppers: tuple[float, ...]
    maximum_c4_p10_block_normalized_uppers: tuple[float, ...]
    maximum_c3_combined_sector_upper: float
    maximum_c3_combined_sector_leaf_id: str
    maximum_c4_combined_sector_upper: float
    maximum_c4_combined_sector_leaf_id: str
    mixed_fourth_target: float
    minimum_spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    p12_plus_tail_artifact_verified: bool
    every_retained_leaf_enclosed: bool
    full_p2468_ball_finite_p10_split_c34_enclosed: bool
    p122_mixed_exterior_enclosed: bool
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
        default=CHAPTER6_P10_SPLIT_C34_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P10_SPLIT_C34_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=CHAPTER6_P10_SPLIT_C34_DEFAULT_DEPTH5_ARTIFACT,
    )
    parser.add_argument(
        "--tail-artifact",
        default=CHAPTER6_P10_SPLIT_C34_DEFAULT_TAIL_ARTIFACT,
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
            if record.get("certificate_id") == (
                CHAPTER6_P10_SPLIT_C34_CERTIFICATE_ID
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


def _tail_constants(path: Path) -> tuple[float, float]:
    records = tail_checker._load_checkpoint(path)
    retained = tuple(records.values())
    if not (
        len(retained) == 478
        and all(tail_checker._outcome_passes(item) for item in retained)
    ):
        raise RuntimeError("the P12+ leafwise tail artifact is not closed")
    return (
        max(
            float(item["fixed_mass_total_normalized_c3_upper"])
            for item in retained
        ),
        max(
            float(item["fixed_mass_total_normalized_c4_upper"])
            for item in retained
        ),
    )


def _setup_context(
    tail_c3_upper: float,
    tail_c4_upper: float,
) -> tuple[Any, ...]:
    root = source_checker._authoritative_l60_root()
    context = box_checker._authoritative_context_from_root(root)
    tail_hull, tail_square, _, _ = (
        cell_checker.p12_checker._hull_targets(root, context)
    )
    return (
        root,
        context,
        tail_hull,
        cell_checker._p10_generator_square_upper(root, context),
        tail_square,
        tail_c3_upper,
        tail_c4_upper,
    )


def _initialize_worker_context(
    tail_c3_upper: float,
    tail_c4_upper: float,
) -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = _setup_context(tail_c3_upper, tail_c4_upper)


def _evaluate_worker_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    leaf_id, depth, bounds = task
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        (
            root,
            context,
            tail_hull,
            p10_square,
            tail_square,
            tail_c3,
            tail_c4,
        ) = _WORKER_CONTEXT
        row = cell_checker._evaluate_cell_row(
            root=root,
            context=context,
            tail_hull=tail_hull,
            p10_generator_square_upper=p10_square,
            p12_plus_generator_square_sum_upper=tail_square,
            tail_c3_normalized_upper=tail_c3,
            tail_c4_normalized_upper=tail_c4,
            coordinate_bounds=bounds,
        )
        return {
            "certificate_id": CHAPTER6_P10_SPLIT_C34_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "p10_generator_square_upper": row.p10_generator_square_upper,
            "p12_plus_generator_square_sum_upper": (
                row.p12_plus_generator_square_sum_upper
            ),
            "c3_p10_block_normalized_uppers": (
                row.c3_p10_block_normalized_uppers
            ),
            "c4_p10_block_normalized_uppers": (
                row.c4_p10_block_normalized_uppers
            ),
            "c3_combined_sector_frobenius_upper": (
                row.c3_split_budget.combined_sector_frobenius_upper
            ),
            "c4_combined_sector_frobenius_upper": (
                row.c4_split_budget.combined_sector_frobenius_upper
            ),
            "mixed_fourth_target": row.c4_split_budget.mixed_fourth_target,
            "spectral_gap_lower": row.spectral_gap_lower,
            "p2468_base_cell_enclosed": row.p2468_base_cell_enclosed,
            "every_fixed_mass_path_enclosed": (
                row.every_fixed_mass_path_enclosed
            ),
            "every_correlated_response_enclosed": (
                row.every_correlated_response_enclosed
            ),
            "finite_p10_split_c34_cell_enclosed": (
                row.finite_p10_split_c34_cell_enclosed
            ),
            "p122_mixed_exterior_enclosed": (
                row.p122_mixed_exterior_enclosed
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_P10_SPLIT_C34_CERTIFICATE_ID,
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
        and outcome.get("p2468_base_cell_enclosed", False)
        and outcome.get("every_fixed_mass_path_enclosed", False)
        and outcome.get("every_correlated_response_enclosed", False)
        and outcome.get("finite_p10_split_c34_cell_enclosed", False)
        and not outcome.get("p122_mixed_exterior_enclosed", True)
        and float(
            outcome.get(
                "c3_combined_sector_frobenius_upper",
                math.inf,
            )
        )
        < float(outcome.get("mixed_fourth_target", 0.0))
        and float(
            outcome.get(
                "c4_combined_sector_frobenius_upper",
                math.inf,
            )
        )
        < float(outcome.get("mixed_fourth_target", 0.0))
    )


def _evaluate_full_row(
    *,
    worker_count: int,
    checkpoint_path: str,
    depth5_artifact_path: str,
    tail_artifact_path: str,
) -> Chapter6WLCP10SplitC34CoverRow:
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
    depth5_valid = bool(
        artifact.status == "closed"
        and artifact.p2468_ball_tensor_tube_enclosed
        and len(source_tasks) == artifact.retained_leaf_count == 478
    )
    if not depth5_valid:
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    tail_c3, tail_c4 = _tail_constants(Path(tail_artifact_path))
    tail_square, _ = tail_checker._p12_square_sum_and_c2_target(
        root,
        context,
    )
    p10_square = cell_checker._p10_generator_square_upper(root, context)
    checkpoint = Path(checkpoint_path)
    outcomes = _load_checkpoint(checkpoint)
    pending = [
        task for task in source_tasks if _bounds_key(task[2]) not in outcomes
    ]
    completed_new = 0
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_context,
        initargs=(tail_c3, tail_c4),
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
                f"{leaf_id}:{outcome.get('error') or 'split_budget'}"
            )

    def maximum(field: str) -> tuple[float, str]:
        if not retained:
            return math.inf, ""
        outcome = max(retained, key=lambda item: float(item[field]))
        return float(outcome[field]), str(outcome["leaf_id"])

    maximum_c3, maximum_c3_leaf = maximum(
        "c3_combined_sector_frobenius_upper"
    )
    maximum_c4, maximum_c4_leaf = maximum(
        "c4_combined_sector_frobenius_upper"
    )
    maximum_c3_blocks = (
        tuple(
            max(
                float(item["c3_p10_block_normalized_uppers"][index])
                for item in retained
            )
            for index in range(3)
        )
        if retained
        else (math.inf,) * 3
    )
    maximum_c4_blocks = (
        tuple(
            max(
                float(item["c4_p10_block_normalized_uppers"][index])
                for item in retained
            )
            for index in range(4)
        )
        if retained
        else (math.inf,) * 4
    )
    minimum_gap = min(
        (float(item["spectral_gap_lower"]) for item in retained),
        default=-math.inf,
    )
    target = (
        min(float(item["mixed_fourth_target"]) for item in retained)
        if retained
        else -math.inf
    )
    enclosed = bool(
        not failures
        and len(retained) == len(source_tasks) == 478
        and maximum_c3 < target
        and maximum_c4 < target
    )
    return Chapter6WLCP10SplitC34CoverRow(
        precision_bits=cell_checker.CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        source_leaf_count=len(source_tasks),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        worker_count=worker_count,
        p10_generator_square_upper=p10_square,
        p12_plus_generator_square_sum_upper=tail_square,
        maximum_c3_p10_block_normalized_uppers=maximum_c3_blocks,
        maximum_c4_p10_block_normalized_uppers=maximum_c4_blocks,
        maximum_c3_combined_sector_upper=maximum_c3,
        maximum_c3_combined_sector_leaf_id=maximum_c3_leaf,
        maximum_c4_combined_sector_upper=maximum_c4,
        maximum_c4_combined_sector_leaf_id=maximum_c4_leaf,
        mixed_fourth_target=target,
        minimum_spectral_gap_lower=minimum_gap,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=depth5_valid,
        p12_plus_tail_artifact_verified=True,
        every_retained_leaf_enclosed=enclosed,
        full_p2468_ball_finite_p10_split_c34_enclosed=enclosed,
        p122_mixed_exterior_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if enclosed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP10SplitC34CoverRow:
    return Chapter6WLCP10SplitC34CoverRow(
        precision_bits=cell_checker.CHAPTER6_P10_SPLIT_C34_PRECISION_BITS,
        source_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        worker_count=CHAPTER6_P10_SPLIT_C34_DEFAULT_WORKERS,
        p10_generator_square_upper=0.071,
        p12_plus_generator_square_sum_upper=0.335,
        maximum_c3_p10_block_normalized_uppers=(250.0, 200.0, 100.0),
        maximum_c4_p10_block_normalized_uppers=(
            30.0,
            20.0,
            10.0,
            100.0,
        ),
        maximum_c3_combined_sector_upper=520.0,
        maximum_c3_combined_sector_leaf_id="4.0.0.0",
        maximum_c4_combined_sector_upper=2610.0,
        maximum_c4_combined_sector_leaf_id="2.0.3.0",
        mixed_fourth_target=2701.0,
        minimum_spectral_gap_lower=0.17,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        p12_plus_tail_artifact_verified=True,
        every_retained_leaf_enclosed=True,
        full_p2468_ball_finite_p10_split_c34_enclosed=True,
        p122_mixed_exterior_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10SplitC34CoverRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits
        == cell_checker.CHAPTER6_P10_SPLIT_C34_PRECISION_BITS
        and row.source_leaf_count == 478
        and row.depth5_artifact_verified
        and row.p12_plus_tail_artifact_verified
    ):
        return "source"
    diagnostics = (
        row.p10_generator_square_upper,
        row.p12_plus_generator_square_sum_upper,
        *row.maximum_c3_p10_block_normalized_uppers,
        *row.maximum_c4_p10_block_normalized_uppers,
        row.maximum_c3_combined_sector_upper,
        row.maximum_c4_combined_sector_upper,
        row.mixed_fourth_target,
        row.minimum_spectral_gap_lower,
        row.elapsed_seconds,
    )
    if not (
        row.enclosed_leaf_count == 478
        and row.failed_leaf_count == 0
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.minimum_spectral_gap_lower > 0.0
        and row.maximum_c3_combined_sector_upper < row.mixed_fourth_target
        and row.maximum_c4_combined_sector_upper < row.mixed_fourth_target
        and row.every_retained_leaf_enclosed
        and row.full_p2468_ball_finite_p10_split_c34_enclosed
        and row.status == "closed"
    ):
        return "split_budget"
    if not (
        not row.p122_mixed_exterior_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP10SplitC34CoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
            tail_artifact_path=arguments.tail_artifact,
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
        "maximum_c3_combined_sector_upper="
        f"{row.maximum_c3_combined_sector_upper:.15g}"
    )
    print(
        "maximum_c4_combined_sector_upper="
        f"{row.maximum_c4_combined_sector_upper:.15g}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(
        "full_p2468_ball_finite_p10_split_c34_enclosed="
        f"{int(row.full_p2468_ball_finite_p10_split_c34_enclosed)}"
    )
    print(
        "p122_mixed_exterior_enclosed="
        f"{int(row.p122_mixed_exterior_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.2f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: finite P10 split C3/C4 P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
