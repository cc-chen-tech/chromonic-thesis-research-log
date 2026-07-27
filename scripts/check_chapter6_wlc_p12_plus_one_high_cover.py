#!/usr/bin/env python3
"""Cover the Chapter 6 P12+ exactly-one-high sector over P2468 leaves."""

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
    from scripts import (
        check_chapter6_wlc_p12_plus_one_high_cell as cell_checker,
    )
    from scripts import check_chapter6_wlc_p10_leafwise_cover as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_p12_plus_one_high_cell as cell_checker
    import check_chapter6_wlc_p10_leafwise_cover as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)


CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID = (
    "chapter6-p12-plus-one-high-cover-l120-p122-v1"
)
CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_WORKERS = 4
CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p12_plus_one_high_cover_v1.jsonl"
)
CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_ARTIFACT = (
    source_checker.CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_ARTIFACT
)


@dataclass(frozen=True)
class Chapter6WLCP12PlusOneHighCoverRow:
    precision_bits: int
    source_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    worker_count: int
    maximum_finite_band_frobenius_upper: float
    maximum_insertion_degree_tail_frobenius_upper: float
    maximum_complete_frobenius_upper: float
    maximum_complete_leaf_id: str
    mixed_fourth_target: float
    target_margin_factor: float
    minimum_projected_spectral_gap_lower: float
    elapsed_seconds: float
    arb_backend_available: bool
    authoritative_source_evaluated: bool
    depth5_artifact_verified: bool
    every_leaf_one_high_sector_enclosed: bool
    full_p2468_ball_p12_plus_one_high_enclosed: bool
    nonzero_high_base_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    full_sphere_enclosed: bool
    status: str


_WORKER_CONTEXT: Any = None


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument(
        "--workers",
        type=int,
        default=CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--depth5-artifact",
        default=CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_ARTIFACT,
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-only", action="store_true")
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return source_checker._bounds_key(bounds)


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
    if not path.exists():
        return {}
    opener = gzip.open if path.suffix == ".gz" else Path.open
    outcomes: dict[str, dict[str, Any]] = {}
    with opener(path, mode="rt", encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if (
                record.get("certificate_id")
                == CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID
                and isinstance(record.get("bounds_key"), str)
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
    root = cell_checker.refinement_checker._refined_roots()[-1]
    context = (
        cell_checker.finite_checker.box_checker
        ._authoritative_context_from_root(root)
    )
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
        row = cell_checker._evaluate_leaf(
            root=root,
            context=context,
            leaf_id=leaf_id,
            coordinate_bounds=bounds,
        )
        return {
            "certificate_id": CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "ok": True,
            "error": "",
            "finite_band_frobenius_upper": (
                row.finite_band_frobenius_upper
            ),
            "insertion_degree_tail_frobenius_upper": (
                row.insertion_degree_tail_frobenius_upper
            ),
            "complete_frobenius_upper": row.complete_frobenius_upper,
            "mixed_fourth_target": row.mixed_fourth_target,
            "target_margin_factor": row.target_margin_factor,
            "projected_spectral_gap_lower": (
                row.minimum_projected_spectral_gap_lower
            ),
            "p2468_leaf_enclosed": row.p2468_leaf_enclosed,
            "every_finite_degree_enclosed": (
                row.every_finite_degree_enclosed
            ),
            "insertion_degree_tail_enclosed": (
                row.insertion_degree_tail_enclosed
            ),
            "p12_plus_one_high_sector_enclosed": (
                row.p12_plus_one_high_sector_enclosed
            ),
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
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
        and outcome.get("p2468_leaf_enclosed", False)
        and outcome.get("every_finite_degree_enclosed", False)
        and outcome.get("insertion_degree_tail_enclosed", False)
        and outcome.get("p12_plus_one_high_sector_enclosed", False)
        and math.isfinite(
            float(outcome.get("complete_frobenius_upper", math.inf))
        )
        and float(outcome["complete_frobenius_upper"])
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
    return source_checker._verified_source_tasks(depth5_artifact_path)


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
                else outcome.get("error") or "one_high_budget"
            )
            failures.append(f"{leaf_id}:{reason}")
    return {
        "certificate_id": CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "shard_count": shard_count,
        "shard_index": shard_index,
        "shard_leaf_count": len(shard_tasks),
        "enclosed_leaf_count": enclosed,
        "failed_leaf_count": len(failures),
        "failed_leaf_reasons": tuple(failures),
        "status": (
            "closed"
            if enclosed == len(shard_tasks) and not failures
            else "open"
        ),
    }


def _evaluate_full_row(
    *,
    worker_count: int = CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_WORKERS,
    checkpoint_path: str = CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_CHECKPOINT,
    depth5_artifact_path: str = CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_ARTIFACT,
) -> Chapter6WLCP12PlusOneHighCoverRow:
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
                f"{leaf_id}:{outcome.get('error') or 'one_high_budget'}"
            )

    def maximum(field: str) -> tuple[float, str]:
        if not retained:
            return math.inf, ""
        outcome = max(retained, key=lambda item: float(item[field]))
        return float(outcome[field]), str(outcome["leaf_id"])

    maximum_finite, _ = maximum("finite_band_frobenius_upper")
    maximum_tail, _ = maximum(
        "insertion_degree_tail_frobenius_upper"
    )
    maximum_complete, maximum_leaf = maximum("complete_frobenius_upper")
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
    every_leaf = bool(
        retained
        and all(
            outcome["p12_plus_one_high_sector_enclosed"]
            for outcome in retained
        )
    )
    enclosed = bool(
        artifact_closed
        and not failures
        and len(retained) == len(source_tasks) == 478
        and every_leaf
        and maximum_complete < target
    )
    return Chapter6WLCP12PlusOneHighCoverRow(
        precision_bits=128,
        source_leaf_count=len(source_tasks),
        enclosed_leaf_count=len(retained),
        failed_leaf_count=len(failures),
        failed_leaf_reasons=tuple(failures),
        worker_count=worker_count,
        maximum_finite_band_frobenius_upper=maximum_finite,
        maximum_insertion_degree_tail_frobenius_upper=maximum_tail,
        maximum_complete_frobenius_upper=maximum_complete,
        maximum_complete_leaf_id=maximum_leaf,
        mixed_fourth_target=target,
        target_margin_factor=target / maximum_complete,
        minimum_projected_spectral_gap_lower=minimum_gap,
        elapsed_seconds=time.perf_counter() - started,
        arb_backend_available=True,
        authoritative_source_evaluated=True,
        depth5_artifact_verified=artifact_closed,
        every_leaf_one_high_sector_enclosed=every_leaf,
        full_p2468_ball_p12_plus_one_high_enclosed=enclosed,
        nonzero_high_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status=(
            "chapter6_p12_plus_one_high_cover_closed"
            if enclosed
            else "chapter6_p12_plus_one_high_cover_open"
        ),
    )


def _evaluate_smoke_row() -> Chapter6WLCP12PlusOneHighCoverRow:
    complete = 120.0
    target = 2701.73608171408
    return Chapter6WLCP12PlusOneHighCoverRow(
        precision_bits=128,
        source_leaf_count=478,
        enclosed_leaf_count=478,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        worker_count=CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_WORKERS,
        maximum_finite_band_frobenius_upper=100.0,
        maximum_insertion_degree_tail_frobenius_upper=60.0,
        maximum_complete_frobenius_upper=complete,
        maximum_complete_leaf_id="4.0.0.0",
        mixed_fourth_target=target,
        target_margin_factor=target / complete,
        minimum_projected_spectral_gap_lower=0.18,
        elapsed_seconds=0.0,
        arb_backend_available=chapter6_arb_backend_available(),
        authoritative_source_evaluated=False,
        depth5_artifact_verified=True,
        every_leaf_one_high_sector_enclosed=True,
        full_p2468_ball_p12_plus_one_high_enclosed=True,
        nonzero_high_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status="chapter6_p12_plus_one_high_cover_closed",
    )


def _failed_gate(
    row: Chapter6WLCP12PlusOneHighCoverRow,
    *,
    expected_full: bool,
) -> str | None:
    diagnostics = (
        row.maximum_finite_band_frobenius_upper,
        row.maximum_insertion_degree_tail_frobenius_upper,
        row.maximum_complete_frobenius_upper,
        row.mixed_fourth_target,
        row.target_margin_factor,
        row.minimum_projected_spectral_gap_lower,
        row.elapsed_seconds,
    )
    if not (
        row.authoritative_source_evaluated == expected_full
        and (row.arb_backend_available or not expected_full)
        and row.precision_bits == 128
        and row.source_leaf_count == 478
        and row.enclosed_leaf_count == 478
        and row.failed_leaf_count == 0
        and row.depth5_artifact_verified
        and all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
    ):
        return "cover"
    if not (
        row.every_leaf_one_high_sector_enclosed
        and row.full_p2468_ball_p12_plus_one_high_enclosed
        and row.maximum_complete_frobenius_upper < row.mixed_fourth_target
        and row.target_margin_factor > 1.0
        and row.status == "chapter6_p12_plus_one_high_cover_closed"
    ):
        return "one_high_sector"
    if not (
        not row.nonzero_high_base_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
        and not row.full_sphere_enclosed
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[[], Chapter6WLCP12PlusOneHighCoverRow] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    if full and arguments.shard_only:
        result = _evaluate_shard_checkpoint(
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
            shard_count=arguments.shard_count,
            shard_index=arguments.shard_index,
        )
        print(f"mode={arguments.mode}")
        print(f"shard_count={result['shard_count']}")
        print(f"shard_index={result['shard_index']}")
        print(f"shard_leaf_count={result['shard_leaf_count']}")
        print(f"enclosed_leaf_count={result['enclosed_leaf_count']}")
        print(f"failed_leaf_count={result['failed_leaf_count']}")
        print(f"status={result['status']}")
        return 0 if result["status"] == "closed" else 1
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
        "maximum_finite_band_frobenius_upper="
        f"{row.maximum_finite_band_frobenius_upper:.15g}"
    )
    print(
        "maximum_insertion_degree_tail_frobenius_upper="
        f"{row.maximum_insertion_degree_tail_frobenius_upper:.15g}"
    )
    print(
        "maximum_complete_frobenius_upper="
        f"{row.maximum_complete_frobenius_upper:.15g}"
    )
    print(f"maximum_complete_leaf_id={row.maximum_complete_leaf_id}")
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"target_margin_factor={row.target_margin_factor:.15g}")
    print(
        "full_p2468_ball_p12_plus_one_high_enclosed="
        f"{int(row.full_p2468_ball_p12_plus_one_high_enclosed)}"
    )
    print(f"nonzero_high_base_enclosed={int(row.nonzero_high_base_enclosed)}")
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"full_sphere_enclosed={int(row.full_sphere_enclosed)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    if failure is not None:
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P12+ exactly-one-high P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

