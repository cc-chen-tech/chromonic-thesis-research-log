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
from numbers import Real
from pathlib import Path
import time
from typing import Any

try:
    from scripts import (
        check_chapter6_wlc_p12_plus_one_high_cell as cell_checker,
    )
    from scripts import (
        check_chapter6_wlc_p2468_depth5_artifact as artifact_checker,
    )
    from scripts import check_chapter6_wlc_p10_leafwise_cover as source_checker
except ModuleNotFoundError:
    import check_chapter6_wlc_p12_plus_one_high_cell as cell_checker
    import check_chapter6_wlc_p2468_depth5_artifact as artifact_checker
    import check_chapter6_wlc_p10_leafwise_cover as source_checker

from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
)


CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID = (
    "chapter6-p12-plus-one-high-cover-l120-p122-v2"
)
CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_WORKERS = 4
CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_CHECKPOINT = (
    "tmp/chapter6_p12_plus_one_high_cover_v1.jsonl"
)
CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_ARTIFACT = (
    source_checker.CHAPTER6_P10_LEAFWISE_COVER_DEFAULT_ARTIFACT
)
CHAPTER6_P12_PLUS_ONE_HIGH_PRECISION_BITS = 128
CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY = "legacy-2"
CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY = "support-6"
CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES = {
    CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY: (10, 10),
    CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY: (3, 6, 1, 1, 6, 3),
}
CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS = ("4.3.0.1",)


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
    source_keys_exactly_once: bool
    support_fallback_leaf_count: int
    support_fallback_leaf_ids: tuple[str, ...]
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
    parser.add_argument(
        "--single-fallback-leaf",
        choices=CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS,
    )
    return parser.parse_args(argv)


def _bounds_key(bounds: tuple[tuple[float, float], ...]) -> str:
    return source_checker._bounds_key(bounds)


def _strict_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalized_bounds(
    value: object,
) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        return None
    normalized = []
    for interval in value:
        if not isinstance(interval, (tuple, list)) or len(interval) != 2:
            return None
        lower, upper = interval
        if (
            isinstance(lower, bool)
            or isinstance(upper, bool)
            or not isinstance(lower, Real)
            or not isinstance(upper, Real)
        ):
            return None
        lower_float = float(lower)
        upper_float = float(upper)
        if (
            not math.isfinite(lower_float)
            or not math.isfinite(upper_float)
            or lower_float > upper_float
        ):
            return None
        normalized.append((lower_float, upper_float))
    return tuple(normalized)


def _source_tasks_are_exact(
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
) -> bool:
    if len(tasks) != 478:
        return False
    keys = set()
    for task in tasks:
        if len(task) != 3:
            return False
        leaf_id, depth, bounds = task
        normalized = _normalized_bounds(bounds)
        if (
            not isinstance(leaf_id, str)
            or not _strict_integer(depth)
            or normalized is None
        ):
            return False
        keys.add(_bounds_key(normalized))
    return len(keys) == 478


def _strategy_for_task(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> str:
    return (
        CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY
        if task[0] in CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS
        else CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY
    )


def _outward_l2(left: float, right: float) -> float:
    squares = (
        math.nextafter(left * left, math.inf),
        math.nextafter(right * right, math.inf),
    )
    total = math.nextafter(math.fsum(squares), math.inf)
    return math.nextafter(math.sqrt(total), math.inf)


def _outcome_passes(outcome: dict[str, Any]) -> bool:
    try:
        finite = float(outcome["finite_band_frobenius_upper"])
        tail = float(outcome["insertion_degree_tail_frobenius_upper"])
        complete = float(outcome["complete_frobenius_upper"])
        target = float(outcome["mixed_fourth_target"])
        margin = float(outcome["target_margin_factor"])
        gap = float(outcome["projected_spectral_gap_lower"])
        elapsed = float(outcome["elapsed_seconds"])
    except (KeyError, TypeError, ValueError):
        return False
    expected_complete = _outward_l2(finite, tail)
    expected_margin = target / expected_complete
    return bool(
        outcome.get("ok") is True
        and outcome.get("certificate_id")
        == CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID
        and outcome.get("p2468_leaf_enclosed") is True
        and outcome.get("every_finite_degree_enclosed") is True
        and outcome.get("insertion_degree_tail_enclosed") is True
        and outcome.get("p12_plus_one_high_sector_enclosed") is True
        and all(
            math.isfinite(value) and value >= 0.0
            for value in (
                finite,
                tail,
                complete,
                target,
                margin,
                gap,
                elapsed,
            )
        )
        and finite > 0.0
        and tail > 0.0
        and gap > 0.0
        and complete == expected_complete
        and margin == expected_margin
        and complete < target
        and margin > 1.0
    )


def record_matches_task(
    record: dict[str, Any],
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> bool:
    leaf_id, depth, bounds = task
    normalized = _normalized_bounds(record.get("bounds"))
    expected_bounds = _normalized_bounds(bounds)
    if normalized is None or expected_bounds is None:
        return False
    strategy = _strategy_for_task(task)
    group_sizes = CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES[strategy]
    expected_key = _bounds_key(expected_bounds)
    return bool(
        record.get("certificate_id")
        == CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID
        and record.get("leaf_id") == leaf_id
        and _strict_integer(record.get("depth"))
        and record["depth"] == depth
        and normalized == expected_bounds
        and record.get("bounds_key") == expected_key
        and _strict_integer(record.get("precision_bits"))
        and record["precision_bits"]
        == CHAPTER6_P12_PLUS_ONE_HIGH_PRECISION_BITS
        and record.get("finite_hull_strategy") == strategy
        and _strict_integer(record.get("finite_hull_group_count"))
        and record["finite_hull_group_count"] == len(group_sizes)
        and tuple(record.get("finite_hull_group_sizes", ())) == group_sizes
        and _outcome_passes(record)
    )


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


def _load_checkpoint(
    path: Path,
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    opener = gzip.open if path.suffix == ".gz" else Path.open
    outcomes: dict[str, dict[str, Any]] = {}
    expected = {_bounds_key(task[2]): task for task in tasks}
    with opener(path, mode="rt", encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            key = record.get("bounds_key")
            task = expected.get(key) if isinstance(key, str) else None
            if task is not None and record_matches_task(record, task):
                outcomes[str(key)] = record
    return outcomes


def _checkpoint_record_audit(
    path: Path,
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
) -> tuple[dict[str, int], int, int]:
    if not path.exists():
        return {}, 0, 0
    opener = gzip.open if path.suffix == ".gz" else Path.open
    counts: dict[str, int] = {}
    invalid = 0
    extra = 0
    expected = {_bounds_key(task[2]): task for task in tasks}
    with opener(path, mode="rt", encoding="utf-8") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if record.get("certificate_id") != (
                CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID
            ):
                extra += 1
                continue
            key = record.get("bounds_key")
            task = expected.get(key) if isinstance(key, str) else None
            if task is None:
                extra += 1
            elif not record_matches_task(record, task):
                invalid += 1
            else:
                key = str(key)
                counts[key] = counts.get(key, 0) + 1
    return counts, invalid, extra


def _checkpoint_has_exact_keys(
    path: Path,
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
    *,
    reject_extra: bool,
) -> bool:
    counts, invalid, extra = _checkpoint_record_audit(path, tasks)
    expected = {_bounds_key(bounds) for _, _, bounds in tasks}
    if invalid or any(counts.get(key) != 1 for key in expected):
        return False
    return not reject_extra or not extra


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
    strategy = _strategy_for_task(task)
    group_sizes = CHAPTER6_P12_PLUS_ONE_HIGH_STRATEGY_GROUP_SIZES[strategy]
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
            finite_hull_strategy=strategy,
        )
        return {
            "certificate_id": CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
            "leaf_id": leaf_id,
            "depth": depth,
            "bounds": bounds,
            "bounds_key": _bounds_key(bounds),
            "precision_bits": CHAPTER6_P12_PLUS_ONE_HIGH_PRECISION_BITS,
            "finite_hull_strategy": strategy,
            "finite_hull_group_count": len(group_sizes),
            "finite_hull_group_sizes": group_sizes,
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
            "precision_bits": CHAPTER6_P12_PLUS_ONE_HIGH_PRECISION_BITS,
            "finite_hull_strategy": strategy,
            "finite_hull_group_count": len(group_sizes),
            "finite_hull_group_sizes": group_sizes,
            "ok": False,
            "error": f"{type(error).__name__}:{error}",
            "elapsed_seconds": time.perf_counter() - started,
        }

def _populate_checkpoint_tasks(
    tasks: Sequence[tuple[str, int, tuple[tuple[float, float], ...]]],
    *,
    checkpoint: Path,
    outcomes: dict[str, dict[str, Any]],
    worker_count: int,
) -> dict[str, dict[str, Any]]:
    pending = [
        task
        for task in tasks
        if not record_matches_task(
            outcomes.get(_bounds_key(task[2]), {}),
            task,
        )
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
    expected_path = artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT.resolve()
    received_path = Path(depth5_artifact_path).expanduser().resolve()
    if received_path != expected_path:
        return (), False
    artifact = artifact_checker._evaluate_artifact_row()
    if artifact_checker._failed_gate(artifact) is not None:
        return (), False
    source_tasks, source_closed = source_checker._verified_source_tasks(
        str(expected_path)
    )
    if not source_closed or not _source_tasks_are_exact(source_tasks):
        return (), False
    return source_tasks, True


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
        outcomes=_load_checkpoint(checkpoint, shard_tasks),
        worker_count=worker_count,
    )
    failures = []
    enclosed = 0
    for task in shard_tasks:
        leaf_id, _, bounds = task
        outcome = outcomes.get(_bounds_key(bounds))
        if outcome is not None and record_matches_task(outcome, task):
            enclosed += 1
        else:
            reason = (
                "missing"
                if outcome is None
                else outcome.get("error") or "one_high_budget"
            )
            failures.append(f"{leaf_id}:{reason}")
    exact_records = _checkpoint_has_exact_keys(
        checkpoint,
        shard_tasks,
        reject_extra=False,
    )
    return {
        "certificate_id": CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "shard_count": shard_count,
        "shard_index": shard_index,
        "shard_leaf_count": len(shard_tasks),
        "enclosed_leaf_count": enclosed,
        "failed_leaf_count": len(failures),
        "failed_leaf_reasons": tuple(failures),
        "status": "closed" if not failures and exact_records else "open",
    }


def _evaluate_single_fallback_checkpoint(
    *,
    leaf_id: str,
    worker_count: int,
    checkpoint_path: str,
    depth5_artifact_path: str,
) -> dict[str, Any]:
    if leaf_id not in CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS:
        raise ValueError("leaf_id is not a designated support fallback")
    if not chapter6_arb_backend_available():
        raise RuntimeError("python-flint is required for the full checker")
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    source_tasks, artifact_closed = _verified_source_tasks(
        depth5_artifact_path
    )
    if not artifact_closed:
        raise RuntimeError("the depth-5 P2468 cover artifact is not closed")
    matches = tuple(task for task in source_tasks if task[0] == leaf_id)
    if len(matches) != 1:
        raise ValueError("fallback leaf_id must identify one source task")
    checkpoint = Path(checkpoint_path)
    outcomes = _populate_checkpoint_tasks(
        matches,
        checkpoint=checkpoint,
        outcomes=_load_checkpoint(checkpoint, matches),
        worker_count=worker_count,
    )
    outcome = outcomes.get(_bounds_key(matches[0][2]))
    enclosed = int(
        outcome is not None and record_matches_task(outcome, matches[0])
    )
    exact = _checkpoint_has_exact_keys(
        checkpoint,
        matches,
        reject_extra=True,
    )
    return {
        "certificate_id": CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "leaf_id": leaf_id,
        "enclosed_leaf_count": enclosed,
        "failed_leaf_count": 0 if enclosed else 1,
        "status": "closed" if enclosed and exact else "open",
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
        outcomes=_load_checkpoint(checkpoint, source_tasks),
        worker_count=worker_count,
    )
    retained = []
    failures = []
    for task in source_tasks:
        leaf_id, _, bounds = task
        outcome = outcomes.get(_bounds_key(bounds))
        if outcome is not None and record_matches_task(outcome, task):
            retained.append(outcome)
        else:
            reason = (
                "missing"
                if outcome is None
                else outcome.get("error") or "one_high_budget"
            )
            failures.append(f"{leaf_id}:{reason}")
    exact_source_keys_once = _checkpoint_has_exact_keys(
        checkpoint,
        source_tasks,
        reject_extra=True,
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
        and exact_source_keys_once
        and not failures
        and len(retained) == len(source_tasks) == 478
        and every_leaf
        and maximum_complete < target
    )
    return Chapter6WLCP12PlusOneHighCoverRow(
        precision_bits=CHAPTER6_P12_PLUS_ONE_HIGH_PRECISION_BITS,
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
        source_keys_exactly_once=exact_source_keys_once,
        support_fallback_leaf_count=len(
            CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS
        ),
        support_fallback_leaf_ids=(
            CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS
        ),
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
        precision_bits=CHAPTER6_P12_PLUS_ONE_HIGH_PRECISION_BITS,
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
        source_keys_exactly_once=True,
        support_fallback_leaf_count=len(
            CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS
        ),
        support_fallback_leaf_ids=(
            CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS
        ),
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
        and row.source_keys_exactly_once
        and row.support_fallback_leaf_count
        == len(CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS)
        and row.support_fallback_leaf_ids
        == CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS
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
    if full and arguments.single_fallback_leaf is not None:
        result = _evaluate_single_fallback_checkpoint(
            leaf_id=arguments.single_fallback_leaf,
            worker_count=arguments.workers,
            checkpoint_path=arguments.checkpoint,
            depth5_artifact_path=arguments.depth5_artifact,
        )
        print(f"mode={arguments.mode}")
        print(f"leaf_id={result['leaf_id']}")
        print(f"enclosed_leaf_count={result['enclosed_leaf_count']}")
        print(f"failed_leaf_count={result['failed_leaf_count']}")
        print(f"status={result['status']}")
        return 0 if result["status"] == "closed" else 1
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
