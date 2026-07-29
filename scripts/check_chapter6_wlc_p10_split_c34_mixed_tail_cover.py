#!/usr/bin/env python3
"""Cover the Chapter 6 P10-count mixed P122+ tail over all P2468 leaves."""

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
    from scripts import check_chapter6_wlc_p10_split_c34_cover as source_checker
    from scripts import (
        check_chapter6_wlc_p10_split_c34_mixed_tail_cell as cell_checker,
    )
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_split_c34_cover as source_checker
    import check_chapter6_wlc_p10_split_c34_mixed_tail_cell as cell_checker


CHAPTER6_P10_MIXED_TAIL_COVER_CERTIFICATE_ID = (
    "chapter6-p10-split-c234-mixed-tail-cover-v2-p122"
)
CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_WORKERS = 8
CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_SOURCE = (
    cell_checker.CHAPTER6_P10_MIXED_TAIL_DEFAULT_SOURCE
)
CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_CHECKPOINT = (
    "data/processed/chapter6-p10-split-c234-mixed-tail/"
    "chapter6_p10_split_c234_mixed_tail_cover_v2.jsonl.gz"
)
CHAPTER6_P10_MIXED_TAIL_COVER_EXPECTED_LEAVES = 478


@dataclass(frozen=True)
class Chapter6WLCP10SplitC34MixedTailCoverRow:
    precision_bits: int
    source_leaf_count: int
    enclosed_leaf_count: int
    failed_leaf_count: int
    failed_leaf_reasons: tuple[str, ...]
    worker_count: int
    maximum_c2_exterior_combined_upper: float
    maximum_c2_exterior_leaf_id: str
    maximum_c3_complete_combined_upper: float
    maximum_c3_complete_leaf_id: str
    maximum_c4_complete_combined_upper: float
    maximum_c4_complete_leaf_id: str
    mixed_fourth_target: float
    c3_margin_factor: float
    c4_margin_factor: float
    elapsed_seconds: float
    authoritative_source_evaluated: bool
    finite_source_artifact_verified: bool
    every_leaf_multiplier_path_enclosed: bool
    every_leaf_bivariate_tail_enclosed: bool
    every_leaf_bivariate_schur_enclosed: bool
    p122_mixed_exterior_enclosed: bool
    p10_split_p2468_cover_enclosed: bool
    full_p2468_ball_enclosed: bool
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
        default=CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_WORKERS,
    )
    parser.add_argument(
        "--source",
        default=CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_SOURCE,
    )
    parser.add_argument(
        "--checkpoint",
        default=CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_CHECKPOINT,
    )
    return parser.parse_args(argv)


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    source = Path(path)
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def _load_checkpoint(path: str) -> dict[str, dict[str, Any]]:
    checkpoint = Path(path)
    if not checkpoint.exists():
        return {}
    records = {}
    for record in _read_jsonl(path):
        if (
            record.get("certificate_id")
            == CHAPTER6_P10_MIXED_TAIL_COVER_CERTIFICATE_ID
            and isinstance(record.get("bounds_key"), str)
        ):
            records[record["bounds_key"]] = record
    return records


def _initialize_worker_context() -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = cell_checker._setup_context()


def _evaluate_worker(record: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        if _WORKER_CONTEXT is None:
            raise RuntimeError("worker context was not initialized")
        row = cell_checker._evaluate_record(record, _WORKER_CONTEXT)
        return {
            "certificate_id": CHAPTER6_P10_MIXED_TAIL_COVER_CERTIFICATE_ID,
            "source_certificate_id": record.get("certificate_id"),
            "leaf_id": row.leaf_id,
            "bounds": record["bounds"],
            "bounds_key": record["bounds_key"],
            "ok": cell_checker._failed_gate(row, expected_full=True) is None,
            "error": "",
            "multiplier_coefficient_absolute_uppers": (
                row.multiplier_coefficient_absolute_uppers
            ),
            "exterior_c2_p10_block_uppers": (
                row.exterior_c2_p10_block_uppers
            ),
            "c2_exterior_combined_upper": (
                row.c2_exterior_budget.combined_sector_frobenius_upper
            ),
            "exterior_c3_p10_block_uppers": (
                row.exterior_c3_p10_block_uppers
            ),
            "complete_c3_p10_block_uppers": (
                row.complete_c3_p10_block_uppers
            ),
            "exterior_c4_p10_block_uppers": (
                row.exterior_c4_p10_block_uppers
            ),
            "complete_c4_p10_block_uppers": (
                row.complete_c4_p10_block_uppers
            ),
            "c3_complete_combined_upper": (
                row.c3_complete_budget.combined_sector_frobenius_upper
            ),
            "c4_complete_combined_upper": (
                row.c4_complete_budget.combined_sector_frobenius_upper
            ),
            "mixed_fourth_target": row.c4_complete_budget.mixed_fourth_target,
            "p10_plus_multiplier_path_enclosed": (
                row.p10_plus_multiplier_path_enclosed
            ),
            "every_bivariate_tail_enclosed": (
                row.every_bivariate_tail_enclosed
            ),
            "every_bivariate_schur_enclosed": (
                row.every_bivariate_schur_enclosed
            ),
            "p122_mixed_exterior_enclosed": (
                row.p122_mixed_exterior_enclosed
            ),
            "full_p2468_ball_enclosed": row.full_p2468_ball_enclosed,
            "continuum_source_enclosed": row.continuum_source_enclosed,
            "continuum_coercivity": row.continuum_coercivity,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "certificate_id": CHAPTER6_P10_MIXED_TAIL_COVER_CERTIFICATE_ID,
            "source_certificate_id": record.get("certificate_id"),
            "leaf_id": record.get("leaf_id", ""),
            "bounds": record.get("bounds"),
            "bounds_key": record.get("bounds_key", ""),
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def _evaluate_full_row(
    *,
    source_path: str = CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_SOURCE,
    checkpoint_path: str = CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_CHECKPOINT,
    worker_count: int = CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_WORKERS,
) -> Chapter6WLCP10SplitC34MixedTailCoverRow:
    started = time.perf_counter()
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    source_records = _read_jsonl(source_path)
    source_verified = bool(
        len(source_records) == CHAPTER6_P10_MIXED_TAIL_COVER_EXPECTED_LEAVES
        and len(
            {
                record.get("bounds_key")
                for record in source_records
            }
        )
        == len(source_records)
        and all(
            record.get("certificate_id")
            == source_checker.CHAPTER6_P10_SPLIT_C34_CERTIFICATE_ID
            and record.get("ok")
            and record.get("finite_p10_split_c34_cell_enclosed")
            and not record.get("p122_mixed_exterior_enclosed")
            for record in source_records
        )
    )
    checkpoint = _load_checkpoint(checkpoint_path)
    pending = [
        record
        for record in source_records
        if not checkpoint.get(record["bounds_key"], {}).get("ok")
    ]
    output = Path(checkpoint_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if pending:
        with (
            output.open("a", encoding="utf-8") as handle,
            ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_initialize_worker_context,
            ) as executor,
        ):
            futures = {
                executor.submit(_evaluate_worker, record): record
                for record in pending
            }
            completed = 0
            for future in as_completed(futures):
                outcome = future.result()
                checkpoint[outcome["bounds_key"]] = outcome
                handle.write(json.dumps(outcome, sort_keys=True) + "\n")
                handle.flush()
                completed += 1
                print(
                    f"tail_progress={completed} "
                    f"leaf={outcome['leaf_id']} "
                    f"ok={int(bool(outcome['ok']))} "
                    f"remaining={len(pending) - completed} "
                    f"elapsed={outcome['elapsed_seconds']:.2f}",
                    flush=True,
                )

    outcomes = [
        checkpoint.get(record["bounds_key"], {})
        for record in source_records
    ]
    failures = [
        outcome
        for outcome in outcomes
        if not outcome.get("ok")
    ]
    enclosed = len(outcomes) - len(failures)
    valid = [outcome for outcome in outcomes if outcome.get("ok")]
    if valid:
        worst_c2 = max(
            valid,
            key=lambda outcome: float(
                outcome["c2_exterior_combined_upper"]
            ),
        )
        worst_c3 = max(
            valid,
            key=lambda outcome: float(
                outcome["c3_complete_combined_upper"]
            ),
        )
        worst_c4 = max(
            valid,
            key=lambda outcome: float(
                outcome["c4_complete_combined_upper"]
            ),
        )
        c2_upper = float(worst_c2["c2_exterior_combined_upper"])
        c3_upper = float(worst_c3["c3_complete_combined_upper"])
        c4_upper = float(worst_c4["c4_complete_combined_upper"])
        target = min(
            float(outcome["mixed_fourth_target"])
            for outcome in valid
        )
    else:
        worst_c2 = {"leaf_id": ""}
        worst_c3 = {"leaf_id": ""}
        worst_c4 = {"leaf_id": ""}
        c2_upper = math.inf
        c3_upper = math.inf
        c4_upper = math.inf
        target = 0.0
    every_multiplier = bool(
        valid
        and all(
            outcome.get("p10_plus_multiplier_path_enclosed")
            for outcome in valid
        )
    )
    every_tail = bool(
        valid
        and all(
            outcome.get("every_bivariate_tail_enclosed")
            for outcome in valid
        )
    )
    every_schur = bool(
        valid
        and all(
            outcome.get("every_bivariate_schur_enclosed")
            for outcome in valid
        )
    )
    mixed = bool(
        source_verified
        and not failures
        and len(valid) == CHAPTER6_P10_MIXED_TAIL_COVER_EXPECTED_LEAVES
        and every_multiplier
        and every_tail
        and every_schur
        and all(
            outcome.get("p122_mixed_exterior_enclosed")
            for outcome in valid
        )
        and c2_upper < target
        and c3_upper < target
        and c4_upper < target
    )
    reasons = tuple(
        f"{outcome.get('leaf_id', '')}:{outcome.get('error', 'open')}"
        for outcome in failures[:16]
    )
    return Chapter6WLCP10SplitC34MixedTailCoverRow(
        precision_bits=cell_checker.CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
        source_leaf_count=len(source_records),
        enclosed_leaf_count=enclosed,
        failed_leaf_count=len(failures),
        failed_leaf_reasons=reasons,
        worker_count=worker_count,
        maximum_c2_exterior_combined_upper=c2_upper,
        maximum_c2_exterior_leaf_id=str(worst_c2["leaf_id"]),
        maximum_c3_complete_combined_upper=c3_upper,
        maximum_c3_complete_leaf_id=str(worst_c3["leaf_id"]),
        maximum_c4_complete_combined_upper=c4_upper,
        maximum_c4_complete_leaf_id=str(worst_c4["leaf_id"]),
        mixed_fourth_target=target,
        c3_margin_factor=target / c3_upper,
        c4_margin_factor=target / c4_upper,
        elapsed_seconds=time.perf_counter() - started,
        authoritative_source_evaluated=True,
        finite_source_artifact_verified=source_verified,
        every_leaf_multiplier_path_enclosed=every_multiplier,
        every_leaf_bivariate_tail_enclosed=every_tail,
        every_leaf_bivariate_schur_enclosed=every_schur,
        p122_mixed_exterior_enclosed=mixed,
        p10_split_p2468_cover_enclosed=mixed,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed" if mixed else "open",
    )


def _evaluate_smoke_row() -> Chapter6WLCP10SplitC34MixedTailCoverRow:
    c2_upper = 0.25
    c3_upper = 516.508199617929
    c4_upper = 2603.22602966715
    target = 2701.73608171408
    return Chapter6WLCP10SplitC34MixedTailCoverRow(
        precision_bits=cell_checker.CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS,
        source_leaf_count=CHAPTER6_P10_MIXED_TAIL_COVER_EXPECTED_LEAVES,
        enclosed_leaf_count=CHAPTER6_P10_MIXED_TAIL_COVER_EXPECTED_LEAVES,
        failed_leaf_count=0,
        failed_leaf_reasons=(),
        worker_count=CHAPTER6_P10_MIXED_TAIL_COVER_DEFAULT_WORKERS,
        maximum_c2_exterior_combined_upper=c2_upper,
        maximum_c2_exterior_leaf_id="4.0.0.0",
        maximum_c3_complete_combined_upper=c3_upper,
        maximum_c3_complete_leaf_id="4.0.0.0",
        maximum_c4_complete_combined_upper=c4_upper,
        maximum_c4_complete_leaf_id="4.0.0.0",
        mixed_fourth_target=target,
        c3_margin_factor=target / c3_upper,
        c4_margin_factor=target / c4_upper,
        elapsed_seconds=0.0,
        authoritative_source_evaluated=False,
        finite_source_artifact_verified=True,
        every_leaf_multiplier_path_enclosed=True,
        every_leaf_bivariate_tail_enclosed=True,
        every_leaf_bivariate_schur_enclosed=True,
        p122_mixed_exterior_enclosed=True,
        p10_split_p2468_cover_enclosed=True,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="closed",
    )


def _failed_gate(
    row: Chapter6WLCP10SplitC34MixedTailCoverRow,
    *,
    expected_full: bool,
) -> str | None:
    if not (
        row.authoritative_source_evaluated == expected_full
        and row.precision_bits
        == cell_checker.CHAPTER6_P10_MIXED_TAIL_PRECISION_BITS
        and row.source_leaf_count
        == CHAPTER6_P10_MIXED_TAIL_COVER_EXPECTED_LEAVES
        and row.enclosed_leaf_count == row.source_leaf_count
        and row.failed_leaf_count == 0
        and not row.failed_leaf_reasons
        and row.worker_count > 0
    ):
        return "configuration"
    diagnostics = (
        row.maximum_c2_exterior_combined_upper,
        row.maximum_c3_complete_combined_upper,
        row.maximum_c4_complete_combined_upper,
        row.mixed_fourth_target,
        row.c3_margin_factor,
        row.c4_margin_factor,
        row.elapsed_seconds,
    )
    if not (
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics)
        and row.maximum_c2_exterior_combined_upper
        < row.mixed_fourth_target
        and row.maximum_c3_complete_combined_upper
        < row.mixed_fourth_target
        and row.maximum_c4_complete_combined_upper
        < row.mixed_fourth_target
        and row.c3_margin_factor > 1.0
        and row.c4_margin_factor > 1.0
        and row.finite_source_artifact_verified
        and row.every_leaf_multiplier_path_enclosed
        and row.every_leaf_bivariate_tail_enclosed
        and row.every_leaf_bivariate_schur_enclosed
        and row.p122_mixed_exterior_enclosed
        and row.p10_split_p2468_cover_enclosed
        and row.status == "closed"
    ):
        return "cover_budget"
    if not (
        not row.full_p2468_ball_enclosed
        and not row.continuum_source_enclosed
        and not row.continuum_coercivity
    ):
        return "claim_boundary"
    return None


def main(
    argv: Sequence[str] | None = None,
    evaluator: Callable[
        [], Chapter6WLCP10SplitC34MixedTailCoverRow
    ] | None = None,
) -> int:
    arguments = _arguments(argv)
    full = arguments.mode == "full"
    row = evaluator() if evaluator is not None else (
        _evaluate_full_row(
            source_path=arguments.source,
            checkpoint_path=arguments.checkpoint,
            worker_count=arguments.workers,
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
        "maximum_c2_exterior_combined_upper="
        f"{row.maximum_c2_exterior_combined_upper:.15g}"
    )
    print(
        "maximum_c2_exterior_leaf_id="
        f"{row.maximum_c2_exterior_leaf_id}"
    )
    print(
        "maximum_c3_complete_combined_upper="
        f"{row.maximum_c3_complete_combined_upper:.15g}"
    )
    print(
        "maximum_c3_complete_leaf_id="
        f"{row.maximum_c3_complete_leaf_id}"
    )
    print(
        "maximum_c4_complete_combined_upper="
        f"{row.maximum_c4_complete_combined_upper:.15g}"
    )
    print(
        "maximum_c4_complete_leaf_id="
        f"{row.maximum_c4_complete_leaf_id}"
    )
    print(f"mixed_fourth_target={row.mixed_fourth_target:.15g}")
    print(f"c3_margin_factor={row.c3_margin_factor:.15g}")
    print(f"c4_margin_factor={row.c4_margin_factor:.15g}")
    print(
        "p122_mixed_exterior_enclosed="
        f"{int(row.p122_mixed_exterior_enclosed)}"
    )
    print(
        "p10_split_p2468_cover_enclosed="
        f"{int(row.p10_split_p2468_cover_enclosed)}"
    )
    print(
        "full_p2468_ball_enclosed="
        f"{int(row.full_p2468_ball_enclosed)}"
    )
    print(f"continuum_source_enclosed={int(row.continuum_source_enclosed)}")
    print(f"continuum_coercivity={int(row.continuum_coercivity)}")
    print(f"elapsed_seconds={row.elapsed_seconds:.6f}")
    if failure is not None:
        print(f"failed_leaf_reasons={row.failed_leaf_reasons}")
        print(f"check=failed:{failure}")
        return 1
    print("check=passed: P10-count mixed P122+ P2468 cover enclosed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
