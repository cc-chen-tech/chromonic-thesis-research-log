#!/usr/bin/env python3
"""Build the immutable P12+ one-high artifact from audited shard records."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from scripts import check_chapter6_wlc_p12_plus_one_high_cover as cover
except ModuleNotFoundError:
    import check_chapter6_wlc_p12_plus_one_high_cover as cover


CHAPTER6_P12_PLUS_ONE_HIGH_V1_CERTIFICATE_ID = (
    "chapter6-p12-plus-one-high-cover-l120-p122-v1"
)


def _record_identity_matches(
    record: dict[str, Any],
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> bool:
    leaf_id, depth, bounds = task
    normalized = cover._normalized_bounds(record.get("bounds"))
    expected_bounds = cover._normalized_bounds(bounds)
    return bool(
        normalized is not None
        and expected_bounds is not None
        and record.get("certificate_id")
        == CHAPTER6_P12_PLUS_ONE_HIGH_V1_CERTIFICATE_ID
        and record.get("leaf_id") == leaf_id
        and cover._strict_integer(record.get("depth"))
        and record["depth"] == depth
        and normalized == expected_bounds
        and record.get("bounds_key") == cover._bounds_key(expected_bounds)
    )


def normalize_legacy_record(
    record: dict[str, Any],
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, Any]:
    if cover._strategy_for_task(task) != (
        cover.CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY
    ):
        raise ValueError("the designated fallback leaf requires support-6")
    candidate = {
        **record,
        "certificate_id": cover.CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "precision_bits": cover.CHAPTER6_P12_PLUS_ONE_HIGH_PRECISION_BITS,
        "finite_hull_strategy": (
            cover.CHAPTER6_P12_PLUS_ONE_HIGH_LEGACY_STRATEGY
        ),
        "finite_hull_group_count": 2,
        "finite_hull_group_sizes": (10, 10),
    }
    if not _record_identity_matches(record, task):
        raise ValueError("invalid legacy record identity")
    if not cover.record_matches_task(candidate, task):
        raise ValueError("invalid legacy record evidence")
    return candidate


def merge_records(
    source_tasks: Sequence[
        tuple[str, int, tuple[tuple[float, float], ...]]
    ],
    *,
    legacy_records: Iterable[dict[str, Any]],
    support_records: Iterable[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    expected: dict[
        str,
        tuple[str, int, tuple[tuple[float, float], ...]],
    ] = {}
    for task in source_tasks:
        key = cover._bounds_key(task[2])
        if key in expected:
            raise ValueError("duplicate source task")
        expected[key] = task

    legacy: dict[str, dict[str, Any]] = {}
    failed_fallbacks: set[str] = set()
    for record in legacy_records:
        key = record.get("bounds_key")
        task = expected.get(key) if isinstance(key, str) else None
        if task is None:
            raise ValueError("invalid or extra legacy record")
        if cover._strategy_for_task(task) == (
            cover.CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY
        ):
            if not _record_identity_matches(record, task):
                raise ValueError("invalid fallback diagnostic identity")
            if record.get("ok") is not False or not record.get("error"):
                raise ValueError("the designated fallback leaf requires support-6")
            if key in failed_fallbacks:
                raise ValueError("duplicate fallback diagnostic")
            failed_fallbacks.add(key)
            continue
        normalized = normalize_legacy_record(record, task)
        if key in legacy:
            raise ValueError("duplicate passing legacy record")
        legacy[key] = normalized

    support: dict[str, dict[str, Any]] = {}
    for record in support_records:
        key = record.get("bounds_key")
        task = expected.get(key) if isinstance(key, str) else None
        if task is None or cover._strategy_for_task(task) != (
            cover.CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY
        ):
            raise ValueError("invalid or extra support record")
        if not cover.record_matches_task(record, task):
            raise ValueError("invalid support record evidence")
        if key in support:
            raise ValueError("duplicate support record")
        support[key] = record

    merged = []
    for task in source_tasks:
        key = cover._bounds_key(task[2])
        if cover._strategy_for_task(task) == (
            cover.CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_STRATEGY
        ):
            if key not in failed_fallbacks:
                raise ValueError("missing failed fallback diagnostic")
            record = support.get(key)
            if record is None:
                raise ValueError("missing support fallback record")
        else:
            record = legacy.get(key)
            if record is None:
                raise ValueError("missing legacy record")
        merged.append(record)
    return tuple(merged)


def _read_records(path: Path) -> tuple[dict[str, Any], ...]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", encoding="utf-8") as stream:
        return tuple(
            json.loads(line)
            for line in stream
            if line.strip()
        )


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-input", action="append", required=True)
    parser.add_argument("--support-input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    source_tasks, source_closed = cover._verified_source_tasks(
        cover.CHAPTER6_P12_PLUS_ONE_HIGH_DEFAULT_ARTIFACT
    )
    if not source_closed:
        raise RuntimeError("the authoritative depth-5 source is not closed")
    legacy_records = tuple(
        record
        for name in arguments.legacy_input
        for record in _read_records(Path(name))
    )
    support_records = tuple(
        record
        for name in arguments.support_input
        for record in _read_records(Path(name))
    )
    merged = merge_records(
        source_tasks,
        legacy_records=legacy_records,
        support_records=support_records,
    )
    raw = (
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in merged)
    ).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(compressed)
    summary = {
        "certificate_id": cover.CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "record_count": len(merged),
        "support_fallback_leaf_ids": (
            cover.CHAPTER6_P12_PLUS_ONE_HIGH_SUPPORT_FALLBACK_LEAF_IDS
        ),
        "raw_sha256": _sha256(raw),
        "gzip_sha256": _sha256(compressed),
    }
    summary_output = Path(arguments.summary_output)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
