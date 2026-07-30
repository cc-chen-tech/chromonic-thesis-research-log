#!/usr/bin/env python3
"""Build the immutable P10 support-hull artifact from audited shard records."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from scripts import check_chapter6_wlc_p10_support_hull_cover as cover
except ModuleNotFoundError:
    import check_chapter6_wlc_p10_support_hull_cover as cover


def merge_records(
    source_tasks: Sequence[
        tuple[str, int, tuple[tuple[float, float], ...]]
    ],
    *,
    records: Iterable[dict[str, Any]],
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

    accepted: dict[str, dict[str, Any]] = {}
    for record in records:
        key = record.get("bounds_key")
        task = expected.get(key) if isinstance(key, str) else None
        if task is None:
            raise ValueError("extra record")
        if not cover.record_matches_task(record, task):
            raise ValueError("invalid record")
        if key in accepted:
            raise ValueError("duplicate record")
        accepted[key] = record

    missing = set(expected) - set(accepted)
    if missing:
        raise ValueError("missing record")
    return tuple(
        accepted[cover._bounds_key(task[2])]
        for task in source_tasks
    )


def build_artifact_payload(
    records: Sequence[dict[str, Any]],
) -> tuple[bytes, bytes, dict[str, Any]]:
    raw = (
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    ).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    summary = {
        "certificate_id": (
            cover.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID
        ),
        "record_count": len(records),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "gzip_sha256": hashlib.sha256(compressed).hexdigest(),
    }
    return raw, compressed, summary


def _read_records(path: Path) -> tuple[dict[str, Any], ...]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt", encoding="utf-8") as stream:
        return tuple(json.loads(line) for line in stream if line.strip())


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    source_tasks, source_closed = cover._verified_source_tasks(
        cover.CHAPTER6_P10_SUPPORT_HULL_COVER_DEFAULT_ARTIFACT
    )
    if not source_closed:
        raise RuntimeError("the authoritative depth-5 source is not closed")
    records = tuple(
        record
        for name in arguments.input
        for record in _read_records(Path(name))
    )
    merged = merge_records(source_tasks, records=records)
    _, compressed, summary = build_artifact_payload(merged)

    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(compressed)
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
