from __future__ import annotations

import gzip
import hashlib
import json
import math

import pytest

from scripts import build_chapter6_wlc_p10_support_hull_artifact as builder
from scripts import check_chapter6_wlc_p10_support_hull_cover as cover


def _task(
    leaf_id: str,
    offset: float,
) -> tuple[str, int, tuple[tuple[float, float], ...]]:
    return (
        leaf_id,
        5,
        tuple(
            (offset + axis, offset + axis + 0.5)
            for axis in range(4)
        ),
    )


def _record(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, object]:
    leaf_id, depth, bounds = task
    finite = 10.0
    exterior = 20.0
    complete = math.nextafter(math.fsum((finite, exterior)), math.inf)
    target = 100.0
    return {
        "certificate_id": cover.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID,
        "leaf_id": leaf_id,
        "depth": depth,
        "bounds": bounds,
        "bounds_key": cover._bounds_key(bounds),
        "precision_bits": 128,
        "support_group_count": 6,
        "support_group_sizes": (3, 6, 1, 1, 6, 3),
        "ok": True,
        "error": "",
        "finite_p10_frobenius_upper": finite,
        "exterior_p10_frobenius_upper": exterior,
        "complete_p10_frobenius_upper": complete,
        "mixed_fourth_target": target,
        "target_margin_factor": target / complete,
        "projected_spectral_gap_lower": 0.1,
        "p2468_leaf_enclosed": True,
        "support_hulls_enclosed": True,
        "matched_exterior_enclosed": True,
        "p10_support_hull_primitive_enclosed": True,
        "elapsed_seconds": 1.0,
    }


def test_merge_records_uses_authoritative_source_order():
    first = _task("first", 0.0)
    second = _task("second", 8.0)

    merged = builder.merge_records(
        (first, second),
        records=(_record(second), _record(first)),
    )

    assert tuple(record["leaf_id"] for record in merged) == (
        "first",
        "second",
    )


def test_merge_records_requires_one_exact_record_per_source_task():
    first = _task("first", 0.0)
    second = _task("second", 8.0)
    first_record = _record(first)
    second_record = _record(second)

    with pytest.raises(ValueError, match="duplicate"):
        builder.merge_records(
            (first, second),
            records=(first_record, first_record, second_record),
        )
    with pytest.raises(ValueError, match="missing"):
        builder.merge_records(
            (first, second),
            records=(first_record,),
        )
    with pytest.raises(ValueError, match="extra"):
        builder.merge_records(
            (first,),
            records=(first_record, second_record),
        )
    with pytest.raises(ValueError, match="invalid"):
        builder.merge_records(
            (first,),
            records=({**first_record, "precision_bits": 127},),
        )


def test_build_artifact_payload_is_deterministic_and_hashed():
    records = (_record(_task("first", 0.0)),)

    raw, compressed, summary = builder.build_artifact_payload(records)
    repeated = builder.build_artifact_payload(records)

    assert (raw, compressed, summary) == repeated
    assert gzip.decompress(compressed) == raw
    assert json.loads(raw)["certificate_id"] == (
        cover.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID
    )
    assert summary == {
        "certificate_id": (
            cover.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID
        ),
        "record_count": 1,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "gzip_sha256": hashlib.sha256(compressed).hexdigest(),
    }


def test_main_writes_exact_merged_artifact_and_summary(monkeypatch, tmp_path):
    first = _task("first", 0.0)
    second = _task("second", 8.0)
    shard_a = tmp_path / "shard-a.jsonl"
    shard_b = tmp_path / "shard-b.jsonl"
    shard_a.write_text(
        json.dumps(_record(second)) + "\n",
        encoding="utf-8",
    )
    shard_b.write_text(
        json.dumps(_record(first)) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "artifact.jsonl.gz"
    summary_output = tmp_path / "summary.json"
    monkeypatch.setattr(
        builder.cover,
        "_verified_source_tasks",
        lambda _path: ((first, second), True),
    )

    assert builder.main(
        [
            "--input",
            str(shard_a),
            "--input",
            str(shard_b),
            "--output",
            str(output),
            "--summary-output",
            str(summary_output),
        ]
    ) == 0

    records = [
        json.loads(line)
        for line in gzip.decompress(output.read_bytes()).decode().splitlines()
    ]
    assert [record["leaf_id"] for record in records] == ["first", "second"]
    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert summary["record_count"] == 2
    assert summary["raw_sha256"] == hashlib.sha256(
        gzip.decompress(output.read_bytes())
    ).hexdigest()
