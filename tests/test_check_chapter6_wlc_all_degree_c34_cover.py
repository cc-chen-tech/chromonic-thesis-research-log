from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
import json

import pytest

from scripts import check_chapter6_wlc_all_degree_c34_cover as checker


def _current_checkpoint_record(*, run_fingerprint: str, leaf_id: str):
    bounds = ((-1.0, 0.0),) * 4
    return {
        "certificate_id": checker.CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID,
        "run_fingerprint": run_fingerprint,
        "leaf_id": leaf_id,
        "depth": 0,
        "bounds": bounds,
        "bounds_key": checker._bounds_key(bounds),
        "precision_bits": (
            checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        ),
        "checkpoint_schema_version": (
            checker.CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
        ),
    }


def test_all_degree_c34_checkpoint_rejects_stale_run_fingerprint(tmp_path):
    checkpoint = tmp_path / "all-degree-c34-stale.jsonl"
    bounds = ((-1.0, 0.0),) * 4
    checkpoint.write_text(
        json.dumps(
            {
                "certificate_id": (
                    checker.CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID
                ),
                "run_fingerprint": "old-run",
                "leaf_id": "leaf",
                "bounds": bounds,
                "bounds_key": checker._bounds_key(bounds),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert checker._load_checkpoint(
        checkpoint,
        run_fingerprint="current-run",
    ) == {}


def test_all_degree_c34_checkpoint_loads_real_gzip_stream(tmp_path):
    checkpoint = tmp_path / "all-degree-c34-current.jsonl.gz"
    record = _current_checkpoint_record(
        run_fingerprint="current-run",
        leaf_id="leaf",
    )
    with gzip.open(checkpoint, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")

    loaded = checker._load_checkpoint(
        checkpoint,
        run_fingerprint="current-run",
    )

    assert tuple(loaded) == (record["bounds_key"],)
    assert loaded[record["bounds_key"]]["leaf_id"] == "leaf"


def test_all_degree_c34_checkpoint_appends_without_corrupting_gzip(tmp_path):
    checkpoint = tmp_path / "all-degree-c34-current.jsonl.gz"
    first = _current_checkpoint_record(
        run_fingerprint="current-run",
        leaf_id="first",
    )
    second = {**first, "leaf_id": "second"}
    with gzip.open(checkpoint, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(first) + "\n")

    checker._append_checkpoint(checkpoint, second)

    with gzip.open(checkpoint, mode="rt", encoding="utf-8") as stream:
        records = tuple(json.loads(line) for line in stream if line.strip())
    assert tuple(record["leaf_id"] for record in records) == (
        "first",
        "second",
    )
    assert all(
        record["certificate_id"]
        == checker.CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID
        for record in records
    )


def test_all_degree_c34_frozen_replay_is_hash_bound_and_read_only(tmp_path):
    replay = tmp_path / "frozen-certificate.jsonl.gz"
    record = {
        "certificate_id": "frozen-v3",
        "bounds_key": "frozen-bounds",
        "leaf_id": "leaf",
    }
    with gzip.open(replay, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    original = replay.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    loader = getattr(checker, "_load_frozen_replay_certificate", None)

    assert loader is not None
    loaded = loader(
        replay,
        expected_compressed_sha256=digest,
        expected_certificate_id="frozen-v3",
    )

    assert loaded == {"frozen-bounds": record}
    assert replay.read_bytes() == original
    with pytest.raises(RuntimeError, match="compressed SHA-256"):
        loader(
            replay,
            expected_compressed_sha256="0" * 64,
            expected_certificate_id="frozen-v3",
        )
    assert replay.read_bytes() == original


def test_all_degree_c34_checkpoint_record_must_match_current_task():
    bounds = ((-1.0, 0.0),) * 4
    task = ("leaf", 0, bounds)
    record = {
        "certificate_id": checker.CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID,
        "run_fingerprint": "current-run",
        "leaf_id": "leaf",
        "depth": 0,
        "bounds": bounds,
        "bounds_key": checker._bounds_key(bounds),
        "precision_bits": 64,
        "checkpoint_schema_version": (
            checker.CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
        ),
        "high_degrees": (16, 18),
        "normalized_c3_target": 10.0,
        "normalized_c4_target": 20.0,
    }

    assert not checker._checkpoint_outcome_matches_task(
        record,
        task,
        run_fingerprint="current-run",
        high_degrees=(16, 18),
        c3_target=10.0,
        c4_target=20.0,
    )


def test_all_degree_c34_artifact_loader_rejects_substituted_payload(tmp_path):
    substituted = tmp_path / "substituted.jsonl.gz"
    record = {
        "certificate_id": "chapter6-p2468-cell-v2-prefix120-multiplier",
        "leaf_id": "same-leaf",
        "bounds_key": "same-bounds",
        "bounds": ((0.0, 0.0),) * 4,
    }
    substituted.write_bytes(
        gzip.compress(
            ("\n".join(json.dumps(record) for _ in range(478)) + "\n").encode()
        )
    )

    with pytest.raises(RuntimeError, match="artifact.*SHA-256"):
        checker._load_verified_depth5_leaf_tasks(
            substituted,
            quadratic_tensor_ceiling=1.0,
        )


def test_all_degree_c34_run_fingerprint_binds_source_and_hull():
    provenance = (
        checker.artifact_checker.Chapter6WLCP2468Depth5ArtifactProvenance(
            compressed_sha256="compressed",
            uncompressed_sha256="uncompressed",
            retained_set_sha256="retained",
            compressed_sha256_verified=True,
            uncompressed_sha256_verified=True,
            exact_retained_set_verified=True,
        )
    )
    common = {
        "provenance": provenance,
        "high_degrees": (16, 18),
        "c3_target": 10.0,
        "c4_target": 20.0,
        "source_signature": "source-a",
    }

    first = checker._run_fingerprint(
        **common,
        hull_signature="hull-a",
    )
    second = checker._run_fingerprint(
        **common,
        hull_signature="hull-b",
    )

    assert first != second


def test_all_degree_c34_cover_smoke_closes_ball_only(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == 478
    assert row.retained_leaf_count == 478
    assert row.failed_leaf_count == 0
    assert row.maximum_normalized_c3_upper < row.normalized_c3_target
    assert row.maximum_normalized_c4_upper < row.normalized_c4_target
    assert row.full_p2468_ball_all_degree_c34_enclosed
    assert not row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_all_degree_c34_enclosed=1" in output
    assert "full_p16_plus_multihigh_sector_enclosed=0" in output


def test_all_degree_c34_cover_rejects_terminal_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_p16_plus_multihigh_sector_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
