from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
import json

import pytest

from scripts import check_chapter6_wlc_all_degree_c34_cover as checker


def _checkpoint_record(*, run_fingerprint="current-run"):
    bounds = ((-1.0, 0.0),) * 4
    return {
        "certificate_id": checker.CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID,
        "run_fingerprint": run_fingerprint,
        "leaf_id": "leaf",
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


def test_resumable_checkpoint_rejects_compressed_artifact(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl.gz"
    with gzip.open(checkpoint, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(_checkpoint_record()) + "\n")
    original = checkpoint.read_bytes()

    with pytest.raises(ValueError, match="replay-only"):
        checker._load_checkpoint(
            checkpoint,
            run_fingerprint="current-run",
        )
    with pytest.raises(ValueError, match="replay-only"):
        checker._append_checkpoint(checkpoint, _checkpoint_record())

    assert checkpoint.read_bytes() == original


def test_frozen_gzip_replay_validates_hash_and_record_metadata(tmp_path):
    artifact = tmp_path / "certificate.jsonl.gz"
    record = _checkpoint_record()
    with gzip.open(artifact, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    compressed = artifact.read_bytes()
    uncompressed = gzip.decompress(compressed)

    loaded = checker._load_frozen_replay_certificate(
        artifact,
        expected_compressed_sha256=hashlib.sha256(compressed).hexdigest(),
        expected_uncompressed_sha256=hashlib.sha256(uncompressed).hexdigest(),
        expected_certificate_id=record["certificate_id"],
        expected_run_fingerprint="current-run",
        expected_schema_version=(
            checker.CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
        ),
        expected_precision_bits=(
            checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
        ),
    )

    assert tuple(loaded) == (record["bounds_key"],)
    assert loaded[record["bounds_key"]]["run_fingerprint"] == "current-run"
    assert loaded[record["bounds_key"]]["precision_bits"] == (
        checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
    )
    assert artifact.read_bytes() == compressed


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("run_fingerprint", "stale-run"),
        ("checkpoint_schema_version", 999),
        ("precision_bits", 64),
    ),
)
def test_frozen_gzip_replay_fails_closed_on_metadata_drift(
    tmp_path,
    field,
    value,
):
    artifact = tmp_path / "certificate.jsonl.gz"
    record = {**_checkpoint_record(), field: value}
    with gzip.open(artifact, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    compressed = artifact.read_bytes()
    uncompressed = gzip.decompress(compressed)

    with pytest.raises(RuntimeError, match="metadata"):
        checker._load_frozen_replay_certificate(
            artifact,
            expected_compressed_sha256=hashlib.sha256(compressed).hexdigest(),
            expected_uncompressed_sha256=(
                hashlib.sha256(uncompressed).hexdigest()
            ),
            expected_certificate_id=(
                checker.CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID
            ),
            expected_run_fingerprint="current-run",
            expected_schema_version=(
                checker.CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
            ),
            expected_precision_bits=(
                checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
            ),
        )


def test_frozen_gzip_replay_fails_closed_on_uncompressed_hash_drift(tmp_path):
    artifact = tmp_path / "certificate.jsonl.gz"
    with gzip.open(artifact, mode="wt", encoding="utf-8") as stream:
        stream.write(json.dumps(_checkpoint_record()) + "\n")
    compressed = artifact.read_bytes()

    with pytest.raises(RuntimeError, match="uncompressed SHA-256"):
        checker._load_frozen_replay_certificate(
            artifact,
            expected_compressed_sha256=hashlib.sha256(compressed).hexdigest(),
            expected_uncompressed_sha256="0" * 64,
            expected_certificate_id=(
                checker.CHAPTER6_ALL_DEGREE_C34_COVER_CERTIFICATE_ID
            ),
            expected_run_fingerprint="current-run",
            expected_schema_version=(
                checker.CHAPTER6_ALL_DEGREE_C34_COVER_CHECKPOINT_SCHEMA_VERSION
            ),
            expected_precision_bits=(
                checker.cell_checker.CHAPTER6_ALL_DEGREE_C34_CELL_PRECISION_BITS
            ),
        )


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
