from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
import json

import pytest

from scripts import check_chapter6_wlc_all_degree_c2_cover as checker
from chromonic.chapter6_wlc_arb_block_jet import _load_flint


def test_all_degree_c2_checkpoint_keeps_latest_matching_certificate(tmp_path):
    checkpoint = tmp_path / "all-degree-c2.jsonl"
    bounds = ((-1.0, 0.0),) * 4
    first = {
        "certificate_id": checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID,
        "run_fingerprint": "current-run",
        "bounds_key": checker._bounds_key(bounds),
        "normalized_c2_upper": 2.0,
    }
    latest = {**first, "normalized_c2_upper": 1.0}
    wrong = {
        **first,
        "certificate_id": "wrong",
        "normalized_c2_upper": 0.0,
    }
    checkpoint.write_text(
        "\n".join(map(json.dumps, (first, wrong, latest))) + "\n",
        encoding="utf-8",
    )

    loaded = checker._load_checkpoint(
        checkpoint,
        run_fingerprint="current-run",
    )

    assert loaded[checker._bounds_key(bounds)]["normalized_c2_upper"] == 1.0


def test_all_degree_c2_checkpoint_rejects_stale_run_fingerprint(tmp_path):
    checkpoint = tmp_path / "all-degree-c2-stale.jsonl"
    bounds = ((-1.0, 0.0),) * 4
    checkpoint.write_text(
        json.dumps(
            {
                "certificate_id": (
                    checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID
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


def test_all_degree_c2_checkpoint_record_must_match_current_task():
    bounds = ((-1.0, 0.0),) * 4
    task = ("leaf", 0, bounds)
    record = {
        "certificate_id": checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID,
        "run_fingerprint": "current-run",
        "leaf_id": "leaf",
        "refinement_depth": 0,
        "bounds": bounds,
        "bounds_key": checker._bounds_key(bounds),
        "precision_bits": 64,
        "checkpoint_schema_version": (
            checker.CHAPTER6_ALL_DEGREE_C2_COVER_CHECKPOINT_SCHEMA_VERSION
        ),
        "length_prefix": checker.CHAPTER6_ALL_DEGREE_C2_COVER_LENGTH_PREFIX,
        "ordered_exponential_backend": (
            checker.CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
        ),
        "high_degrees": (16, 18),
        "normalized_c2_target": 10.0,
        "maximum_refinement_depth": 5,
    }

    assert not checker._checkpoint_outcome_matches_task(
        record,
        task,
        run_fingerprint="current-run",
        high_degrees=(16, 18),
        normalized_target=10.0,
        maximum_refinement_depth=5,
    )


def test_all_degree_c2_artifact_loader_rejects_substituted_payload(tmp_path):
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


def test_all_degree_c2_artifact_loader_returns_exact_unique_retained_set():
    ceiling = (
        checker.artifact_checker._evaluate_artifact_row().quadratic_tensor_ceiling
    )
    tasks, provenance = checker._load_verified_depth5_leaf_tasks(
        checker.Path(checker.CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT),
        quadratic_tensor_ceiling=ceiling,
    )

    assert len(tasks) == 478
    assert len({task[0] for task in tasks}) == 478
    assert len({checker._bounds_key(task[2]) for task in tasks}) == 478
    assert provenance.compressed_sha256_verified
    assert provenance.uncompressed_sha256_verified
    assert provenance.exact_retained_set_verified


def _write_rehashed_artifact(monkeypatch, path, records):
    uncompressed = (
        "\n".join(json.dumps(record) for record in records) + "\n"
    ).encode()
    compressed = gzip.compress(uncompressed)
    path.write_bytes(compressed)
    monkeypatch.setattr(
        checker.artifact_checker,
        "CHAPTER6_DEPTH5_COMPRESSED_SHA256",
        hashlib.sha256(compressed).hexdigest(),
    )
    monkeypatch.setattr(
        checker.artifact_checker,
        "CHAPTER6_DEPTH5_UNCOMPRESSED_SHA256",
        hashlib.sha256(uncompressed).hexdigest(),
    )


def test_all_degree_c2_artifact_rejects_missing_retained_leaf(
    tmp_path,
    monkeypatch,
):
    ceiling = (
        checker.artifact_checker._evaluate_artifact_row().quadratic_tensor_ceiling
    )
    authentic = checker.Path(
        checker.CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT
    )
    records = [
        json.loads(line)
        for line in gzip.decompress(authentic.read_bytes()).decode().splitlines()
        if line.strip()
    ]
    tasks, _ = checker._load_verified_depth5_leaf_tasks(
        authentic,
        quadratic_tensor_ceiling=ceiling,
    )
    retained_id = tasks[0][0]
    records = [record for record in records if record["leaf_id"] != retained_id]
    substituted = tmp_path / "missing-retained.jsonl.gz"
    _write_rehashed_artifact(monkeypatch, substituted, records)

    with pytest.raises(RuntimeError, match="retained leaf set"):
        checker._load_verified_depth5_leaf_tasks(
            substituted,
            quadratic_tensor_ceiling=ceiling,
        )


def test_all_degree_c2_artifact_rejects_duplicate_retained_leaf(
    tmp_path,
    monkeypatch,
):
    ceiling = (
        checker.artifact_checker._evaluate_artifact_row().quadratic_tensor_ceiling
    )
    authentic = checker.Path(
        checker.CHAPTER6_ALL_DEGREE_C2_COVER_DEFAULT_ARTIFACT
    )
    records = [
        json.loads(line)
        for line in gzip.decompress(authentic.read_bytes()).decode().splitlines()
        if line.strip()
    ]
    tasks, _ = checker._load_verified_depth5_leaf_tasks(
        authentic,
        quadratic_tensor_ceiling=ceiling,
    )
    first_id, second_id = tasks[0][0], tasks[1][0]
    first_record = next(
        record for record in records if record["leaf_id"] == first_id
    )
    second_index = next(
        index
        for index, record in enumerate(records)
        if record["leaf_id"] == second_id
    )
    records[second_index] = first_record
    substituted = tmp_path / "duplicate-retained.jsonl.gz"
    _write_rehashed_artifact(monkeypatch, substituted, records)

    with pytest.raises(RuntimeError, match="retained leaf set"):
        checker._load_verified_depth5_leaf_tasks(
            substituted,
            quadratic_tensor_ceiling=ceiling,
        )


def test_all_degree_c2_run_fingerprint_binds_source_and_hull():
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
        "normalized_target": 10.0,
        "maximum_refinement_depth": 5,
        "hull_signature": "hull-a",
    }

    first = checker._run_fingerprint(
        **common,
        source_signature="source-a",
    )
    second = checker._run_fingerprint(
        **common,
        source_signature="source-b",
    )

    assert first != second


def test_arb_matrix_signature_distinguishes_hidden_low_bits():
    arb, arb_mat, context = _load_flint()
    previous = context.prec
    try:
        context.prec = 128
        lower = arb_mat([[arb("0.9999999999999999")]])
        upper = arb_mat([[arb("1.0000000000000001")]])
        context.prec = 53
        assert str(lower) == str(upper)

        lower_hash = checker.arb_matrix_exact_sha256(lower)
        upper_hash = checker.arb_matrix_exact_sha256(upper)
    finally:
        context.prec = previous

    assert lower_hash != upper_hash


def test_all_degree_c2_cover_smoke_closes_finite_ball_only(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == 478
    assert row.initial_task_count == 478
    assert row.high_degrees == tuple(range(16, 121, 2))
    assert row.gaunt_selection_limit == 120
    assert row.gaunt_selection_tail_zero
    assert (
        row.ordered_exponential_backend
        == checker.CHAPTER6_ALL_DEGREE_C2_COVER_ORDERED_EXPONENTIAL_BACKEND
    )
    assert row.every_retained_leaf_enclosed
    assert row.full_p2468_ball_all_degree_c2_enclosed
    assert not row.full_p16_plus_multihigh_sector_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_all_degree_c2_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_all_degree_c2_cover_uses_distinct_certificate():
    assert "all-degree" in checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID
    assert "quadratic-v1" in (
        checker.CHAPTER6_ALL_DEGREE_C2_COVER_CERTIFICATE_ID
    )


def test_all_degree_c2_cover_rejects_claim_boundary_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        continuum_coercivity=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
