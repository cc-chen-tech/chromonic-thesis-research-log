from __future__ import annotations

import gzip
import json
import math
from types import SimpleNamespace

import pytest

from scripts import check_chapter6_wlc_finite_band_source_response as checker


def _records(
    *,
    source_fingerprint: str = "a" * 64,
    diagonal_total: float = 0.0082,
    cross_total: float = 0.018,
):
    degrees = checker.CHAPTER6_FINITE_BAND_DEGREES
    diagonal = diagonal_total / len(degrees)
    component = cross_total / math.sqrt(4 * len(degrees))
    return tuple(
        {
            "certificate_id": checker.CHAPTER6_FINITE_BAND_CERTIFICATE_ID,
            "source_fingerprint": source_fingerprint,
            "degree": degree,
            "interaction_weight": 1e-4,
            "diagonal_response_upper": diagonal,
            "low_cross_component_uppers": [component] * 4,
            "fixed_mass_diagonal_enclosed": True,
            "every_low_cross_enclosed": True,
            "modal_response_enclosed": True,
            "status": "chapter6_finite_band_modal_response_enclosed",
        }
        for degree in degrees
    )


def _full_row(records=None):
    return checker._build_row(
        records=_records() if records is None else records,
        source_fingerprint="a" * 64,
        canonical_stream_sha256="b" * 64,
        compressed_artifact_sha256="c" * 64,
        low_response_upper=0.712663379440343,
        tail_response_upper=0.00437167343111419,
        low_residual_upper=0.0,
        high_residual_upper=0.00396112993373436,
        low_coordinate_radius=0.0045 / 16,
        high_working_radius=0.0045,
        exterior_cross_upper=0.00708784626637902,
        finite_band_cross_taylor_upper=0.018,
        finite_band_cross_taylor_certified=True,
        fixed_mass_response_psd_certified=True,
        same_operator_response_certified=True,
        low_residual_energy_norm_certified=True,
        small_box_response_certified=True,
        exterior_cross_certified=True,
        tail_response_certified=True,
        authoritative_source_evaluated=True,
        artifact_verified=True,
        expected_weight_by_degree={
            degree: 1e-4 for degree in checker.CHAPTER6_FINITE_BAND_DEGREES
        },
    )


def test_exact_records_build_closed_authoritative_row():
    row = _full_row()

    assert checker._failed_gate(row, expected_full=True) is None
    assert row.record_count == 116
    assert row.exact_source_keys
    assert row.artifact_verified
    assert row.response.closed
    assert not row.response.continuum_source


@pytest.mark.parametrize(
    "mutation",
    ("missing", "duplicate", "foreign", "failed", "weight"),
)
def test_record_merge_rejects_invalid_artifact(mutation):
    records = list(_records())
    if mutation == "missing":
        records.pop()
    elif mutation == "duplicate":
        records[-1] = records[0]
    elif mutation == "foreign":
        records[-1] = {**records[-1], "source_fingerprint": "d" * 64}
    elif mutation == "failed":
        records[-1] = {
            **records[-1],
            "modal_response_enclosed": False,
            "status": "chapter6_finite_band_modal_response_open",
        }
    else:
        records[-1] = {
            **records[-1],
            "interaction_weight": 1.0,
        }

    with pytest.raises(ValueError):
        _full_row(tuple(records))


def test_non_authoritative_row_keeps_every_claim_open():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert not row.authoritative_source_evaluated
    assert not row.artifact_verified
    assert not row.response.closed
    assert not row.response.finite_band_diagonal_certified
    assert not row.response.finite_band_cross_certified
    assert not row.response.continuum_source


def test_failed_gate_rejects_promoted_continuum_claim():
    row = _full_row()
    promoted = row.response.__class__(
        **{
            **row.response.__dict__,
            "continuum_source": True,
        }
    )
    changed = row.__class__(**{**row.__dict__, "response": promoted})

    assert checker._failed_gate(changed, expected_full=True) == "claim_boundary"


def test_plain_jsonl_checkpoint_can_be_resumed(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    records = _records()[:2]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    assert checker._read_jsonl(path) == records


def test_source_contract_fingerprint_is_frozen_and_platform_independent():
    l60 = "6c481ee7548087770d4ad8507703c98d733c62a99c5da34f1b595e2e3297dc0f"
    l200 = "b" * 64

    assert checker._source_fingerprint(l60) != checker._source_fingerprint(l200)
    assert checker._source_fingerprint(l60) == (
        "9762f16ea833ac4e261a15d356ad2e1f1c4d686b9b7e30a9bceb4c5eedbe450f"
    )


def test_finite_band_provenance_authorizes_only_the_completed_shards():
    manifest = checker._load_finite_band_provenance()

    assert manifest["source_state"]["source_state_fingerprint"] == (
        "58ad5621527f9e4976c4579108d1bbc7c918255f0dea42c6363ea8297aefef80"
    )
    assert sum(
        row["record_count"] for row in manifest["checkpoint_contracts"]
    ) == len(checker.CHAPTER6_FINITE_BAND_DEGREES)
    assert not any(manifest["claim_boundary"].values())


def test_modal_artifact_row_closes_only_exact_modal_evidence(tmp_path):
    records = _records()
    artifact = tmp_path / "modal.jsonl.gz"
    checker._freeze_artifact(artifact, records)
    compressed = artifact.read_bytes()
    canonical = gzip.decompress(compressed)
    context = SimpleNamespace(
        source_state_fingerprint="b" * 64,
        source_fingerprint="a" * 64,
        weight_by_degree={
            degree: 1e-4 for degree in checker.CHAPTER6_FINITE_BAND_DEGREES
        },
    )

    row = checker._modal_artifact_row(
        context=context,
        records=records,
        canonical=canonical,
        compressed=compressed,
        provenance_verified=True,
    )

    assert row.modal_evidence_closed
    assert row.canonical_replay_verified
    assert not row.finite_l200_response_certified
    assert not row.continuum_source
    assert not row.continuum_coercivity
    assert not row.full_sphere


def test_artifact_hashes_require_frozen_manifest(monkeypatch):
    canonical = b'{"degree":10}\n'
    compressed = b"deterministic-gzip-bytes"

    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_EXPECTED_CANONICAL_SHA256",
        "",
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_EXPECTED_GZIP_SHA256",
        "",
    )
    assert not checker._artifact_hashes_match(canonical, compressed)

    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_EXPECTED_CANONICAL_SHA256",
        checker._sha256(canonical),
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_EXPECTED_GZIP_SHA256",
        checker._sha256(compressed),
    )
    assert checker._artifact_hashes_match(canonical, compressed)
    assert not checker._artifact_hashes_match(
        canonical + b"tampered",
        compressed,
    )


def test_selected_degrees_require_an_even_inclusive_range():
    assert checker._selected_degrees(30, 36) == (30, 32, 34, 36)

    with pytest.raises(ValueError, match="even"):
        checker._selected_degrees(31, 36)
    with pytest.raises(ValueError, match="ordered"):
        checker._selected_degrees(36, 30)
    with pytest.raises(ValueError, match="P10 through P240"):
        checker._selected_degrees(8, 36)


def test_checkpoint_merge_accepts_disjoint_exact_keys(tmp_path):
    records = _records()
    low_path = tmp_path / "low.jsonl"
    high_path = tmp_path / "high.jsonl"
    low_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records[:50]),
        encoding="utf-8",
    )
    high_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records[50:]),
        encoding="utf-8",
    )

    accepted = checker._merge_checkpoint_records(
        (low_path, high_path),
        source_fingerprint="a" * 64,
        require_complete=True,
    )

    assert tuple(sorted(accepted)) == checker.CHAPTER6_FINITE_BAND_DEGREES


def test_checkpoint_merge_rejects_duplicate_exact_key(tmp_path):
    records = _records()
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
    second.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        checker._merge_checkpoint_records(
            (first, second),
            source_fingerprint="a" * 64,
            require_complete=False,
        )


def test_checkpoint_merge_migrates_only_exact_platform_legacy_key(tmp_path):
    record = {
        **_records(source_fingerprint="d" * 64)[0],
    }
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    accepted = checker._merge_checkpoint_records(
        (path,),
        source_fingerprint="a" * 64,
        authorized_legacy_source_fingerprints=("d" * 64,),
        authorized_legacy_checkpoint_sha256s=(
            checker._sha256(path.read_bytes()),
        ),
        require_complete=False,
    )

    assert accepted[10]["source_fingerprint"] == "a" * 64
    assert "legacy_source_fingerprint" not in accepted[10]

    with pytest.raises(ValueError, match="foreign"):
        checker._merge_checkpoint_records(
            (path,),
            source_fingerprint="a" * 64,
            authorized_legacy_source_fingerprints=("e" * 64,),
            authorized_legacy_checkpoint_sha256s=(
                checker._sha256(path.read_bytes()),
            ),
            require_complete=False,
        )

    with pytest.raises(ValueError, match="unauthorized legacy checkpoint"):
        checker._merge_checkpoint_records(
            (path,),
            source_fingerprint="a" * 64,
            authorized_legacy_source_fingerprints=("d" * 64,),
            authorized_legacy_checkpoint_sha256s=("e" * 64,),
            require_complete=False,
        )
