from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from scripts import check_chapter6_wlc_finite_band_cross_taylor as checker


def _records(source_fingerprint: str = "a" * 64):
    group_count = len(checker.CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
    component = 0.0179 / math.sqrt(group_count) / 2.0
    center = checker._outward_l2((component,) * 4)
    third = 0.14 / math.sqrt(group_count)
    return tuple(
        {
            "certificate_id": checker.CHAPTER6_FINITE_BAND_TAYLOR_ID,
            "source_fingerprint": source_fingerprint,
            "degrees": list(group),
            "center_cross_component_uppers": [component] * 4,
            "center_cross_upper": center,
            "third_tensor_upper": third,
            "third_tensor_scope": "certified_center_box",
            "center_box_coordinate_radius": (
                checker.CHAPTER6_FINITE_BAND_TAYLOR_CENTER_RADIUS
            ),
            "center_cross_enclosed": True,
            "third_tensor_enclosed": True,
            "group_response_enclosed": True,
            "status": "chapter6_finite_band_taylor_group_enclosed",
        }
        for group in checker.CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
    )


def test_exact_group_records_build_closed_taylor_row():
    row = checker._build_row(
        records=_records(),
        source_fingerprint="a" * 64,
        canonical_stream_sha256="b" * 64,
        compressed_artifact_sha256="c" * 64,
        fourth_tensor_upper=2098.77,
        low_box_euclidean_radius=0.0005625,
        fourth_tensor_certified=True,
        authoritative_source_evaluated=True,
        artifact_verified=True,
    )

    assert checker._failed_gate(row, expected_full=True) is None
    assert row.group_record_count == 9
    assert row.response.closed
    assert not row.response.continuum_source


@pytest.mark.parametrize(
    "mutation",
    (
        "missing",
        "duplicate",
        "foreign",
        "failed",
        "inconsistent",
        "float-degree",
    ),
)
def test_group_record_merge_rejects_invalid_rows(mutation):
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
            "group_response_enclosed": False,
            "status": "chapter6_finite_band_taylor_group_open",
        }
    elif mutation == "inconsistent":
        records[-1] = {
            **records[-1],
            "center_cross_upper": 0.0,
        }
    else:
        records[0] = {
            **records[0],
            "degrees": [10.0],
        }

    with pytest.raises(ValueError):
        checker._build_row(
            records=records,
            source_fingerprint="a" * 64,
            canonical_stream_sha256="b" * 64,
            compressed_artifact_sha256="c" * 64,
            fourth_tensor_upper=2098.77,
            low_box_euclidean_radius=0.0005625,
            fourth_tensor_certified=True,
            authoritative_source_evaluated=True,
            artifact_verified=True,
        )


def test_smoke_row_keeps_certificate_and_global_claims_open():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert not row.response.closed
    assert not row.response.nonzero_high_correction_base
    assert not row.response.continuum_source
    assert not row.response.continuum_coercivity
    assert not row.response.full_sphere


def test_artifact_hashes_require_frozen_manifest(monkeypatch):
    canonical = b'{"degrees":[10]}\n'
    compressed = b"deterministic-gzip-bytes"

    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_CANONICAL_SHA256",
        "",
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_GZIP_SHA256",
        "",
    )
    assert not checker._artifact_hashes_match(canonical, compressed)

    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_CANONICAL_SHA256",
        checker.source_checker._sha256(canonical),
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_FINITE_BAND_TAYLOR_EXPECTED_GZIP_SHA256",
        checker.source_checker._sha256(compressed),
    )
    assert checker._artifact_hashes_match(canonical, compressed)
    assert not checker._artifact_hashes_match(
        canonical,
        compressed + b"tampered",
    )


def test_c1_remainder_rejects_a_different_projected_source(monkeypatch):
    row = SimpleNamespace(
        source_state_fingerprint="6" * 64,
        single_source_operator_certified=True,
        coordinate_normalization="interaction-energy-whitened-v1",
        source_energy_radius=0.02,
    )
    monkeypatch.setattr(checker.c1_checker, "_evaluate_full_row", lambda: row)
    monkeypatch.setattr(checker.c1_checker, "_failed_gate", lambda _row: None)

    with pytest.raises(RuntimeError, match="source-state mismatch"):
        checker._c1_row(
            expected_source_state_fingerprint="2" * 64,
            required_energy_radius=0.001,
        )


def test_c1_remainder_rejects_mixed_source_artifacts(monkeypatch):
    row = SimpleNamespace(single_source_operator_certified=False)
    monkeypatch.setattr(checker.c1_checker, "_evaluate_full_row", lambda: row)
    monkeypatch.setattr(checker.c1_checker, "_failed_gate", lambda _row: None)

    with pytest.raises(RuntimeError, match="not a single-source"):
        checker._c1_row(
            expected_source_state_fingerprint="2" * 64,
            required_energy_radius=0.001,
        )
