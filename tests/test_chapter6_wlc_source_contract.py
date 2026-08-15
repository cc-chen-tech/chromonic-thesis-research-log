from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from chromonic.chapter6_wlc_source_contract import (
    CHAPTER6_C1_PROVENANCE_MANIFEST,
    CHAPTER6_C1_PROVENANCE_MANIFEST_SHA256,
    _parse_chapter6_c1_source_contract,
    load_chapter6_c1_source_contract,
    verify_chapter6_c1_source_artifacts,
)


def _canonical_json(payload: object) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("ascii")


def test_default_manifest_binds_the_frozen_c1_artifacts():
    contract = load_chapter6_c1_source_contract()

    assert contract.manifest_verified
    assert contract.artifacts_verified
    assert contract.manifest_sha256 == CHAPTER6_C1_PROVENANCE_MANIFEST_SHA256
    assert contract.source_contract_fingerprint == (
        "6e73056687dd39f8a20c830e5c390e5bc984adc01601304278562beb1fae4432"
    )
    assert contract.field_degrees == tuple(range(2, 62, 2))
    assert contract.p2468_coordinate_degrees == (2, 4, 6, 8)
    assert contract.coverage_radius_hex == "0x1.93b358b939b54p-7"
    assert {artifact.role for artifact in contract.artifacts} == {
        "p2468_source",
        "p10_c1",
        "p12_plus_c1",
    }


def test_manifest_rejects_missing_required_source_field():
    payload = json.loads(CHAPTER6_C1_PROVENANCE_MANIFEST.read_text("ascii"))
    del payload["source"]["field_coefficients_sha256"]
    raw = _canonical_json(payload)

    with pytest.raises(ValueError, match="source fields"):
        _parse_chapter6_c1_source_contract(
            raw,
            expected_manifest_sha256=hashlib.sha256(raw).hexdigest(),
        )


def test_manifest_rejects_tampering_before_parsing(tmp_path):
    payload = json.loads(CHAPTER6_C1_PROVENANCE_MANIFEST.read_text("ascii"))
    payload["physical_parameters"]["persistence_length_hex"] = (
        "0x1.6000000000000p+3"
    )
    path = tmp_path / "tampered.json"
    path.write_bytes(_canonical_json(payload))

    with pytest.raises(ValueError, match="manifest SHA256"):
        load_chapter6_c1_source_contract(path)


def test_artifact_verification_rejects_gzip_tampering(tmp_path):
    contract = load_chapter6_c1_source_contract()
    paths = {
        artifact.role: Path(artifact.path)
        for artifact in contract.artifacts
    }
    p10 = paths["p10_c1"]
    tampered = tmp_path / p10.name
    payload = bytearray(p10.read_bytes())
    payload[-1] ^= 1
    tampered.write_bytes(payload)
    paths["p10_c1"] = tampered

    with pytest.raises(ValueError, match="p10_c1 gzip SHA256"):
        verify_chapter6_c1_source_artifacts(contract, paths)


def test_artifact_verification_rejects_raw_tampering(tmp_path):
    contract = load_chapter6_c1_source_contract()
    paths = {
        artifact.role: Path(artifact.path)
        for artifact in contract.artifacts
    }
    p12 = paths["p12_plus_c1"]
    raw = gzip.decompress(p12.read_bytes()) + b"\n"
    tampered = tmp_path / p12.name
    tampered.write_bytes(gzip.compress(raw, mtime=0))
    paths["p12_plus_c1"] = tampered

    with pytest.raises(ValueError, match="p12_plus_c1"):
        verify_chapter6_c1_source_artifacts(contract, paths)
