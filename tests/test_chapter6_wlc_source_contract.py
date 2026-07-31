from __future__ import annotations

import json

import pytest

from chromonic import chapter6_wlc_source_contract as contract


def test_c1_manifest_is_immutable_and_binds_the_l60_state():
    manifest = contract.load_chapter6_wlc_c1_provenance_manifest()

    assert manifest["manifest_id"] == "chapter6-p10-p12-c1-provenance-v1"
    assert contract.chapter6_wlc_c1_source_state_fingerprint() == (
        "6c481ee7548087770d4ad8507703c98d733c62a99c5da34f1b595e2e3297dc0f"
    )
    assert contract.chapter6_wlc_ordered_source_contract_fingerprint() == (
        contract.chapter6_wlc_c1_provenance_fingerprint()
    )
    assert not contract.chapter6_wlc_c1_single_source_certified()
    assert manifest["component_source_contract"]["p2468_source_cover"][
        "angular_basis_maximum_degree"
    ] == 60
    assert manifest["component_source_contract"]["p10_support_hull"][
        "angular_basis_maximum_degree"
    ] == 120


def test_c1_manifest_rejects_byte_or_field_tampering(tmp_path):
    source = contract.CHAPTER6_WLC_C1_PROVENANCE_MANIFEST.read_bytes()
    changed = json.loads(source)
    changed["source_state"]["angular_basis_maximum_degree"] = 200
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")

    with pytest.raises(RuntimeError, match="SHA256"):
        contract.load_chapter6_wlc_c1_provenance_manifest(path)


def test_state_fingerprint_distinguishes_l60_and_l200_fields():
    manifest = contract.load_chapter6_wlc_c1_provenance_manifest()
    source = manifest["source_state"]
    l60 = contract.chapter6_wlc_state_fingerprint(
        angular_basis_maximum_degree=60,
        molecular_density_hex=source["molecular_density_hex"],
        lambda_effective_hex=source["lambda_effective_hex"],
        field_coefficients_hex=source["field_coefficients_hex"],
    )
    l200 = contract.chapter6_wlc_state_fingerprint(
        angular_basis_maximum_degree=200,
        molecular_density_hex=source["molecular_density_hex"],
        lambda_effective_hex=source["lambda_effective_hex"],
        field_coefficients_hex=[
            *source["field_coefficients_hex"],
            *(["0x0.0p+0"] * 70),
        ],
    )

    assert l60 == source["state_fingerprint"]
    assert l200 != l60
