"""Immutable provenance and source-state identities for Chapter 6."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence


_ROOT = Path(__file__).resolve().parents[2]
CHAPTER6_WLC_C1_PROVENANCE_MANIFEST = (
    _ROOT
    / "data"
    / "processed"
    / "chapter6-p10-p12-c1"
    / "chapter6_p10_p12_c1_provenance_v1.json"
)
CHAPTER6_WLC_C1_PROVENANCE_MANIFEST_SHA256 = (
    "cd3a80a234b538eda3b19119351683735585a657253b1abce357c4947dfe4a04"
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _valid_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return _sha256(encoded)


def chapter6_wlc_state_fingerprint(
    *,
    angular_basis_maximum_degree: int,
    molecular_density_hex: str,
    lambda_effective_hex: str,
    field_coefficients_hex: Sequence[str],
) -> str:
    """Hash one exact binary64 projected source state and its coordinates."""

    maximum = angular_basis_maximum_degree
    fields = tuple(field_coefficients_hex)
    if (
        isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or maximum < 8
        or maximum % 2
        or len(fields) != maximum // 2
    ):
        raise ValueError("source state must contain P2 through P_L exactly")
    for value, name in (
        (molecular_density_hex, "molecular_density_hex"),
        (lambda_effective_hex, "lambda_effective_hex"),
    ):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a binary64 hexadecimal string")
        parsed = float.fromhex(value)
        if not parsed == parsed or abs(parsed) == float("inf"):
            raise ValueError(f"{name} must be finite")
    if any(
        not isinstance(value, str)
        or not float.fromhex(value) == float.fromhex(value)
        or abs(float.fromhex(value)) == float("inf")
        for value in fields
    ):
        raise ValueError("field coefficients must be finite binary64 hex")
    payload = {
        "angular_basis_maximum_degree": maximum,
        "molecular_density_hex": molecular_density_hex,
        "lambda_effective_hex": lambda_effective_hex,
        "field_degrees": list(range(2, maximum + 2, 2)),
        "field_coefficients_hex": list(fields),
        "coordinate_normalization": "interaction-energy-whitened-v1",
        "low_degrees": [2, 4, 6, 8],
        "zero_high_base": True,
    }
    return _canonical_sha256(payload)


def load_chapter6_wlc_c1_provenance_manifest(
    path: Path | str = CHAPTER6_WLC_C1_PROVENANCE_MANIFEST,
) -> dict[str, Any]:
    """Load the frozen C1 manifest and reject any byte or schema drift."""

    payload = Path(path).read_bytes()
    if _sha256(payload) != CHAPTER6_WLC_C1_PROVENANCE_MANIFEST_SHA256:
        raise RuntimeError("Chapter 6 C1 provenance manifest SHA256 mismatch")
    manifest = json.loads(payload)
    if not isinstance(manifest, dict):
        raise RuntimeError("Chapter 6 C1 provenance manifest must be an object")
    if not (
        manifest.get("manifest_id")
        == "chapter6-p10-p12-c1-provenance-v1"
        and manifest.get("schema_version") == 1
    ):
        raise RuntimeError("Chapter 6 C1 provenance schema mismatch")

    source = manifest.get("source_state")
    if not isinstance(source, dict):
        raise RuntimeError("Chapter 6 C1 source state is missing")
    expected_state = chapter6_wlc_state_fingerprint(
        angular_basis_maximum_degree=source.get(
            "angular_basis_maximum_degree"
        ),
        molecular_density_hex=source.get("molecular_density_hex"),
        lambda_effective_hex=source.get("lambda_effective_hex"),
        field_coefficients_hex=source.get("field_coefficients_hex", ()),
    )
    if source.get("state_fingerprint") != expected_state:
        raise RuntimeError("Chapter 6 C1 source-state fingerprint mismatch")
    components = manifest.get("component_source_contract")
    if not (
        isinstance(components, dict)
        and components.get("same_source_operator_certified") is False
        and components.get("p2468_source_cover", {}).get(
            "angular_basis_maximum_degree"
        )
        == 60
        and components.get("p2468_source_cover", {}).get(
            "source_state_fingerprint"
        )
        == expected_state
        and components.get("p10_support_hull", {}).get(
            "angular_basis_maximum_degree"
        )
        == 120
        and components.get("p10_support_hull", {}).get(
            "source_state_recorded_in_artifact"
        )
        is False
        and components.get("p12_plus_one_high", {}).get(
            "angular_basis_maximum_degree"
        )
        == 120
        and components.get("p12_plus_one_high", {}).get(
            "source_state_recorded_in_artifact"
        )
        is False
    ):
        raise RuntimeError("Chapter 6 C1 component-source boundary mismatch")

    artifacts = manifest.get("artifact_contracts")
    if not isinstance(artifacts, dict):
        raise RuntimeError("Chapter 6 C1 artifact contracts are missing")
    for name in (
        "p2468_source_cover",
        "p10_support_hull",
        "p12_plus_one_high",
    ):
        artifact = artifacts.get(name)
        if not isinstance(artifact, dict) or not all(
            _valid_sha256(artifact.get(key))
            for key in ("raw_sha256", "gzip_sha256")
        ):
            raise RuntimeError(f"Chapter 6 C1 {name} hashes are invalid")

    interaction = manifest.get("interaction_contract")
    if not isinstance(interaction, dict) or not _valid_sha256(
        interaction.get("weights_sha256")
    ):
        raise RuntimeError("Chapter 6 C1 interaction contract is invalid")
    claims = manifest.get("claim_boundary")
    if not isinstance(claims, dict) or any(claims.values()):
        raise RuntimeError("Chapter 6 C1 broad claims must remain false")
    return manifest


def chapter6_wlc_c1_provenance_fingerprint() -> str:
    """Return the canonical fingerprint read from the immutable manifest."""

    return _canonical_sha256(load_chapter6_wlc_c1_provenance_manifest())


def chapter6_wlc_c1_source_state_fingerprint() -> str:
    """Return the exact L60 state recorded by the P2468 source cover."""

    manifest = load_chapter6_wlc_c1_provenance_manifest()
    return str(manifest["source_state"]["state_fingerprint"])


def chapter6_wlc_c1_single_source_certified() -> bool:
    """Return whether all C1 component artifacts bind one source operator."""

    manifest = load_chapter6_wlc_c1_provenance_manifest()
    return bool(
        manifest["component_source_contract"][
            "same_source_operator_certified"
        ]
    )


def chapter6_wlc_ordered_source_contract_fingerprint() -> str:
    """Compatibility alias for the immutable C1 provenance fingerprint."""

    return chapter6_wlc_c1_provenance_fingerprint()
