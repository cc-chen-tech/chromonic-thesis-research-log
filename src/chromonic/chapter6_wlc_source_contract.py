"""Immutable provenance contract for the Chapter 6 complete C1 certificate."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any


_ROOT = Path(__file__).resolve().parents[2]
CHAPTER6_C1_PROVENANCE_MANIFEST = (
    _ROOT
    / "data"
    / "processed"
    / "chapter6-c1-provenance"
    / "chapter6_c1_provenance_manifest_v1.json"
)
CHAPTER6_C1_PROVENANCE_MANIFEST_SHA256 = (
    "45e7939a6e5fd234d5e908ebdbe6fe3e2a3cebc9314207da53adc24013ea6d41"
)
CHAPTER6_SOURCE_CONTRACT_FINGERPRINT = (
    "6e73056687dd39f8a20c830e5c390e5bc984adc01601304278562beb1fae4432"
)

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_ARTIFACT_ROLES = ("p2468_source", "p10_c1", "p12_plus_c1")
_FIELD_DEGREES = tuple(range(2, 62, 2))
_P2468_DEGREES = (2, 4, 6, 8)


@dataclass(frozen=True)
class Chapter6C1ArtifactContract:
    role: str
    path: Path
    certificate_id: str
    gzip_sha256: str
    raw_sha256: str
    record_count: int
    retained_leaf_count: int | None


@dataclass(frozen=True)
class Chapter6C1SourceContract:
    manifest_id: str
    manifest_sha256: str
    source_contract_fingerprint: str
    artifacts: tuple[Chapter6C1ArtifactContract, ...]
    physical_parameters: tuple[tuple[str, str | bool], ...]
    maximum_degree: int
    lambda_effective_hex: str
    field_degrees: tuple[int, ...]
    field_coefficients_encoding: str
    field_coefficients_sha256: str
    interaction_weight_contract: tuple[tuple[str, str], ...]
    p2468_coordinate_degrees: tuple[int, ...]
    p2468_basis: str
    p2468_normalization: str
    p2468_coordinate_metric: str
    coverage_radius_hex: str
    manifest_verified: bool
    artifacts_verified: bool


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest field: {key}")
        result[key] = value
    return result


def _mapping_with_exact_fields(
    value: Any,
    expected: set[str],
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} fields do not match the frozen schema")
    return value


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _hex_float(value: Any, label: str, *, positive: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a binary64 hex string")
    try:
        parsed = float.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a binary64 hex string") from error
    if (
        not math.isfinite(parsed)
        or parsed.hex() != value
        or (positive and parsed <= 0.0)
    ):
        raise ValueError(f"{label} must be a canonical finite binary64 value")
    return value


def _relative_artifact_path(value: Any, label: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"{label} path must be relative")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.parts[:2] != (
        "data",
        "processed",
    ):
        raise ValueError(f"{label} path must stay below data/processed")
    return _ROOT.joinpath(*path.parts)


def _parse_artifact(role: str, value: Any) -> Chapter6C1ArtifactContract:
    expected = {
        "certificate_id",
        "gzip_sha256",
        "path",
        "raw_sha256",
        "record_count",
    }
    if role == "p2468_source":
        expected.add("retained_leaf_count")
    artifact = _mapping_with_exact_fields(
        value,
        expected,
        f"{role} artifact",
    )
    certificate_id = artifact["certificate_id"]
    if not isinstance(certificate_id, str) or not certificate_id:
        raise ValueError(f"{role} certificate_id must be nonempty")
    retained = (
        _positive_integer(
            artifact["retained_leaf_count"],
            f"{role} retained_leaf_count",
        )
        if role == "p2468_source"
        else None
    )
    return Chapter6C1ArtifactContract(
        role=role,
        path=_relative_artifact_path(artifact["path"], role),
        certificate_id=certificate_id,
        gzip_sha256=_sha256(artifact["gzip_sha256"], f"{role} gzip SHA256"),
        raw_sha256=_sha256(artifact["raw_sha256"], f"{role} raw SHA256"),
        record_count=_positive_integer(
            artifact["record_count"],
            f"{role} record_count",
        ),
        retained_leaf_count=retained,
    )


def _parse_chapter6_c1_source_contract(
    raw: bytes,
    *,
    expected_manifest_sha256: str,
) -> Chapter6C1SourceContract:
    actual_manifest_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_manifest_sha256 != expected_manifest_sha256:
        raise ValueError(
            "Chapter 6 C1 provenance manifest SHA256 does not match"
        )
    try:
        payload = json.loads(raw.decode("ascii"), object_pairs_hook=_json_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Chapter 6 C1 provenance manifest is not valid JSON") from error
    root = _mapping_with_exact_fields(
        payload,
        {
            "artifacts",
            "interaction_weight_contract",
            "manifest_id",
            "p2468_coordinates",
            "physical_parameters",
            "schema_version",
            "source",
            "source_contract_fingerprint",
        },
        "manifest",
    )
    if root["schema_version"] != 1:
        raise ValueError("unsupported Chapter 6 C1 provenance schema")
    if root["manifest_id"] != "chapter6-c1-provenance-v1":
        raise ValueError("unexpected Chapter 6 C1 provenance manifest_id")

    stored_fingerprint = _sha256(
        root["source_contract_fingerprint"],
        "source contract fingerprint",
    )

    artifact_payload = _mapping_with_exact_fields(
        root["artifacts"],
        set(_ARTIFACT_ROLES),
        "artifact",
    )
    artifacts = tuple(
        _parse_artifact(role, artifact_payload[role])
        for role in _ARTIFACT_ROLES
    )

    physical = _mapping_with_exact_fields(
        root["physical_parameters"],
        {
            "angular_excluded_scale_hex",
            "beta_hex",
            "maier_saupe_strength_hex",
            "molecular_density_hex",
            "persistence_length_hex",
            "require_ordered",
            "stacking_energy_hex",
        },
        "physical parameter",
    )
    if physical["require_ordered"] is not True:
        raise ValueError("physical parameter require_ordered must be true")
    for field in (
        "angular_excluded_scale_hex",
        "beta_hex",
        "maier_saupe_strength_hex",
        "molecular_density_hex",
        "persistence_length_hex",
        "stacking_energy_hex",
    ):
        _hex_float(physical[field], f"physical parameter {field}", positive=True)

    source = _mapping_with_exact_fields(
        root["source"],
        {
            "field_coefficients_encoding",
            "field_coefficients_sha256",
            "field_degrees",
            "lambda_effective_hex",
            "maximum_degree",
        },
        "source",
    )
    if source["maximum_degree"] != 60:
        raise ValueError("source maximum_degree must be 60")
    if tuple(source["field_degrees"]) != _FIELD_DEGREES:
        raise ValueError("source field_degrees must be P2 through P60")
    encoding = source["field_coefficients_encoding"]
    if encoding != r"ascii-lines:P<degree>=<binary64-hex>\n":
        raise ValueError("source field coefficient encoding is not frozen")
    field_hash = _sha256(
        source["field_coefficients_sha256"],
        "source field coefficients SHA256",
    )
    lambda_effective = _hex_float(
        source["lambda_effective_hex"],
        "source lambda_effective",
    )

    weights = _mapping_with_exact_fields(
        root["interaction_weight_contract"],
        {
            "maier_saupe_p2_shift",
            "onsager_weight_formula",
            "positivity_requirement",
            "whitened_generator_direction",
        },
        "interaction weight contract",
    )
    expected_weights = {
        "maier_saupe_p2_shift": (
            "w_2+=maier_saupe_strength*molecular_density/5"
        ),
        "onsager_weight_formula": (
            "w_l=-2*angular_excluded_scale*molecular_density*"
            "onsager_eigenvalue_l"
        ),
        "positivity_requirement": "w_l>0 for every retained field degree",
        "whitened_generator_direction": (
            "delta_h=-sum_l x_l*sqrt(w_l)*P_l"
        ),
    }
    if weights != expected_weights:
        raise ValueError("interaction weight convention is not frozen")

    coordinates = _mapping_with_exact_fields(
        root["p2468_coordinates"],
        {
            "basis",
            "coordinate_degrees",
            "coordinate_metric",
            "coordinate_order",
            "coverage_radius_hex",
            "coverage_shape",
            "generator_map",
            "legendre_normalization",
        },
        "P2468 coordinate",
    )
    if (
        tuple(coordinates["coordinate_degrees"]) != _P2468_DEGREES
        or coordinates["basis"] != "axisymmetric Legendre P_l(cos(theta))"
        or coordinates["legendre_normalization"] != "P_l(1)=1"
        or coordinates["coordinate_order"] != "P2,P4,P6,P8"
        or coordinates["coordinate_metric"]
        != "interaction-energy-whitened Euclidean l2"
        or coordinates["coverage_shape"] != "closed_l2_ball"
        or coordinates["generator_map"]
        != "delta_h=-sum_l x_l*sqrt(w_l)*P_l"
    ):
        raise ValueError("P2468 coordinate convention is not frozen")
    coverage_radius = _hex_float(
        coordinates["coverage_radius_hex"],
        "P2468 coverage radius",
        positive=True,
    )
    if stored_fingerprint != CHAPTER6_SOURCE_CONTRACT_FINGERPRINT:
        raise ValueError("source contract fingerprint is not frozen")

    return Chapter6C1SourceContract(
        manifest_id=root["manifest_id"],
        manifest_sha256=actual_manifest_sha256,
        source_contract_fingerprint=stored_fingerprint,
        artifacts=artifacts,
        physical_parameters=tuple(sorted(physical.items())),
        maximum_degree=source["maximum_degree"],
        lambda_effective_hex=lambda_effective,
        field_degrees=_FIELD_DEGREES,
        field_coefficients_encoding=encoding,
        field_coefficients_sha256=field_hash,
        interaction_weight_contract=tuple(sorted(weights.items())),
        p2468_coordinate_degrees=_P2468_DEGREES,
        p2468_basis=coordinates["basis"],
        p2468_normalization=coordinates["legendre_normalization"],
        p2468_coordinate_metric=coordinates["coordinate_metric"],
        coverage_radius_hex=coverage_radius,
        manifest_verified=True,
        artifacts_verified=False,
    )


def verify_chapter6_c1_source_artifacts(
    contract: Chapter6C1SourceContract,
    artifact_paths: Mapping[str, Path] | None = None,
) -> bool:
    if not isinstance(contract, Chapter6C1SourceContract):
        raise TypeError("contract has the wrong type")
    expected_roles = {artifact.role for artifact in contract.artifacts}
    if artifact_paths is not None and set(artifact_paths) != expected_roles:
        raise ValueError("artifact path roles do not match the manifest")

    for artifact in contract.artifacts:
        path = (
            artifact.path
            if artifact_paths is None
            else Path(artifact_paths[artifact.role])
        )
        try:
            compressed = path.read_bytes()
        except OSError as error:
            raise ValueError(f"{artifact.role} artifact cannot be read") from error
        if hashlib.sha256(compressed).hexdigest() != artifact.gzip_sha256:
            raise ValueError(f"{artifact.role} gzip SHA256 does not match")
        try:
            raw = gzip.decompress(compressed)
        except OSError as error:
            raise ValueError(f"{artifact.role} gzip payload is invalid") from error
        if hashlib.sha256(raw).hexdigest() != artifact.raw_sha256:
            raise ValueError(f"{artifact.role} raw SHA256 does not match")
        try:
            records = [
                json.loads(line)
                for line in raw.splitlines()
                if line.strip()
            ]
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{artifact.role} raw payload is invalid") from error
        if len(records) != artifact.record_count:
            raise ValueError(f"{artifact.role} record count does not match")
        if any(
            not isinstance(record, dict)
            or record.get("certificate_id") != artifact.certificate_id
            for record in records
        ):
            raise ValueError(f"{artifact.role} certificate_id does not match")
    return True


def load_chapter6_c1_source_contract(
    manifest_path: Path = CHAPTER6_C1_PROVENANCE_MANIFEST,
    *,
    artifact_paths: Mapping[str, Path] | None = None,
) -> Chapter6C1SourceContract:
    try:
        raw = Path(manifest_path).read_bytes()
    except OSError as error:
        raise ValueError("Chapter 6 C1 provenance manifest cannot be read") from error
    contract = _parse_chapter6_c1_source_contract(
        raw,
        expected_manifest_sha256=CHAPTER6_C1_PROVENANCE_MANIFEST_SHA256,
    )
    verify_chapter6_c1_source_artifacts(contract, artifact_paths)
    return replace(contract, artifacts_verified=True)
