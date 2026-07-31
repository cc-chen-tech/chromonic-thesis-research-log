#!/usr/bin/env python3
"""Validate the immutable Chapter 5 l_p=10 continuum-root evidence bundle."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIRECTORY = (
    REPOSITORY_ROOT / "data" / "processed" / "chapter5-continuum-root-lp10"
)
MANIFEST_FILENAME = "manifest.json"
REQUIRED_ARTIFACT_FILENAMES = {
    "source_l400": "chapter5-wlc-source-l400.npz",
    "quartic_l400": "chapter5-wlc-quartic-l400-v3.json",
    "quartic_l400_exact_infinite": (
        "chapter5-wlc-quartic-l400-exact-infinite.json"
    ),
    "low_hessian_l400": "chapter5-wlc-low-hessian-l400.json",
    "low_hessian_density_tube_l400": (
        "chapter5-wlc-low-hessian-density-tube-l400.json"
    ),
    "low_ball_atlas": "l400-low-ball-atlas.jsonl",
    "multihigh_p14_l400_exact_infinite": (
        "chapter5-wlc-multihigh-p14-l400-exact-infinite.json"
    ),
    "multihigh_p16_l400_exact_infinite": (
        "chapter5-wlc-multihigh-p16-l400-exact-infinite.json"
    ),
    "distinct_p14_p16_l400_exact_infinite": (
        "chapter5-wlc-distinct-p14-p16-l400-exact-infinite.json"
    ),
    "distinct_high_gaunts_l400": "chapter5-wlc-distinct-high-gaunts-l400.npz",
    "one_high_p14_l400": "chapter5-wlc-one-high-p14-l400.json",
    "one_high_p16_l400": "chapter5-wlc-one-high-p16-l400.json",
}
RUNTIME_BOUND_CHECKPOINT_ROLES = frozenset(
    {
        "quartic_l400",
        "quartic_l400_exact_infinite",
        "low_hessian_l400",
        "low_hessian_density_tube_l400",
        "multihigh_p14_l400_exact_infinite",
        "multihigh_p16_l400_exact_infinite",
        "distinct_p14_p16_l400_exact_infinite",
        "one_high_p14_l400",
        "one_high_p16_l400",
    }
)
FAIL_CLOSED_CLAIM_BOUNDARIES = frozenset(
    {
        "persistence_interval_certified",
        "continuum_branch_tube_certified",
        "global_uniqueness_certified",
        "continuum_coercivity",
    }
)


@dataclass(frozen=True)
class Chapter5ContinuumCheckpointBundle:
    """Hash-validated paths and provenance for one immutable evidence bundle."""

    bundle_id: str
    directory: Path
    runtime_versions: dict[str, str]
    artifact_paths: dict[str, Path]
    claim_boundaries: dict[str, bool]
    manifest: dict[str, Any]

    def path(self, role: str) -> Path:
        try:
            return self.artifact_paths[role]
        except KeyError as error:
            raise KeyError(f"unknown Chapter 5 bundle artifact role: {role}") from error


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _validated_runtime(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("generation runtime must be a JSON object")
    runtime = dict(value)
    if set(runtime) != {"python", "numpy", "python_flint"} or any(
        not isinstance(item, str) or not item for item in runtime.values()
    ):
        raise ValueError(
            "generation runtime must name Python, NumPy, and python-flint"
        )
    return runtime


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _validate_atlas(path: Path, expected_records: Any) -> None:
    keys: set[str] = set()
    count = 0
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise ValueError(
                        f"low-ball atlas contains blank line {line_number}"
                    )
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"low-ball atlas line {line_number} is invalid JSON"
                    ) from error
                if not isinstance(record, dict):
                    raise ValueError("low-ball atlas records must be JSON objects")
                if record.get("certificate_id") != (
                    "chapter5-low-ball-l400-signed-projection-v1"
                ):
                    raise ValueError("low-ball atlas certificate id does not match")
                key = record.get("bounds_key")
                if not isinstance(key, str) or not key:
                    raise ValueError("low-ball atlas record has no bounds key")
                if key in keys:
                    raise ValueError("low-ball atlas contains a duplicate bounds key")
                keys.add(key)
                count += 1
    except (OSError, UnicodeError) as error:
        raise ValueError(f"low-ball atlas cannot be read: {path}") from error
    if count <= 0:
        raise ValueError("low-ball atlas is empty")
    if expected_records is not None and (
        not isinstance(expected_records, int)
        or isinstance(expected_records, bool)
        or expected_records <= 0
        or count != expected_records
    ):
        raise ValueError("low-ball atlas record count does not match manifest")


def load_chapter5_continuum_checkpoint_bundle(
    directory: Path = BUNDLE_DIRECTORY,
) -> Chapter5ContinuumCheckpointBundle:
    """Load one complete immutable bundle, rejecting any ambiguous evidence."""

    root = Path(directory)
    manifest = _load_json_object(
        root / MANIFEST_FILENAME,
        label="Chapter 5 checkpoint manifest",
    )
    if manifest.get("schema_version") != 1:
        raise ValueError("Chapter 5 checkpoint manifest schema does not match")
    bundle_id = manifest.get("bundle_id")
    if not isinstance(bundle_id, str) or not bundle_id:
        raise ValueError("Chapter 5 checkpoint bundle id is missing")
    runtime = _validated_runtime(manifest.get("generation_runtime"))
    raw_boundaries = manifest.get("claim_boundaries")
    if not isinstance(raw_boundaries, dict):
        raise ValueError("Chapter 5 checkpoint claim boundaries are missing")
    boundaries = dict(raw_boundaries)
    if set(boundaries) != FAIL_CLOSED_CLAIM_BOUNDARIES or any(
        value is not False for value in boundaries.values()
    ):
        raise ValueError("Chapter 5 checkpoint claim boundary was promoted")

    raw_artifacts = manifest.get("artifacts")
    if not isinstance(raw_artifacts, list):
        raise ValueError("Chapter 5 checkpoint artifacts must be a list")
    by_role: dict[str, dict[str, Any]] = {}
    filenames: set[str] = set()
    for raw in raw_artifacts:
        if not isinstance(raw, dict):
            raise ValueError("Chapter 5 checkpoint artifact must be an object")
        role = raw.get("role")
        filename = raw.get("filename")
        if not isinstance(role, str) or not role:
            raise ValueError("Chapter 5 checkpoint artifact role is missing")
        if role in by_role:
            raise ValueError(f"duplicate artifact role: {role}")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"artifact filename is missing for role {role}")
        if Path(filename).name != filename:
            raise ValueError("artifact filename must not escape the bundle")
        if filename in filenames:
            raise ValueError(f"duplicate artifact filename: {filename}")
        by_role[role] = raw
        filenames.add(filename)
    if set(by_role) != set(REQUIRED_ARTIFACT_FILENAMES):
        raise ValueError("Chapter 5 checkpoint artifact roles do not match")

    paths: dict[str, Path] = {}
    for role, expected_filename in REQUIRED_ARTIFACT_FILENAMES.items():
        artifact = by_role[role]
        if artifact.get("filename") != expected_filename:
            raise ValueError(f"artifact filename does not match role {role}")
        path = root / expected_filename
        if not path.is_file():
            raise FileNotFoundError(path)
        expected_size = artifact.get("size_bytes")
        if (
            not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or expected_size <= 0
            or path.stat().st_size != expected_size
        ):
            raise ValueError(f"artifact size does not match manifest for {role}")
        expected_hash = artifact.get("sha256")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or _sha256(path) != expected_hash
        ):
            raise ValueError(f"artifact sha256 does not match manifest for {role}")
        producer_commit = artifact.get("producer_commit")
        if (
            not isinstance(producer_commit, str)
            or len(producer_commit) != 40
            or any(character not in "0123456789abcdef" for character in producer_commit)
        ):
            raise ValueError(f"artifact producer commit is invalid for {role}")
        if role in RUNTIME_BOUND_CHECKPOINT_ROLES:
            payload = _load_json_object(path, label=f"checkpoint {role}")
            if payload.get("runtime_versions") != runtime:
                raise ValueError(
                    f"checkpoint {role} does not match generation runtime"
                )
            declared_signature = artifact.get("source_signature")
            if declared_signature is not None and (
                not isinstance(declared_signature, str)
                or payload.get("source_signature") != declared_signature
            ):
                raise ValueError(
                    f"checkpoint {role} source signature does not match manifest"
                )
        elif role == "low_ball_atlas":
            _validate_atlas(path, artifact.get("record_count"))
        paths[role] = path

    return Chapter5ContinuumCheckpointBundle(
        bundle_id=bundle_id,
        directory=root,
        runtime_versions=runtime,
        artifact_paths=paths,
        claim_boundaries=boundaries,
        manifest=manifest,
    )
