import hashlib
import json
from pathlib import Path

import pytest

from scripts.chapter5_continuum_checkpoint_bundle import (
    BUNDLE_DIRECTORY,
    REQUIRED_ARTIFACT_FILENAMES,
    load_chapter5_continuum_checkpoint_bundle,
)


RUNTIME = {
    "python": "3.9.6",
    "numpy": "2.0.2",
    "python_flint": "0.6.0",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_test_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    artifacts = []
    for role, filename in REQUIRED_ARTIFACT_FILENAMES.items():
        path = bundle / filename
        if role == "source_l400":
            path.write_bytes(b"synthetic-npz")
        elif role == "low_ball_atlas":
            path.write_text(
                json.dumps(
                    {
                        "certificate_id": (
                            "chapter5-low-ball-l400-signed-projection-v1"
                        ),
                        "bounds_key": "synthetic",
                        "closed": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        else:
            path.write_text(
                json.dumps(
                    {
                        "runtime_versions": RUNTIME,
                        "source_signature": f"signature-{role}",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        artifacts.append(
            {
                "role": role,
                "filename": filename,
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
                "producer_commit": "0" * 40,
            }
        )
    manifest = {
        "schema_version": 1,
        "bundle_id": "chapter5-continuum-root-lp10-v1",
        "generation_runtime": RUNTIME,
        "artifacts": artifacts,
        "claim_boundaries": {
            "persistence_interval_certified": False,
            "continuum_branch_tube_certified": False,
            "global_uniqueness_certified": False,
            "continuum_coercivity": False,
        },
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return bundle


def test_production_bundle_is_hash_bound_and_fail_closed():
    bundle = load_chapter5_continuum_checkpoint_bundle(BUNDLE_DIRECTORY)

    assert bundle.bundle_id == "chapter5-continuum-root-lp10-v1"
    assert bundle.runtime_versions == RUNTIME
    assert set(bundle.artifact_paths) == set(REQUIRED_ARTIFACT_FILENAMES)
    assert {
        "multihigh_p14_l400_exact_infinite",
        "multihigh_p16_l400_exact_infinite",
        "distinct_p14_p16_l400_exact_infinite",
    } <= set(bundle.artifact_paths)
    assert not bundle.claim_boundaries["persistence_interval_certified"]
    assert not bundle.claim_boundaries["continuum_branch_tube_certified"]
    assert not bundle.claim_boundaries["global_uniqueness_certified"]
    assert not bundle.claim_boundaries["continuum_coercivity"]


def test_bundle_rejects_tampered_artifact(tmp_path):
    bundle = _write_test_bundle(tmp_path)
    (bundle / REQUIRED_ARTIFACT_FILENAMES["source_l400"]).write_bytes(
        b"tampered"
    )

    with pytest.raises(ValueError, match="size|sha256"):
        load_chapter5_continuum_checkpoint_bundle(bundle)


def test_bundle_rejects_mixed_checkpoint_runtime(tmp_path):
    bundle = _write_test_bundle(tmp_path)
    checkpoint = bundle / REQUIRED_ARTIFACT_FILENAMES["quartic_l400"]
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload["runtime_versions"] = {**RUNTIME, "numpy": "2.5.1"}
    checkpoint.write_text(
        json.dumps(payload, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for artifact in manifest["artifacts"]:
        if artifact["role"] == "quartic_l400":
            artifact["sha256"] = _sha256(checkpoint)
            artifact["size_bytes"] = checkpoint.stat().st_size
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="generation runtime"):
        load_chapter5_continuum_checkpoint_bundle(bundle)


def test_bundle_rejects_duplicate_artifact_role(tmp_path):
    bundle = _write_test_bundle(tmp_path)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"].append(dict(manifest["artifacts"][0]))
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate artifact role"):
        load_chapter5_continuum_checkpoint_bundle(bundle)


def test_bundle_rejects_promoted_claim_boundary(tmp_path):
    bundle = _write_test_bundle(tmp_path)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["claim_boundaries"]["continuum_branch_tube_certified"] = True
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="claim boundary"):
        load_chapter5_continuum_checkpoint_bundle(bundle)
