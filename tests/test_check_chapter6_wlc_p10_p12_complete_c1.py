from __future__ import annotations

import gzip
import json
import math
from dataclasses import replace

import pytest

from scripts import check_chapter6_wlc_p10_p12_complete_c1 as checker
from scripts import check_chapter6_wlc_p10_support_hull_cover as p10
from scripts import check_chapter6_wlc_p12_plus_one_high_cover as p12


def _task(
    leaf_id: str = "leaf",
    offset: float = 0.0,
) -> tuple[str, int, tuple[tuple[float, float], ...]]:
    return (
        leaf_id,
        5,
        tuple(
            (offset + float(axis), offset + float(axis) + 0.5)
            for axis in range(4)
        ),
    )


def _p10_record(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, object]:
    leaf_id, depth, bounds = task
    finite = 10.0
    exterior = 20.0
    complete = math.nextafter(math.fsum((finite, exterior)), math.inf)
    target = 100.0
    return {
        "certificate_id": p10.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID,
        "leaf_id": leaf_id,
        "depth": depth,
        "bounds": bounds,
        "bounds_key": p10._bounds_key(bounds),
        "precision_bits": 128,
        "support_group_count": 6,
        "support_group_sizes": (3, 6, 1, 1, 6, 3),
        "ok": True,
        "error": "",
        "finite_p10_frobenius_upper": finite,
        "exterior_p10_frobenius_upper": exterior,
        "complete_p10_frobenius_upper": complete,
        "mixed_fourth_target": target,
        "target_margin_factor": target / complete,
        "projected_spectral_gap_lower": 0.2,
        "p2468_leaf_enclosed": True,
        "support_hulls_enclosed": True,
        "matched_exterior_enclosed": True,
        "p10_support_hull_primitive_enclosed": True,
        "elapsed_seconds": 1.0,
    }


def _p12_record(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
) -> dict[str, object]:
    leaf_id, depth, bounds = task
    finite = 6.0
    tail = 8.0
    complete = p12._outward_l2(finite, tail)
    target = 100.0
    return {
        "certificate_id": p12.CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "leaf_id": leaf_id,
        "depth": depth,
        "bounds": bounds,
        "bounds_key": p12._bounds_key(bounds),
        "precision_bits": 128,
        "finite_hull_strategy": "legacy-2",
        "finite_hull_group_count": 2,
        "finite_hull_group_sizes": (10, 10),
        "ok": True,
        "error": "",
        "finite_band_frobenius_upper": finite,
        "insertion_degree_tail_frobenius_upper": tail,
        "complete_frobenius_upper": complete,
        "mixed_fourth_target": target,
        "target_margin_factor": target / complete,
        "projected_spectral_gap_lower": 0.18,
        "p2468_leaf_enclosed": True,
        "every_finite_degree_enclosed": True,
        "insertion_degree_tail_enclosed": True,
        "p12_plus_one_high_sector_enclosed": True,
        "elapsed_seconds": 1.0,
    }


def test_exact_source_key_combination_keeps_single_source_c1_open():
    task = _task()

    row = checker._combine_records(
        (task,),
        p10_records=(_p10_record(task),),
        p12_records=(_p12_record(task),),
        authoritative=True,
    )

    assert row.source_leaf_count == row.enclosed_leaf_count == 1
    assert row.provenance_manifest_verified
    assert row.source_state_fingerprint == (
        checker.chapter6_wlc_c1_source_state_fingerprint()
    )
    assert row.coordinate_normalization == "interaction-energy-whitened-v1"
    assert row.source_energy_radius > 0.0
    assert row.p10_p12_source_maximum_degree == 120
    assert not row.p10_p12_source_state_recorded
    assert not row.single_source_operator_certified
    assert row.failed_leaf_count == 0
    assert row.maximum_complete_c1_upper == checker._outward_l2(
        _p10_record(task)["complete_p10_frobenius_upper"],
        _p12_record(task)["complete_frobenius_upper"],
    )
    assert row.every_zero_high_base_c1_leaf_enclosed
    assert not row.full_p2468_ball_zero_high_base_c1_enclosed
    assert not row.nonzero_p10_base_enclosed
    assert not row.nonzero_p12_plus_base_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert not row.full_sphere_enclosed


def test_combination_requires_one_exact_record_from_each_artifact():
    task = _task()
    extra = _task("extra", 8.0)
    p10_record = _p10_record(task)
    p12_record = _p12_record(task)

    with pytest.raises(ValueError, match="duplicate"):
        checker._combine_records(
            (task,),
            p10_records=(p10_record, p10_record),
            p12_records=(p12_record,),
            authoritative=True,
        )
    with pytest.raises(ValueError, match="missing"):
        checker._combine_records(
            (task,),
            p10_records=(),
            p12_records=(p12_record,),
            authoritative=True,
        )
    with pytest.raises(ValueError, match="extra"):
        checker._combine_records(
            (task,),
            p10_records=(p10_record, _p10_record(extra)),
            p12_records=(p12_record,),
            authoritative=True,
        )
    with pytest.raises(ValueError, match="invalid"):
        checker._combine_records(
            (task,),
            p10_records=({**p10_record, "precision_bits": 127},),
            p12_records=(p12_record,),
            authoritative=True,
        )


def test_full_evaluation_replays_both_artifacts_without_recomputation(
    monkeypatch,
    tmp_path,
):
    task = _task()
    p10_artifact = tmp_path / "p10.jsonl.gz"
    p12_artifact = tmp_path / "p12.jsonl.gz"
    for path, record in (
        (p10_artifact, _p10_record(task)),
        (p12_artifact, _p12_record(task)),
    ):
        path.write_bytes(
            gzip.compress(
                (json.dumps(record) + "\n").encode(),
                mtime=0,
            )
        )
    monkeypatch.setattr(
        checker.p10_checker,
        "_verified_source_tasks",
        lambda _path: ((task,), True),
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_P10_SUPPORT_HULL_RAW_SHA256",
        checker.hashlib.sha256(gzip.decompress(p10_artifact.read_bytes())).hexdigest(),
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_P10_SUPPORT_HULL_GZIP_SHA256",
        checker.hashlib.sha256(p10_artifact.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_P12_PLUS_ONE_HIGH_RAW_SHA256",
        checker.hashlib.sha256(gzip.decompress(p12_artifact.read_bytes())).hexdigest(),
    )
    monkeypatch.setattr(
        checker,
        "CHAPTER6_P12_PLUS_ONE_HIGH_GZIP_SHA256",
        checker.hashlib.sha256(p12_artifact.read_bytes()).hexdigest(),
    )

    row = checker._evaluate_full_row(
        p10_artifact_path=str(p10_artifact),
        p12_artifact_path=str(p12_artifact),
    )

    assert not row.authoritative_source_evaluated
    assert row.source_keys_exactly_once
    assert row.enclosed_leaf_count == 1
    assert row.provenance_manifest_verified


def test_full_audit_preserves_478_diagnostic_but_rejects_c1_promotion():
    tasks = tuple(
        _task(f"leaf-{index}", float(index * 8))
        for index in range(478)
    )
    row = checker._combine_records(
        tasks,
        p10_records=tuple(_p10_record(task) for task in tasks),
        p12_records=tuple(_p12_record(task) for task in tasks),
        authoritative=True,
    )

    assert checker._failed_gate(row) is None
    assert row.mixed_source_diagnostic
    assert not row.single_source_operator_certified
    assert not row.full_p2468_ball_zero_high_base_c1_enclosed
    for field in (
        "nonzero_p10_base_enclosed",
        "nonzero_p12_plus_base_enclosed",
        "continuum_source_enclosed",
        "continuum_coercivity",
        "full_sphere_enclosed",
    ):
        assert checker._failed_gate(replace(row, **{field: True})) == (
            "claim_boundary"
        )


def test_cli_labels_the_narrow_claim_and_open_boundaries(capsys):
    tasks = tuple(
        _task(f"leaf-{index}", float(index * 8))
        for index in range(478)
    )
    row = checker._combine_records(
        tasks,
        p10_records=tuple(_p10_record(task) for task in tasks),
        p12_records=tuple(_p12_record(task) for task in tasks),
        authoritative=True,
    )

    assert checker.main([], evaluator=lambda: row) == 0
    output = capsys.readouterr().out
    assert "source_leaf_count=478" in output
    assert "p10_p12_source_maximum_degree=120" in output
    assert "p10_p12_source_state_recorded=0" in output
    assert "single_source_operator_certified=0" in output
    assert "mixed_source_diagnostic=1" in output
    assert "full_p2468_ball_zero_high_base_c1_enclosed=0" in output
    assert "nonzero_p10_base_enclosed=0" in output
    assert "nonzero_p12_plus_base_enclosed=0" in output
    assert "continuum_source_enclosed=0" in output
    assert "continuum_coercivity=0" in output
    assert "full_sphere_enclosed=0" in output
    assert "single-source C1 remains open" in output
