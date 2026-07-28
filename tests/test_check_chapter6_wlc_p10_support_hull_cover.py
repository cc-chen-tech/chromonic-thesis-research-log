from __future__ import annotations

from dataclasses import replace
import json
import math

from scripts import check_chapter6_wlc_p10_support_hull_cover as checker


def _passing_outcome(bounds_key: str = "leaf") -> dict[str, object]:
    finite = 10.0
    exterior = 20.0
    complete = math.nextafter(math.fsum((finite, exterior)), math.inf)
    target = 100.0
    return {
        "certificate_id": checker.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID,
        "bounds_key": bounds_key,
        "leaf_id": bounds_key,
        "ok": True,
        "error": "",
        "finite_p10_frobenius_upper": finite,
        "exterior_p10_frobenius_upper": exterior,
        "complete_p10_frobenius_upper": complete,
        "mixed_fourth_target": target,
        "target_margin_factor": target / complete,
        "projected_spectral_gap_lower": 0.1,
        "p2468_leaf_enclosed": True,
        "support_hulls_enclosed": True,
        "matched_exterior_enclosed": True,
        "p10_support_hull_primitive_enclosed": True,
        "elapsed_seconds": 0.0,
    }


def test_smoke_cover_closes_only_p10_support_hull_ball(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == row.enclosed_leaf_count == 478
    assert row.full_p2468_ball_p10_support_hull_enclosed
    assert not row.complete_p10_plus_c1_enclosed
    assert not row.nonzero_p10_base_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert not row.full_sphere_enclosed
    assert not hasattr(row, "p12_plus_companion_frobenius_upper")

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_p10_support_hull_enclosed=1" in output
    assert "complete_p10_plus_c1_enclosed=0" in output
    assert "p12" not in output.lower()


def test_checkpoint_loader_rejects_foreign_certificate_rows(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    valid = _passing_outcome("valid")
    foreign = {**_passing_outcome("foreign"), "certificate_id": "foreign"}
    checkpoint.write_text(
        json.dumps(valid) + "\n" + json.dumps(foreign) + "\n",
        encoding="utf-8",
    )

    assert checker._load_checkpoint(checkpoint) == {"valid": valid}


def test_exact_checkpoint_key_check_rejects_duplicate_source_rows(tmp_path):
    task = ("leaf", 5, ((0.0, 1.0),))
    key = checker._bounds_key(task[2])
    checkpoint = tmp_path / "checkpoint.jsonl"
    checker._append_checkpoint(checkpoint, _passing_outcome(key))
    checker._append_checkpoint(checkpoint, _passing_outcome(key))

    assert not checker._checkpoint_has_exact_keys(
        checkpoint,
        (task,),
        reject_extra=True,
    )


def test_cover_recomputes_complete_p10_before_accepting_checkpoint():
    outcome = _passing_outcome()
    assert checker._outcome_passes(outcome)

    tampered = {**outcome, "complete_p10_frobenius_upper": 29.0}
    assert not checker._outcome_passes(tampered)


def test_shard_selection_is_disjoint_and_exhaustive():
    tasks = tuple(
        (str(index), 0, ((float(index), float(index + 1)),))
        for index in range(478)
    )
    shards = tuple(
        checker._select_shard_tasks(
            tasks,
            shard_count=7,
            shard_index=index,
        )
        for index in range(7)
    )

    flattened = tuple(task for shard in shards for task in shard)
    assert len(flattened) == len(tasks)
    assert len({task[0] for task in flattened}) == len(tasks)


def test_shard_only_cli_reports_closed_checkpoint(monkeypatch, capsys):
    monkeypatch.setattr(
        checker,
        "_evaluate_shard_checkpoint",
        lambda **_: {
            "certificate_id": (
                checker.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID
            ),
            "shard_count": 8,
            "shard_index": 3,
            "shard_leaf_count": 60,
            "enclosed_leaf_count": 60,
            "failed_leaf_count": 0,
            "failed_leaf_reasons": (),
            "status": "closed",
        },
    )

    assert checker.main(
        [
            "--mode",
            "full",
            "--shard-only",
            "--shard-count",
            "8",
            "--shard-index",
            "3",
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "shard_leaf_count=60" in output
    assert "failed_leaf_count=0" in output


def test_resume_uses_existing_checkpoint_record(monkeypatch, tmp_path):
    task = ("leaf", 5, ((0.0, 1.0),))
    outcome = _passing_outcome(checker._bounds_key(task[2]))
    checkpoint = tmp_path / "checkpoint.jsonl"
    checker._append_checkpoint(checkpoint, outcome)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("resumed leaf must not be re-evaluated")

    monkeypatch.setattr(checker, "_evaluate_worker_task", fail_if_called)
    outcomes = checker._populate_checkpoint_tasks(
        (task,),
        checkpoint=checkpoint,
        outcomes=checker._load_checkpoint(checkpoint),
        worker_count=1,
    )

    assert outcomes == {checker._bounds_key(task[2]): outcome}


def test_full_aggregate_rejects_incomplete_coverage(monkeypatch, tmp_path):
    tasks = tuple(
        (str(index), 5, ((float(index), float(index + 1)),))
        for index in range(478)
    )
    partial = {
        checker._bounds_key(bounds): _passing_outcome(
            checker._bounds_key(bounds)
        )
        for _, _, bounds in tasks[:-1]
    }
    monkeypatch.setattr(
        checker,
        "_verified_source_tasks",
        lambda _path: (tasks, True),
    )
    monkeypatch.setattr(checker, "_load_checkpoint", lambda _path: partial)
    monkeypatch.setattr(
        checker,
        "_populate_checkpoint_tasks",
        lambda _tasks, **kwargs: kwargs["outcomes"],
    )

    row = checker._evaluate_full_row(
        worker_count=1,
        checkpoint_path=str(tmp_path / "checkpoint.jsonl"),
    )

    assert row.source_leaf_count == 478
    assert row.enclosed_leaf_count == 477
    assert row.failed_leaf_count == 1
    assert not row.full_p2468_ball_p10_support_hull_enclosed
    assert checker._failed_gate(row, expected_full=True) == "cover"


def test_cover_rejects_every_broadened_claim_promotion():
    base = checker._evaluate_smoke_row()

    for field in (
        "complete_p10_plus_c1_enclosed",
        "nonzero_p10_base_enclosed",
        "continuum_source_enclosed",
        "continuum_coercivity",
        "full_sphere_enclosed",
    ):
        row = replace(base, **{field: True})
        assert checker._failed_gate(row, expected_full=False) == "claim_boundary"
