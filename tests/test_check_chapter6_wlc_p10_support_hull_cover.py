from __future__ import annotations

from dataclasses import replace
import json
import math

from scripts import check_chapter6_wlc_p10_support_hull_cover as checker


def _task(index: int = 0) -> tuple[str, int, tuple[tuple[float, float], ...]]:
    start = float(index * 8)
    return (
        f"leaf-{index}",
        5,
        tuple((start + axis, start + axis + 0.5) for axis in range(4)),
    )


def _tasks(
    count: int,
) -> tuple[tuple[str, int, tuple[tuple[float, float], ...]], ...]:
    return tuple(_task(index) for index in range(count))


def _passing_outcome(
    task: tuple[str, int, tuple[tuple[float, float], ...]] | None = None,
) -> dict[str, object]:
    source_task = _task() if task is None else task
    leaf_id, depth, bounds = source_task
    finite = 10.0
    exterior = 20.0
    complete = math.nextafter(math.fsum((finite, exterior)), math.inf)
    target = 100.0
    return {
        "certificate_id": checker.CHAPTER6_P10_SUPPORT_HULL_COVER_CERTIFICATE_ID,
        "leaf_id": leaf_id,
        "depth": depth,
        "bounds": bounds,
        "bounds_key": checker._bounds_key(bounds),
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


def test_source_tasks_require_authoritative_artifact_path(monkeypatch, tmp_path):
    monkeypatch.setattr(
        checker.artifact_checker,
        "_evaluate_artifact_row",
        lambda: (_ for _ in ()).throw(AssertionError("must not be read")),
    )

    assert checker._verified_source_tasks(str(tmp_path / "crafted.jsonl.gz")) == (
        (),
        False,
    )


def test_source_tasks_reject_duplicate_or_wrong_cardinality_bounds_keys():
    duplicate = tuple(_task() for _ in range(478))
    short = _tasks(477)

    assert not checker._source_tasks_are_exact(duplicate)
    assert not checker._source_tasks_are_exact(short)


def test_verified_source_tasks_reject_duplicate_tasks_after_artifact_check(
    monkeypatch,
):
    duplicate = tuple(_task() for _ in range(478))
    monkeypatch.setattr(
        checker.artifact_checker,
        "_evaluate_artifact_row",
        lambda: object(),
    )
    monkeypatch.setattr(checker.artifact_checker, "_failed_gate", lambda _row: None)
    monkeypatch.setattr(
        checker.source_checker,
        "_verified_source_tasks",
        lambda _path: (duplicate, True),
    )

    assert checker._verified_source_tasks(
        str(checker.artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT)
    ) == ((), False)


def test_checkpoint_loader_rejects_foreign_certificate_rows(tmp_path):
    task = _task()
    checkpoint = tmp_path / "checkpoint.jsonl"
    valid = _passing_outcome(task)
    foreign = {**_passing_outcome(_task(1)), "certificate_id": "foreign"}
    checkpoint.write_text(
        json.dumps(valid) + "\n" + json.dumps(foreign) + "\n",
        encoding="utf-8",
    )

    loaded = checker._load_checkpoint(checkpoint, (task,))
    assert set(loaded) == {checker._bounds_key(task[2])}
    assert checker.record_matches_task(loaded[checker._bounds_key(task[2])], task)


def test_record_matches_task_rejects_identity_and_metadata_mismatches():
    task = _task()
    base = _passing_outcome(task)

    assert checker.record_matches_task(base, task)
    for field, value in (
        ("leaf_id", "copied-leaf"),
        ("depth", True),
        ("bounds", _task(1)[2]),
        ("bounds_key", "copied-key"),
        ("precision_bits", 127),
        ("support_group_count", 5),
        ("support_group_sizes", (10, 10)),
    ):
        assert not checker.record_matches_task({**base, field: value}, task)


def test_record_matches_task_requires_literal_true_boolean_gates():
    task = _task()
    base = _passing_outcome(task)

    for field in (
        "ok",
        "p2468_leaf_enclosed",
        "support_hulls_enclosed",
        "matched_exterior_enclosed",
        "p10_support_hull_primitive_enclosed",
    ):
        assert not checker.record_matches_task({**base, field: "false"}, task)
        assert not checker.record_matches_task({**base, field: 1}, task)


def test_exact_checkpoint_key_check_rejects_duplicate_source_rows(tmp_path):
    task = _task()
    checkpoint = tmp_path / "checkpoint.jsonl"
    checker._append_checkpoint(checkpoint, _passing_outcome(task))
    checker._append_checkpoint(checkpoint, _passing_outcome(task))

    assert not checker._checkpoint_has_exact_keys(
        checkpoint,
        (task,),
        reject_extra=True,
    )


def test_cover_recomputes_complete_p10_before_accepting_checkpoint():
    task = _task()
    outcome = _passing_outcome(task)
    assert checker._outcome_passes(outcome)

    tampered = {**outcome, "complete_p10_frobenius_upper": 29.0}
    assert not checker._outcome_passes(tampered)


def test_shard_selection_is_disjoint_and_exhaustive():
    tasks = _tasks(478)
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


def test_resume_uses_only_a_valid_exact_checkpoint_record(monkeypatch, tmp_path):
    task = _task()
    outcome = _passing_outcome(task)
    checkpoint = tmp_path / "checkpoint.jsonl"
    checker._append_checkpoint(checkpoint, outcome)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("valid resumed leaf must not be re-evaluated")

    monkeypatch.setattr(checker, "_evaluate_worker_task", fail_if_called)
    outcomes = checker._populate_checkpoint_tasks(
        (task,),
        checkpoint=checkpoint,
        outcomes=checker._load_checkpoint(checkpoint, (task,)),
        worker_count=1,
    )

    assert set(outcomes) == {checker._bounds_key(task[2])}
    assert checker.record_matches_task(outcomes[checker._bounds_key(task[2])], task)


def test_mismatched_checkpoint_record_is_not_retained_or_skipped(tmp_path):
    task = _task()
    checkpoint = tmp_path / "checkpoint.jsonl"
    mismatched = {**_passing_outcome(task), "leaf_id": "copied-leaf"}
    checker._append_checkpoint(checkpoint, mismatched)

    assert checker._load_checkpoint(checkpoint, (task,)) == {}
    assert not checker._checkpoint_has_exact_keys(
        checkpoint,
        (task,),
        reject_extra=True,
    )


def test_full_aggregate_rejects_incomplete_coverage(monkeypatch, tmp_path):
    tasks = _tasks(478)
    partial = {
        checker._bounds_key(task[2]): _passing_outcome(task)
        for task in tasks[:-1]
    }
    monkeypatch.setattr(
        checker,
        "_verified_source_tasks",
        lambda _path: (tasks, True),
    )
    monkeypatch.setattr(
        checker,
        "_load_checkpoint",
        lambda _path, _tasks: partial,
    )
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


def test_full_aggregate_rejects_same_certificate_identity_mismatch(
    monkeypatch,
    tmp_path,
):
    tasks = _tasks(478)
    outcomes = {
        checker._bounds_key(task[2]): _passing_outcome(task)
        for task in tasks
    }
    outcomes[checker._bounds_key(tasks[17][2])] = {
        **outcomes[checker._bounds_key(tasks[17][2])],
        "depth": 4,
    }
    monkeypatch.setattr(
        checker,
        "_verified_source_tasks",
        lambda _path: (tasks, True),
    )
    monkeypatch.setattr(
        checker,
        "_load_checkpoint",
        lambda _path, _tasks: outcomes,
    )
    monkeypatch.setattr(
        checker,
        "_checkpoint_has_exact_keys",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        checker,
        "_populate_checkpoint_tasks",
        lambda _tasks, **kwargs: kwargs["outcomes"],
    )

    row = checker._evaluate_full_row(
        worker_count=1,
        checkpoint_path=str(tmp_path / "checkpoint.jsonl"),
    )

    assert row.enclosed_leaf_count == 477
    assert row.failed_leaf_count == 1
    assert not row.full_p2468_ball_p10_support_hull_enclosed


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
