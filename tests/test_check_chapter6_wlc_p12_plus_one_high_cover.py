from __future__ import annotations

from dataclasses import replace
import json

from scripts import check_chapter6_wlc_p12_plus_one_high_cover as checker


def _task(
    leaf_id: str = "leaf-0",
    offset: float = 0.0,
) -> tuple[str, int, tuple[tuple[float, float], ...]]:
    return (
        leaf_id,
        0,
        tuple(
            (offset + axis, offset + axis + 0.5)
            for axis in range(4)
        ),
    )


def _passing_outcome(
    task: tuple[str, int, tuple[tuple[float, float], ...]],
    *,
    strategy: str = "legacy-2",
) -> dict[str, object]:
    leaf_id, depth, bounds = task
    finite = 100.0
    tail = 50.0
    complete = 111.80339887498951
    target = 2701.73608171408
    group_sizes = (10, 10) if strategy == "legacy-2" else (3, 6, 1, 1, 6, 3)
    return {
        "certificate_id": checker.CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "leaf_id": leaf_id,
        "depth": depth,
        "bounds": bounds,
        "bounds_key": checker._bounds_key(bounds),
        "precision_bits": 128,
        "finite_hull_strategy": strategy,
        "finite_hull_group_count": len(group_sizes),
        "finite_hull_group_sizes": group_sizes,
        "ok": True,
        "error": "",
        "finite_band_frobenius_upper": finite,
        "insertion_degree_tail_frobenius_upper": tail,
        "complete_frobenius_upper": complete,
        "mixed_fourth_target": target,
        "target_margin_factor": target / complete,
        "projected_spectral_gap_lower": 0.1,
        "p2468_leaf_enclosed": True,
        "every_finite_degree_enclosed": True,
        "insertion_degree_tail_enclosed": True,
        "p12_plus_one_high_sector_enclosed": True,
        "elapsed_seconds": 0.0,
    }


def test_smoke_cover_closes_only_the_p12_plus_one_high_sector(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == 478
    assert row.enclosed_leaf_count == 478
    assert row.failed_leaf_count == 0
    assert row.maximum_complete_frobenius_upper < row.mixed_fourth_target
    assert row.every_leaf_one_high_sector_enclosed
    assert row.full_p2468_ball_p12_plus_one_high_enclosed
    assert not row.nonzero_high_base_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert not row.full_sphere_enclosed
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_p12_plus_one_high_enclosed=1" in output
    assert "continuum_source_enclosed=0" in output


def test_cover_shards_are_disjoint_and_exhaustive():
    tasks = tuple(
        _task(str(index), float(index * 8))
        for index in range(10)
    )
    shards = tuple(
        checker._select_shard_tasks(
            tasks,
            shard_count=3,
            shard_index=index,
        )
        for index in range(3)
    )

    assert sum(len(shard) for shard in shards) == len(tasks)
    assert {
        task[0] for shard in shards for task in shard
    } == {task[0] for task in tasks}
    assert not (
        {task[0] for task in shards[0]}
        & {task[0] for task in shards[1]}
    )


def test_checkpoint_loader_rejects_stale_certificate(tmp_path):
    task = _task()
    checkpoint = tmp_path / "checkpoint.jsonl"
    valid = _passing_outcome(task)
    stale = {
        "certificate_id": "stale-certificate",
        "bounds_key": "stale",
    }
    checkpoint.write_text(
        json.dumps(valid) + "\n" + json.dumps(stale) + "\n",
        encoding="utf-8",
    )

    loaded = checker._load_checkpoint(checkpoint, (task,))
    assert set(loaded) == {checker._bounds_key(task[2])}
    assert checker.record_matches_task(
        loaded[checker._bounds_key(task[2])],
        task,
    )


def test_support_fallback_is_bound_to_the_single_observed_bad_leaf():
    ordinary = _task()
    fallback = _task("4.3.0.1")

    assert checker._strategy_for_task(ordinary) == "legacy-2"
    assert checker._strategy_for_task(fallback) == "support-6"


def test_record_matches_task_rejects_failed_or_wrong_strategy_rows():
    ordinary = _task()
    fallback = _task("4.3.0.1")
    ordinary_row = _passing_outcome(ordinary)
    fallback_row = _passing_outcome(fallback, strategy="support-6")

    assert checker.record_matches_task(ordinary_row, ordinary)
    assert checker.record_matches_task(fallback_row, fallback)
    assert not checker.record_matches_task(
        {**ordinary_row, "ok": False, "error": "interval failure"},
        ordinary,
    )
    assert not checker.record_matches_task(
        _passing_outcome(fallback, strategy="legacy-2"),
        fallback,
    )
    assert not checker.record_matches_task(
        _passing_outcome(ordinary, strategy="support-6"),
        ordinary,
    )


def test_record_matches_task_requires_exact_identity_and_literal_true_gates():
    task = _task()
    base = _passing_outcome(task)

    for field, value in (
        ("leaf_id", "copied-leaf"),
        ("depth", True),
        ("bounds", _task("other", 16.0)[2]),
        ("bounds_key", "copied-key"),
        ("precision_bits", 127),
        ("finite_hull_group_count", 6),
        ("finite_hull_group_sizes", (3, 6, 1, 1, 6, 3)),
    ):
        assert not checker.record_matches_task({**base, field: value}, task)

    for field in (
        "ok",
        "p2468_leaf_enclosed",
        "every_finite_degree_enclosed",
        "insertion_degree_tail_enclosed",
        "p12_plus_one_high_sector_enclosed",
    ):
        assert not checker.record_matches_task({**base, field: 1}, task)
        assert not checker.record_matches_task({**base, field: "true"}, task)


def test_checkpoint_exact_key_audit_rejects_duplicate_and_extra_rows(tmp_path):
    task = _task()
    extra_task = _task("extra", 16.0)
    checkpoint = tmp_path / "checkpoint.jsonl"
    checker._append_checkpoint(checkpoint, _passing_outcome(task))
    checker._append_checkpoint(checkpoint, _passing_outcome(task))
    checker._append_checkpoint(checkpoint, _passing_outcome(extra_task))

    assert not checker._checkpoint_has_exact_keys(
        checkpoint,
        (task,),
        reject_extra=True,
    )


def test_checkpoint_exact_key_audit_rejects_foreign_certificate_rows(tmp_path):
    task = _task()
    checkpoint = tmp_path / "checkpoint.jsonl"
    checker._append_checkpoint(checkpoint, _passing_outcome(task))
    checker._append_checkpoint(
        checkpoint,
        {
            **_passing_outcome(_task("foreign", 16.0)),
            "certificate_id": "foreign",
        },
    )

    assert not checker._checkpoint_has_exact_keys(
        checkpoint,
        (task,),
        reject_extra=True,
    )


def test_checkpoint_loader_does_not_resume_a_failed_row(tmp_path):
    task = _task()
    failed = {
        **_passing_outcome(task),
        "ok": False,
        "error": "ValueError:nonfinite interval",
    }
    checkpoint = tmp_path / "checkpoint.jsonl"
    checker._append_checkpoint(checkpoint, failed)

    assert checker._load_checkpoint(checkpoint, (task,)) == {}


def test_cover_recomputes_complete_norm_before_accepting_checkpoint():
    task = _task()
    outcome = _passing_outcome(task)

    assert checker._outcome_passes(outcome)
    assert not checker._outcome_passes(
        {**outcome, "complete_frobenius_upper": 1.0}
    )


def test_cover_rejects_nonfinite_elapsed_evidence():
    outcome = _passing_outcome(_task())

    assert not checker._outcome_passes(
        {**outcome, "elapsed_seconds": float("nan")}
    )


def test_source_tasks_require_the_pinned_authoritative_artifact(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        checker.artifact_checker,
        "_evaluate_artifact_row",
        lambda: (_ for _ in ()).throw(AssertionError("must not be read")),
    )

    assert checker._verified_source_tasks(
        str(tmp_path / "crafted.jsonl.gz")
    ) == ((), False)


def test_verified_source_tasks_reject_duplicate_source_keys(monkeypatch):
    duplicate = tuple(_task() for _ in range(478))
    monkeypatch.setattr(
        checker.artifact_checker,
        "_evaluate_artifact_row",
        lambda: object(),
    )
    monkeypatch.setattr(
        checker.artifact_checker,
        "_failed_gate",
        lambda _row: None,
    )
    monkeypatch.setattr(
        checker.source_checker,
        "_verified_source_tasks",
        lambda _path: (duplicate, True),
    )

    assert checker._verified_source_tasks(
        str(checker.artifact_checker.CHAPTER6_DEPTH5_CHECKPOINT)
    ) == ((), False)


def test_single_fallback_cli_writes_only_the_designated_leaf(
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        checker,
        "_evaluate_single_fallback_checkpoint",
        lambda **_: {
            "leaf_id": "4.3.0.1",
            "enclosed_leaf_count": 1,
            "failed_leaf_count": 0,
            "status": "closed",
        },
    )

    assert checker.main(
        [
            "--mode",
            "full",
            "--single-fallback-leaf",
            "4.3.0.1",
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "leaf_id=4.3.0.1" in output
    assert "enclosed_leaf_count=1" in output
    assert "status=closed" in output


def test_cover_rejects_broad_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_sphere_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"
