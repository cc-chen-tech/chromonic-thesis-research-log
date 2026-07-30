from dataclasses import replace

from scripts import check_chapter6_wlc_p10_leafwise_cover as checker


def test_p10_leafwise_smoke_closes_one_high_ball_only(capsys):
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(row, expected_full=False) is None
    assert row.source_leaf_count == row.enclosed_leaf_count == 478
    assert row.failed_leaf_count == 0
    assert row.maximum_combined_p10_frobenius_upper < row.mixed_fourth_target
    assert row.full_p2468_ball_p10_one_high_enclosed
    assert not row.nonzero_p10_coordinate_ball_enclosed
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "full_p2468_ball_p10_one_high_enclosed=1" in output
    assert "nonzero_p10_coordinate_ball_enclosed=0" in output


def test_p10_leafwise_cover_rejects_nonzero_p10_ball_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        nonzero_p10_coordinate_ball_enclosed=True,
    )

    assert checker._failed_gate(row, expected_full=False) == "claim_boundary"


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
    assert {task[0] for task in flattened} == {task[0] for task in tasks}


def test_shard_only_cli_reports_closed_checkpoint(monkeypatch, capsys):
    monkeypatch.setattr(
        checker,
        "_evaluate_shard_checkpoint",
        lambda **_: {
            "certificate_id": (
                checker.CHAPTER6_P10_LEAFWISE_COVER_CERTIFICATE_ID
            ),
            "shard_count": 8,
            "shard_index": 3,
            "shard_leaf_count": 60,
            "enclosed_leaf_count": 60,
            "failed_leaf_count": 0,
            "failed_leaf_reasons": (),
            "elapsed_seconds": 1.25,
            "status": "closed",
        },
    )

    result = checker.main(
        [
            "--mode",
            "full",
            "--shard-only",
            "--shard-count",
            "8",
            "--shard-index",
            "3",
        ]
    )

    assert result == 0
    output = capsys.readouterr().out
    assert "shard_leaf_count=60" in output
    assert "failed_leaf_count=0" in output
    assert "check=passed: P10 leafwise checkpoint shard enclosed" in output
