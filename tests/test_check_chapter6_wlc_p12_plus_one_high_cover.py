from __future__ import annotations

from dataclasses import replace
import json

from scripts import check_chapter6_wlc_p12_plus_one_high_cover as checker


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
        (str(index), 0, ((float(index), float(index + 1)),))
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
    checkpoint = tmp_path / "checkpoint.jsonl"
    valid = {
        "certificate_id": checker.CHAPTER6_P12_PLUS_ONE_HIGH_CERTIFICATE_ID,
        "bounds_key": "valid",
    }
    stale = {
        "certificate_id": "stale-certificate",
        "bounds_key": "stale",
    }
    checkpoint.write_text(
        json.dumps(valid) + "\n" + json.dumps(stale) + "\n",
        encoding="utf-8",
    )

    assert checker._load_checkpoint(checkpoint) == {"valid": valid}


def test_cover_rejects_broad_claim_promotion():
    row = replace(
        checker._evaluate_smoke_row(),
        full_sphere_enclosed=True,
    )

    assert checker._failed_gate(
        row,
        expected_full=False,
    ) == "claim_boundary"

