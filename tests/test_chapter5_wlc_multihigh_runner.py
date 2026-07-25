import json
from types import SimpleNamespace

import pytest

from scripts import run_chapter5_wlc_multihigh_directions_l400 as runner


def test_multihigh_runner_status_is_fail_closed_without_checkpoint(
    tmp_path,
    capsys,
):
    checkpoint = tmp_path / "missing.json"

    assert (
        runner.main(
            [
                "--status-only",
                "--checkpoint",
                str(checkpoint),
                "--high-degree",
                "12",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "completed=0/15" in output
    assert "multihigh_sector_certified=false" in output


def test_multihigh_runner_separates_checkpoints_by_high_degree():
    assert runner._checkpoint_for_high_degree(12) == runner.DEFAULT_CHECKPOINT
    assert runner._checkpoint_for_high_degree(14).name == (
        "chapter5-wlc-multihigh-p14-l400.json"
    )


def test_multihigh_runner_rejects_conflicting_direction_controls():
    with pytest.raises(ValueError, match="mutually exclusive"):
        runner.main(
            [
                "--direction-index",
                "3",
                "--max-new-directions",
                "1",
            ]
        )


def test_incomplete_multihigh_state_never_promotes_sector(capsys):
    state = SimpleNamespace(
        completed_directions=1,
        total_directions=15,
        complete=False,
        results=(None,) * 15,
    )

    runner._print_completion(state, high_degree=12)

    output = capsys.readouterr().out
    assert "completed=1/15" in output
    assert "multihigh_sector_certified=false" in output
    assert "status=multihigh_p12_direction_run_checkpointed" in output


def test_status_only_never_promotes_complete_count(tmp_path, capsys):
    checkpoint = tmp_path / "count-only.json"
    checkpoint.write_text(
        json.dumps(
            {
                "total_directions": 15,
                "results": {str(index): {} for index in range(15)},
            }
        ),
        encoding="utf-8",
    )

    assert (
        runner.main(
            [
                "--status-only",
                "--checkpoint",
                str(checkpoint),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "completed=15/15" in output
    assert "multihigh_sector_certified=false" in output
    assert "status=status_only_does_not_reconstruct_tensor" in output
