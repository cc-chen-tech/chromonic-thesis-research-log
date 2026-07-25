import json
from types import SimpleNamespace

from scripts import run_chapter5_wlc_low_hessian_directions_l400 as runner


def test_low_hessian_runner_status_is_fail_closed_without_checkpoint(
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
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "completed=0/10" in output
    assert "center_low_block_certified=false" in output


def test_low_hessian_status_count_never_promotes_without_reconstruction(
    tmp_path,
    capsys,
):
    checkpoint = tmp_path / "count-only.json"
    checkpoint.write_text(
        json.dumps(
            {
                "total_directions": 10,
                "results": {str(index): {} for index in range(10)},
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
    assert "completed=10/10" in output
    assert "center_low_block_certified=false" in output


def test_incomplete_low_hessian_state_never_promotes(capsys):
    state = SimpleNamespace(
        completed_directions=3,
        total_directions=10,
        complete=False,
        results=(None,) * 10,
    )

    runner._print_completion(state)

    output = capsys.readouterr().out
    assert "completed=3/10" in output
    assert "center_low_block_certified=false" in output
    assert "status=low_hessian_direction_run_checkpointed" in output
