import json
from types import SimpleNamespace

import pytest

from scripts import run_chapter5_wlc_one_high_p10_directions_l400 as runner


def test_one_high_runner_status_is_fail_closed_without_checkpoint(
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
    assert "completed=0/20" in output
    assert "one_high_low_sphere_bound_certified=false" in output


def test_status_only_never_promotes_checkpoint_count_to_tensor_certificate(
    tmp_path,
    capsys,
):
    checkpoint = tmp_path / "complete-count-only.json"
    checkpoint.write_text(
        json.dumps(
            {
                "total_directions": 20,
                "results": {str(index): {} for index in range(20)},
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
    assert "completed=20/20" in output
    assert "one_high_low_sphere_bound_certified=false" in output
    assert "status=status_only_does_not_reconstruct_tensor" in output


def test_one_high_runner_rejects_conflicting_direction_controls():
    with pytest.raises(ValueError, match="mutually exclusive"):
        runner.main(
            [
                "--direction-index",
                "3",
                "--max-new-directions",
                "1",
            ]
        )


@pytest.mark.parametrize("value", ("9", "11", "0"))
def test_one_high_runner_rejects_nonproduction_high_degree(value):
    with pytest.raises(ValueError, match="even integer at least 10"):
        runner._parse_high_degree(value)


def test_one_high_runner_separates_checkpoints_by_high_degree():
    assert runner._checkpoint_for_high_degree(10) == runner.DEFAULT_CHECKPOINT
    assert runner._checkpoint_for_high_degree(12).name == (
        "chapter5-wlc-one-high-p12-l400.json"
    )
    assert runner._checkpoint_for_high_degree(14).name == (
        "chapter5-wlc-one-high-p14-l400.json"
    )


def test_completion_reports_full_symmetric_one_high_sector(capsys):
    design = runner.chapter5_wlc_one_high_cubic_direction_design()
    state = SimpleNamespace(
        completed_directions=20,
        total_directions=20,
        complete=True,
        results=tuple(
            SimpleNamespace(
                index=index,
                direction=direction,
                lower=0.0,
                upper=0.0,
                jet_closed=True,
                elapsed_seconds=0.0,
            )
            for index, direction in enumerate(design.directions)
        ),
    )

    runner._print_completion(state, high_degree=12)

    output = capsys.readouterr().out
    assert "one_high_low_cubic_frobenius_upper=0" in output
    assert "one_high_symmetric_slot_count=4" in output
    assert "one_high_sector_frobenius_upper=0" in output
    assert "one_high_sector_frobenius_certified=true" in output
    assert "one_high_sector_target=" in output
    assert "one_high_sector_budget_positive=true" in output
    assert "status=one_high_p12_sector_budget_closed" in output
