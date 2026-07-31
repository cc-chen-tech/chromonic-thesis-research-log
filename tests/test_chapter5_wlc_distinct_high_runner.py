import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import run_chapter5_wlc_distinct_high_directions_l400 as runner
from scripts.run_chapter5_wlc_quartic_directions_l400 import (
    Chapter5WLCQuarticSourceData,
)


def _source():
    return Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )


def test_distinct_high_runner_status_is_fail_closed_without_checkpoint(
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
                "--first-high-degree",
                "14",
                "--second-high-degree",
                "16",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "completed=0/21" in output
    assert "distinct_high_sector_certified=false" in output


def test_distinct_high_checkpoint_canonicalizes_degree_order():
    first = runner._checkpoint_for_high_degrees(14, 16)
    second = runner._checkpoint_for_high_degrees(16, 14)
    assert first == second
    assert first.name == "chapter5-wlc-distinct-p14-p16-l400-exact-infinite.json"


def test_distinct_high_signature_canonicalizes_paired_mode_data():
    source = _source()
    first_gaunt = np.eye(2)
    second_gaunt = np.eye(2) * 2.0

    forward = runner._source_signature_for_high_degrees(
        source,
        first_gaunt,
        4.0,
        second_gaunt,
        5.0,
        first_high_degree=14,
        second_high_degree=16,
    )
    reverse = runner._source_signature_for_high_degrees(
        source,
        second_gaunt,
        5.0,
        first_gaunt,
        4.0,
        first_high_degree=16,
        second_high_degree=14,
    )

    assert forward == reverse


def test_exact_infinite_evaluator_uses_both_high_modes():
    ball = SimpleNamespace(lower=lambda: -3.0, upper=lambda: 6.0)
    jet = SimpleNamespace(
        closed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        normalized_fourth_derivative_ball=ball,
    )
    direction = (1, 0, 0, 0, 2, 1)

    with patch(
        "scripts.run_chapter5_wlc_distinct_high_directions_l400."
        "evaluate_chapter6_arb_fixed_mass_direction_jet",
        return_value=jet,
    ) as evaluator:
        result = runner._production_evaluator(
            _source(),
            np.eye(2),
            4.0,
            np.eye(2) * 2.0,
            5.0,
        )(0, direction)

    keyword = evaluator.call_args.kwargs
    assert keyword["direction_coordinates"] == direction
    assert len(keyword["gaunt_matrices"]) == 6
    assert len(keyword["interaction_weights"]) == 6
    assert keyword["normalize_direction_coordinates"] is True
    assert keyword["exact_infinite_length"] is True
    assert keyword["maximum_order"] == 4
    assert result["jet_closed"]
    norm = math.sqrt(sum(component * component for component in direction))
    assert result["lower"] < -3.0 * norm**4
    assert result["upper"] > 6.0 * norm**4


def test_incomplete_distinct_high_state_never_promotes_sector(capsys):
    state = SimpleNamespace(
        completed_directions=1,
        total_directions=21,
        complete=False,
        results=(None,) * 21,
    )

    runner._print_completion(state, first_high_degree=14, second_high_degree=16)

    output = capsys.readouterr().out
    assert "completed=1/21" in output
    assert "distinct_high_sector_certified=false" in output
    assert "status=distinct_p14_p16_direction_run_checkpointed" in output


def test_distinct_high_runner_rejects_conflicting_direction_controls():
    with pytest.raises(ValueError, match="mutually exclusive"):
        runner.main(
            [
                "--direction-index",
                "3",
                "--max-new-directions",
                "1",
            ]
        )


def test_status_only_never_promotes_complete_count(tmp_path, capsys):
    checkpoint = tmp_path / "count-only.json"
    checkpoint.write_text(
        json.dumps(
            {
                "total_directions": 21,
                "results": {str(index): {} for index in range(21)},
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
    assert "completed=21/21" in output
    assert "distinct_high_sector_certified=false" in output
    assert "status=status_only_does_not_reconstruct_tensor" in output


def test_single_high_tensor_loader_rejects_complete_open_checkpoint():
    open_result = SimpleNamespace(
        lower=-1.0,
        upper=1.0,
        jet_closed=False,
    )
    state = SimpleNamespace(results=(open_result,) * 15)

    with (
        patch.object(
            runner,
            "_known_tensor_enclosures",
            return_value=(SimpleNamespace(), SimpleNamespace()),
        ),
        patch.object(
            runner,
            "load_chapter5_wlc_quartic_runner_state",
            return_value=state,
        ),
        pytest.raises(RuntimeError, match="jet_closed"),
    ):
        runner._single_high_tensors(
            source=_source(),
            high_gaunt=np.eye(2),
            high_weight=4.0,
            high_degree=14,
        )


def test_single_high_tensor_loader_replays_declared_checkpoint_runtime(
    tmp_path,
):
    checkpoint = tmp_path / "multihigh.json"
    runtime = {
        "python": "3.9.6",
        "numpy": "2.0.2",
        "python_flint": "0.6.0",
    }
    checkpoint.write_text(
        json.dumps({"runtime_versions": runtime}),
        encoding="utf-8",
    )
    open_result = SimpleNamespace(lower=-1.0, upper=1.0, jet_closed=False)

    with (
        patch.object(
            runner,
            "_known_tensor_enclosures",
            return_value=(SimpleNamespace(), SimpleNamespace()),
        ),
        patch.object(
            runner,
            "load_chapter5_wlc_quartic_runner_state",
            return_value=SimpleNamespace(results=(open_result,) * 15),
        ) as loader,
        pytest.raises(RuntimeError, match="jet_closed"),
    ):
        runner._single_high_tensors(
            source=_source(),
            high_gaunt=np.eye(2),
            high_weight=4.0,
            high_degree=14,
            checkpoint_path=checkpoint,
        )

    assert loader.call_args.kwargs["checkpoint_path"] == checkpoint
    assert loader.call_args.kwargs["runtime_versions"] == runtime
