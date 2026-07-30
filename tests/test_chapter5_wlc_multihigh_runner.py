import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import run_chapter5_wlc_multihigh_directions_l400 as runner
from scripts.run_chapter5_wlc_quartic_directions_l400 import (
    Chapter5WLCQuarticSourceData,
)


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


def test_exact_infinite_multihigh_runner_uses_separate_checkpoint():
    assert runner._checkpoint_for_high_degree(
        12,
        exact_infinite_length=True,
    ).name == "chapter5-wlc-multihigh-p12-l400-exact-infinite.json"


def test_exact_infinite_multihigh_reconstruction_uses_exact_low_checkpoint():
    assert runner._low_checkpoint_for_reconstruction(
        exact_infinite_length=False,
    ) == runner.DEFAULT_LOW_CHECKPOINT
    assert runner._low_checkpoint_for_reconstruction(
        exact_infinite_length=True,
    ).name == "chapter5-wlc-quartic-l400-exact-infinite.json"


def test_known_tensor_loader_rejects_complete_open_low_checkpoint():
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    open_result = SimpleNamespace(jet_closed=False)
    state = SimpleNamespace(results=(open_result,) * 35)

    with (
        patch.object(
            runner,
            "load_chapter5_wlc_quartic_runner_state",
            return_value=state,
        ),
        pytest.raises(RuntimeError, match="low.*jet_closed"),
    ):
        runner._known_tensor_enclosures(
            source=source,
            high_gaunt=np.eye(2),
            high_weight=4.0,
            high_degree=14,
            exact_infinite_length=True,
        )


def test_finite_multihigh_source_signature_remains_checkpoint_compatible():
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )

    assert (
        runner._multihigh_source_signature(
            source,
            np.eye(2),
            4.0,
            high_degree=12,
        )
        == "ab3de07632377b7e6c209367ec70409bcb57adb978af800d5dd034a8af18274a"
    )


def test_exact_infinite_production_direction_removes_length_cutoff():
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    ball = SimpleNamespace(lower=lambda: -3.0, upper=lambda: 6.0)
    jet = SimpleNamespace(
        closed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        normalized_fourth_derivative_ball=ball,
    )
    direction = (2, 1, 0, 0, 1)

    with patch(
        "scripts.run_chapter5_wlc_multihigh_directions_l400."
        "evaluate_chapter6_arb_fixed_mass_direction_jet",
        return_value=jet,
    ) as evaluator:
        result = runner._exact_infinite_production_evaluator(
            source,
            np.eye(2),
            4.0,
        )(0, direction)

    keyword = evaluator.call_args.kwargs
    assert keyword["direction_coordinates"] == direction
    assert keyword["normalize_direction_coordinates"] is True
    assert keyword["exact_infinite_length"] is True
    assert keyword["maximum_order"] == 4
    assert result["jet_closed"]
    norm = math.sqrt(sum(component * component for component in direction))
    assert result["lower"] < -3.0 * norm**4
    assert result["upper"] > 6.0 * norm**4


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


def test_repeated_degree_normalization_restores_slots_and_generator_weight():
    bound = SimpleNamespace(
        sector_frobenius_upper={
            2: math.sqrt(6.0) * 4.0 * 3.0,
            3: 2.0 * 8.0 * 5.0,
            4: 16.0 * 7.0,
        },
    )

    constants = runner._repeated_degree_normalized_constants(
        bound,
        high_generator_square_weight=4.0,
    )

    assert constants == pytest.approx({2: 3.0, 3: 5.0, 4: 7.0})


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
