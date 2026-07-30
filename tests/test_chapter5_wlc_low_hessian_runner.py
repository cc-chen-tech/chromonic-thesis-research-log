import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_direction_jet,
)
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


def test_complete_low_hessian_state_promotes_only_reconstructed_contraction(
    capsys,
):
    design = runner.chapter5_wlc_symmetric_hessian_direction_design()
    matrix = [
        [0.4 if row == column else 0.01 for column in range(4)] for row in range(4)
    ]
    results = []
    for index, direction in enumerate(design.directions):
        value = sum(
            direction[row] * matrix[row][column] * direction[column]
            for row in range(4)
            for column in range(4)
        )
        results.append(
            SimpleNamespace(
                index=index,
                direction=direction,
                lower=value,
                upper=value,
                jet_closed=True,
                elapsed_seconds=0.0,
            )
        )
    state = SimpleNamespace(
        completed_directions=10,
        total_directions=10,
        complete=True,
        results=tuple(results),
    )

    runner._print_completion(state)

    output = capsys.readouterr().out
    assert "center_low_response_row_sum_upper=" in output
    assert "center_low_response_midpoint_spectral_upper=" in output
    assert "center_low_response_interval_perturbation_upper=" in output
    assert "center_low_response_operator_norm_upper=" in output
    assert "center_low_block_certified=true" in output
    assert "status=low_hessian_center_block_closed" in output


@pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is not installed",
)
def test_low_hessian_second_response_respects_fixed_mass_scalar_gauge():
    activity = 0.7
    source_lambda = 0.8
    ratio = math.exp(-source_lambda)
    target = activity * ratio / (1.0 - ratio) ** 2
    jet = evaluate_chapter6_arb_fixed_mass_direction_jet(
        generator=((0.0,),),
        gaunt_matrices=(((1.0,),),),
        interaction_weights=(0.04,),
        direction_coordinates=(1.0,),
        lambda_effective=source_lambda,
        activity_prefactor=activity,
        target_molecular_density=target,
        spectral_gap_lower=source_lambda,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=True,
    )

    response = runner._normalized_second_derivative_ball(jet)

    assert jet.closed
    assert response.is_finite()
    assert response.contains(0.0)


def test_density_tube_evaluator_forwards_target_density_radius():
    source = runner.Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    ball = SimpleNamespace(
        lower=lambda: 0.3,
        upper=lambda: 0.4,
        is_finite=lambda: True,
    )
    jet = SimpleNamespace(
        order=2,
        closed=True,
        normalized_second_derivative_ball=ball,
    )

    with patch(
        "scripts.run_chapter5_wlc_low_hessian_directions_l400."
        "evaluate_chapter6_arb_fixed_mass_direction_jet",
        return_value=jet,
    ) as evaluator:
        result = runner._production_evaluator(
            source,
            target_density_radius=1e-6,
        )(0, (1, 0, 0, 0))

    assert evaluator.call_args.kwargs["target_molecular_density_radius"] == 1e-6
    assert result["jet_closed"]


def test_density_tube_run_uses_distinct_checkpoint_and_signature():
    source = runner.Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )

    assert runner.DEFAULT_DENSITY_TUBE_CHECKPOINT != runner.DEFAULT_CHECKPOINT
    assert runner._low_hessian_source_signature(
        source,
        target_density_radius=1e-6,
    ) != runner._low_hessian_source_signature(source)
