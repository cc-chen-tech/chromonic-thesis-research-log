import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts.run_chapter5_wlc_quartic_directions_l400 import (
    Chapter5WLCQuarticSourceData,
    DEFAULT_CHECKPOINT,
    EXACT_INFINITE_CHECKPOINT,
    _exact_infinite_production_evaluator,
    _load_source_cache,
    _outward_binary64_interval,
    _outward_rescale_interval,
    _production_evaluator,
    _quartic_source_signature,
    _save_source_cache,
    _source_signature,
    load_chapter5_wlc_quartic_runner_state,
    migrate_chapter5_wlc_quartic_unit_axes,
    reconstruct_multiplier_taylor_from_runner_state,
    run_direction_index_queue,
    run_direction_jobs,
    run_selected_direction_job,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    chapter5_wlc_quartic_direction_design,
)


def _synthetic_evaluator(index, direction):
    value = float(sum(component**4 for component in direction))
    return {
        "lower": value - 0.01,
        "upper": value + 0.01,
        "multiplier_coefficient_intervals": [
            [float(order + index) - 0.01, float(order + index) + 0.01]
            for order in range(1, 5)
        ],
        "jet_closed": True,
        "elapsed_seconds": float(index + 1),
    }


def test_quartic_runner_checkpoints_and_resumes(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    design = chapter5_wlc_quartic_direction_design()
    first_calls = []

    def first_evaluator(index, direction):
        first_calls.append(index)
        return _synthetic_evaluator(index, direction)

    first = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=design.directions,
        evaluator=first_evaluator,
        maximum_new_directions=3,
    )

    assert first_calls == [0, 1, 2]
    assert first.completed_directions == 3
    assert not first.complete
    assert checkpoint.exists()

    second_calls = []

    def second_evaluator(index, direction):
        second_calls.append(index)
        return _synthetic_evaluator(index, direction)

    second = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=design.directions,
        evaluator=second_evaluator,
        maximum_new_directions=2,
    )

    assert second_calls == [3, 4]
    assert second.completed_directions == 5
    assert not second.complete
    payload = json.loads(checkpoint.read_text())
    assert sorted(payload["results"], key=int) == ["0", "1", "2", "3", "4"]
    assert len(payload["results"]["0"]["multiplier_coefficient_intervals"]) == 4
    assert set(payload["runtime_versions"]) == {
        "numpy",
        "python",
        "python_flint",
    }


def test_quartic_runner_does_not_recompute_completed_directions(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    directions = ((1, 0, 0, 0), (0, 1, 0, 0))
    first = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        evaluator=_synthetic_evaluator,
    )
    assert first.complete

    def forbidden_evaluator(index, direction):
        raise AssertionError((index, direction))

    second = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        evaluator=forbidden_evaluator,
    )
    assert second.complete
    assert second.completed_directions == 2


def test_direction_checkpoint_engine_supports_consistent_five_vectors(tmp_path):
    checkpoint = tmp_path / "five-dimensional.json"
    directions = (
        (0, 0, 0, 0, 1),
        (1, 0, 0, 0, 1),
        (-1, 0, 0, 0, 1),
    )

    produced = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-five",
        directions=directions,
        evaluator=_synthetic_evaluator,
    )
    loaded = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=checkpoint,
        source_signature="source-five",
        directions=directions,
        require_complete=True,
    )

    assert produced.complete
    assert loaded.complete
    assert tuple(result.direction for result in loaded.results) == directions


def test_selected_direction_job_merges_without_recomputing_prefix(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    directions = (
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    )
    first = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        evaluator=_synthetic_evaluator,
        maximum_new_directions=1,
    )
    assert first.completed_directions == 1

    calls = []

    def selected(index, direction):
        calls.append((index, direction))
        return _synthetic_evaluator(index, direction)

    merged = run_selected_direction_job(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        direction_index=3,
        evaluator=selected,
    )

    assert calls == [(3, directions[3])]
    assert merged.completed_directions == 2
    assert merged.results[0] is not None
    assert merged.results[3] is not None

    def forbidden(index, direction):
        raise AssertionError((index, direction))

    repeated = run_selected_direction_job(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        direction_index=3,
        evaluator=forbidden,
    )
    assert repeated.completed_directions == 2


def test_selected_direction_job_can_replace_only_an_open_result(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    directions = ((1, 1, 0, 0),)

    def open_result(index, direction):
        result = _synthetic_evaluator(index, direction)
        result["jet_closed"] = False
        return result

    first = run_selected_direction_job(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        direction_index=0,
        evaluator=open_result,
    )
    assert first.results[0] is not None
    assert not first.results[0].jet_closed

    calls = []

    def closed_result(index, direction):
        calls.append(index)
        return _synthetic_evaluator(index, direction)

    replaced = run_selected_direction_job(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        direction_index=0,
        evaluator=closed_result,
        replace_open_result=True,
    )

    assert calls == [0]
    assert replaced.results[0] is not None
    assert replaced.results[0].jet_closed

    def forbidden(index, direction):
        raise AssertionError((index, direction))

    repeated = run_selected_direction_job(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        direction_index=0,
        evaluator=forbidden,
        replace_open_result=True,
    )
    assert repeated.results[0] is not None
    assert repeated.results[0].jet_closed


def test_direction_index_queue_runs_declared_disjoint_order(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    directions = (
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    )
    calls = []

    def evaluator(index, direction):
        calls.append(index)
        return _synthetic_evaluator(index, direction)

    state = run_direction_index_queue(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        direction_indices=(3, 1),
        evaluator=evaluator,
    )

    assert calls == [3, 1]
    assert state.completed_directions == 2
    assert state.results[3] is not None
    assert state.results[1] is not None

    with pytest.raises(ValueError, match="unique"):
        run_direction_index_queue(
            checkpoint_path=checkpoint,
            source_signature="source-a",
            directions=directions,
            direction_indices=(2, 2),
            evaluator=evaluator,
        )


def test_quartic_runner_replays_multiplier_taylor_from_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    design = chapter5_wlc_quartic_direction_design()
    state = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=design.directions,
        evaluator=_synthetic_evaluator,
    )

    taylor = reconstruct_multiplier_taylor_from_runner_state(state)

    assert taylor.closed
    assert taylor.dimension == 4
    assert len(taylor.homogeneous_polynomials) == 4


def test_multiplier_replay_respects_the_checkpoint_direction_order(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    design = chapter5_wlc_quartic_direction_design()
    linear_coefficients = (1.0, 2.0, 3.0, 4.0)

    def evaluator(_index, direction):
        norm = math.sqrt(sum(component * component for component in direction))
        linear = sum(
            coefficient * component / norm
            for coefficient, component in zip(linear_coefficients, direction)
        )
        return {
            "lower": -0.01,
            "upper": 0.01,
            "multiplier_coefficient_intervals": [
                [linear, linear],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            "jet_closed": True,
            "elapsed_seconds": 0.0,
        }

    state = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=design.directions,
        evaluator=evaluator,
        require_multiplier_coefficients=True,
    )
    taylor = reconstruct_multiplier_taylor_from_runner_state(state)
    linear = taylor.homogeneous_polynomials[0]

    for axis, expected in enumerate(linear_coefficients):
        alpha = tuple(int(index == axis) for index in range(4))
        assert linear.coefficient_balls[alpha].contains(expected)


def test_quartic_evaluator_revision_migrates_only_unchanged_unit_axes(tmp_path):
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(201),
        gaunt_top4=np.stack([np.eye(201)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    design = chapter5_wlc_quartic_direction_design()
    legacy_path = tmp_path / "legacy.json"
    revised_path = tmp_path / "revised.json"
    legacy = run_direction_jobs(
        checkpoint_path=legacy_path,
        source_signature=_source_signature(source),
        directions=design.directions,
        evaluator=_synthetic_evaluator,
        maximum_new_directions=6,
        require_multiplier_coefficients=True,
    )
    assert legacy.completed_directions == 6
    assert _quartic_source_signature(source) != _source_signature(source)

    revised = migrate_chapter5_wlc_quartic_unit_axes(
        legacy_checkpoint_path=legacy_path,
        revised_checkpoint_path=revised_path,
        source=source,
    )

    assert revised.completed_directions == 4
    assert all(revised.results[index] is not None for index in range(4))
    assert all(
        revised.results[index] is None for index in range(4, len(design.directions))
    )
    assert revised.source_signature == _quartic_source_signature(source)


def test_quartic_runner_loads_complete_checkpoint_without_evaluation(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    design = chapter5_wlc_quartic_direction_design()
    produced = run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=design.directions,
        evaluator=_synthetic_evaluator,
    )
    assert produced.complete

    loaded = load_chapter5_wlc_quartic_runner_state(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=design.directions,
        require_complete=True,
        require_multiplier_coefficients=True,
    )

    assert loaded.complete
    assert loaded.completed_directions == len(design.directions)
    assert loaded.results == produced.results


def test_quartic_runner_read_only_load_fails_closed_on_partial_checkpoint(
    tmp_path,
):
    checkpoint = tmp_path / "checkpoint.json"
    design = chapter5_wlc_quartic_direction_design()
    run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=design.directions,
        evaluator=_synthetic_evaluator,
        maximum_new_directions=1,
    )

    with pytest.raises(ValueError, match="incomplete"):
        load_chapter5_wlc_quartic_runner_state(
            checkpoint_path=checkpoint,
            source_signature="source-a",
            directions=design.directions,
            require_complete=True,
            require_multiplier_coefficients=True,
        )


def test_quartic_runner_rejects_source_or_design_mismatch(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    directions = ((1, 0, 0, 0), (0, 1, 0, 0))
    run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        evaluator=_synthetic_evaluator,
        maximum_new_directions=1,
    )

    with pytest.raises(ValueError, match="source signature"):
        run_direction_jobs(
            checkpoint_path=checkpoint,
            source_signature="source-b",
            directions=directions,
            evaluator=_synthetic_evaluator,
        )
    with pytest.raises(ValueError, match="direction design"):
        run_direction_jobs(
            checkpoint_path=checkpoint,
            source_signature="source-a",
            directions=((1, 0, 0, 0),),
            evaluator=_synthetic_evaluator,
        )


def test_quartic_runner_rejects_runtime_mismatch(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    directions = ((1, 0, 0, 0),)
    run_direction_jobs(
        checkpoint_path=checkpoint,
        source_signature="source-a",
        directions=directions,
        evaluator=_synthetic_evaluator,
        runtime_versions={
            "python": "3.test",
            "numpy": "2.test",
            "python_flint": "0.test",
        },
    )

    with pytest.raises(ValueError, match="runtime versions"):
        run_direction_jobs(
            checkpoint_path=checkpoint,
            source_signature="source-a",
            directions=directions,
            evaluator=_synthetic_evaluator,
            runtime_versions={
                "python": "3.other",
                "numpy": "2.test",
                "python_flint": "0.test",
            },
        )


@pytest.mark.parametrize("limit", (0, -1, True))
def test_quartic_runner_rejects_invalid_new_direction_limit(tmp_path, limit):
    with pytest.raises((TypeError, ValueError)):
        run_direction_jobs(
            checkpoint_path=tmp_path / "checkpoint.json",
            source_signature="source-a",
            directions=((1, 0, 0, 0),),
            evaluator=_synthetic_evaluator,
            maximum_new_directions=limit,
        )


def test_quartic_runner_rejects_invalid_interval_result(tmp_path):
    def reversed_interval(index, direction):
        return {
            "lower": 2.0,
            "upper": 1.0,
            "multiplier_coefficient_intervals": [[0.0, 1.0] for _ in range(4)],
            "jet_closed": True,
            "elapsed_seconds": 1.0,
        }

    with pytest.raises(ValueError, match="interval"):
        run_direction_jobs(
            checkpoint_path=tmp_path / "checkpoint.json",
            source_signature="source-a",
            directions=((1, 0, 0, 0),),
            evaluator=reversed_interval,
        )


def test_quartic_runner_rejects_missing_multiplier_jet(tmp_path):
    def missing_multiplier_intervals(index, direction):
        return {
            "lower": 0.0,
            "upper": 1.0,
            "jet_closed": True,
            "elapsed_seconds": 1.0,
        }

    with pytest.raises(ValueError, match="multiplier"):
        run_direction_jobs(
            checkpoint_path=tmp_path / "checkpoint.json",
            source_signature="source-a",
            directions=((1, 0, 0, 0),),
            evaluator=missing_multiplier_intervals,
            require_multiplier_coefficients=True,
        )


def test_quartic_runner_rounds_arb_endpoints_outward():
    lower, upper = _outward_binary64_interval(-0.1, 0.2)

    assert lower < -0.1
    assert upper > 0.2


@pytest.mark.parametrize(
    ("lower_endpoint", "upper_endpoint"),
    ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.2)),
)
def test_quartic_runner_rescales_every_interval_sign_outward(
    lower_endpoint,
    upper_endpoint,
):
    factor = math.sqrt(5.0)
    lower, upper = _outward_rescale_interval(
        lower_endpoint,
        upper_endpoint,
        factor,
    )

    assert lower < lower_endpoint * factor
    assert upper > upper_endpoint * factor


def test_quartic_production_direction_does_not_require_polarized_budget():
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    jet = SimpleNamespace(
        closed=True,
        multiplier_coefficient_balls=(
            None,
            *[SimpleNamespace(lower=lambda: -0.1, upper=lambda: 0.1)] * 4,
        ),
    )
    response = SimpleNamespace(
        closed=False,
        p2_center_fourth_response_enclosed=True,
        p2_outward_budget_positive=False,
        normalized_fourth_derivative_ball=SimpleNamespace(
            lower=lambda: -3.0,
            upper=lambda: 6.0,
        ),
    )

    with (
        patch(
            "scripts.run_chapter5_wlc_quartic_directions_l400."
            "evaluate_chapter6_arb_fixed_mass_p2_jet",
            return_value=jet,
        ) as jet_evaluator,
        patch(
            "scripts.run_chapter5_wlc_quartic_directions_l400."
            "evaluate_chapter6_arb_p2_center_fourth_response",
            return_value=response,
        ),
    ):
        result = _production_evaluator(source)(0, (2, 1, 0, 0))

    assert result["jet_closed"]
    norm = math.sqrt(5.0)
    assert np.allclose(
        jet_evaluator.call_args.kwargs["p2_gaunt_matrix"],
        3.0 * np.eye(2),
    )
    assert jet_evaluator.call_args.kwargs["interaction_weight"] == 0.2
    assert result["lower"] < -3.0 * norm**4
    assert result["upper"] > 6.0 * norm**4
    for order, (lower, upper) in enumerate(
        result["multiplier_coefficient_intervals"],
        start=1,
    ):
        assert lower < -0.1 * norm**order
        assert upper > 0.1 * norm**order


def test_quartic_finite_signature_remains_checkpoint_compatible():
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
        _quartic_source_signature(source)
        == "ee2f8893bb3a523a3f8c2997efa97df00f53c45ad264fd23183474274db5e466"
    )
    assert _quartic_source_signature(
        source,
        exact_infinite_length=True,
    ) != _quartic_source_signature(source)
    assert EXACT_INFINITE_CHECKPOINT != DEFAULT_CHECKPOINT


def test_exact_infinite_quartic_direction_removes_length_cutoff():
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(2),
        gaunt_top4=np.stack([np.eye(2)] * 4),
        interaction_weights=np.ones(4),
        lambda_effective=1.0,
        molecular_density=2.0,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    jet = SimpleNamespace(
        closed=True,
        infinite_length_sum_certified=True,
        length_cutoff_removed=True,
        normalized_fourth_derivative_ball=SimpleNamespace(
            lower=lambda: -3.0,
            upper=lambda: 6.0,
        ),
        multiplier_coefficient_balls=(
            None,
            *[SimpleNamespace(lower=lambda: -0.1, upper=lambda: 0.1)] * 4,
        ),
    )
    direction = (2, 1, 0, 0)

    with patch(
        "scripts.run_chapter5_wlc_quartic_directions_l400."
        "evaluate_chapter6_arb_fixed_mass_direction_jet",
        return_value=jet,
    ) as evaluator:
        result = _exact_infinite_production_evaluator(source)(0, direction)

    keyword = evaluator.call_args.kwargs
    assert keyword["direction_coordinates"] == direction
    assert keyword["normalize_direction_coordinates"] is True
    assert keyword["exact_infinite_length"] is True
    assert keyword["maximum_order"] == 4
    assert result["jet_closed"]
    norm = math.sqrt(5.0)
    assert result["lower"] < -3.0 * norm**4
    assert result["upper"] > 6.0 * norm**4
    for order, (lower, upper) in enumerate(
        result["multiplier_coefficient_intervals"],
        start=1,
    ):
        assert lower < -0.1 * norm**order
        assert upper > 0.1 * norm**order


def test_quartic_runner_source_cache_round_trips_without_pickle(tmp_path):
    dimension = 201
    source = Chapter5WLCQuarticSourceData(
        generator=np.eye(dimension),
        gaunt_top4=np.stack([np.eye(dimension) * (index + 1) for index in range(4)]),
        interaction_weights=np.array([1.0, 0.5, 0.25, 0.125]),
        lambda_effective=1.5,
        molecular_density=2.3,
        spectral_gap_lower=0.2,
        root_max_abs_residual=1e-12,
    )
    path = tmp_path / "source.npz"

    _save_source_cache(path, source)
    restored = _load_source_cache(path)

    assert np.array_equal(restored.generator, source.generator)
    assert np.array_equal(restored.gaunt_top4, source.gaunt_top4)
    assert np.array_equal(
        restored.interaction_weights,
        source.interaction_weights,
    )
    assert _source_signature(restored) == _source_signature(source)


def test_quartic_runner_source_cache_rejects_incomplete_payload(tmp_path):
    path = tmp_path / "bad-source.npz"
    np.savez(path, generator=np.eye(2))

    with pytest.raises(ValueError, match="fields"):
        _load_source_cache(path)
