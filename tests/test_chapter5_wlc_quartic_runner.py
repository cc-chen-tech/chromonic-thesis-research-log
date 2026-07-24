import json

import pytest

from scripts.run_chapter5_wlc_quartic_directions_l400 import (
    _outward_binary64_interval,
    run_direction_jobs,
)
from chromonic.chapter5_wlc_quartic_reconstruction import (
    chapter5_wlc_quartic_direction_design,
)


def _synthetic_evaluator(index, direction):
    value = float(sum(component**4 for component in direction))
    return {
        "lower": value - 0.01,
        "upper": value + 0.01,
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


def test_quartic_runner_rounds_arb_endpoints_outward():
    lower, upper = _outward_binary64_interval(-0.1, 0.2)

    assert lower < -0.1
    assert upper > 0.2
