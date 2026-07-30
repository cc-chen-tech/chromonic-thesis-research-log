import math
from types import SimpleNamespace

from scripts import run_chapter5_wlc_cubic_directions_l400 as runner


def test_incomplete_cubic_state_never_promotes(capsys):
    state = SimpleNamespace(
        completed_directions=3,
        total_directions=20,
        complete=False,
        results=(None,) * 20,
    )

    runner._print_completion(state)

    output = capsys.readouterr().out
    assert "completed=3/20" in output
    assert "center_cubic_tensor_certified=false" in output
    assert "status=cubic_direction_run_checkpointed" in output


def test_complete_cubic_state_reconstructs_frobenius_bound(capsys):
    frame = runner.chapter6_p2468_anchored_cubic_frame()
    coefficients = (0.75, -0.5, 0.25, 1.0)
    results = []
    for index, direction in enumerate(frame.directions):
        norm = math.sqrt(sum(entry * entry for entry in direction))
        value = sum(
            coefficient * (entry / norm) ** 3
            for coefficient, entry in zip(coefficients, direction)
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
        completed_directions=20,
        total_directions=20,
        complete=True,
        results=tuple(results),
    )

    runner._print_completion(state)

    output = capsys.readouterr().out
    assert "center_cubic_tensor_frobenius_upper=" in output
    assert "center_cubic_tensor_certified=true" in output
    assert "status=cubic_center_tensor_closed" in output
