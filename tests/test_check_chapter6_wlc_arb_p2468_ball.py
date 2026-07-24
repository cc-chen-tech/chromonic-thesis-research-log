from __future__ import annotations

from dataclasses import replace
import importlib


def test_p2468_ball_checker_smoke_closes_without_continuum_promotion(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "initial_retained_box_count=240" in output
    assert "p2468_ball_tensor_tube_enclosed=1" in output
    assert "finite_low_tensor_certified=0" in output
    assert "continuum_source_enclosed=0" in output


def test_p2468_ball_checker_rejects_terminal_failed_leaf(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            failed_leaf_count=1,
            every_retained_leaf_enclosed=False,
            p2468_ball_tensor_tube_enclosed=False,
            status="open",
        ),
    ) == 1
    assert "check=failed:cover" in capsys.readouterr().out


def test_p2468_ball_checker_rejects_continuum_claim_promotion(capsys):
    checker = importlib.import_module(
        "scripts.check_chapter6_wlc_arb_p2468_ball"
    )
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            finite_low_tensor_certified=True,
        ),
    ) == 1
    assert "check=failed:claim_boundary" in capsys.readouterr().out
