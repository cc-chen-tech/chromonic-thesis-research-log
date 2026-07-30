from __future__ import annotations

from dataclasses import replace
import importlib


def test_p246_ball_checker_smoke_closes_without_claim_promotion(capsys):
    checker = importlib.import_module("scripts.check_chapter6_wlc_arb_p246_ball")

    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "p246_ball_tensor_tube_enclosed=1" in output
    assert "source_specific_p246_ball_certified=0" in output
    assert "continuum_source_enclosed=0" in output


def test_p246_ball_checker_rejects_failed_leaf(capsys):
    checker = importlib.import_module("scripts.check_chapter6_wlc_arb_p246_ball")
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            failed_leaf_count=1,
            every_retained_leaf_enclosed=False,
            p246_ball_tensor_tube_enclosed=False,
            status="open",
        ),
    ) == 1
    assert "check=failed:cover" in capsys.readouterr().out


def test_p246_ball_checker_rejects_broader_claim(capsys):
    checker = importlib.import_module("scripts.check_chapter6_wlc_arb_p246_ball")
    row = checker._evaluate_smoke_row()

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: replace(
            row,
            source_specific_p246_ball_certified=True,
        ),
    ) == 1
    assert "check=failed:claim_boundary" in capsys.readouterr().out
