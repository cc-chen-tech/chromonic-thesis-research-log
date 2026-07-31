from dataclasses import replace

from scripts.check_chapter5_wlc_spectral_represented_tail import (
    _evaluate_row,
    main,
)


def test_spectral_represented_checker_accepts_center_theorem(capsys):
    row = _evaluate_row(full=False)

    result = main([], evaluator=lambda: row)

    assert result == 0
    output = capsys.readouterr().out
    assert "infinite_represented_tail_enclosed=true" in output
    assert "center_high_residual_sufficient=true" in output
    assert "source_rectangle_transferred=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_spectral_represented_checker_rejects_root_promotion(capsys):
    row = replace(
        _evaluate_row(full=False),
        source_rectangle_transferred=True,
        joint_interval_newton=True,
        continuous_coexistence_root_certified=True,
    )

    result = main([], evaluator=lambda: row)

    assert result == 1
    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out
