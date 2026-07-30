from dataclasses import replace

from scripts.check_chapter5_wlc_continuum_thermodynamics import (
    _evaluate_smoke_row,
    main,
)


def test_continuum_thermodynamic_checker_accepts_joint_value_transfer(capsys):
    result = main([], evaluator=_evaluate_smoke_row)

    assert result == 0
    output = capsys.readouterr().out
    assert "thermodynamic_tail_transfer=true" in output
    assert "joint_interval_newton=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_continuum_thermodynamic_checker_rejects_root_promotion(capsys):
    row = replace(
        _evaluate_smoke_row(),
        joint_interval_newton=True,
        continuous_coexistence_root_certified=True,
    )

    result = main([], evaluator=lambda: row)

    assert result == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=claim_boundary" in output
