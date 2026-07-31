from dataclasses import replace

from scripts.check_chapter5_wlc_center_multiplier_transfer import (
    _evaluate_row,
    main,
)


def test_center_multiplier_checker_accepts_center_only_transfer(capsys):
    row = _evaluate_row(full=False)

    result = main([], evaluator=lambda: row)

    assert result == 0
    output = capsys.readouterr().out
    assert "center_multiplier_precision_sufficient=true" in output
    assert "density_parameterized_multiplier_transfer=false" in output
    assert "thermodynamic_derivative_transfer=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_center_multiplier_checker_rejects_density_or_root_promotion(capsys):
    row = replace(
        _evaluate_row(full=False),
        density_parameterized_multiplier_transfer=True,
        joint_interval_newton=True,
        continuous_coexistence_root_certified=True,
    )

    result = main([], evaluator=lambda: row)

    assert result == 1
    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out
