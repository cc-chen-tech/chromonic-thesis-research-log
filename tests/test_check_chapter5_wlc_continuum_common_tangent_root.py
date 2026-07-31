from dataclasses import replace

from scripts import (
    check_chapter5_wlc_continuum_common_tangent_root as checker,
)


def test_joint_root_checker_smoke_remains_fail_closed(capsys):
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "thermodynamic_value_transfer=true" in output
    assert "thermodynamic_derivative_transfer=true" in output
    assert "joint_interval_newton=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_joint_root_checker_rejects_unverified_promotion(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        joint_interval_newton=True,
        continuous_coexistence_root_certified=True,
    )

    assert checker.main([], evaluator=lambda: row) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=claim_boundary" in output
