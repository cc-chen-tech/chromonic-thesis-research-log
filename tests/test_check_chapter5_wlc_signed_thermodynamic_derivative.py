from dataclasses import replace

from scripts import (
    check_chapter5_wlc_signed_thermodynamic_derivative as checker,
)


def test_signed_thermodynamic_derivative_checker_accepts_transfer(capsys):
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "thermodynamic_derivative_transfer=true" in output
    assert "joint_interval_newton=false" in output
    assert "continuous_coexistence_root_certified=false" in output
    assert "check=passed" in output


def test_signed_thermodynamic_derivative_checker_rejects_root_promotion(
    capsys,
):
    row = replace(
        checker._evaluate_smoke_row(),
        joint_interval_newton=True,
        continuous_coexistence_root_certified=True,
    )

    assert checker.main([], evaluator=lambda: row) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=claim_boundary" in output


def test_signed_thermodynamic_derivative_checker_rejects_open_sign(capsys):
    row = replace(
        checker._evaluate_smoke_row(),
        nematic_physical_derivative_upper=0.01,
        nematic_derivative_strictly_negative=False,
        thermodynamic_derivative_transfer=False,
        status="chapter5_wlc_signed_thermodynamic_derivative_open",
    )

    assert checker.main([], evaluator=lambda: row) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=signed_derivative" in output
