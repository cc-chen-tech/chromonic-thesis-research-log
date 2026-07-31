from dataclasses import replace

from scripts import check_chapter5_wlc_mass_target_scaling as checker


def test_mass_target_scaling_smoke_exposes_the_omitted_term(capsys):
    assert checker.main(["--mode", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "mass_target_scaling_identity_closed=true" in output
    assert "thermodynamic_derivative_transfer=false" in output
    assert "continuous_coexistence_root_certified=false" in output


def test_mass_target_scaling_checker_rejects_false_root_promotion(capsys):
    row = replace(
        checker._smoke_row(),
        continuous_coexistence_root_certified=True,
    )

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: row,
    ) == 1
    assert "first_failed_gate=claim_boundary" in capsys.readouterr().out


def test_mass_target_scaling_checker_rejects_uncorrected_identity(capsys):
    row = replace(
        checker._smoke_row(),
        corrected_identity_defect=1e-3,
        mass_target_scaling_identity_closed=False,
    )

    assert checker.main(
        ["--mode", "smoke"],
        evaluator=lambda: row,
    ) == 1
    assert "first_failed_gate=mass_target_identity" in capsys.readouterr().out
