from dataclasses import replace

from scripts import check_chapter6_wlc_one_high_principal_response as checker


def test_one_high_principal_response_smoke_closes_aggregate_high_sector(
    capsys,
):
    row = checker._evaluate_smoke_row()

    assert row.projector_fourth_upper < row.mixed_fourth_response_target
    assert row.principal_fourth_upper < row.mixed_fourth_response_target
    assert row.aggregate_high_response_certified
    assert checker._failed_gate(row, expected_full=False) is None
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "projector_fourth_upper=656.182993778" in output
    assert "principal_fourth_upper=898.320411592" in output
    assert "fixed_mass_tensor_certified=0" in output


def test_one_high_principal_response_rejects_fixed_mass_promotion():
    row = checker._evaluate_smoke_row()

    assert checker._failed_gate(
        replace(row, fixed_mass_tensor_certified=True),
        expected_full=False,
    ) == "claim_boundary"
