from dataclasses import replace

from scripts import check_chapter6_wlc_harmonic_localization as checker


def test_smoke_row_closes_continuum_projector_and_principal_channels() -> None:
    row = checker._evaluate_smoke_row()

    assert row.low_maximum_degree == 60
    assert row.high_minimum_degree == 122
    assert row.continuum_high_embedding > 0.0
    assert row.full_interaction_embedding > row.continuum_high_embedding
    assert row.localization_ratio < 0.013
    assert row.principal_first_derivative_factor < 0.013
    assert row.principal_first_derivative_bound < 0.0023
    assert row.principal_second_derivative_factor < 0.082
    assert row.principal_second_derivative_bound < 0.03
    assert row.principal_third_derivative_bound < 1.37
    assert row.generic_principal_third_derivative_bound > 100.0
    assert row.principal_fourth_derivative_bound < 71.0
    assert row.generic_principal_fourth_derivative_bound > 5500.0
    assert row.principal_third_channel_closed
    assert row.principal_fourth_channel_closed
    assert row.localized_fourth_projector_bound < 152.0
    assert row.generic_fourth_projector_bound > 11000.0
    assert row.harmonic_support_separated
    assert row.high_resolvent_consumed
    assert not row.fixed_mass_tensor_certified
    assert not row.continuum_source_enclosed
    assert not row.continuum_coercivity
    assert row.status == "closed"
    assert checker._failed_gate(row, expected_full=False) is None


def test_checker_rejects_claim_promotion() -> None:
    row = checker._evaluate_smoke_row()

    assert (
        checker._failed_gate(
            replace(row, fixed_mass_tensor_certified=True),
            expected_full=False,
        )
        == "claim_boundary"
    )


def test_checker_main_reports_pass(capsys) -> None:
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "harmonic_support_separated=1" in output
    assert "principal_third_channel_closed=1" in output
    assert "principal_fourth_channel_closed=1" in output
    assert "fixed_mass_tensor_certified=0" in output
    assert "continuum_source_enclosed=0" in output
    assert "check=passed" in output
