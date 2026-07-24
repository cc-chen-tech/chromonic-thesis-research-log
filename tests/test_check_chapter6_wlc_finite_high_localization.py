from dataclasses import replace

from scripts import check_chapter6_wlc_finite_high_localization as checker


def test_smoke_schedule_closes_representative_finite_high_modes() -> None:
    rows = checker._evaluate_smoke_rows()

    assert tuple(row.harmonic_degree for row in rows) == (18, 60)
    assert tuple(row.low_maximum_degree for row in rows) == (8, 28)
    assert all(row.harmonic_degree > 2 * row.low_maximum_degree for row in rows)
    assert all(row.uniform_gap_lower > 0.0 for row in rows)
    assert all(row.localized_fourth_projector_bound > 0.0 for row in rows)
    assert all(
        row.localized_fourth_projector_bound
        < row.generic_fourth_projector_bound
        for row in rows
    )
    assert all(row.principal_first_derivative_bound > 0.0 for row in rows)
    assert all(row.principal_second_derivative_bound > 0.0 for row in rows)
    assert all(
        row.principal_third_derivative_bound
        < row.generic_principal_third_derivative_bound
        for row in rows
    )
    assert all(
        row.principal_fourth_derivative_bound
        < row.generic_principal_fourth_derivative_bound
        for row in rows
    )
    assert all(row.projector_channel_closed for row in rows)
    assert all(row.principal_first_channel_closed for row in rows)
    assert all(row.principal_second_channel_closed for row in rows)
    assert not rows[0].projector_quadratic_budget_positive
    assert rows[-1].projector_quadratic_budget_positive
    assert all(row.principal_third_channel_closed for row in rows)
    assert all(row.principal_fourth_channel_closed for row in rows)
    assert all(row.finite_high_spectral_method == "arb" for row in rows)
    assert all(row.finite_high_spectral_upper_certified for row in rows)
    assert all(not row.fixed_mass_tensor_certified for row in rows)
    assert all(row.status == "closed" for row in rows)
    assert checker._failed_gate(rows, expected_full=False) is None


def test_schedule_rejects_promoted_claim() -> None:
    rows = list(checker._evaluate_smoke_rows())
    rows[0] = replace(rows[0], fixed_mass_tensor_certified=True)

    assert (
        checker._failed_gate(tuple(rows), expected_full=False)
        == "claim_boundary"
    )


def test_checker_main_reports_pass(capsys) -> None:
    assert checker.main(["--mode", "smoke"]) == 0

    output = capsys.readouterr().out
    assert "covered_degree_min=18" in output
    assert "covered_degree_max=60" in output
    assert "projector_budget_degree_min=20" in output
    assert "principal_third_channel_closed=1" in output
    assert "principal_fourth_channel_closed=1" in output
    assert "fixed_mass_tensor_certified=0" in output
    assert "check=passed" in output
