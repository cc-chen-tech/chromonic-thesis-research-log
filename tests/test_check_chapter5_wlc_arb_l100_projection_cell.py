from types import SimpleNamespace

from scripts import check_chapter5_wlc_arb_l100_projection_cell as checker


def test_projection_cell_report_promotes_only_complete_l400_lift():
    projected = SimpleNamespace(
        closed=True,
        total_frobenius_upper=100.0,
    )
    lifted = SimpleNamespace(
        closed=True,
        projected_maximum_degree=100,
        source_maximum_degree=400,
        base_comparison_spectral_upper=-0.3,
        maximum_directional_projection_error_upper=1e-12,
        projection_error_frobenius_upper=2e-12,
        exterior_mass_residual_upper=1e-12,
        exterior_susceptibility_upper=1e-12,
        full_susceptibility_lower=10.0,
        lambda0_correction_upper=1e-13,
        lambda0_domain_margin_lower=1e-3,
        positive_fixed_mass_fourth_frobenius_upper=1e12,
        full_fixed_mass_fourth_frobenius_upper=100.000000000002,
        maximum_directional_signed_fixed_mass_correction_upper=1e-13,
        signed_fixed_mass_correction_frobenius_upper=2e-12,
        total_frobenius_upper=100.000000000002,
        common_multiplier_path_projection_enclosed=True,
        fixed_mass_projection_error_certified=True,
        full_multiplier_root_enclosed=True,
        every_full_multiplier_majorant_enclosed=True,
        full_l400_fixed_mass_tensor_enclosed=True,
        every_signed_multiplier_correction_enclosed=True,
    )
    variation = SimpleNamespace(
        closed=True,
        total_hessian_variation_upper=0.01,
        remaining_variation_margin_lower=0.02,
    )

    report = checker.assemble_chapter5_wlc_l100_projection_cell_report(
        projected_cell=projected,
        lifted_cell=lifted,
        variation=variation,
        authoritative_source_evaluated=True,
    )

    assert report.closed
    assert report.common_multiplier_path_projection_enclosed
    assert report.fixed_mass_projection_error_certified
    assert report.every_signed_multiplier_correction_enclosed
    assert report.fourth_response_budget_positive
    assert report.finite_l400_cell_certified
    assert not report.full_low_ball_certified
    assert not report.continuum_source_enclosed


def test_projection_cell_report_fails_closed_without_lift():
    report = checker.assemble_chapter5_wlc_l100_projection_cell_report(
        projected_cell=SimpleNamespace(
            closed=True,
            total_frobenius_upper=100.0,
        ),
        lifted_cell=SimpleNamespace(
            closed=False,
            projected_maximum_degree=100,
            source_maximum_degree=400,
            base_comparison_spectral_upper=-0.3,
            maximum_directional_projection_error_upper=1e-12,
            projection_error_frobenius_upper=2e-12,
            exterior_mass_residual_upper=1e-12,
            exterior_susceptibility_upper=1e-12,
            full_susceptibility_lower=10.0,
            lambda0_correction_upper=1e-13,
            lambda0_domain_margin_lower=1e-3,
            positive_fixed_mass_fourth_frobenius_upper=1e12,
            full_fixed_mass_fourth_frobenius_upper=100.000000000002,
            maximum_directional_signed_fixed_mass_correction_upper=0.0,
            signed_fixed_mass_correction_frobenius_upper=0.0,
            total_frobenius_upper=100.000000000002,
            common_multiplier_path_projection_enclosed=False,
            fixed_mass_projection_error_certified=False,
            full_multiplier_root_enclosed=False,
            every_full_multiplier_majorant_enclosed=False,
            full_l400_fixed_mass_tensor_enclosed=False,
            every_signed_multiplier_correction_enclosed=False,
        ),
        variation=SimpleNamespace(
            closed=False,
            total_hessian_variation_upper=0.01,
            remaining_variation_margin_lower=0.02,
        ),
        authoritative_source_evaluated=True,
    )

    assert not report.closed
    assert not report.finite_l400_cell_certified


def test_projection_cell_checker_prints_claim_boundary(capsys):
    exit_code = checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "common_multiplier_path_projection_enclosed=true" in output
    assert "fixed_mass_projection_error_certified=false" in output
    assert "full_l400_fixed_mass_tensor_enclosed=true" in output
    assert "fourth_response_budget_positive=false" in output
    assert "finite_l400_cell_certified=false" in output
    assert "full_low_ball_certified=false" in output
    assert "continuum_source_enclosed=false" in output
