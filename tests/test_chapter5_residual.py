import numpy as np


def _project_p2_coefficient(grid, values):
    from chromonic.odf import integrate, legendre_p2

    p2 = legendre_p2(grid.nodes)
    return integrate(grid, values * p2) / integrate(grid, p2 * p2)


def test_chapter5_single_phase_residual_vanishes_on_isotropic_branch():
    from chromonic.chapter5_residual import evaluate_chapter5_single_phase_residual
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=48)
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.8,
        lmax=12,
    )
    residual = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=branch.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, branch.isotropic_field),
        beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=256,
    )

    assert np.max(np.abs(residual.field_residual)) < 2e-4
    assert abs(residual.scalar_residual) < 1e-10


def test_chapter5_single_phase_residual_default_is_definition_convention():
    from chromonic.chapter5_residual import evaluate_chapter5_single_phase_residual
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    field = 0.2 + 0.03 * legendre_p2(grid.nodes)

    default = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.6,
        lmax=8,
        field=field,
        beta_lambda_1=-1.1,
        azimuth_points=128,
    )
    explicit = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.6,
        lmax=8,
        field=field,
        beta_lambda_1=-1.1,
        azimuth_points=128,
        field_update_convention="definition",
    )

    assert np.allclose(default.field_update, explicit.field_update)
    assert np.allclose(default.field_residual, explicit.field_residual)
    assert np.isclose(default.scalar_residual, explicit.scalar_residual)


def test_chapter5_printed_residual_variant_fails_isotropic_definition_branch():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_single_phase_residual_variants,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=48)
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.8,
        lmax=12,
    )
    comparison = diagnose_chapter5_single_phase_residual_variants(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=branch.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, branch.isotropic_field),
        beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=256,
    )

    assert comparison.max_definition_field_residual < 2e-4
    assert comparison.scalar_residual_difference == 0.0
    assert comparison.max_printed_field_residual > 0.2
    assert comparison.max_field_update_difference > 0.2


def test_chapter5_residual_jacobian_matches_p2_gain_near_isotropic_branch():
    from chromonic.chapter5_residual import evaluate_chapter5_single_phase_residual
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=64)
    epsilon = 1e-6
    for d_rho in (0.8, 4.0):
        branch = diagnose_chapter5_p2_isotropic_branch(
            beta=1.0,
            stacking_energy=1.4,
            d_rho=d_rho,
            lmax=12,
        )
        base_field = np.full_like(grid.nodes, branch.isotropic_field)
        perturbed_field = base_field + epsilon * legendre_p2(grid.nodes)
        base = evaluate_chapter5_single_phase_residual(
            grid=grid,
            beta=1.0,
            stacking_energy=1.4,
            d_rho=d_rho,
            lmax=12,
            field=base_field,
            beta_lambda_1=branch.beta_lambda_1,
            azimuth_points=384,
        )
        perturbed = evaluate_chapter5_single_phase_residual(
            grid=grid,
            beta=1.0,
            stacking_energy=1.4,
            d_rho=d_rho,
            lmax=12,
            field=perturbed_field,
            beta_lambda_1=branch.beta_lambda_1,
            azimuth_points=384,
        )

        residual_direction = (perturbed.field_residual - base.field_residual) / epsilon
        residual_p2_coefficient = _project_p2_coefficient(grid, residual_direction)
        update_gain_from_residual = 1.0 - residual_p2_coefficient

        assert np.isclose(update_gain_from_residual, branch.p2_gain, rtol=2e-4, atol=2e-4)


def test_chapter5_p2_linearization_diagnostic_links_kernel_moment_and_residual():
    from chromonic.chapter5_residual import diagnose_chapter5_p2_residual_linearization
    from chromonic.linear_stability import solve_chapter5_critical_p2_d_rho
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=64)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
    )
    diagnostic = diagnose_chapter5_p2_residual_linearization(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=1.05 * critical.d_rho,
        lmax=12,
        azimuth_points=384,
        epsilon=1e-6,
    )

    assert np.isclose(diagnostic.kernel_p2_eigenvalue, -np.pi / 32.0)
    assert np.isclose(
        diagnostic.analytic_update_gain,
        -2.0
        * diagnostic.d_rho
        * diagnostic.kernel_p2_eigenvalue
        * diagnostic.second_length_moment,
    )
    assert np.isclose(
        diagnostic.finite_difference_update_gain,
        diagnostic.analytic_update_gain,
        rtol=2e-5,
        atol=2e-5,
    )
    assert np.isclose(
        diagnostic.residual_jacobian_p2_coefficient,
        1.0 - diagnostic.analytic_update_gain,
        rtol=2e-5,
        atol=2e-5,
    )
    assert diagnostic.is_p2_unstable


def test_chapter5_near_critical_modal_branch_emerges_from_p2_threshold():
    from chromonic.chapter5_residual import diagnose_chapter5_near_critical_modal_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_modal_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.converged
    assert diagnostic.critical_d_rho > 0.0
    assert diagnostic.max_abs_residual < 1e-8
    assert np.all(np.diff(diagnostic.p2_coefficients) > 0.0)
    assert np.all(diagnostic.p2_coefficients > 0.0)
    assert diagnostic.p2_linear_slope > 0.0
    assert diagnostic.max_relative_linear_fit_error < 0.12


def test_chapter5_landau_amplitude_diagnostic_predicts_near_critical_branch():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_amplitude_expansion,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_amplitude_expansion(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.branch.converged
    assert diagnostic.transition_indicator == (
        "near_critical_branch_continuous_from_p2_threshold"
    )
    assert diagnostic.landau_residual_coefficients.shape == (2,)
    assert diagnostic.landau_residual_coefficients[0] > 0.0
    assert np.max(np.abs(diagnostic.landau_equation_residuals)) < 2e-4
    assert diagnostic.max_relative_landau_prediction_error < 0.12
    assert np.all(diagnostic.landau_predicted_amplitudes > 0.0)
    assert np.all(np.diff(diagnostic.landau_predicted_amplitudes) > 0.0)
    assert "not a closed-form H(theta)" in diagnostic.interpretation


def test_chapter5_landau_derivative_tensor_diagnostic_projects_critical_mode():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_derivative_tensor,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_derivative_tensor(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        max_degree=6,
        azimuth_points=192,
        finite_difference_step=2e-5,
    )

    assert diagnostic.diagnostic_kind == "landau_derivative_tensor"
    assert diagnostic.degrees == (0, 2, 4, 6)
    assert diagnostic.critical_mode_degree == 2
    assert abs(diagnostic.critical_jacobian_coefficient) < 2e-4
    assert diagnostic.stable_block_condition_number < 50.0
    assert diagnostic.adjoint_critical_covector.shape == (5,)
    assert np.isclose(
        diagnostic.adjoint_critical_covector[diagnostic.critical_mode_index],
        1.0,
        atol=1e-10,
    )
    assert diagnostic.adjoint_left_null_residual_norm < 2e-5
    assert abs(diagnostic.adjoint_projection_correction) < 1e-8
    assert diagnostic.landau_linear_coefficient > 0.0
    assert np.isclose(
        diagnostic.landau_linear_coefficient,
        3.69350441612,
        rtol=0.08,
        atol=0.08,
    )
    assert np.isfinite(diagnostic.slaved_second_order_vector).all()
    assert diagnostic.slaved_mixed_epsilon_vector.shape == (5,)
    assert diagnostic.slaved_mixed_epsilon_vector[diagnostic.critical_mode_index] == 0.0
    assert np.isfinite(diagnostic.slaved_mixed_epsilon_vector).all()
    assert diagnostic.mixed_epsilon_slaving_residual_norm < 1e-5
    assert diagnostic.third_derivative_critical_coefficient < 0.0
    assert np.isclose(
        diagnostic.third_derivative_critical_coefficient,
        -12.9681,
        rtol=1e-3,
        atol=1e-3,
    )
    assert np.isclose(
        diagnostic.adjoint_third_derivative_coefficient,
        diagnostic.third_derivative_critical_coefficient,
        rtol=1e-6,
        atol=1e-6,
    )
    assert diagnostic.cubic_projection_amplitudes.shape == (4,)
    assert diagnostic.cubic_adjoint_projection_estimates.shape == (
        diagnostic.cubic_projection_amplitudes.size,
    )
    assert np.isfinite(diagnostic.cubic_adjoint_projection_estimates).all()
    assert np.all(diagnostic.cubic_adjoint_projection_estimates < 0.0)
    assert diagnostic.cubic_adjoint_projection_spread > 1.0
    assert diagnostic.cubic_projection_status == (
        "precision_limited_cubic_projection_not_full_b2"
    )
    assert diagnostic.projected_linear_leak_at_critical < 0.0
    assert diagnostic.linear_leak_cubic_contamination.shape == (
        diagnostic.cubic_projection_amplitudes.size,
    )
    assert diagnostic.corrected_cubic_adjoint_projection_estimates.shape == (
        diagnostic.cubic_projection_amplitudes.size,
    )
    assert np.isfinite(diagnostic.corrected_cubic_adjoint_projection_estimates).all()
    assert diagnostic.corrected_cubic_adjoint_projection_spread < (
        diagnostic.cubic_adjoint_projection_spread / 5.0
    )
    assert diagnostic.corrected_cubic_projection_status == (
        "linear_leak_subtracted_cubic_projection"
    )
    assert diagnostic.cubic_tensor_mixed_e_y20_projection > 0.0
    assert diagnostic.cubic_tensor_e3_projection < 0.0
    assert np.isclose(
        diagnostic.cubic_tensor_split_projection,
        np.mean(diagnostic.corrected_cubic_adjoint_projection_estimates),
        rtol=0.03,
        atol=0.03,
    )
    assert abs(diagnostic.cubic_tensor_split_to_corrected_mean_gap) < 0.03
    assert diagnostic.cubic_tensor_split_status == (
        "cubic_tensor_split_matches_corrected_path_projection"
    )
    assert diagnostic.corrected_assembled_quadratic_coefficient > 0.0
    assert diagnostic.corrected_assembled_quadratic_coefficient_status == (
        "linear_leak_correction_exposes_missing_b2_terms"
    )
    assert diagnostic.corrected_stable_cubic_residual_vector.shape == (5,)
    assert diagnostic.corrected_stable_cubic_residual_vector[
        diagnostic.critical_mode_index
    ] == 0.0
    assert np.isfinite(diagnostic.corrected_stable_cubic_residual_vector).all()
    assert diagnostic.third_order_stable_slaving_vector.shape == (5,)
    assert diagnostic.third_order_stable_slaving_vector[
        diagnostic.critical_mode_index
    ] == 0.0
    assert np.isfinite(diagnostic.third_order_stable_slaving_vector).all()
    assert diagnostic.third_order_stable_slaving_residual_norm < 1e-8
    assert abs(diagnostic.third_order_stable_projection_leak) < 1e-4
    assert diagnostic.third_order_stable_slaving_status == (
        "stable_cubic_slaving_ready_for_b2_formula_audit"
    )
    assert diagnostic.linear_gain_epsilon_second_derivative < 0.0
    assert diagnostic.reduced_quadratic_epsilon_derivative > 0.0
    assert diagnostic.assembled_quadratic_coefficient_estimates.shape == (
        diagnostic.cubic_projection_amplitudes.size,
    )
    assert np.isfinite(diagnostic.assembled_quadratic_coefficient_estimates).all()
    assert diagnostic.assembled_quadratic_coefficient_spread > 5.0
    assert diagnostic.assembled_quadratic_coefficient_status == (
        "precision_limited_lyapunov_schmidt_b2_estimate"
    )
    assert diagnostic.refined_cubic_fit_amplitudes.shape == (9,)
    assert diagnostic.refined_cubic_projection_coefficient < 0.0
    assert np.isclose(
        diagnostic.refined_assembled_quadratic_coefficient,
        -6.28,
        rtol=0.08,
        atol=0.25,
    )
    assert diagnostic.refined_assembled_quadratic_coefficient_status == (
        "window_fit_refined_b2_not_asymptotic_proof"
    )
    assert diagnostic.slaved_second_order_epsilon_derivative_vector.shape == (5,)
    assert (
        diagnostic.slaved_second_order_epsilon_derivative_vector[
            diagnostic.critical_mode_index
        ]
        == 0.0
    )
    assert np.isfinite(
        diagnostic.slaved_second_order_epsilon_derivative_vector
    ).all()
    assert 0.3 < np.linalg.norm(
        diagnostic.slaved_second_order_epsilon_derivative_vector
    ) < 0.4
    assert diagnostic.second_order_epsilon_derivative_residual_norm < 1e-10
    assert "derivative tensor" in diagnostic.interpretation


def test_chapter5_landau_reduced_branch_solves_fixed_amplitude_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_reduced_amplitude_branch,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_reduced_amplitude_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.diagnostic_kind == "landau_reduced_fixed_amplitude_branch"
    assert diagnostic.converged
    assert np.all(np.diff(diagnostic.reduced_distances) > 0.0)
    assert diagnostic.max_abs_residual < 1e-8
    assert diagnostic.landau_residual_coefficients.shape == (2,)
    assert diagnostic.derivative_linear_coefficient > 0.0
    assert np.isclose(
        diagnostic.derivative_linear_coefficient,
        diagnostic.derivative.landau_linear_coefficient,
    )
    assert 0.0 < diagnostic.derivative_to_fit_linear_relative_error < 0.03
    assert diagnostic.derivative_linear_prediction_values.shape == (
        diagnostic.fixed_amplitudes.size,
    )
    assert diagnostic.derivative_linear_residuals.shape == (
        diagnostic.fixed_amplitudes.size,
    )
    assert diagnostic.max_abs_derivative_linear_residual > np.max(
        np.abs(diagnostic.landau_fit_residuals)
    )
    assert diagnostic.quadratic_coefficient_target == diagnostic.landau_residual_coefficients[1]
    assert diagnostic.intercept_augmented_landau_coefficients.shape == (3,)
    assert diagnostic.intercept_augmented_landau_coefficients[0] > 1e-4
    assert diagnostic.intercept_augmented_landau_coefficients[2] > 0.0
    assert abs(
        diagnostic.intercept_augmented_quadratic_coefficient
        - diagnostic.quadratic_coefficient_target
    ) > 10.0
    assert diagnostic.intercept_augmented_fit_residuals.shape == (
        diagnostic.fixed_amplitudes.size,
    )
    assert diagnostic.intercept_augmented_quadratic_status == (
        "finite_amplitude_window_changes_quadratic_fit"
    )
    assert diagnostic.quadratic_coefficient_status == (
        "reduced_branch_target_not_third_derivative_tensor"
    )
    assert diagnostic.required_quadratic_derivative_terms == (
        "mixed_derivative_b2_formula_audit",
    )
    assert diagnostic.available_quadratic_derivative_terms == (
        "R_AAA",
        "R_Aepsilon_stable_slaving",
        "epsilon_derivative_of_second_order_slaving",
        "adjoint_projection",
        "cubic_adjoint_projection_ladder",
        "b2_lyapunov_schmidt_assembly_ladder",
        "explicit_cubic_tensor_split",
        "stable_cubic_residual_vector",
        "third_order_stable_slaving_projection_leak",
    )
    assert diagnostic.cubic_path_tensor_estimates.shape == (
        diagnostic.fixed_amplitudes.size,
    )
    assert diagnostic.cubic_path_fit_estimates.shape == (
        diagnostic.fixed_amplitudes.size,
    )
    assert diagnostic.cubic_path_fit_estimates[-1] < 0.0
    assert abs(diagnostic.refined_derivative_quadratic_relative_error) < 0.05
    assert diagnostic.refined_quadratic_coefficient_status == (
        "window_fit_matches_reduced_branch_not_final_proof"
    )
    assert diagnostic.corrected_derivative_quadratic_coefficient > 0.0
    assert abs(diagnostic.corrected_derivative_quadratic_relative_error) > 1.0
    assert diagnostic.corrected_cubic_projection_mean < 0.0
    assert diagnostic.required_cubic_projection_for_quadratic_target < (
        diagnostic.corrected_cubic_projection_mean
    )
    assert diagnostic.missing_cubic_projection_for_quadratic_target < -1.0
    assert abs(diagnostic.third_order_stable_projection_b2_shift) < 1e-6
    assert abs(
        diagnostic.second_order_epsilon_slaving_cubic_projection
    ) < 1e-6
    assert abs(
        diagnostic.same_order_stable_linear_cubic_projection
    ) < 1e-6
    assert np.isclose(
        diagnostic.remaining_cubic_projection_after_stable_linear_audit,
        diagnostic.missing_cubic_projection_for_quadratic_target,
        rtol=1e-6,
        atol=1e-6,
    )
    assert diagnostic.same_order_stable_linear_audit_status == (
        "stable_linear_projection_terms_do_not_close_b2_gap"
    )
    assert diagnostic.b2_formula_audit_status == (
        "corrected_cubic_requires_mixed_derivative_formula_audit"
    )
    assert np.isclose(
        diagnostic.cubic_path_fit_estimates[-1],
        diagnostic.quadratic_coefficient_target,
        rtol=0.1,
        atol=0.1,
    )
    assert diagnostic.cubic_path_tensor_estimates[-1] > 0.0
    assert diagnostic.cubic_path_status == "precision_limited_path_estimate"
    assert np.isclose(
        diagnostic.landau_residual_coefficients[0],
        3.69350441612,
        rtol=0.05,
        atol=0.05,
    )
    assert np.isclose(
        diagnostic.landau_residual_coefficients[1],
        -6.19029785676,
        rtol=0.2,
        atol=0.2,
    )
    assert np.max(np.abs(diagnostic.landau_fit_residuals)) < 2e-4
    assert diagnostic.max_relative_landau_fit_error < 0.1
    assert "fixed P2 amplitude" in diagnostic.interpretation


def test_chapter5_landau_asymptotic_branch_stays_on_critical_branch():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_asymptotic_branch,
    )
    from chromonic.odf import axisymmetric_grid

    diagnostic = diagnose_chapter5_landau_asymptotic_branch(
        grid=axisymmetric_grid(num_points=56),
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(5e-5, 1e-4, 2e-4, 4e-4),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.diagnostic_kind == "landau_asymptotic_fixed_amplitude_branch"
    assert diagnostic.converged
    assert diagnostic.max_abs_scaled_residual < 1e-6
    assert diagnostic.max_abs_physical_residual < 1e-14
    assert diagnostic.max_abs_isotropic_baseline_residual > 1e-7
    assert diagnostic.kernel_projection_kind == "analytic_legendre_spectrum"
    assert np.all(np.diff(diagnostic.reduced_distances) > 0.0)
    assert np.max(
        np.abs(
            diagnostic.reduced_slopes
            - diagnostic.derivative_linear_coefficient
        )
    ) < 0.1
    assert abs(
        diagnostic.fitted_linear_coefficient
        - diagnostic.derivative_linear_coefficient
    ) < 0.05
    assert np.isfinite(diagnostic.fitted_quadratic_coefficient)
    assert diagnostic.branch_selection_status == "critical_branch_selected"


def test_chapter5_landau_asymptotic_b2_is_window_stable():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_asymptotic_branch,
    )
    from chromonic.odf import axisymmetric_grid

    common = dict(
        grid=axisymmetric_grid(num_points=56),
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    small = diagnose_chapter5_landau_asymptotic_branch(
        fixed_amplitudes=(5e-5, 1e-4, 2e-4, 4e-4),
        **common,
    )
    larger = diagnose_chapter5_landau_asymptotic_branch(
        fixed_amplitudes=(1e-4, 2e-4, 4e-4, 8e-4),
        **common,
    )

    assert abs(
        small.fitted_quadratic_coefficient
        - larger.fitted_quadratic_coefficient
    ) < 0.02
    assert abs(
        small.fitted_quadratic_coefficient
        - small.derivative_anchored_quadratic_coefficient
    ) < 0.01
    assert small.fitted_to_derivative_quadratic_relative_error < 0.001
    assert larger.fitted_to_derivative_quadratic_relative_error < 0.002
    assert small.derivative_quadratic_coefficient == (
        small.derivative.corrected_assembled_quadratic_coefficient
    )
    assert small.quadratic_coefficient_status == (
        "asymptotic_branch_matches_derivative_tensor"
    )


def test_chapter5_landau_b2_refinement_scan_tracks_grid_step_window_stability():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_b2_refinement_scan,
    )

    diagnostic = diagnose_chapter5_landau_b2_refinement_scan(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        grid_points=(40, 56),
        finite_difference_steps=(2e-5,),
        fit_amplitude_windows=(
            (0.0014, 0.0016, 0.0018, 0.0020, 0.0022, 0.0025, 0.0027, 0.0030, 0.0032),
            (0.0012, 0.0014, 0.0016, 0.0018, 0.0020, 0.0022, 0.0025, 0.0027, 0.0030),
        ),
        max_degree=6,
        azimuth_points=192,
    )

    assert diagnostic.diagnostic_kind == "landau_b2_refinement_scan"
    assert len(diagnostic.points) == 4
    assert diagnostic.refined_b2_values.shape == (4,)
    assert np.isfinite(diagnostic.refined_b2_values).all()
    assert np.all(diagnostic.refined_b2_values < 0.0)
    assert np.isclose(diagnostic.reduced_branch_b2_target, -6.20267972571)
    assert np.min(np.abs(diagnostic.relative_errors)) < 0.03
    assert diagnostic.max_abs_relative_error > 0.5
    assert diagnostic.best_point.grid_points == 56
    assert diagnostic.best_point.refined_b2_relative_error == min(
        point.refined_b2_relative_error for point in diagnostic.points
    )
    assert diagnostic.refinement_status == (
        "window_grid_step_sensitive_but_branch_matched"
    )


def test_chapter5_landau_b2_refinement_scan_keeps_canonical_target_grid():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_b2_refinement_scan,
    )

    diagnostic = diagnose_chapter5_landau_b2_refinement_scan(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        grid_points=(56, 72),
        finite_difference_steps=(2e-5,),
        fit_amplitude_windows=(
            (0.0014, 0.0016, 0.0018, 0.0020, 0.0022, 0.0025, 0.0027, 0.0030, 0.0032),
        ),
        max_degree=6,
        azimuth_points=192,
        target_grid_points=56,
    )

    assert diagnostic.target_grid_points == 56
    assert np.isclose(diagnostic.reduced_branch_b2_target, -6.20267972571)
    assert len(diagnostic.points) == 2
    assert diagnostic.points[0].grid_points == 56
    assert diagnostic.points[1].grid_points == 72
    assert diagnostic.points[0].refined_b2_relative_error < 0.03
    assert diagnostic.points[1].refined_b2_relative_error > 0.5


def test_chapter5_landau_seeded_parent_binodal_residual_preserves_common_tangent_gap():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_parent_binodal_residual,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_seeded_parent_binodal_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        target_reduced_distance=0.01,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.modal_root.converged
    assert diagnostic.residual_kind == "landau_seeded_common_tangent_gap"
    assert diagnostic.seed_to_root_relative_error < 0.15
    assert diagnostic.combined.modal.max_abs_residual < 1e-8
    assert diagnostic.combined.binodal.residual.max_lever_rule_residual < 1e-12
    assert diagnostic.combined.binodal.residual.max_chemical_potential_residual > 1e-6
    assert abs(diagnostic.combined.binodal.residual.pressure_residual) > 1e-6
    assert diagnostic.fractionation_ratio > 1.0


def test_chapter5_landau_seeded_low_order_root_closes_with_required_linear_channel():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_low_order_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_seeded_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        target_reduced_distance=0.01,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.root.converged
    assert diagnostic.modal_root.converged
    assert diagnostic.modal_root.residual.max_abs_residual < 1e-8
    assert diagnostic.residual_kind == "landau_seeded_low_order_projection_root"
    assert diagnostic.seed_to_root_relative_error < 0.15
    assert diagnostic.root.aggregate_density > 0.0
    assert abs(diagnostic.root.residual.pressure_residual) < 1e-12
    assert abs(diagnostic.root.residual.global_molecule_residual) < 1e-12
    assert np.max(
        np.abs(diagnostic.root.residual.chemical_potential_projection.coefficients)
    ) < 1e-10
    assert diagnostic.full_length_mu_gap < 1e-10
    assert diagnostic.root.nematic_linear_shift > 1e-7
    assert diagnostic.fractionation_ratio > 1.0


def test_chapter5_reduced_landau_low_order_root_uses_fixed_amplitude_seed():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_reduced_landau_low_order_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.residual_kind == "reduced_landau_low_order_projection_root"
    assert diagnostic.reduced_point.converged
    assert diagnostic.root.converged
    assert diagnostic.reduced_point.max_abs_residual < 1e-10
    assert abs(diagnostic.root.residual.pressure_residual) < 1e-12
    assert abs(diagnostic.root.residual.global_molecule_residual) < 1e-12
    assert diagnostic.projected_mu_gap < 1e-10
    assert diagnostic.full_length_mu_gap < 1e-10
    assert diagnostic.root.nematic_linear_shift > 1e-7
    assert diagnostic.fractionation_ratio > 1.0
    assert "required length channel" in diagnostic.interpretation


def test_chapter5_reduced_landau_kN_maps_to_standard_state_mechanism_target():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_reduced_landau_kN_standard_state_target,
        diagnose_chapter5_reduced_landau_low_order_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    root = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    target = diagnose_chapter5_reduced_landau_kN_standard_state_target(
        root,
        beta=1.0,
    )

    assert target.mechanism_kind == "reduced_landau_nematic_standard_state_kN_target"
    assert target.free_energy_form == "F_mech,N = k_N sum_l l rho_l^N"
    assert np.isclose(target.required_nematic_linear_shift, root.root.nematic_linear_shift)
    assert np.isclose(target.required_standard_state_shift, root.root.nematic_linear_shift)
    assert abs(target.pressure_shift) < 1e-14
    assert target.max_replayed_residual < 1e-10
    assert target.baseline_channel_is_pressure_neutral
    assert "standard-state" in target.interpretation


def test_chapter5_reduced_landau_kN_derives_from_two_state_binding_partition():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_reduced_landau_kN_binding_partition_target,
        diagnose_chapter5_reduced_landau_kN_standard_state_target,
        diagnose_chapter5_reduced_landau_low_order_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    root = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    standard = diagnose_chapter5_reduced_landau_kN_standard_state_target(
        root,
        beta=1.0,
    )
    partition = diagnose_chapter5_reduced_landau_kN_binding_partition_target(
        standard,
        activity=100.0,
        isotropic_binding_constant=0.01,
    )

    assert partition.mechanism_kind == "two_state_binding_standard_state_target"
    assert partition.model_form == "Delta J_N = log[(1 + K_I a)/(1 + K_N a)]"
    assert partition.nematic_binding_constant < partition.isotropic_binding_constant
    assert 0.999 < partition.binding_constant_ratio < 1.0
    assert partition.nematic_site_grand_potential > partition.isotropic_site_grand_potential
    assert abs(partition.standard_state_shift_residual) < 1e-12
    assert partition.replayed_residual_matches_standard_target
    assert "two-state binding partition function" in partition.interpretation


def test_chapter5_reduced_landau_kN_derives_order_coupled_binding_penalty():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_reduced_landau_kN_binding_partition_target,
        diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target,
        diagnose_chapter5_reduced_landau_kN_standard_state_target,
        diagnose_chapter5_reduced_landau_low_order_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    root = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    standard = diagnose_chapter5_reduced_landau_kN_standard_state_target(
        root,
        beta=1.0,
    )
    partition = diagnose_chapter5_reduced_landau_kN_binding_partition_target(
        standard,
        activity=100.0,
        isotropic_binding_constant=0.01,
    )
    order = diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target(
        partition,
        grid=grid,
    )

    assert order.mechanism_kind == "order_coupled_binding_penalty_target"
    assert order.binding_law == "ln K_alpha = ln K0 - chi S_alpha"
    assert order.isotropic_order_parameter == 0.0
    assert order.nematic_order_parameter > 0.0
    assert order.order_parameter_gap > 0.0
    assert order.required_order_binding_penalty > 0.0
    assert np.isclose(
        order.reconstructed_binding_constant_ratio,
        partition.binding_constant_ratio,
    )
    assert abs(order.binding_ratio_residual) < 1e-12
    assert abs(order.standard_state_shift_residual) < 1e-12
    assert "order-coupled binding penalty" in order.interpretation


def test_chapter5_reduced_landau_kN_derives_order_coupled_site_free_energy():
    from chromonic.chapter5_residual import (
        derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy,
        diagnose_chapter5_reduced_landau_kN_binding_partition_target,
        diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target,
        diagnose_chapter5_reduced_landau_kN_standard_state_target,
        diagnose_chapter5_reduced_landau_low_order_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    root = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    standard = diagnose_chapter5_reduced_landau_kN_standard_state_target(
        root,
        beta=1.0,
    )
    partition = diagnose_chapter5_reduced_landau_kN_binding_partition_target(
        standard,
        activity=100.0,
        isotropic_binding_constant=0.01,
    )
    order = diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target(
        partition,
        grid=grid,
    )
    derivation = derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy(
        order,
    )

    assert derivation.source is order
    assert derivation.site_free_energy_form == (
        "x log x + (1 - x) log(1 - x) - x log(K0 a) + chi S x"
    )
    assert np.allclose(derivation.site_stationarity_residuals, 0.0, atol=1e-12)
    assert derivation.nematic_occupancy < derivation.isotropic_occupancy
    assert np.isclose(
        derivation.reconstructed_binding_constant_ratio,
        order.reconstructed_binding_constant_ratio,
    )
    assert abs(derivation.binding_ratio_residual) < 1e-12
    assert abs(derivation.standard_state_shift_residual) < 1e-12
    assert abs(derivation.replayed_residual.max_chemical_potential_residual) < 1e-10
    assert abs(derivation.replayed_residual.pressure_residual) < 1e-12
    assert derivation.pressure_neutral_molecular_channel
    assert derivation.free_energy_minimization_derives_binding_law
    assert "site free energy" in derivation.interpretation


def test_chapter5_reduced_landau_kN_maps_to_crowding_free_volume_cost():
    from chromonic.chapter5_residual import (
        derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy,
        diagnose_chapter5_reduced_landau_kN_binding_partition_target,
        diagnose_chapter5_reduced_landau_kN_crowding_free_volume_cost,
        diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target,
        diagnose_chapter5_reduced_landau_kN_standard_state_target,
        diagnose_chapter5_reduced_landau_low_order_coexistence_root,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    root = diagnose_chapter5_reduced_landau_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        target_fixed_amplitude=0.0027,
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    standard = diagnose_chapter5_reduced_landau_kN_standard_state_target(
        root,
        beta=1.0,
    )
    partition = diagnose_chapter5_reduced_landau_kN_binding_partition_target(
        standard,
        activity=100.0,
        isotropic_binding_constant=0.01,
    )
    order = diagnose_chapter5_reduced_landau_kN_order_coupled_binding_target(
        partition,
        grid=grid,
    )
    site = derive_chapter5_reduced_landau_kN_order_coupled_site_free_energy(
        order,
    )
    crowding = diagnose_chapter5_reduced_landau_kN_crowding_free_volume_cost(
        site,
        crowder_osmotic_pressure=0.25,
        max_excluded_volume_between_phases=0.01,
    )

    assert crowding.source is site
    assert crowding.mechanism_form == (
        "chi = beta_Pi_crowder * delta_excluded_volume_per_order"
    )
    assert np.isclose(crowding.crowder_osmotic_pressure, 0.25)
    assert np.isclose(
        crowding.required_excluded_volume_per_order,
        site.order_binding_penalty / 0.25,
    )
    assert np.isclose(
        crowding.required_excluded_volume_between_phases,
        crowding.required_excluded_volume_per_order
        * site.source.order_parameter_gap,
    )
    assert crowding.required_excluded_volume_between_phases < 0.01
    assert np.isclose(
        crowding.reconstructed_order_binding_penalty,
        site.order_binding_penalty,
    )
    assert abs(crowding.order_binding_penalty_residual) < 1e-12
    assert crowding.feasible_under_volume_bound
    assert crowding.sign == "nematic_binding_weakened_by_crowding_free_volume_cost"
    assert crowding.site_free_energy_replay_preserved
    assert "crowding free-volume cost" in crowding.interpretation


def test_chapter5_landau_seeded_low_order_branch_tracks_required_kN():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert branch.branch_kind == "landau_seeded_low_order_kN_target_branch"
    assert len(branch.points) == 4
    assert all(point.root.converged for point in branch.points)
    assert branch.max_modal_residual < 1e-8
    assert branch.max_projected_mu_gap < 1e-10
    assert branch.max_full_length_mu_gap < 1e-10
    assert np.all(branch.required_nematic_linear_shifts > 0.0)
    assert np.all(np.diff(branch.required_nematic_linear_shifts) > 0.0)
    assert np.all(branch.fractionation_ratios > 1.0)
    assert np.all(np.diff(branch.fractionation_ratios) > 0.0)
    assert branch.linear_shift_slope > 0.0
    assert branch.linear_shift_affine_coefficients.shape == (2,)
    assert branch.linear_shift_affine_coefficients[0] > 0.0
    assert branch.linear_shift_affine_coefficients[1] > 0.0
    assert branch.max_relative_affine_shift_fit_error < 0.05


def test_chapter5_landau_seeded_kN_activity_map_reconstructs_required_shift():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )

    assert activity.map_name == "log_activity_kN_target"
    assert activity.activity_name == "salt_mM"
    assert np.isclose(activity.activities[0], 1.0)
    assert np.isclose(activity.activities[-1], 100.0)
    assert np.all(np.diff(activity.activities) > 0.0)
    assert activity.activity_slope > 0.0
    assert activity.max_reconstructed_kN_error < 1e-18
    assert np.allclose(
        activity.reconstructed_nematic_linear_shifts,
        branch.required_nematic_linear_shifts,
    )
    assert "not a microscopic derivation" in activity.interpretation


def test_chapter5_landau_seeded_kN_activity_replay_replaces_linear_shift():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_activity_replay,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    replay = diagnose_chapter5_landau_seeded_kN_activity_replay(activity)

    assert replay.replay_kind == "molecular_free_energy_linear_length_replay"
    assert len(replay.points) == len(activity.points)
    assert replay.max_replayed_residual < 1e-10
    assert replay.max_pressure_residual < 1e-12
    assert replay.max_global_molecule_residual < 1e-12
    assert replay.max_phase_fraction_residual == 0.0
    assert np.allclose(
        replay.replayed_nematic_linear_shifts,
        branch.required_nematic_linear_shifts,
    )
    assert "F_mech" in replay.interpretation


def test_chapter5_landau_seeded_kN_counterion_equivalent_is_small_and_feasible():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )

    assert equivalent.sign_convention == "Delta k_N = -nu log(a_ref/a)"
    assert np.isclose(
        equivalent.effective_released_counterions_per_monomer,
        activity.activity_slope,
    )
    assert 0.0 < equivalent.effective_released_counterions_per_monomer < 1e-5
    assert equivalent.required_bound_fraction_drop_per_site < 1e-5
    assert 0.0 < equivalent.nematic_bound_fraction < equivalent.isotropic_bound_fraction
    assert equivalent.binding_constant_ratio < 1.0
    assert equivalent.baseline_requires_separate_channel
    assert equivalent.feasible


def test_chapter5_landau_seeded_two_channel_kN_replay_splits_baseline_and_release():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)

    assert replay.replay_kind == "baseline_plus_counterion_release_kN_replay"
    assert np.isclose(replay.baseline_nematic_linear_shift, activity.baseline_nematic_linear_shift)
    assert np.isclose(
        replay.effective_released_counterions_per_monomer,
        equivalent.effective_released_counterions_per_monomer,
    )
    assert np.allclose(
        replay.baseline_nematic_linear_shifts + replay.release_nematic_linear_shifts,
        branch.required_nematic_linear_shifts,
    )
    assert replay.max_replayed_residual < 1e-10
    assert replay.max_pressure_residual < 1e-12
    assert replay.max_release_channel_pressure < 1e-14
    assert replay.max_baseline_channel_pressure < 1e-14


def test_chapter5_landau_seeded_two_channel_kN_derivative_ledger_splits_terms():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)

    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)

    assert ledger.ledger_kind == "baseline_plus_release_derivative_contribution_ledger"
    assert len(ledger.points) == len(replay.points)
    assert ledger.max_combined_shift_error < 1e-14
    assert ledger.max_abs_pressure_shift < 1e-14

    high_activity = ledger.points[-1]
    assert high_activity.baseline_contribution.name == "baseline_molecular_length_channel"
    assert high_activity.release_contribution.name == "counterion_release_length_channel"
    assert high_activity.baseline_contribution.free_energy_density > 0.0
    assert high_activity.release_contribution.free_energy_density > 0.0
    assert np.allclose(
        high_activity.combined_chemical_potential_shifts,
        high_activity.source.total_nematic_linear_shift * high_activity.lengths,
    )


def test_chapter5_landau_seeded_baseline_kN_maps_to_standard_state_stacking_shift():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    base_stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=beta,
        stacking_energy=base_stacking_energy,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)

    stacking = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
    )

    assert stacking.mechanism_kind == "nematic_standard_state_stacking_baseline"
    assert np.isclose(
        stacking.beta_effective_stacking_shift,
        ledger.source.baseline_nematic_linear_shift,
    )
    assert np.isclose(
        stacking.effective_stacking_energy_shift,
        ledger.source.baseline_nematic_linear_shift / beta,
    )
    assert stacking.effective_stacking_energy > base_stacking_energy
    assert stacking.max_baseline_shift_error < 1e-14
    assert stacking.max_abs_pressure_shift < 1e-14
    assert all(
        point.stacking_contribution.name
        == "nematic_standard_state_stacking_length_channel"
        for point in stacking.points
    )
    assert np.allclose(
        stacking.points[-1].stacking_contribution.chemical_potential_shifts,
        ledger.points[-1].baseline_contribution.chemical_potential_shifts,
    )


def test_chapter5_landau_seeded_activity_stacking_response_replays_total_kN():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    base_stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=beta,
        stacking_energy=base_stacking_energy,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
    )

    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)

    assert response.response_kind == "activity_dependent_nematic_stacking_response"
    assert np.isclose(
        response.baseline_stacking_shift,
        ledger.source.baseline_nematic_linear_shift / beta,
    )
    assert np.isclose(
        response.log_activity_stacking_slope,
        equivalent.effective_released_counterions_per_monomer / beta,
    )
    assert response.max_total_shift_error < 1e-14
    assert response.max_abs_pressure_shift < 1e-14
    assert response.max_replayed_residual < 1e-10
    assert np.allclose(
        response.beta_effective_stacking_shifts,
        ledger.source.total_nematic_linear_shifts,
    )
    assert response.points[-1].effective_stacking_energy > response.points[0].effective_stacking_energy
    assert np.allclose(
        response.points[-1].stacking_contribution.chemical_potential_shifts,
        ledger.points[-1].combined_chemical_potential_shifts,
    )


def test_chapter5_landau_seeded_activity_phase_diagram_replay_exposes_fractionation():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    base_stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=beta,
        stacking_energy=base_stacking_energy,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)

    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)

    assert phase.replay_kind == "activity_stacking_low_order_phase_diagram_replay"
    assert len(phase.points) == len(response.points)
    assert np.allclose(phase.activities, response.activities)
    assert np.allclose(
        phase.effective_stacking_energies,
        response.effective_stacking_energies,
    )
    assert np.allclose(phase.fractionation_ratios, branch.fractionation_ratios)
    assert phase.max_replayed_residual < 1e-10
    assert phase.max_total_shift_error < 1e-14
    assert phase.points[-1].activity == response.points[-1].activity
    assert np.isclose(
        phase.points[-1].nematic_mean_length / phase.points[-1].isotropic_mean_length,
        phase.points[-1].fractionation_ratio,
    )
    assert phase.points[-1].fractionation_ratio > phase.points[0].fractionation_ratio
    assert phase.points[-1].phase_fraction == 0.37
    assert phase.points[-1].aggregate_density > 0.0


def test_chapter5_landau_seeded_activity_parent_binodal_seed_closes_lever_rule():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    base_stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=beta,
        stacking_energy=base_stacking_energy,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)

    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)

    assert seed.seed_kind == "activity_stacking_parent_binodal_seed"
    assert len(seed.points) == len(phase.points)
    assert seed.max_lever_rule_residual < 1e-14
    assert seed.max_global_molecule_residual < 1e-12
    assert seed.max_corrected_chemical_potential_residual < 1e-10
    assert seed.max_abs_pressure_residual < 1e-12
    assert np.allclose(seed.activities, phase.activities)
    assert np.all(seed.parent_molecule_densities > 0.0)
    assert np.allclose(seed.parent_molecule_densities, 2.0)
    assert np.all(seed.points[-1].parent_aggregate_densities > 0.0)
    assert np.allclose(
        seed.points[-1].parent_aggregate_densities,
        seed.points[-1].residual.parent_aggregate_densities,
    )
    assert np.isclose(
        seed.points[-1].corrected_chemical_potential_residuals[0],
        seed.points[-1].residual.chemical_potential_residuals[0]
        - seed.points[-1].beta_effective_stacking_shift,
    )


def test_chapter5_landau_seeded_activity_parent_binodal_log_state_seed_matches_layout():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=beta,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=beta,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)

    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)

    assert log_seed.seed_kind == "activity_stacking_parent_binodal_log_state_seed"
    assert len(log_seed.points) == len(seed.points)
    assert log_seed.max_abs_residual < 1e-10
    assert log_seed.max_vector_reconstruction_error == 0.0
    last = log_seed.points[-1]
    length_count = last.lengths.size
    assert last.state_vector.shape == (2 * length_count + 1,)
    assert last.residual_vector.shape == (2 * length_count + 1,)
    assert np.allclose(
        np.exp(last.log_isotropic_aggregate_densities),
        seed.points[-1].isotropic_aggregate_densities,
    )
    assert np.allclose(
        np.exp(last.log_nematic_aggregate_densities),
        seed.points[-1].nematic_aggregate_densities,
    )
    assert np.isclose(last.nematic_fraction, seed.points[-1].residual.nematic_fraction)
    assert np.allclose(
        last.residual_vector[:length_count],
        seed.points[-1].corrected_chemical_potential_residuals,
    )
    assert np.isclose(
        last.residual_vector[length_count],
        seed.points[-1].pressure_residual,
    )
    assert np.allclose(
        last.residual_vector[length_count + 1 :],
        seed.points[-1].residual.lever_rule_residuals,
    )


def test_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)

    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )

    assert tangent.tangent_kind == "activity_parent_log_state_secant_tangent"
    assert len(tangent.intervals) == len(log_seed.points) - 1
    assert tangent.max_endpoint_state_reconstruction_error < 1e-14
    assert tangent.max_endpoint_residual_reconstruction_error < 1e-20
    assert tangent.max_abs_state_tangent > 0.0
    assert np.all(tangent.fractionation_tangents > 0.0)
    first = tangent.intervals[0]
    assert first.state_tangent.shape == log_seed.points[0].state_vector.shape
    assert first.residual_tangent.shape == log_seed.points[0].residual_vector.shape
    assert first.delta_log_activity > 0.0


def test_chapter5_landau_seeded_activity_parent_log_state_predictor_interpolates_state():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )

    interval = tangent.intervals[1]
    target_activity = float(np.sqrt(interval.start.activity * interval.end.activity))
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=target_activity,
        interval_index=1,
    )
    endpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=interval.end.activity,
        interval_index=1,
    )

    assert midpoint.prediction_kind == "activity_parent_log_state_secant_prediction"
    assert np.isclose(midpoint.interpolation_fraction, 0.5)
    assert midpoint.state_size == midpoint.residual_size == 25
    assert midpoint.length_count == 12
    assert np.all(midpoint.predicted_isotropic_aggregate_densities > 0.0)
    assert np.all(midpoint.predicted_nematic_aggregate_densities > 0.0)
    assert 0.0 < midpoint.predicted_nematic_fraction < 1.0
    assert np.isclose(
        midpoint.predicted_state_vector[-1],
        midpoint.predicted_nematic_fraction_logit,
    )
    assert np.allclose(
        midpoint.predicted_state_vector[: midpoint.length_count],
        np.log(midpoint.predicted_isotropic_aggregate_densities),
    )
    assert np.allclose(
        midpoint.predicted_state_vector[
            midpoint.length_count : 2 * midpoint.length_count
        ],
        np.log(midpoint.predicted_nematic_aggregate_densities),
    )
    assert midpoint.max_abs_predicted_residual <= max(
        interval.start.max_abs_residual,
        interval.end.max_abs_residual,
    ) + 1e-10
    assert endpoint.max_endpoint_state_error < 1e-14
    assert endpoint.max_endpoint_residual_error < 1e-20
    assert np.allclose(endpoint.predicted_state_vector, interval.end.state_vector)
    assert np.allclose(endpoint.predicted_residual_vector, interval.end.residual_vector)


def test_chapter5_landau_seeded_activity_parent_log_state_residual_replay_uses_true_evaluator():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )

    interval = tangent.intervals[1]
    endpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=interval.end.activity,
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )

    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            endpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )

    assert (
        residual_replay.replay_kind
        == "activity_parent_log_state_true_residual_replay"
    )
    assert np.isclose(residual_replay.parent_prediction_fraction, 1.0)
    assert np.isclose(
        residual_replay.beta_effective_stacking_shift,
        interval.end.source.beta_effective_stacking_shift,
    )
    assert residual_replay.state_size == residual_replay.residual_size == 25
    assert residual_replay.max_abs_corrected_residual < 1e-10
    assert residual_replay.max_abs_raw_residual > residual_replay.max_abs_corrected_residual
    assert residual_replay.corrected.residual.max_lever_rule_residual < 1e-14
    assert np.allclose(
        residual_replay.corrected.residual_vector,
        endpoint.predicted_residual_vector,
        atol=1e-12,
    )


def test_chapter5_landau_seeded_activity_parent_log_state_corrector_reduces_midpoint_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )

    interval = tangent.intervals[1]
    target_activity = float(np.sqrt(interval.start.activity * interval.end.activity))
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=target_activity,
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            midpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )

    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        residual_replay,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        tolerance=1e-7,
        max_iterations=15,
    )

    assert correction.correction_kind == "activity_parent_log_state_fixed_odf_newton"
    assert correction.initial_max_abs_residual > 1e-3
    assert correction.final_max_abs_residual < 1e-6
    assert correction.residual_reduction_factor > 1e4
    assert correction.root.converged
    assert correction.root.iterations > 0
    assert correction.boundary_hit
    assert correction.corrected_nematic_fraction > 1.0 - 1e-8
    assert correction.distance_to_nearest_phase_boundary < 1e-8
    assert correction.max_lever_rule_residual < 1e-6
    assert correction.max_state_update > 0.0


def test_chapter5_landau_seeded_activity_parent_corrector_routes_to_cloud_shadow():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    interval = tangent.intervals[1]
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(np.sqrt(interval.start.activity * interval.end.activity)),
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            midpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )
    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        residual_replay,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        tolerance=1e-7,
        max_iterations=15,
    )

    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )

    assert boundary.boundary_kind == "activity_parent_corrector_cloud_shadow_boundary"
    assert boundary.collapse.boundary_hit
    assert boundary.collapse.majority_phase == "nematic"
    assert boundary.collapse.recommended_next_problem == "isotropic_shadow_from_nematic_cloud"
    assert boundary.cloud_shadow.problem == "isotropic_shadow_from_nematic_cloud"
    assert boundary.cloud_shadow.cloud_phase == "nematic"
    assert boundary.cloud_shadow.shadow_phase == "isotropic"
    assert boundary.cloud_shadow.max_abs_residual < 1e-6
    assert boundary.cloud_shadow.max_parent_cloud_distribution_residual < 1e-6
    assert np.isclose(boundary.cloud_shadow.pressure_residual, -correction.pressure_residual)
    assert boundary.next_problem == "explicit_cloud_shadow_continuation"


def test_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap_dominates():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    interval = tangent.intervals[1]
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(np.sqrt(interval.start.activity * interval.end.activity)),
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            midpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )
    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        residual_replay,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        tolerance=1e-7,
        max_iterations=15,
    )
    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )

    gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
        boundary
    )

    assert gap.gap_kind == "activity_cloud_shadow_stationarity_gap"
    assert gap.cloud_shadow_residual_size == 13
    assert gap.cloud_stationarity_size == 12
    assert gap.shadow_stationarity_size == 12
    assert gap.residual_vector.shape == (37,)
    assert np.allclose(
        gap.residual_vector[: gap.cloud_shadow_residual_size],
        boundary.cloud_shadow.residual_vector,
    )
    assert gap.max_abs_cloud_shadow_residual < 1e-6
    assert gap.max_abs_stationarity_residual > 1.0
    assert gap.max_abs_residual == gap.max_abs_stationarity_residual
    assert gap.stationarity_dominates
    assert gap.next_problem == "target_activity_modal_odf_update"


def test_chapter5_landau_seeded_activity_cloud_shadow_modal_update_reports_remaining_gap():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update,
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    interval = tangent.intervals[1]
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(np.sqrt(interval.start.activity * interval.end.activity)),
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            midpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )
    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        residual_replay,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        tolerance=1e-7,
        max_iterations=15,
    )
    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )
    gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
        boundary
    )

    update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
        gap,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        tolerance=1e-9,
        max_iterations=20,
    )

    assert update.update_kind == "activity_cloud_shadow_single_phase_modal_update"
    assert update.cloud_phase == "nematic"
    assert update.modal_root.converged
    assert update.modal_root.residual.max_abs_residual < 1e-8
    assert update.updated_cloud_stationarity_residual > 1.0
    assert update.retained_shadow_stationarity_residual > 1.0
    assert update.stationarity_reduction_factor > 0.0
    assert update.max_abs_updated_joint_residual == max(
        gap.max_abs_cloud_shadow_residual,
        update.updated_cloud_stationarity_residual,
        update.retained_shadow_stationarity_residual,
    )
    assert update.next_problem == "coupled_cloud_shadow_modal_corrector"


def test_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual_blocks():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update,
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap,
        diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    interval = tangent.intervals[1]
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(np.sqrt(interval.start.activity * interval.end.activity)),
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            midpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )
    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        residual_replay,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        tolerance=1e-7,
        max_iterations=15,
    )
    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )
    gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
        boundary
    )
    update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
        gap,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        tolerance=1e-9,
        max_iterations=20,
    )

    residual = diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual(
        update
    )

    assert residual.residual_kind == "coupled_cloud_shadow_modal_residual"
    assert residual.cloud_shadow_residual_size == 13
    assert residual.modal_residual_size == 5
    assert residual.cloud_stationarity_size == 12
    assert residual.shadow_stationarity_size == 12
    assert residual.residual_vector.shape == (42,)
    assert np.allclose(
        residual.residual_vector[: residual.cloud_shadow_residual_size],
        residual.cloud_shadow_residual_vector,
    )
    modal_start = residual.cloud_shadow_residual_size
    modal_stop = modal_start + residual.modal_residual_size
    assert np.allclose(
        residual.residual_vector[modal_start:modal_stop],
        update.modal_root.residual.vector,
    )
    assert residual.max_abs_modal_residual < 1e-8
    assert residual.max_abs_stationarity_residual > 1.0
    assert residual.max_abs_residual == np.max(np.abs(residual.residual_vector))
    assert residual.next_problem == "newton_solve_coupled_cloud_shadow_modal_residual"


def test_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton_step_descends():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update,
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap,
        diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton_step,
        diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    interval = tangent.intervals[1]
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(np.sqrt(interval.start.activity * interval.end.activity)),
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            midpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )
    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        residual_replay,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        tolerance=1e-7,
        max_iterations=15,
    )
    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )
    gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
        boundary
    )
    update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
        gap,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        tolerance=1e-9,
        max_iterations=20,
    )
    residual = diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual(
        update
    )

    step = diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton_step(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
    )

    assert step.step_kind == "coupled_cloud_shadow_modal_gauss_newton_step"
    assert step.state_size == 29
    assert step.residual_size == 42
    assert step.jacobian_shape == (42, 29)
    assert np.isclose(step.initial_max_abs_residual, residual.max_abs_residual)
    assert step.accepted
    assert step.accepted_damping <= 1.0
    assert step.accepted_max_abs_residual < step.initial_max_abs_residual
    assert step.residual_reduction_factor > 1.0
    assert step.next_problem == "iterate_coupled_cloud_shadow_modal_newton"


def test_chapter5_landau_seeded_activity_scaled_coupled_cloud_shadow_modal_step_balances_blocks():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update,
        diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap,
        diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton_step,
        diagnose_chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton,
        diagnose_chapter5_landau_seeded_activity_scaled_coupled_cloud_shadow_modal_gauss_newton_step,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    interval = tangent.intervals[1]
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(np.sqrt(interval.start.activity * interval.end.activity)),
        interval_index=1,
    )
    low_order = interval.end.source
    while not hasattr(low_order, "modal_root"):
        low_order = low_order.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    residual_replay = (
        diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
            midpoint,
            isotropic_diagnostic=isotropic_diagnostic,
            nematic_diagnostic=nematic_diagnostic,
        )
    )
    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        residual_replay,
        isotropic_diagnostic=isotropic_diagnostic,
        nematic_diagnostic=nematic_diagnostic,
        tolerance=1e-7,
        max_iterations=15,
    )
    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )
    gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
        boundary
    )
    update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
        gap,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        tolerance=1e-9,
        max_iterations=20,
    )
    unscaled = diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_gauss_newton_step(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
    )

    scaled = diagnose_chapter5_landau_seeded_activity_scaled_coupled_cloud_shadow_modal_gauss_newton_step(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
    )

    assert scaled.step_kind == "scaled_coupled_cloud_shadow_modal_gauss_newton_step"
    assert scaled.state_size == 29
    assert scaled.residual_size == 42
    assert scaled.jacobian_shape == (42, 29)
    assert scaled.accepted
    assert scaled.initial_scaled_max_abs_residual == 1.0
    assert scaled.accepted_scaled_max_abs_residual < 1.0
    assert scaled.scaled_residual_reduction_factor > 1.0
    assert scaled.accepted_result.max_abs_cloud_shadow_residual <= (
        scaled.initial.max_abs_cloud_shadow_residual
    )
    assert unscaled.accepted_result.max_abs_residual < unscaled.initial_max_abs_residual
    assert scaled.next_problem == "iterate_scaled_coupled_cloud_shadow_modal_newton"

    iteration = diagnose_chapter5_landau_seeded_activity_iterated_scaled_coupled_cloud_shadow_modal_gauss_newton(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )

    assert iteration.iteration_kind == "iterated_scaled_coupled_cloud_shadow_modal_gauss_newton"
    assert iteration.state_size == 29
    assert iteration.residual_size == 42
    assert iteration.iterations <= 4
    assert iteration.accepted_steps >= 1
    assert len(iteration.scaled_residual_history) == iteration.iterations + 1
    assert iteration.scaled_residual_history[0] == 1.0
    assert iteration.scaled_residual_history[-1] < iteration.scaled_residual_history[0]
    assert np.all(np.diff(iteration.scaled_residual_history) <= 1e-12)
    assert iteration.final.max_abs_residual <= iteration.initial.max_abs_residual
    assert iteration.converged
    assert iteration.scaled_residual_history[-1] < 1e-6
    assert iteration.final.max_abs_cloud_shadow_residual < 1e-8
    assert iteration.final.max_abs_modal_residual < 1e-8
    assert iteration.next_problem == "continue_scaled_newton_or_continuation"


def test_chapter5_landau_seeded_activity_iterated_scaled_continuation_reports_fractionation():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_dense_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_dense_binodal_fractionation_table,
        diagnose_chapter5_landau_seeded_activity_bidirectional_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )

    continuation = diagnose_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )

    assert continuation.continuation_kind == "iterated_scaled_activity_cloud_shadow_modal_continuation"
    assert len(continuation.points) == 2
    assert continuation.activity_values.shape == (2,)
    assert np.all(np.diff(continuation.activity_values) > 0.0)
    assert continuation.fractionation_ratios.shape == (2,)
    assert np.all(continuation.fractionation_ratios > 1.0)
    assert np.all(np.diff(continuation.fractionation_ratios) > 0.0)
    assert continuation.max_final_scaled_residual < 1e-3
    assert continuation.max_final_cloud_shadow_residual < 1e-8
    assert continuation.max_final_modal_residual < 1e-8
    assert any(point.iteration.converged for point in continuation.points)
    assert all(point.final_scaled_residual < 1e-3 for point in continuation.points)
    assert all(point.cloud_aggregate_densities.shape == (12,) for point in continuation.points)
    assert all(point.shadow_aggregate_densities.shape == (12,) for point in continuation.points)
    assert continuation.next_problem == "continue_activity_cloud_shadow_modal_branch"

    predictor = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )

    assert predictor.continuation_kind == "predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
    assert np.allclose(predictor.activity_values, continuation.activity_values)
    assert predictor.max_final_scaled_residual <= continuation.max_final_scaled_residual
    assert predictor.points[-1].final_scaled_residual < continuation.points[-1].final_scaled_residual
    assert predictor.points[-1].iteration.initial_state_source == "previous_corrected_delta_state"
    assert predictor.next_problem == "extend_predictor_corrector_activity_branch"

    dense = diagnose_chapter5_landau_seeded_activity_dense_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=5,
    )

    assert dense.continuation_kind == "dense_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
    assert dense.attempted_interval_indices == tuple(range(len(tangent.intervals)))
    assert dense.rejected_interval_indices == (0,)
    assert len(dense.points) == len(tangent.intervals) - 1
    assert np.all(np.diff(dense.activity_values) > 0.0)
    assert np.all(np.diff(dense.fractionation_ratios) > 0.0)
    assert dense.max_final_scaled_residual < 1e-6
    assert all(point.iteration.converged for point in dense.points)
    assert dense.points[0].iteration.initial_state_source == "local_update_state"
    assert all(
        point.iteration.initial_state_source == "previous_corrected_delta_state"
        for point in dense.points[1:]
    )
    assert dense.next_problem == "reconstruct_activity_binodal_phase_diagram"

    table = diagnose_chapter5_landau_seeded_activity_dense_binodal_fractionation_table(
        dense
    )

    assert table.table_kind == "activity_binodal_fractionation_table"
    assert table.attempted_interval_indices == dense.attempted_interval_indices
    assert table.rejected_interval_indices == dense.rejected_interval_indices
    assert len(table.rows) == len(dense.points)
    assert np.allclose(table.activity_values, dense.activity_values)
    assert np.all(np.diff(table.fractionation_ratios) > 0.0)
    assert table.max_final_scaled_residual == dense.max_final_scaled_residual
    assert table.max_final_scaled_residual < 1e-6
    assert all(row.isotropic_aggregate_densities.shape == (12,) for row in table.rows)
    assert all(row.nematic_aggregate_densities.shape == (12,) for row in table.rows)
    assert all(row.nematic_mean_length > row.isotropic_mean_length for row in table.rows)
    assert np.allclose(
        table.fractionation_ratios,
        [row.fractionation_ratio for row in table.rows],
    )
    assert table.next_problem == "render_activity_binodal_fractionation_phase_diagram"

    recovered = diagnose_chapter5_landau_seeded_activity_bidirectional_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=6,
    )

    assert recovered.continuation_kind == "bidirectional_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
    assert recovered.attempted_interval_indices == tuple(range(len(tangent.intervals)))
    assert recovered.rejected_interval_indices == ()
    assert len(recovered.points) == len(tangent.intervals)
    assert np.all(np.diff(recovered.activity_values) > 0.0)
    assert np.all(np.diff(recovered.fractionation_ratios) > 0.0)
    assert recovered.max_final_scaled_residual < 1e-6
    assert all(point.iteration.converged for point in recovered.points)
    assert recovered.points[0].iteration.initial_state_source == "previous_corrected_delta_state"
    assert recovered.next_problem == "render_activity_binodal_fractionation_phase_diagram"


def test_chapter5_activity_binodal_residual_vector_appends_lever_rule_block():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_binodal_residual_vector,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    point = continuation.points[0]
    cloud_fraction = point.cloud_aggregate_densities / np.sum(
        point.cloud_aggregate_densities
    )
    shadow_fraction = point.shadow_aggregate_densities / np.sum(
        point.shadow_aggregate_densities
    )
    parent = 0.5 * (cloud_fraction + shadow_fraction)

    residual = diagnose_chapter5_landau_seeded_activity_binodal_residual_vector(
        point,
        parent_number_fractions=parent,
    )

    assert residual.residual_kind == "activity_cloud_shadow_modal_binodal_residual_vector"
    assert residual.block_labels == (
        "cloud_shadow",
        "modal_self_consistency",
        "cloud_stationarity",
        "shadow_stationarity",
        "lever_rule",
    )
    assert residual.residual_vector.size == point.iteration.final.residual_vector.size + 12
    assert np.allclose(
        residual.coupled_residual_vector,
        point.iteration.final.residual_vector,
    )
    assert np.allclose(
        residual.lever_rule_residuals,
        residual.reconstructed_parent_fractions - parent,
    )
    assert residual.max_abs_lever_rule_residual < 1e-10
    assert abs(residual.phase_fraction_candidate - 0.5) < 1e-4
    assert residual.max_abs_residual == max(
        point.iteration.final.max_abs_residual,
        residual.max_abs_lever_rule_residual,
    )
    assert residual.next_problem == "solve_activity_binodal_unknowns_with_modal_residual_vector"


def test_chapter5_targeted_predictor_corrected_continuation_accepts_arbitrary_activity():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    interval = tangent.intervals[1]
    target_log_activity = (
        interval.log_activity_start
        + 0.4 * (interval.log_activity_end - interval.log_activity_start)
    )
    target_activity = float(np.exp(target_log_activity))

    continuation = diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        target_activities=(target_activity,),
        interval_indices=(1,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=5,
    )

    assert continuation.continuation_kind == (
        "targeted_predictor_corrected_scaled_activity_cloud_shadow_modal_continuation"
    )
    assert len(continuation.points) == 1
    assert np.isclose(continuation.activity_values[0], target_activity)
    assert continuation.points[0].interval_index == 1
    assert continuation.max_final_scaled_residual < 1e-6
    assert continuation.max_final_cloud_shadow_residual < 1e-8
    assert continuation.max_final_modal_residual < 1e-8
    assert continuation.next_problem == "evaluate_targeted_parent_activity_seed"


def test_chapter5_targeted_parent_activity_corrector_scan_selects_best_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )

    scan = diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan(
        tangent,
        parent_number_fractions=parent,
        phase_fraction_seed=interpolation.best_phase_fraction,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        target_activities=(
            interpolation.best_activity * 0.9,
            interpolation.best_activity,
        ),
        interval_indices=(2, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )

    assert scan.scan_kind == "targeted_parent_activity_corrector_scan"
    assert len(scan.points) == 2
    assert scan.target_activities.shape == (2,)
    assert scan.best_point is scan.points[scan.best_index]
    assert scan.best_lever_rule_residual == np.min(scan.lever_rule_residuals)
    assert scan.best_augmented_residual == scan.best_point.augmented_final_max_abs_residual
    assert scan.best_target_activity in scan.target_activities
    assert np.all(scan.lever_rule_residuals > 0.0)
    assert scan.next_problem == "root_solve_activity_with_external_parent_lever_rule"


def test_chapter5_targeted_parent_activity_phase_grid_reports_balanced_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_targeted_parent_activity_phase_corrector_grid,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )

    grid_scan = diagnose_chapter5_landau_seeded_targeted_parent_activity_phase_corrector_grid(
        tangent,
        parent_number_fractions=parent,
        phase_fraction_seeds=(0.45, interpolation.best_phase_fraction),
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        target_activities=(
            interpolation.best_activity,
            1.1 * interpolation.best_activity,
        ),
        interval_indices=(2, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )

    assert grid_scan.grid_kind == "targeted_parent_activity_phase_corrector_grid"
    assert len(grid_scan.scans) == 2
    assert grid_scan.point_count == 4
    assert grid_scan.balanced_residuals.shape == (2, 2)
    assert grid_scan.best_scan is grid_scan.scans[grid_scan.best_phase_seed_index]
    assert np.isclose(
        grid_scan.best_balanced_residual,
        np.min(grid_scan.balanced_residuals),
    )
    assert grid_scan.best_lever_rule_residual == grid_scan.best_point.augmented_final_lever_rule_residual
    assert grid_scan.best_coupled_residual == grid_scan.best_point.augmented_final_coupled_residual
    assert grid_scan.next_problem == "solve_joint_activity_phase_parent_residual"


def test_chapter5_outer_activity_phase_gauss_newton_step_reports_jacobian_and_candidate():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_outer_activity_phase_gauss_newton_step,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )

    step = diagnose_chapter5_landau_seeded_outer_activity_phase_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )

    assert step.step_kind == "outer_activity_phase_gauss_newton_step"
    assert step.initial_unknown_vector.shape == (2,)
    assert step.jacobian_shape == (step.initial_residual_vector.size, 2)
    assert step.step_vector.shape == (2,)
    assert step.accepted_unknown_vector.shape == (2,)
    assert step.accepted_balanced_residual <= step.initial_balanced_residual
    assert step.accepted_lever_rule_residual <= step.accepted_balanced_residual
    assert step.accepted_coupled_residual <= step.accepted_balanced_residual
    assert 0.0 < step.accepted_phase_fraction_seed < 1.0
    assert step.next_problem == "iterate_outer_activity_phase_parent_root"


def test_chapter5_bounded_outer_activity_phase_gauss_newton_step_stays_interior():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_bounded_outer_activity_phase_gauss_newton_step,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )

    step = diagnose_chapter5_landau_seeded_bounded_outer_activity_phase_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_bounds=(0.05, 0.95),
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )

    assert step.step_kind == "bounded_outer_activity_phase_gauss_newton_step"
    assert 0.05 <= step.accepted_phase_fraction_seed <= 0.95
    assert step.accepted_balanced_residual <= step.initial_balanced_residual
    assert step.accepted_damping > 0.0
    assert step.step_accepted
    assert step.next_problem == "iterate_bounded_outer_activity_phase_parent_root"


def test_chapter5_phase_anchored_outer_activity_phase_step_adds_anchor_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_phase_anchored_outer_activity_phase_gauss_newton_step,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )

    step = diagnose_chapter5_landau_seeded_phase_anchored_outer_activity_phase_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )

    assert step.step_kind == "phase_anchored_outer_activity_phase_gauss_newton_step"
    assert step.initial_residual_vector.size == step.initial_scan.best_point.augmented.final.residual_vector.size + 1
    assert step.jacobian_shape == (step.initial_residual_vector.size, 2)
    assert 0.05 <= step.accepted_phase_fraction_seed <= 0.95
    assert abs(step.accepted_phase_fraction_seed - interpolation.best_phase_fraction) < 0.2
    assert step.accepted_balanced_residual <= step.initial_balanced_residual
    assert step.next_problem == "iterate_phase_anchored_outer_activity_phase_parent_root"


def test_chapter5_iterated_phase_anchored_outer_activity_phase_root_records_history():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )

    root = diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
        max_outer_iterations=2,
        root_tolerance=1e-6,
    )

    assert root.root_kind == "iterated_phase_anchored_outer_activity_phase_root"
    assert 1 <= root.iteration_count <= 2
    assert len(root.steps) == root.iteration_count
    assert root.initial_balanced_residual == root.steps[0].initial_balanced_residual
    assert root.final_balanced_residual <= root.initial_balanced_residual
    assert root.final_target_activity == root.steps[-1].accepted_target_activity
    assert root.final_phase_fraction_seed == root.steps[-1].accepted_phase_fraction_seed
    assert all(step.jacobian_shape[0] == step.initial_residual_vector.size for step in root.steps)
    assert abs(root.final_phase_fraction_seed - interpolation.best_phase_fraction) < 0.2
    assert root.next_problem == "promote_to_combined_parent_activity_phase_state_root"


def test_chapter5_combined_activity_phase_state_step_includes_activity_column():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_combined_activity_phase_state_gauss_newton_step,
        diagnose_chapter5_landau_seeded_fixed_scale_phase_anchored_combined_activity_phase_state_root,
        diagnose_chapter5_landau_seeded_iterated_scaled_phase_anchored_combined_activity_phase_state_root,
        diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )
    outer = diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
        max_outer_iterations=2,
        root_tolerance=1e-6,
    )
    seed_residual = outer.steps[-1].accepted_scan.best_point.augmented.final

    step = diagnose_chapter5_landau_seeded_combined_activity_phase_state_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
    )

    assert step.step_kind == "combined_activity_phase_state_gauss_newton_step"
    assert step.unknown_vector_size == seed_residual.state_vector.size + 2
    assert step.residual_size == seed_residual.residual_vector.size
    assert step.jacobian_shape == (step.residual_size, step.unknown_vector_size)
    assert step.activity_jacobian_column_norm > 0.0
    interval = tangent.intervals[2]
    lower_activity = min(
        np.exp(interval.log_activity_start),
        np.exp(interval.log_activity_end),
    )
    upper_activity = max(
        np.exp(interval.log_activity_start),
        np.exp(interval.log_activity_end),
    )
    assert lower_activity <= step.accepted_target_activity <= upper_activity
    assert step.accepted_max_abs_residual <= step.initial_max_abs_residual
    assert step.next_problem == "iterate_combined_parent_activity_phase_state_root"


def test_chapter5_phase_anchored_combined_step_adds_interior_phase_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_combined_activity_phase_state_gauss_newton_step,
        diagnose_chapter5_landau_seeded_fixed_scale_phase_anchored_combined_activity_phase_state_root,
        diagnose_chapter5_landau_seeded_iterated_scaled_phase_anchored_combined_activity_phase_state_root,
        diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_phase_anchored_combined_activity_phase_state_gauss_newton_step,
        diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step,
        diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )
    outer = diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
        max_outer_iterations=2,
        root_tolerance=1e-6,
    )
    seed_residual = outer.steps[-1].accepted_scan.best_point.augmented.final
    base = diagnose_chapter5_landau_seeded_combined_activity_phase_state_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
    )

    anchored = diagnose_chapter5_landau_seeded_phase_anchored_combined_activity_phase_state_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
    )

    assert anchored.step_kind == "phase_anchored_combined_activity_phase_state_gauss_newton_step"
    assert anchored.residual_size == base.residual_size + 1
    assert anchored.jacobian_shape == (anchored.residual_size, anchored.unknown_vector_size)
    assert anchored.activity_jacobian_column_norm > 0.0
    assert anchored.accepted_max_abs_residual <= anchored.initial_max_abs_residual
    assert abs(anchored.accepted_phase_fraction - interpolation.best_phase_fraction) < 0.2
    assert anchored.next_problem == "iterate_phase_anchored_combined_parent_activity_phase_state_root"

    scaled = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
    )

    assert scaled.step_kind == "scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step"
    assert scaled.residual_size == anchored.residual_size
    assert scaled.jacobian_shape == anchored.jacobian_shape
    assert scaled.coupled_scale > 0.0
    assert scaled.lever_rule_scale > 0.0
    assert scaled.phase_anchor_scale > 0.0
    assert scaled.accepted_scaled_max_abs_residual <= scaled.initial_scaled_max_abs_residual
    assert abs(scaled.accepted_phase_fraction - interpolation.best_phase_fraction) < 0.2
    assert scaled.next_problem == "iterate_scaled_phase_anchored_combined_parent_activity_phase_state_root"

    iterated_scaled = diagnose_chapter5_landau_seeded_iterated_scaled_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        max_iterations=2,
    )

    interval = tangent.intervals[2]
    lower_activity, upper_activity = sorted(
        (
            np.exp(interval.log_activity_start),
            np.exp(interval.log_activity_end),
        )
    )
    assert (
        iterated_scaled.root_kind
        == "iterated_scaled_phase_anchored_combined_activity_phase_state_root"
    )
    assert iterated_scaled.iteration_count == len(iterated_scaled.steps)
    assert 1 <= iterated_scaled.iteration_count <= 2
    assert iterated_scaled.initial_scaled_max_abs_residual == scaled.initial_scaled_max_abs_residual
    assert iterated_scaled.final_scaled_max_abs_residual <= iterated_scaled.initial_scaled_max_abs_residual
    assert iterated_scaled.scaled_residual_history.shape == (
        iterated_scaled.iteration_count + 1,
    )
    assert iterated_scaled.raw_residual_history.shape == (
        iterated_scaled.iteration_count + 1,
    )
    assert iterated_scaled.accepted_damping_history.shape == (
        iterated_scaled.iteration_count,
    )
    assert iterated_scaled.step_accepted_history.shape == (
        iterated_scaled.iteration_count,
    )
    assert lower_activity <= iterated_scaled.final_target_activity <= upper_activity
    assert abs(iterated_scaled.final_phase_fraction - interpolation.best_phase_fraction) < 0.2
    assert iterated_scaled.next_problem == "continue_parent_controlled_scaled_combined_root"

    fixed_scale = diagnose_chapter5_landau_seeded_fixed_scale_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        max_iterations=2,
    )

    assert (
        fixed_scale.root_kind
        == "fixed_scale_phase_anchored_combined_activity_phase_state_root"
    )
    assert fixed_scale.iteration_count == 1
    assert fixed_scale.reference_coupled_scale == scaled.coupled_scale
    assert fixed_scale.reference_lever_rule_scale == scaled.lever_rule_scale
    assert fixed_scale.reference_phase_anchor_scale == scaled.phase_anchor_scale
    assert fixed_scale.fixed_scale_residual_history.shape == (2,)
    assert fixed_scale.fixed_scale_residual_history[0] == scaled.initial_scaled_max_abs_residual
    assert fixed_scale.fixed_scale_residual_history[-1] == scaled.accepted_scaled_max_abs_residual
    assert fixed_scale.final_scaled_max_abs_residual == fixed_scale.fixed_scale_residual_history[-1]
    assert fixed_scale.final_scaled_max_abs_residual > 1.0
    assert fixed_scale.line_search_outcome == "zero_damping_anchor_preferred_to_damped_candidates"
    assert fixed_scale.damped_candidate_count > 0
    assert fixed_scale.best_damped_candidate_damping > 0.0
    assert (
        fixed_scale.best_damped_candidate_fixed_scale_residual
        >= fixed_scale.final_scaled_max_abs_residual
    )
    assert fixed_scale.best_damped_candidate_lever_rule_residual <= fixed_scale.final_lever_rule_residual
    assert fixed_scale.best_damped_candidate_coupled_residual <= fixed_scale.final_coupled_residual
    assert fixed_scale.next_problem == "add_fixed_scale_multiblock_line_search"

    staged = diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        restart_max_iterations=2,
    )

    assert (
        staged.root_kind
        == "staged_phase_anchored_combined_activity_phase_state_root"
    )
    assert staged.stage_count == 2
    assert staged.interior_restart_iteration_count == 2
    assert staged.anchor_stage_final_scaled_residual == fixed_scale.final_scaled_max_abs_residual
    assert abs(staged.interior_restart_initial_phase_fraction - interpolation.best_phase_fraction) < 1e-12
    assert staged.interior_restart_initial_coupled_residual == fixed_scale.final_coupled_residual
    assert staged.staged_scaled_residual_history.shape == (3,)
    assert staged.staged_scaled_residual_history[1] == fixed_scale.final_scaled_max_abs_residual
    assert staged.final_scaled_max_abs_residual == staged.staged_scaled_residual_history[-1]
    assert staged.restart_zero_damping_rejected
    assert staged.restart_zero_damping_rejected_history.shape == (2,)
    assert np.all(staged.restart_zero_damping_rejected_history)
    assert staged.restart_positive_candidate_count == 0
    assert staged.restart_positive_candidate_count_history.shape == (2,)
    assert staged.restart_positive_candidate_count_history[0] > 0
    assert staged.restart_positive_candidate_count_history[1] == 0
    assert staged.restart_out_of_interval_candidate_count_history.shape == (2,)
    assert staged.restart_out_of_interval_candidate_count_history[1] > 0
    assert staged.restart_below_interval_candidate_count_history.shape == (2,)
    assert staged.restart_above_interval_candidate_count_history.shape == (2,)
    assert (
        staged.restart_below_interval_candidate_count_history[1]
        + staged.restart_above_interval_candidate_count_history[1]
        == staged.restart_out_of_interval_candidate_count_history[1]
    )
    assert staged.restart_interval_stall_side_history[1] in (
        "below_activity_interval",
        "above_activity_interval",
        "straddles_activity_interval",
    )
    assert staged.restart_nearest_out_of_interval_damping_history.shape == (2,)
    assert staged.restart_nearest_out_of_interval_damping_history[1] > 0.0
    assert staged.restart_nearest_out_of_interval_log_activity_history.shape == (2,)
    assert np.isfinite(staged.restart_nearest_out_of_interval_log_activity_history[1])
    assert staged.restart_nearest_out_of_interval_boundary_gap_history.shape == (2,)
    assert np.isfinite(staged.restart_nearest_out_of_interval_boundary_gap_history[1])
    assert not np.isfinite(staged.restart_best_positive_damping)
    assert staged.restart_best_positive_damping_history.shape == (2,)
    assert staged.restart_best_positive_damping_history[0] > 0.0
    assert not np.isfinite(staged.restart_best_positive_damping_history[1])
    assert not np.isfinite(staged.restart_best_positive_scaled_residual)
    assert not np.isfinite(staged.restart_best_positive_lever_rule_residual)
    assert not np.isfinite(staged.restart_best_positive_coupled_residual)
    assert staged.restart_line_search_outcome == "no_positive_restart_candidate_in_interval"
    assert staged.restart_line_search_outcome_history == (
        "positive_candidate_satisfies_physical_nonworsening",
        "no_positive_restart_candidate_in_interval",
    )
    assert staged.interior_restart_accepted_damping == staged.restart_best_positive_damping_history[0]
    assert staged.step_accepted_history.tolist() == [True, True]
    assert staged.final_lever_rule_residual <= fixed_scale.final_lever_rule_residual
    assert staged.final_coupled_residual <= fixed_scale.final_coupled_residual
    assert staged.staged_scaled_residual_history[-1] <= staged.staged_scaled_residual_history[-2]
    assert staged.coupled_residual_history[-1] <= staged.coupled_residual_history[-2]
    assert staged.next_problem == "iterate_positive_damping_interior_restart"

    relaxed = diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        restart_max_iterations=2,
        activity_interval_relaxation=0.005,
    )

    assert relaxed.interior_restart_iteration_count == 2
    assert relaxed.activity_interval_relaxation == 0.005
    assert relaxed.restart_positive_candidate_count_history.shape == (2,)
    assert relaxed.restart_positive_candidate_count_history[1] > 0
    assert relaxed.restart_line_search_outcome_history == (
        "positive_candidate_satisfies_physical_nonworsening",
        "positive_candidate_satisfies_physical_nonworsening",
    )
    assert relaxed.restart_interval_stall_side_history[1] == "below_activity_interval"
    assert relaxed.stage_count == 3
    assert relaxed.staged_scaled_residual_history.shape == (4,)
    assert relaxed.final_scaled_max_abs_residual <= 1.0
    assert relaxed.final_lever_rule_residual <= staged.final_lever_rule_residual
    assert relaxed.final_coupled_residual <= staged.final_coupled_residual
    assert relaxed.step_accepted_history.tolist() == [True, True, True]

    auto_relaxed = diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=outer.final_target_activity,
        interval_index=2,
        initial_state_vector=seed_residual.state_vector,
        initial_phase_fraction_logit=seed_residual.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        restart_max_iterations=2,
        activity_interval_relaxation_policy="nearest_boundary_gap",
        max_activity_interval_relaxation=0.005,
    )

    assert auto_relaxed.activity_interval_relaxation == 0.0
    assert auto_relaxed.activity_interval_relaxation_policy == "nearest_boundary_gap"
    assert auto_relaxed.max_activity_interval_relaxation == 0.005
    assert auto_relaxed.activity_interval_relaxation_used_history.shape == (2,)
    assert auto_relaxed.activity_interval_relaxation_used_history[0] == 0.0
    assert (
        auto_relaxed.activity_interval_relaxation_used_history[1]
        == auto_relaxed.restart_nearest_out_of_interval_boundary_gap_history[1]
    )
    assert auto_relaxed.restart_line_search_outcome_history == (
        "positive_candidate_satisfies_physical_nonworsening",
        "positive_candidate_satisfies_physical_nonworsening",
    )
    assert auto_relaxed.restart_positive_candidate_count_history.tolist() == [8, 1]
    assert auto_relaxed.restart_adjacent_interval_index_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_index_history.tolist() == [-1, 1]
    assert auto_relaxed.restart_candidate_in_adjacent_interval_history.shape == (2,)
    assert auto_relaxed.restart_candidate_in_adjacent_interval_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_reevaluated_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_reevaluated_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_lever_rule_residual_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_lever_rule_residual_history[1])
    assert auto_relaxed.restart_adjacent_interval_coupled_residual_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_coupled_residual_history[1])
    assert auto_relaxed.restart_adjacent_interval_residual_delta_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_residual_delta_history[1])
    assert auto_relaxed.restart_adjacent_interval_corrected_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_corrected_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_corrected_coupled_residual_history.shape == (2,)
    assert (
        auto_relaxed.restart_adjacent_interval_corrected_coupled_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_coupled_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_corrected_lever_rule_residual_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_corrected_lever_rule_residual_history[1])
    assert auto_relaxed.restart_adjacent_interval_corrected_damping_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_corrected_damping_history[1] >= 0.0
    assert auto_relaxed.restart_adjacent_interval_seeded_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_seeded_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_seeded_coupled_residual_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_seeded_coupled_residual_history[1])
    assert (
        auto_relaxed.restart_adjacent_interval_seeded_coupled_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_coupled_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_seeded_lever_rule_residual_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_seeded_lever_rule_residual_history[1])
    assert auto_relaxed.restart_adjacent_interval_seeded_damping_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_seeded_damping_history[1] >= 0.0
    assert auto_relaxed.restart_adjacent_interval_seeded_promoted_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_seeded_promoted_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_phase_optimized_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_phase_optimized_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_phase_optimized_fraction_history.shape == (2,)
    assert 0.0 < auto_relaxed.restart_adjacent_interval_phase_optimized_fraction_history[1] < 1.0
    assert auto_relaxed.restart_adjacent_interval_phase_optimized_lever_rule_residual_history.shape == (2,)
    assert (
        auto_relaxed.restart_adjacent_interval_phase_optimized_lever_rule_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_seeded_lever_rule_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_phase_optimized_coupled_residual_history.shape == (2,)
    assert (
        auto_relaxed.restart_adjacent_interval_phase_optimized_coupled_residual_history[1]
        == auto_relaxed.restart_adjacent_interval_seeded_coupled_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_activity_probe_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_activity_probe_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_activity_probe_count_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_activity_probe_count_history[1] >= 3
    assert auto_relaxed.restart_adjacent_interval_activity_probe_best_activity_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_activity_probe_best_activity_history[1])
    assert auto_relaxed.restart_adjacent_interval_activity_probe_best_lever_rule_residual_history.shape == (2,)
    assert (
        auto_relaxed.restart_adjacent_interval_activity_probe_best_lever_rule_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_phase_optimized_lever_rule_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_activity_probe_best_coupled_residual_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_activity_probe_best_coupled_residual_history[1])
    assert auto_relaxed.restart_adjacent_interval_activity_probe_best_phase_fraction_history.shape == (2,)
    assert 0.0 < auto_relaxed.restart_adjacent_interval_activity_probe_best_phase_fraction_history[1] < 1.0
    assert auto_relaxed.restart_adjacent_interval_activity_scan_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_activity_scan_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_activity_scan_count_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_activity_scan_count_history[1] >= 5
    assert auto_relaxed.restart_adjacent_interval_activity_scan_best_activity_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_activity_scan_best_activity_history[1])
    assert auto_relaxed.restart_adjacent_interval_activity_scan_best_lever_rule_residual_history.shape == (2,)
    assert (
        auto_relaxed.restart_adjacent_interval_activity_scan_best_lever_rule_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_activity_probe_best_lever_rule_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_activity_scan_best_coupled_residual_history.shape == (2,)
    assert np.isfinite(auto_relaxed.restart_adjacent_interval_activity_scan_best_coupled_residual_history[1])
    assert auto_relaxed.restart_adjacent_interval_activity_scan_best_phase_fraction_history.shape == (2,)
    assert 0.0 < auto_relaxed.restart_adjacent_interval_activity_scan_best_phase_fraction_history[1] < 1.0
    assert auto_relaxed.restart_adjacent_interval_parent_retarget_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_retarget_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_parent_retarget_best_activity_history.shape == (2,)
    assert np.isclose(
        auto_relaxed.restart_adjacent_interval_parent_retarget_best_activity_history[1],
        auto_relaxed.restart_adjacent_interval_activity_scan_best_activity_history[1],
    )
    assert auto_relaxed.restart_adjacent_interval_parent_retarget_phase_fraction_history.shape == (2,)
    assert np.isclose(
        auto_relaxed.restart_adjacent_interval_parent_retarget_phase_fraction_history[1],
        auto_relaxed.restart_adjacent_interval_activity_scan_best_phase_fraction_history[1],
    )
    assert auto_relaxed.restart_adjacent_interval_parent_retarget_required_shift_history.shape == (2,)
    assert np.isclose(
        auto_relaxed.restart_adjacent_interval_parent_retarget_required_shift_history[1],
        auto_relaxed.restart_adjacent_interval_activity_scan_best_lever_rule_residual_history[1],
    )
    assert auto_relaxed.restart_adjacent_interval_parent_retargeted_lever_rule_residual_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_retargeted_lever_rule_residual_history[1] <= 1e-14
    assert auto_relaxed.restart_adjacent_interval_parent_retarget_coupled_residual_history.shape == (2,)
    assert np.isclose(
        auto_relaxed.restart_adjacent_interval_parent_retarget_coupled_residual_history[1],
        auto_relaxed.restart_adjacent_interval_activity_scan_best_coupled_residual_history[1],
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_count_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_count_history[1] >= 5
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history[1] <= 1e-14
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history.shape == (2,)
    assert np.isclose(
        auto_relaxed.restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history[1],
        auto_relaxed.restart_adjacent_interval_parent_retarget_required_shift_history[1],
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_max_coupled_residual_history.shape == (2,)
    assert np.isclose(
        auto_relaxed.restart_adjacent_interval_parent_homotopy_max_coupled_residual_history[1],
        auto_relaxed.restart_adjacent_interval_parent_retarget_coupled_residual_history[1],
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_count_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_count_history[1] >= 5
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history.shape == (2,)
    assert 0.0 <= auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history[1] <= 1.0
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history.shape == (2,)
    assert np.isfinite(
        auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history[1]
    )
    assert (
        auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history.shape == (2,)
    assert np.isfinite(
        auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_count_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_count_history[1] >= 5
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history[1] == 1.0
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history.shape == (2,)
    assert (
        auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history.shape == (2,)
    assert np.isfinite(
        auto_relaxed.restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_sensitivity_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_sensitivity_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history[1] > 0.0
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history[1] > 0
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history[1] >= 0.0
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_projected_residual_history.shape == (2,)
    assert np.isfinite(
        auto_relaxed.restart_adjacent_interval_parent_homotopy_projected_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_history.tolist() == [False, True]
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_count_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_count_history[1] > 0
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_best_damping_history.shape == (2,)
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_best_damping_history[1] >= 0.0
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_lever_rule_residual_history.shape == (2,)
    assert (
        auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_lever_rule_residual_history[1]
        <= auto_relaxed.restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history[1]
    )
    assert auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_coupled_residual_history.shape == (2,)
    assert np.isfinite(
        auto_relaxed.restart_adjacent_interval_parent_homotopy_constrained_predictor_coupled_residual_history[1]
    )
    assert (
        auto_relaxed.final_lever_rule_residual
        == auto_relaxed.restart_adjacent_interval_phase_optimized_lever_rule_residual_history[1]
    )
    assert (
        auto_relaxed.final_coupled_residual
        == auto_relaxed.restart_adjacent_interval_phase_optimized_coupled_residual_history[1]
    )
    assert auto_relaxed.final_lever_rule_residual < auto_relaxed.restart_adjacent_interval_seeded_lever_rule_residual_history[1]
    assert auto_relaxed.final_lever_rule_residual < auto_relaxed.restart_best_positive_lever_rule_residual_history[1]
    assert auto_relaxed.final_coupled_residual < auto_relaxed.restart_best_positive_coupled_residual_history[1]


def test_chapter5_activity_augmented_binodal_evaluator_uses_state_and_phase_fraction():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    point = continuation.points[0]
    update = point.iteration.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
    )
    isotropic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    cloud_fraction = point.cloud_aggregate_densities / np.sum(
        point.cloud_aggregate_densities
    )
    shadow_fraction = point.shadow_aggregate_densities / np.sum(
        point.shadow_aggregate_densities
    )
    parent = 0.5 * (cloud_fraction + shadow_fraction)

    residual = diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
        update,
        isotropic_diagnostic=isotropic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        state_vector=point.iteration.final_state_vector,
        phase_fraction_logit=0.0,
        parent_number_fractions=parent,
        azimuth_points=192,
    )

    assert residual.residual_kind == "activity_cloud_shadow_modal_augmented_binodal_residual_vector"
    assert residual.state_vector.shape == point.iteration.final_state_vector.shape
    assert residual.phase_fraction == 0.5
    assert residual.coupled_residual_vector.size == point.iteration.final.residual_vector.size
    assert residual.residual_vector.size == residual.coupled_residual_vector.size + 12
    assert np.allclose(
        residual.coupled_residual_vector,
        point.iteration.final.residual_vector,
    )
    assert residual.max_abs_lever_rule_residual < 1e-10
    assert residual.max_abs_residual == max(
        residual.max_abs_coupled_residual,
        residual.max_abs_lever_rule_residual,
    )
    assert residual.next_problem == "newton_solve_activity_parent_phase_fraction_binodal"


def test_chapter5_activity_augmented_binodal_gauss_newton_step_reduces_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    point = continuation.points[0]
    update = point.iteration.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
    )
    isotropic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    cloud_fraction = point.cloud_aggregate_densities / np.sum(
        point.cloud_aggregate_densities
    )
    shadow_fraction = point.shadow_aggregate_densities / np.sum(
        point.shadow_aggregate_densities
    )
    parent = 0.5 * (cloud_fraction + shadow_fraction)

    step = diagnose_chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step(
        update,
        isotropic_diagnostic=isotropic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        initial_state_vector=point.iteration.final_state_vector,
        initial_phase_fraction_logit=0.0,
        parent_number_fractions=parent,
        azimuth_points=192,
        finite_difference_step=1e-6,
    )

    assert step.step_kind == "activity_augmented_binodal_gauss_newton_step"
    assert step.unknown_vector_size == point.iteration.final_state_vector.size + 1
    assert step.residual_size == step.initial.residual_vector.size
    assert step.jacobian_shape == (step.residual_size, step.unknown_vector_size)
    assert step.initial.phase_fraction == 0.5
    assert 0.0 <= step.accepted.phase_fraction <= 1.0
    assert step.accepted_max_abs_residual <= step.initial_max_abs_residual
    assert step.accepted_max_abs_residual < 1.1e-6
    assert step.residual_reduction_factor <= 1.0
    assert step.next_problem == "iterate_activity_augmented_binodal_newton_or_continue"


def test_chapter5_activity_augmented_binodal_newton_corrector_converges_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
        diagnose_chapter5_single_phase_free_energy,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    point = continuation.points[0]
    update = point.iteration.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
    )
    isotropic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    cloud_fraction = point.cloud_aggregate_densities / np.sum(
        point.cloud_aggregate_densities
    )
    shadow_fraction = point.shadow_aggregate_densities / np.sum(
        point.shadow_aggregate_densities
    )
    parent = 0.5 * (cloud_fraction + shadow_fraction)

    corrector = diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector(
        update,
        isotropic_diagnostic=isotropic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        initial_state_vector=point.iteration.final_state_vector,
        initial_phase_fraction_logit=0.0,
        parent_number_fractions=parent,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-7,
    )

    assert corrector.corrector_kind == "activity_augmented_binodal_newton_corrector"
    assert corrector.unknown_vector_size == point.iteration.final_state_vector.size + 1
    assert corrector.residual_size == corrector.initial.residual_vector.size
    assert corrector.jacobian_shape == (
        corrector.residual_size,
        corrector.unknown_vector_size,
    )
    assert corrector.iterations <= 4
    assert corrector.accepted_steps >= 1
    assert len(corrector.residual_history) == corrector.iterations + 1
    assert len(corrector.damping_history) == corrector.accepted_steps
    assert np.all(np.diff(corrector.residual_history) <= 1e-12)
    assert corrector.final_max_abs_residual < corrector.initial_max_abs_residual
    assert corrector.final_max_abs_residual < 1e-7
    assert corrector.converged
    assert 0.0 <= corrector.final.phase_fraction <= 1.0
    assert corrector.next_problem == "continue_activity_augmented_binodal_branch"


def test_chapter5_activity_augmented_binodal_branch_corrector_tracks_phase_fraction():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )

    ledger = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )

    assert ledger.ledger_kind == "activity_augmented_binodal_branch_corrector"
    assert len(ledger.points) == len(continuation.points)
    assert np.allclose(ledger.activity_values, continuation.activity_values)
    assert np.allclose(ledger.fractionation_ratios, continuation.fractionation_ratios)
    assert ledger.phase_fractions.shape == continuation.activity_values.shape
    assert np.all((ledger.phase_fractions >= 0.0) & (ledger.phase_fractions <= 1.0))
    assert ledger.initial_max_abs_residuals.shape == ledger.final_max_abs_residuals.shape
    assert np.all(ledger.final_max_abs_residuals <= ledger.initial_max_abs_residuals)
    assert ledger.max_final_abs_residual < 1e-6
    assert all(point.corrector.accepted_steps >= 1 for point in ledger.points)
    assert all(np.all(np.diff(point.corrector.residual_history) <= 1e-12) for point in ledger.points)
    assert ledger.next_problem == "continue_parent_density_activity_augmented_binodal"


def test_chapter5_activity_augmented_binodal_phase_table_uses_final_corrector_state():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )

    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )

    assert table.table_kind == "activity_augmented_binodal_phase_table"
    assert len(table.rows) == len(corrected.points)
    assert np.allclose(table.activity_values, corrected.activity_values)
    assert np.allclose(table.phase_fractions, corrected.phase_fractions)
    assert np.all(table.fractionation_ratios > 1.0)
    assert np.all(np.diff(table.fractionation_ratios) > 0.0)
    assert table.max_final_abs_residual == corrected.max_final_abs_residual
    assert table.max_final_abs_residual < 1e-6
    assert all(row.isotropic_number_fractions.shape == (12,) for row in table.rows)
    assert all(row.nematic_number_fractions.shape == (12,) for row in table.rows)
    assert all(np.isclose(np.sum(row.isotropic_number_fractions), 1.0) for row in table.rows)
    assert all(np.isclose(np.sum(row.nematic_number_fractions), 1.0) for row in table.rows)
    assert all(row.nematic_mean_length > row.isotropic_mean_length for row in table.rows)
    assert table.next_problem == "render_activity_parent_phase_fraction_diagram"


def test_chapter5_activity_augmented_parent_tie_line_fit_detects_off_tie_parent():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    row = table.rows[0]
    on_tie_parent = 0.5 * (
        row.isotropic_number_fractions + row.nematic_number_fractions
    )
    perturbed_parent = on_tie_parent.copy()
    perturbed_parent[2] += 1e-3
    perturbed_parent = perturbed_parent / np.sum(perturbed_parent)

    on_tie = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit(
        row,
        parent_number_fractions=on_tie_parent,
    )
    off_tie = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit(
        row,
        parent_number_fractions=perturbed_parent,
    )

    assert on_tie.fit_kind == "activity_augmented_parent_tie_line_fit"
    assert abs(on_tie.best_phase_fraction - 0.5) < 1e-6
    assert on_tie.max_abs_lever_rule_residual < 1e-10
    assert on_tie.on_tie_line
    assert off_tie.max_abs_lever_rule_residual > 1e-5
    assert off_tie.l2_lever_rule_residual > on_tie.l2_lever_rule_residual
    assert not off_tie.on_tie_line
    assert off_tie.next_problem == "solve_parent_controlled_augmented_binodal"


def test_chapter5_activity_augmented_parent_tie_line_scan_selects_best_activity_row():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )
    target_row = table.rows[1]
    parent = 0.25 * target_row.isotropic_number_fractions + 0.75 * (
        target_row.nematic_number_fractions
    )

    scan = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_scan(
        table,
        parent_number_fractions=parent,
    )

    assert scan.scan_kind == "activity_augmented_parent_tie_line_scan"
    assert len(scan.fits) == len(table.rows)
    assert scan.best_fit is scan.fits[1]
    assert scan.best_row_index == 1
    assert np.isclose(scan.best_activity, target_row.activity)
    assert abs(scan.best_phase_fraction - 0.75) < 1e-5
    assert scan.best_max_abs_lever_rule_residual < 1e-10
    assert scan.on_any_tie_line
    assert scan.tie_line_distances[1] < scan.tie_line_distances[0]
    assert scan.next_problem == "continue_parent_activity_to_reduce_tie_line_distance"


def test_chapter5_activity_augmented_parent_tie_line_family_scan_recovers_parent_path():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_family_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )

    family = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_family_scan(
        table,
        target_row_index=1,
        parent_phase_fractions=(0.25, 0.5, 0.75),
    )

    assert family.family_kind == "activity_augmented_parent_tie_line_family_scan"
    assert len(family.scans) == 3
    assert np.all(family.best_row_indices == 1)
    assert np.allclose(family.best_activities, table.rows[1].activity)
    assert np.allclose(family.best_phase_fractions, (0.25, 0.5, 0.75), atol=1e-5)
    assert family.max_best_abs_lever_rule_residual < 1e-10
    assert family.max_best_l2_lever_rule_residual < 1e-10
    assert np.all(family.on_tie_line_flags)
    assert family.monotone_phase_fraction_recovered
    assert family.next_problem == "continue_external_parent_composition_or_activity"


def test_chapter5_activity_augmented_parent_activity_interpolation_scan_recovers_between_rows():
    from chromonic.chapter5_residual import (
        Chapter5LandauSeededActivityAugmentedBinodalPhaseTable,
        Chapter5LandauSeededActivityAugmentedBinodalPhaseTableRow,
        diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
    )

    lengths = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=float)

    def row(activity, isotropic, nematic):
        isotropic = np.asarray(isotropic, dtype=float)
        nematic = np.asarray(nematic, dtype=float)
        return Chapter5LandauSeededActivityAugmentedBinodalPhaseTableRow(
            interval_index=0,
            activity=activity,
            phase_fraction=0.5,
            cloud_phase="isotropic",
            shadow_phase="nematic",
            lengths=lengths,
            isotropic_aggregate_densities=isotropic.copy(),
            nematic_aggregate_densities=nematic.copy(),
            isotropic_number_fractions=isotropic.copy(),
            nematic_number_fractions=nematic.copy(),
            isotropic_mean_length=float(np.dot(lengths, isotropic)),
            nematic_mean_length=float(np.dot(lengths, nematic)),
            fractionation_ratio=float(np.dot(lengths, nematic) / np.dot(lengths, isotropic)),
            final_max_abs_residual=0.0,
            converged=True,
        )

    rows = (
        row(4.0, [0.50, 0.30, 0.15, 0.05], [0.40, 0.32, 0.18, 0.10]),
        row(16.0, [0.45, 0.31, 0.17, 0.07], [0.35, 0.33, 0.20, 0.12]),
    )
    table = Chapter5LandauSeededActivityAugmentedBinodalPhaseTable(
        source=None,
        table_kind="activity_augmented_binodal_phase_table",
        rows=rows,
        activity_values=np.asarray([row.activity for row in rows], dtype=float),
        phase_fractions=np.asarray([row.phase_fraction for row in rows], dtype=float),
        fractionation_ratios=np.asarray([row.fractionation_ratio for row in rows], dtype=float),
        isotropic_mean_lengths=np.asarray([row.isotropic_mean_length for row in rows], dtype=float),
        nematic_mean_lengths=np.asarray([row.nematic_mean_length for row in rows], dtype=float),
        final_max_abs_residuals=np.asarray([row.final_max_abs_residual for row in rows], dtype=float),
        converged_flags=np.asarray([row.converged for row in rows], dtype=bool),
        max_final_abs_residual=0.0,
        next_problem="render_activity_parent_phase_fraction_diagram",
        interpretation="synthetic two-row table",
    )
    target_t = 0.4
    target_phi = 0.65
    isotropic_interp = (
        (1.0 - target_t) * rows[0].isotropic_number_fractions
        + target_t * rows[1].isotropic_number_fractions
    )
    nematic_interp = (
        (1.0 - target_t) * rows[0].nematic_number_fractions
        + target_t * rows[1].nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic_interp + target_phi * nematic_interp

    scan = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=501,
    )

    assert scan.scan_kind == "activity_augmented_parent_activity_interpolation_scan"
    assert scan.best_interval_index == 0
    assert np.isclose(scan.best_interpolation_fraction, target_t)
    assert np.isclose(scan.best_phase_fraction, target_phi)
    assert np.isclose(scan.best_activity, 4.0 * (16.0 / 4.0) ** target_t)
    assert scan.best_max_abs_lever_rule_residual < 1e-12
    assert scan.best_l2_lever_rule_residual < 1e-12
    assert scan.on_interpolated_tie_line
    assert scan.next_problem == "use_interpolated_activity_as_parent_binodal_continuation_seed"


def test_chapter5_activity_augmented_binodal_parent_phase_scan_recovers_phase_ratio():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
        diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
        diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
        diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
        diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
        diagnose_chapter5_landau_seeded_activity_stacking_response,
        diagnose_chapter5_landau_seeded_baseline_stacking_shift,
        diagnose_chapter5_landau_seeded_kN_activity_map,
        diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
        diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
        diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
        diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        interval_indices=(1,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
    )

    scan = diagnose_chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan(
        continuation.points[0],
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fractions=(0.25, 0.5, 0.75),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )

    assert scan.scan_kind == "activity_augmented_binodal_parent_phase_scan"
    assert np.allclose(scan.parent_phase_fractions, (0.25, 0.5, 0.75))
    assert scan.final_phase_fractions.shape == scan.parent_phase_fractions.shape
    assert np.allclose(scan.final_phase_fractions, scan.parent_phase_fractions, atol=4e-3)
    assert np.all(scan.final_max_abs_residuals <= scan.initial_max_abs_residuals)
    assert scan.max_final_abs_residual < 1e-6
    assert scan.max_abs_phase_fraction_error < 4e-3
    assert all(point.corrector.accepted_steps >= 1 for point in scan.points)
    assert scan.next_problem == "continue_parent_phase_fraction_or_density"


def test_chapter5_near_critical_modal_branch_feeds_coexistence_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_coexistence_residuals,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_coexistence_residuals(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        nematic_fraction=0.5,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.branch.converged
    assert len(diagnostic.points) == 4
    assert diagnostic.max_abs_modal_residual < 1e-8
    assert diagnostic.max_abs_pressure_residual < 1e-12
    assert diagnostic.max_chemical_potential_residual < 6e-5
    assert np.all(diagnostic.fractionation_ratios > 1.0)
    assert np.all(np.diff(diagnostic.free_energy_differences) > 0.0)


def test_chapter5_near_critical_affine_correction_closes_mu_residual():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_affine_coexistence_correction,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_affine_coexistence_correction(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        nematic_fraction=0.5,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.source.max_chemical_potential_residual > 4e-5
    assert diagnostic.max_corrected_chemical_potential_residual < 1e-12
    assert diagnostic.max_required_aggregate_excess_magnitude < 1e-9
    assert np.all(diagnostic.required_molecular_excess_coefficients > 0.0)
    assert np.all(np.diff(diagnostic.required_molecular_excess_coefficients) > 0.0)


def test_chapter5_near_critical_kN_replay_closes_phase_state_residual():
    from chromonic.chapter5_residual import diagnose_chapter5_near_critical_kN_replay
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    replay = diagnose_chapter5_near_critical_kN_replay(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        nematic_fraction=0.5,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert replay.source.max_corrected_chemical_potential_residual < 1e-12
    assert replay.max_replayed_chemical_potential_residual < 1e-10
    assert replay.max_replayed_pressure_residual < 1e-12
    assert np.allclose(
        replay.replayed_molecular_excess_coefficients,
        replay.source.required_molecular_excess_coefficients,
    )
    assert np.all(replay.replayed_fractionation_ratios > 1.0)


def test_chapter5_near_critical_kN_cloud_density_scan_is_pressure_degenerate():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_kN_density_degeneracy,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_kN_density_degeneracy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        density_ratios=(0.98, 1.0, 1.02),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.source.max_replayed_chemical_potential_residual < 1e-10
    assert diagnostic.max_unit_density_residual < 1e-10
    assert diagnostic.max_pressure_linearity_error < 1e-12
    assert np.all(diagnostic.lower_pressure_residuals < 0.0)
    assert np.all(diagnostic.upper_pressure_residuals > 0.0)
    assert np.allclose(diagnostic.pressure_root_density_ratios, 1.0)


def test_chapter5_near_critical_pressure_active_cloud_target_closes_nontrivial_density_ratio():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_pressure_active_cloud_target,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_pressure_active_cloud_target(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        target_density_ratio=1.02,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    assert diagnostic.source.max_replayed_chemical_potential_residual < 1e-10
    assert diagnostic.target_density_ratio == 1.02
    assert diagnostic.max_closed_residual < 1e-10
    assert np.all(diagnostic.required_osmotic_offsets > 0.0)
    assert np.all(diagnostic.required_molecular_excess_coefficients < 0.0)
    assert np.allclose(diagnostic.closed_density_ratios, 1.02)


def test_chapter5_near_critical_one_latent_pressure_active_replay_is_low_error():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_pressure_active_cloud_target,
        fit_chapter5_near_critical_one_latent_pressure_active_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    target = diagnose_chapter5_near_critical_pressure_active_cloud_target(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        target_density_ratio=1.02,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )

    assert replay.latent_source == "required_molecular_excess_coefficient"
    assert replay.latent_monotone_increasing
    assert replay.max_parameter_error < 5e-7
    assert replay.max_replayed_residual < 5e-7
    assert abs(replay.aggregate_slope) < 1e-8
    assert replay.molecular_slope > 0.0
    assert replay.osmotic_slope < 0.0
    assert replay.within_tolerance


def test_chapter5_near_critical_one_latent_state_map_replays_from_reduced_distance():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_one_latent_state_map_replay,
        diagnose_chapter5_near_critical_pressure_active_cloud_target,
        fit_chapter5_near_critical_one_latent_pressure_active_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    target = diagnose_chapter5_near_critical_pressure_active_cloud_target(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        target_density_ratio=1.02,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    latent_replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )
    state_replay = diagnose_chapter5_near_critical_one_latent_state_map_replay(
        latent_replay,
        control_name="reduced_distance",
        tolerance=5e-7,
    )

    assert state_replay.control_name == "reduced_distance"
    assert state_replay.state_map.latent_coordinate.curvature < 0.0
    assert state_replay.max_latent_coordinate_error < 4e-4
    assert state_replay.max_replayed_residual < 5e-7
    assert state_replay.within_tolerance


def test_chapter5_near_critical_reservoir_stationarity_model_replays_state_map():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_pressure_active_cloud_target,
        diagnose_chapter5_near_critical_reservoir_stationarity_replay,
        fit_chapter5_near_critical_one_latent_pressure_active_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    target = diagnose_chapter5_near_critical_pressure_active_cloud_target(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        target_density_ratio=1.02,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    latent_replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )
    stationarity = diagnose_chapter5_near_critical_reservoir_stationarity_replay(
        latent_replay,
        tolerance=5e-7,
    )

    assert stationarity.stationarity_model == "x = z - gamma z(1-z)"
    assert 0.0 < stationarity.gamma < 0.01
    assert stationarity.max_latent_coordinate_error < 5e-4
    assert stationarity.max_stationarity_residual < 5e-4
    assert stationarity.max_replayed_residual < 5e-7
    assert stationarity.within_tolerance


def test_chapter5_near_critical_reservoir_potential_has_stable_minima():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_pressure_active_cloud_target,
        diagnose_chapter5_near_critical_reservoir_potential,
        diagnose_chapter5_near_critical_reservoir_stationarity_replay,
        fit_chapter5_near_critical_one_latent_pressure_active_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    target = diagnose_chapter5_near_critical_pressure_active_cloud_target(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        target_density_ratio=1.02,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    latent_replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )
    stationarity = diagnose_chapter5_near_critical_reservoir_stationarity_replay(
        latent_replay,
        tolerance=5e-7,
    )
    potential = diagnose_chapter5_near_critical_reservoir_potential(stationarity)

    assert potential.potential_name == "Phi(z;x)"
    assert potential.max_gradient_magnitude < 1e-14
    assert potential.min_curvature > 0.99
    assert potential.max_endpoint_energy_excess >= 0.0
    assert potential.stable


def test_chapter5_near_critical_salt_activity_map_replays_reservoir_potential():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_near_critical_pressure_active_cloud_target,
        diagnose_chapter5_near_critical_reservoir_stationarity_replay,
        diagnose_chapter5_near_critical_salt_activity_map,
        fit_chapter5_near_critical_one_latent_pressure_active_replay,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=56)
    target = diagnose_chapter5_near_critical_pressure_active_cloud_target(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        aggregate_density=2.0,
        target_density_ratio=1.02,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    latent_replay = fit_chapter5_near_critical_one_latent_pressure_active_replay(
        target,
        tolerance=5e-7,
    )
    stationarity = diagnose_chapter5_near_critical_reservoir_stationarity_replay(
        latent_replay,
        tolerance=5e-7,
    )
    salt = diagnose_chapter5_near_critical_salt_activity_map(
        stationarity,
        salt_activity_min=1.0,
        salt_activity_max=100.0,
        tolerance=5e-7,
    )

    assert salt.map_name == "log_salt_activity"
    assert salt.salt_activity_min == 1.0
    assert salt.salt_activity_max == 100.0
    assert np.isclose(salt.salt_activities[0], 1.0)
    assert np.isclose(salt.salt_activities[-1], 100.0)
    assert np.all(np.diff(salt.salt_activities) > 0.0)
    assert np.allclose(
        salt.reconstructed_latent_coordinates,
        [point.predicted_latent_coordinate for point in stationarity.points],
    )
    assert salt.max_reconstructed_latent_error < 1e-12
    assert salt.max_replayed_residual < 5e-7
    assert salt.within_tolerance


def test_chapter5_single_phase_residual_excluded_volume_scale_matches_rescaled_d_rho():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_single_phase_free_energy,
        evaluate_chapter5_single_phase_residual,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    d_rho = 0.6
    scale = 1.35
    field = 0.2 + 0.03 * legendre_p2(grid.nodes)
    beta_lambda_1 = -1.1

    scaled = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=6,
        field=field,
        beta_lambda_1=beta_lambda_1,
        excluded_volume_scale=scale,
    )
    rescaled_d_rho = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=scale * d_rho,
        lmax=6,
        field=field,
        beta_lambda_1=beta_lambda_1,
    )
    scaled_free_energy = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=6,
        field=field,
        beta_lambda_1=beta_lambda_1,
        excluded_volume_scale=scale,
    )
    rescaled_free_energy = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=scale * d_rho,
        lmax=6,
        field=field,
        beta_lambda_1=beta_lambda_1,
    )

    assert np.allclose(scaled.field_update, rescaled_d_rho.field_update)
    assert np.allclose(scaled.length_probabilities, rescaled_d_rho.length_probabilities)
    assert np.isclose(scaled.scalar_residual, rescaled_d_rho.scalar_residual)
    assert np.isclose(
        scaled_free_energy.excluded_volume_term,
        rescaled_free_energy.excluded_volume_term,
    )
    assert np.allclose(
        scaled_free_energy.internal_log_factors,
        rescaled_free_energy.internal_log_factors,
    )


def test_chapter5_fixed_point_step_matches_below_above_p2_benchmark():
    from chromonic.chapter5_residual import solve_chapter5_single_phase_fixed_point
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=64)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    initial_amplitude = 1e-3
    for factor, should_grow in ((0.95, False), (1.05, True)):
        d_rho = factor * critical.d_rho
        branch = diagnose_chapter5_p2_isotropic_branch(
            beta=1.0,
            stacking_energy=1.4,
            d_rho=d_rho,
            lmax=12,
        )
        initial_field = branch.isotropic_field + initial_amplitude * legendre_p2(grid.nodes)
        result = solve_chapter5_single_phase_fixed_point(
            grid=grid,
            beta=1.0,
            stacking_energy=1.4,
            d_rho=d_rho,
            lmax=12,
            initial_field=initial_field,
            damping=1.0,
            max_iterations=1,
            tolerance=1e-12,
            azimuth_points=384,
        )

        assert len(result.p2_amplitude_history) == 2
        assert np.isclose(result.p2_amplitude_history[0], initial_amplitude, rtol=1e-3)
        if should_grow:
            assert result.p2_amplitude_history[1] > result.p2_amplitude_history[0]
        else:
            assert result.p2_amplitude_history[1] < result.p2_amplitude_history[0]


def test_chapter5_fixed_point_multistep_separates_stable_and_unstable_isotropic_branch():
    from chromonic.chapter5_residual import solve_chapter5_single_phase_fixed_point
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=48)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    initial_amplitude = 1e-3
    outcomes = {}
    for label, factor in (("below", 0.95), ("above", 1.05)):
        d_rho = factor * critical.d_rho
        branch = diagnose_chapter5_p2_isotropic_branch(
            beta=1.0,
            stacking_energy=1.4,
            d_rho=d_rho,
            lmax=12,
        )
        initial_field = branch.isotropic_field + initial_amplitude * legendre_p2(grid.nodes)
        result = solve_chapter5_single_phase_fixed_point(
            grid=grid,
            beta=1.0,
            stacking_energy=1.4,
            d_rho=d_rho,
            lmax=12,
            initial_field=initial_field,
            damping=1.0,
            max_iterations=40,
            tolerance=1e-12,
            azimuth_points=192,
        )

        assert len(result.p2_amplitude_history) == result.iterations + 1
        assert len(result.anisotropy_norm_history) == result.iterations + 1
        assert result.anisotropy_norm_history[0] > 0.0
        outcomes[label] = result

    assert abs(outcomes["below"].p2_amplitude_history[-1]) < 0.5 * initial_amplitude
    assert outcomes["below"].anisotropy_norm_history[-1] < 0.5 * outcomes["below"].anisotropy_norm_history[0]

    assert abs(outcomes["above"].p2_amplitude_history[-1]) > 2.0 * initial_amplitude
    assert outcomes["above"].anisotropy_norm_history[-1] > 2.0 * outcomes["above"].anisotropy_norm_history[0]
    assert not outcomes["above"].converged


def test_chapter5_root_solver_finds_nonconstant_above_critical_branch():
    from chromonic.chapter5_residual import solve_chapter5_single_phase_root
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    initial_field = branch.isotropic_field + 0.04 * legendre_p2(grid.nodes)

    result = solve_chapter5_single_phase_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        initial_field=initial_field,
        initial_beta_lambda_1=branch.beta_lambda_1,
        max_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )

    assert result.converged
    assert result.residual_norm_history[-1] < 5e-9
    assert abs(result.scalar_residual_history[-1]) < 5e-9
    assert result.anisotropy_norm > 0.02
    assert result.p2_amplitude > 0.02


def test_chapter5_branch_continuation_tracks_above_critical_nonconstant_roots():
    from chromonic.chapter5_residual import solve_chapter5_single_phase_branch
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    initial_field = first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes)

    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=initial_field,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )

    assert continuation.converged
    assert tuple(point.d_rho for point in continuation.points) == d_rho_values
    assert all(point.converged for point in continuation.points)
    assert all(point.residual_norm < 5e-9 for point in continuation.points)
    assert all(abs(point.scalar_residual) < 5e-9 for point in continuation.points)

    p2_values = [point.p2_amplitude for point in continuation.points]
    anisotropy_values = [point.anisotropy_norm for point in continuation.points]
    assert all(later > earlier for earlier, later in zip(p2_values, p2_values[1:]))
    assert all(later > earlier for earlier, later in zip(anisotropy_values, anisotropy_values[1:]))


def test_chapter5_solved_field_has_compact_even_legendre_representation():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_field_legendre_modes,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    field = continuation.points[0].field

    modal = diagnose_chapter5_field_legendre_modes(
        grid=grid,
        field=field,
        max_degree=6,
    )

    assert modal.degrees == (0, 2, 4, 6)
    assert np.isclose(modal.coefficients[1], continuation.points[0].p2_amplitude)
    assert modal.max_abs_residual < 2e-5
    assert abs(modal.coefficients[1]) > abs(modal.coefficients[2])
    assert abs(modal.coefficients[2]) > abs(modal.coefficients[3])


def test_chapter5_modal_residual_closes_at_projected_grid_root():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_field_legendre_modes,
        evaluate_chapter5_modal_residual,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    point = continuation.points[0]
    modal = diagnose_chapter5_field_legendre_modes(
        grid=grid,
        field=point.field,
        max_degree=6,
    )

    residual = evaluate_chapter5_modal_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal.degrees,
        coefficients=modal.coefficients,
        beta_lambda_1=point.beta_lambda_1,
        azimuth_points=128,
    )

    assert residual.degrees == modal.degrees
    assert residual.vector.shape == (len(modal.degrees) + 1,)
    assert residual.max_abs_modal_residual < 2e-5
    assert abs(residual.scalar_residual) < 2e-5
    assert residual.max_abs_residual < 2e-5


def test_chapter5_modal_root_solver_recovers_projected_branch_solution():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_field_legendre_modes,
        solve_chapter5_modal_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    point = continuation.points[0]
    modal = diagnose_chapter5_field_legendre_modes(
        grid=grid,
        field=point.field,
        max_degree=6,
    )
    initial_coefficients = modal.coefficients.copy()
    initial_coefficients[1] *= 0.96
    initial_coefficients[2] *= 1.10

    root = solve_chapter5_modal_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal.degrees,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=point.beta_lambda_1 + 0.02,
        azimuth_points=128,
        tolerance=1e-9,
        max_iterations=12,
    )

    assert root.converged
    assert root.residual_norm_history[-1] < 1e-9
    assert root.residual.max_abs_residual < 1e-9
    assert np.allclose(root.coefficients, modal.coefficients, atol=8e-5)
    assert abs(root.beta_lambda_1 - point.beta_lambda_1) < 8e-5


def test_chapter5_modal_self_consistency_ledger_exposes_H_and_lambda_equations():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_modal_self_consistency_ledger,
        solve_chapter5_modal_root,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=32)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.1 * critical.d_rho
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    degrees = (0, 2, 4, 6)
    root = solve_chapter5_modal_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=degrees,
        initial_coefficients=np.array([branch.isotropic_field, 0.02, 0.0, 0.0]),
        initial_beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_iterations=16,
    )

    ledger = diagnose_chapter5_modal_self_consistency_ledger(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=degrees,
        coefficients=root.coefficients,
        beta_lambda_1=root.beta_lambda_1,
        azimuth_points=128,
    )

    assert root.converged
    assert ledger.field_equation == "H_l = update_l"
    assert ledger.lambda_equation == "0 = -beta J + d_rho h_excl_squared + log Z"
    assert np.allclose(ledger.modal_left_coefficients, root.coefficients)
    assert np.allclose(
        ledger.modal_left_coefficients - ledger.modal_update_coefficients,
        ledger.modal_residuals,
    )
    assert np.all(np.abs(ledger.modal_residuals) < 1e-10)
    assert np.isclose(
        ledger.stacking_term + ledger.excluded_term + ledger.log_partition_sum,
        ledger.scalar_residual,
    )
    assert abs(ledger.scalar_residual) < 1e-10
    assert ledger.max_abs_residual < 1e-10
    assert np.isclose(np.sum(ledger.length_probabilities), 1.0)


def test_chapter5_modal_cutoff_refinement_stabilizes_low_modes():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_modal_cutoff_refinement,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    point = continuation.points[-1]

    refinement = diagnose_chapter5_modal_cutoff_refinement(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=point.d_rho,
        lmax=12,
        field=point.field,
        beta_lambda_1=point.beta_lambda_1,
        max_degrees=(6, 8, 10),
        azimuth_points=128,
        tolerance=1e-10,
    )

    assert refinement.reference_max_degree == 10
    assert all(point.converged for point in refinement.points)
    assert all(point.max_abs_residual < 1e-9 for point in refinement.points)
    assert refinement.points[0].max_low_mode_coefficient_error < 5e-6
    assert refinement.points[1].max_low_mode_coefficient_error < 2e-7
    assert refinement.points[0].beta_lambda_error < 5e-7
    assert refinement.points[1].beta_lambda_error < 1e-8
    assert abs(refinement.reference_coefficients[-2]) < 5e-5
    assert abs(refinement.reference_coefficients[-1]) < 1e-5


def test_chapter5_modal_grid_refinement_stabilizes_coefficients():
    from chromonic.chapter5_residual import diagnose_chapter5_modal_grid_refinement

    refinement = diagnose_chapter5_modal_grid_refinement(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        d_rho_factors=(1.2, 1.3, 1.4, 1.5),
        grid_points=(32, 40, 48),
        max_degree=8,
        initial_p2=0.04,
        azimuth_points=128,
        branch_tolerance=5e-9,
        modal_tolerance=1e-10,
    )

    assert refinement.reference_grid_points == 48
    assert all(point.branch_converged for point in refinement.points)
    assert all(point.root.converged for point in refinement.points)
    assert all(point.root.residual.max_abs_residual < 1e-9 for point in refinement.points)
    assert refinement.points[0].max_coefficient_error < 2e-6
    assert refinement.points[1].max_coefficient_error < 6e-7
    assert refinement.points[0].beta_lambda_error < 1.2e-5
    assert refinement.points[1].beta_lambda_error < 5e-6


def test_chapter5_modal_length_cutoff_refinement_stabilizes_coefficients():
    from chromonic.chapter5_residual import diagnose_chapter5_modal_length_refinement

    refinement = diagnose_chapter5_modal_length_refinement(
        beta=1.0,
        stacking_energy=1.4,
        lmax_values=(10, 12, 14),
        d_rho_factors=(1.2, 1.3, 1.4, 1.5),
        grid_points=40,
        max_degree=8,
        initial_p2=0.04,
        azimuth_points=128,
        branch_tolerance=5e-9,
        modal_tolerance=1e-10,
    )

    assert refinement.reference_lmax == 14
    assert all(point.branch_converged for point in refinement.points)
    assert all(point.root.converged for point in refinement.points)
    assert all(point.root.residual.max_abs_residual < 1e-9 for point in refinement.points)
    assert refinement.points[0].max_coefficient_error < 1e-9
    assert refinement.points[1].max_coefficient_error < 1e-10
    assert refinement.points[0].beta_lambda_error < 1e-9
    assert refinement.points[1].beta_lambda_error < 1e-10


def test_chapter5_direct_modal_branch_matches_projected_grid_branch():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_field_legendre_modes,
        solve_chapter5_modal_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=40)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    initial_coefficients = np.zeros(5)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = 0.04

    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        max_degree=8,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    grid_branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )

    assert modal_branch.degrees == (0, 2, 4, 6, 8)
    assert modal_branch.converged
    assert len(modal_branch.points) == len(d_rho_values)
    assert all(point.root.converged for point in modal_branch.points)
    assert all(point.root.residual.max_abs_residual < 1e-9 for point in modal_branch.points)
    for modal_point, grid_point in zip(modal_branch.points, grid_branch.points):
        projected = diagnose_chapter5_field_legendre_modes(
            grid=grid,
            field=grid_point.field,
            max_degree=8,
        )
        assert modal_point.d_rho == grid_point.d_rho
        assert np.max(np.abs(modal_point.root.coefficients - projected.coefficients)) < 2e-6
        assert abs(modal_point.root.beta_lambda_1 - grid_point.beta_lambda_1) < 2e-5


def test_chapter5_modal_root_builds_coexistence_phase_state():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_modal_single_phase_free_energy,
        solve_chapter5_modal_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=40)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    initial_coefficients = np.zeros(5)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = 0.04
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        max_degree=8,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    grid_branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    grid_comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=grid_branch,
        azimuth_points=128,
    )

    modal_diagnostic = diagnose_chapter5_modal_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=modal_branch.points[-1].d_rho,
        lmax=12,
        root=modal_branch.points[-1].root,
        azimuth_points=128,
    )
    modal_state = chapter5_coexistence_phase_state(
        modal_diagnostic,
        aggregate_density=2.0,
    )
    grid_state = chapter5_coexistence_phase_state(
        grid_comparison.entries[-1].nematic,
        aggregate_density=2.0,
    )

    assert modal_branch.points[-1].root.residual.max_abs_residual < 1e-9
    assert modal_diagnostic.field_residual_norm < 5e-6
    assert abs(modal_diagnostic.scalar_residual) < 1e-9
    assert np.isclose(modal_diagnostic.mean_length, grid_comparison.entries[-1].nematic.mean_length)
    assert np.isclose(modal_state.molecule_density, grid_state.molecule_density)
    assert np.max(
        np.abs(modal_state.aggregate_chemical_potentials - grid_state.aggregate_chemical_potentials)
    ) < 2e-6
    assert abs(modal_state.osmotic_pressure - grid_state.osmotic_pressure) < 2e-6


def test_chapter5_modal_branch_drives_coexistence_residual_like_grid_branch():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        chapter5_in_coexistence_residual,
        compare_chapter5_branch_free_energy,
        compare_chapter5_modal_branch_free_energy,
        solve_chapter5_modal_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=40)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    initial_coefficients = np.zeros(5)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = 0.04
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        max_degree=8,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    grid_branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    modal_comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=modal_branch,
        azimuth_points=128,
    )
    grid_comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=grid_branch,
        azimuth_points=128,
    )
    modal_entry = modal_comparison.entries[-1]
    grid_entry = grid_comparison.entries[-1]
    aggregate_density = 2.0
    nematic_fraction = 0.5

    modal_isotropic = chapter5_coexistence_phase_state(
        modal_entry.isotropic,
        aggregate_density=aggregate_density,
    )
    modal_nematic = chapter5_coexistence_phase_state(
        modal_entry.nematic,
        aggregate_density=aggregate_density,
    )
    grid_isotropic = chapter5_coexistence_phase_state(
        grid_entry.isotropic,
        aggregate_density=aggregate_density,
    )
    grid_nematic = chapter5_coexistence_phase_state(
        grid_entry.nematic,
        aggregate_density=aggregate_density,
    )
    total_molecule_density = (
        (1.0 - nematic_fraction) * modal_isotropic.molecule_density
        + nematic_fraction * modal_nematic.molecule_density
    )
    modal_residual = chapter5_in_coexistence_residual(
        isotropic=modal_isotropic,
        nematic=modal_nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
    )
    grid_residual = chapter5_in_coexistence_residual(
        isotropic=grid_isotropic,
        nematic=grid_nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
    )

    assert len(modal_comparison.entries) == len(d_rho_values)
    assert np.max(
        np.abs(modal_entry.nematic.length_probabilities - grid_entry.nematic.length_probabilities)
    ) < 2e-8
    assert abs(modal_entry.free_energy_difference - grid_entry.free_energy_difference) < 3e-7
    assert abs(modal_residual.pressure_residual - grid_residual.pressure_residual) < 1e-12
    assert (
        np.max(
            np.abs(
                modal_residual.chemical_potential_residuals
                - grid_residual.chemical_potential_residuals
            )
        )
        < 2e-7
    )


def test_chapter5_modal_branch_low_order_root_matches_grid_branch_root():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        compare_chapter5_modal_branch_free_energy,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_modal_branch,
        solve_chapter5_modal_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=40)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    initial_coefficients = np.zeros(5)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = 0.04
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        max_degree=8,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    grid_branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    modal_comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=modal_branch,
        azimuth_points=128,
    )
    grid_comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=grid_branch,
        azimuth_points=128,
    )
    nematic_fraction = 0.5
    aggregate_density = 2.0
    modal_entry = modal_comparison.entries[-1]
    total_molecule_density = aggregate_density * (
        (1.0 - nematic_fraction) * modal_entry.isotropic.mean_length
        + nematic_fraction * modal_entry.nematic.mean_length
    )

    modal_root = solve_chapter5_modal_low_order_coexistence_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=modal_branch,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
        branch_index=-1,
        azimuth_points=128,
    )
    grid_root = solve_chapter5_low_order_coexistence_root(
        isotropic=grid_comparison.entries[-1].isotropic,
        nematic=grid_comparison.entries[-1].nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )

    assert modal_root.converged
    assert abs(modal_root.aggregate_density - aggregate_density) < 1e-8
    assert abs(modal_root.residual.pressure_residual) < 1e-12
    assert abs(modal_root.residual.global_molecule_residual) < 1e-12
    assert abs(modal_root.nematic_linear_shift - grid_root.nematic_linear_shift) < 2e-8
    assert (
        np.max(
            np.abs(
                modal_root.residual.chemical_potential_residuals
                - grid_root.residual.chemical_potential_residuals
            )
        )
        < 2e-7
    )


def test_chapter5_modal_molecular_quadratic_density_fraction_root_reports_boundary_failure():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        compare_chapter5_modal_branch_free_energy,
        solve_chapter5_modal_branch,
        solve_chapter5_modal_molecular_quadratic_density_fraction_root,
        solve_chapter5_molecular_quadratic_density_fraction_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    initial_coefficients = np.zeros(5)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = 0.04
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        max_degree=8,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    grid_branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    modal_comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=modal_branch,
        azimuth_points=128,
    )
    grid_comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=grid_branch,
        azimuth_points=128,
    )
    aggregate_density = 2.0
    total_density = aggregate_density * 0.5 * (
        modal_comparison.entries[0].isotropic.mean_length
        + modal_comparison.entries[0].nematic.mean_length
    )

    modal_result = solve_chapter5_modal_molecular_quadratic_density_fraction_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=modal_branch,
        total_molecule_density=total_density,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_nematic_fraction=0.5,
        branch_index=0,
        azimuth_points=128,
    )
    grid_result = solve_chapter5_molecular_quadratic_density_fraction_root(
        isotropic=grid_comparison.entries[0].isotropic,
        nematic=grid_comparison.entries[0].nematic,
        total_molecule_density=total_density,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_nematic_fraction=0.5,
    )

    assert not modal_result.converged
    assert modal_result.boundary_hit
    assert modal_result.nematic_fraction > 0.99
    assert abs(modal_result.nematic_fraction - grid_result.nematic_fraction) < 2e-5
    assert abs(modal_result.residual.max_abs_residual - grid_result.residual.max_abs_residual) < 2e-5


def test_chapter5_modal_state_dependent_molecular_osmotic_branch_replays_grid_closure():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_modal_state_dependent_molecular_osmotic_branch,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        diagnose_chapter5_state_dependent_molecular_osmotic_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        solve_chapter5_modal_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    initial_coefficients = np.zeros(5)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = 0.04
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        max_degree=8,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    grid_branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    grid_comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=grid_branch,
        azimuth_points=128,
    )
    grid_closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=grid_comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    grid_trends = fit_chapter5_molecular_osmotic_closure_trends(
        grid_closure,
        control_name="fractionation_ratio",
    )
    grid_replay = diagnose_chapter5_state_dependent_molecular_osmotic_branch(
        comparison=grid_comparison,
        closure=grid_closure,
        trends=grid_trends,
        tolerance=6e-4,
    )

    modal_replay = diagnose_chapter5_modal_state_dependent_molecular_osmotic_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        control_name="fractionation_ratio",
        closure_tolerance=1e-8,
        replay_tolerance=6e-4,
        azimuth_points=128,
    )

    assert modal_replay.within_tolerance
    assert len(modal_replay.points) == len(grid_replay.points)
    assert modal_replay.max_abs_residual < 6e-4
    assert abs(modal_replay.max_abs_residual - grid_replay.max_abs_residual) < 2e-5
    for modal_point, grid_point in zip(modal_replay.points, grid_replay.points):
        assert abs(modal_point.control_value - grid_point.control_value) < 2e-7
        assert (
            abs(
                modal_point.predicted_nematic_molecular_excess_coefficient
                - grid_point.predicted_nematic_molecular_excess_coefficient
            )
            < 2e-6
        )
        assert abs(modal_point.max_abs_residual - grid_point.max_abs_residual) < 2e-5


def test_chapter5_single_phase_free_energy_diagnostic_compares_isotropic_and_nematic_branches():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_single_phase_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )

    isotropic = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
        field=np.full_like(grid.nodes, isotropic.isotropic_field),
        beta_lambda_1=isotropic.beta_lambda_1,
        azimuth_points=128,
    )
    nematic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
        field=continuation.points[0].field,
        beta_lambda_1=continuation.points[0].beta_lambda_1,
        azimuth_points=128,
    )

    assert np.isclose(np.sum(isotropic_diagnostic.length_probabilities), 1.0)
    assert np.isclose(isotropic_diagnostic.mean_length, isotropic.mean_length)
    assert abs(isotropic_diagnostic.orientational_entropy) < 1e-10
    assert nematic_diagnostic.orientational_entropy > isotropic_diagnostic.orientational_entropy
    assert nematic_diagnostic.p2_amplitude > 0.02
    assert np.isfinite(nematic_diagnostic.reduced_free_energy)

    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    assert len(comparison.entries) == 2
    assert all(np.isfinite(entry.free_energy_difference) for entry in comparison.entries)
    assert comparison.entries[0].nematic.p2_amplitude > comparison.entries[0].isotropic.p2_amplitude


def test_chapter5_free_energy_diagnostic_exposes_onsager_b_matrix_contracting_to_h_excl():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    diagnostic = comparison.entries[0].nematic

    contracted = float(
        diagnostic.length_probabilities
        @ diagnostic.onsager_b_matrix
        @ diagnostic.length_probabilities
    )

    assert diagnostic.onsager_b_matrix.shape == (12, 12)
    assert np.allclose(diagnostic.onsager_b_matrix, diagnostic.onsager_b_matrix.T)
    assert np.isclose(contracted, diagnostic.h_excl_squared, rtol=2e-5, atol=2e-5)


def test_chapter5_coexistence_residual_exposes_pressure_chemical_and_conservation_targets():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        chapter5_in_coexistence_residual,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    aggregate_density = 2.0
    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=aggregate_density,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=aggregate_density,
    )
    nematic_fraction = 0.35
    total_molecule_density = (
        (1.0 - nematic_fraction) * isotropic.molecule_density
        + nematic_fraction * nematic.molecule_density
    )

    residual = chapter5_in_coexistence_residual(
        isotropic=isotropic,
        nematic=nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        projection_order=2,
    )

    assert isotropic.stationarity_residual < 1e-10
    assert nematic.stationarity_residual < 1e-8
    assert abs(residual.pressure_residual) < 1e-12
    assert abs(residual.global_molecule_residual) < 1e-12
    assert residual.phase_fraction_residual == 0.0
    assert residual.max_chemical_potential_residual > 1e-3
    assert residual.chemical_potential_projection.basis_names == ("1", "l")
    assert residual.chemical_potential_projection.max_reconstruction_residual < 1e-10


def test_chapter5_parent_binodal_residual_enforces_length_resolved_lever_rule():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_parent_binodal_residual,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.85,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.15,
    )
    nematic_fraction = 0.4
    parent = (
        (1.0 - nematic_fraction) * isotropic.aggregate_count_densities
        + nematic_fraction * nematic.aggregate_count_densities
    )

    residual = evaluate_chapter5_parent_binodal_residual(
        parent_aggregate_densities=parent,
        isotropic=isotropic,
        nematic=nematic,
        nematic_fraction=nematic_fraction,
    )
    perturbed = evaluate_chapter5_parent_binodal_residual(
        parent_aggregate_densities=parent + np.eye(1, parent.size, 2).ravel() * 0.003,
        isotropic=isotropic,
        nematic=nematic,
        nematic_fraction=nematic_fraction,
    )

    assert residual.chemical_potential_residuals.shape == isotropic.lengths.shape
    assert residual.phase_fraction_residual == 0.0
    assert residual.max_lever_rule_residual < 1e-14
    assert abs(residual.global_molecule_residual) < 1e-13
    assert np.isclose(residual.parent_molecule_density, residual.mixture_molecule_density)
    assert np.isclose(
        residual.max_chemical_potential_residual,
        np.max(np.abs(residual.chemical_potential_residuals)),
    )
    assert residual.max_chemical_potential_residual > 1e-3
    assert perturbed.max_lever_rule_residual == np.max(np.abs(perturbed.lever_rule_residuals))
    assert np.isclose(perturbed.max_lever_rule_residual, 0.003)
    assert np.isclose(perturbed.global_molecule_residual, 3.0 * 0.003)


def test_chapter5_phase_state_from_densities_matches_scaled_probability_state():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        chapter5_coexistence_phase_state_from_densities,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    diagnostic = comparison.entries[0].nematic
    aggregate_density = 2.0

    old_state = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=aggregate_density,
        length_resolved_kernel_excess_coefficient=0.02,
        parsons_lee_excluded_volume_coefficient=0.01,
        parsons_lee_packing_length_scale=0.001,
        unified_excluded_volume_coefficient=0.003,
        unified_maier_saupe_strength=0.002,
        molecular_excess_coefficient=0.004,
        molecular_excess_quadratic_coefficient=0.005,
        osmotic_offset_free_energy_density=-0.006,
    )
    density_state = chapter5_coexistence_phase_state_from_densities(
        diagnostic,
        aggregate_count_densities=old_state.aggregate_count_densities,
        length_resolved_kernel_excess_coefficient=0.02,
        parsons_lee_excluded_volume_coefficient=0.01,
        parsons_lee_packing_length_scale=0.001,
        unified_excluded_volume_coefficient=0.003,
        unified_maier_saupe_strength=0.002,
        molecular_excess_coefficient=0.004,
        molecular_excess_quadratic_coefficient=0.005,
        osmotic_offset_free_energy_density=-0.006,
    )
    biased_counts = old_state.aggregate_count_densities.copy()
    biased_counts[0] *= 1.1
    biased_counts[-1] *= 0.9
    biased_state = chapter5_coexistence_phase_state_from_densities(
        diagnostic,
        aggregate_count_densities=biased_counts,
    )

    assert np.allclose(density_state.aggregate_count_densities, old_state.aggregate_count_densities)
    assert np.allclose(
        density_state.aggregate_chemical_potentials,
        old_state.aggregate_chemical_potentials,
    )
    assert np.isclose(density_state.free_energy_density, old_state.free_energy_density)
    assert np.isclose(density_state.osmotic_pressure, old_state.osmotic_pressure)
    assert np.allclose(biased_state.aggregate_count_densities, biased_counts)
    assert np.isclose(biased_state.aggregate_density, np.sum(biased_counts))
    assert np.isclose(biased_state.molecule_density, np.dot(diagnostic.lengths, biased_counts))
    assert not np.allclose(biased_state.length_probabilities, diagnostic.length_probabilities)


def test_chapter5_parent_binodal_log_state_vector_matches_explicit_residual_layout():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_parent_binodal_residual,
        evaluate_chapter5_parent_binodal_residual_from_log_state,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.9,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.1,
    )
    nematic_fraction = 0.37
    parent = (
        (1.0 - nematic_fraction) * isotropic.aggregate_count_densities
        + nematic_fraction * nematic.aggregate_count_densities
    )
    explicit = evaluate_chapter5_parent_binodal_residual(
        parent_aggregate_densities=parent,
        isotropic=isotropic,
        nematic=nematic,
        nematic_fraction=nematic_fraction,
    )
    vector = evaluate_chapter5_parent_binodal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        nematic_diagnostic=comparison.entries[0].nematic,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=np.log(nematic_fraction / (1.0 - nematic_fraction)),
    )
    l_count = isotropic.lengths.size

    assert np.all(vector.isotropic.aggregate_count_densities > 0.0)
    assert np.all(vector.nematic.aggregate_count_densities > 0.0)
    assert np.isclose(vector.residual.nematic_fraction, nematic_fraction)
    assert np.allclose(
        vector.residual.chemical_potential_residuals,
        explicit.chemical_potential_residuals,
    )
    assert np.allclose(vector.residual.lever_rule_residuals, explicit.lever_rule_residuals)
    assert np.isclose(vector.residual.pressure_residual, explicit.pressure_residual)
    assert vector.residual_vector.shape == (2 * l_count + 1,)
    assert np.allclose(vector.residual_vector[:l_count], explicit.chemical_potential_residuals)
    assert np.isclose(vector.residual_vector[l_count], explicit.pressure_residual)
    assert np.allclose(vector.residual_vector[l_count + 1 :], explicit.lever_rule_residuals)
    assert np.isclose(vector.max_abs_residual, np.max(np.abs(vector.residual_vector)))


def test_chapter5_parent_binodal_log_state_accepts_phase_specific_molecular_osmotic_terms():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_parent_binodal_residual_from_log_state,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.9,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.1,
    )
    nematic_fraction = 0.37
    parent = (
        (1.0 - nematic_fraction) * isotropic.aggregate_count_densities
        + nematic_fraction * nematic.aggregate_count_densities
    )
    logit = np.log(nematic_fraction / (1.0 - nematic_fraction))
    baseline = evaluate_chapter5_parent_binodal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        nematic_diagnostic=comparison.entries[0].nematic,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=logit,
    )
    coefficient = 0.0007
    offset = 0.003
    shifted = evaluate_chapter5_parent_binodal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        nematic_diagnostic=comparison.entries[0].nematic,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=logit,
        nematic_molecular_excess_coefficient=coefficient,
        nematic_osmotic_offset_free_energy_density=offset,
    )

    assert np.allclose(
        shifted.residual.chemical_potential_residuals
        - baseline.residual.chemical_potential_residuals,
        -coefficient * baseline.residual.lengths,
    )
    assert np.isclose(
        shifted.residual.pressure_residual - baseline.residual.pressure_residual,
        offset,
    )
    assert np.allclose(
        shifted.residual.lever_rule_residuals,
        baseline.residual.lever_rule_residuals,
    )
    assert np.isclose(shifted.nematic.molecular_excess_coefficient, coefficient)
    assert np.isclose(shifted.nematic.osmotic_offset_free_energy_density, offset)


def test_chapter5_parent_binodal_affine_reservoir_calibration_removes_full_length_residual():
    from chromonic.chapter5_residual import (
        calibrate_chapter5_parent_binodal_affine_reservoir,
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_field_legendre_modes,
        evaluate_chapter5_parent_binodal_modal_residual_from_log_state,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    point = continuation.points[0]
    modal_projection = diagnose_chapter5_field_legendre_modes(
        grid=grid,
        field=point.field,
        max_degree=6,
    )
    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.9,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.1,
    )
    nematic_fraction = 0.37
    parent = (
        (1.0 - nematic_fraction) * isotropic.aggregate_count_densities
        + nematic_fraction * nematic.aggregate_count_densities
    )
    combined = evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal_projection.degrees,
        nematic_coefficients=modal_projection.coefficients,
        nematic_beta_lambda_1=point.beta_lambda_1,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=np.log(nematic_fraction / (1.0 - nematic_fraction)),
        azimuth_points=128,
    )

    calibration = calibrate_chapter5_parent_binodal_affine_reservoir(
        combined.binodal.residual,
    )
    shifted = evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal_projection.degrees,
        nematic_coefficients=modal_projection.coefficients,
        nematic_beta_lambda_1=point.beta_lambda_1,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=np.log(nematic_fraction / (1.0 - nematic_fraction)),
        azimuth_points=128,
        nematic_aggregate_excess_coefficient=(
            calibration.nematic_aggregate_excess_coefficient
        ),
        nematic_molecular_excess_coefficient=(
            calibration.nematic_molecular_excess_coefficient
        ),
        nematic_osmotic_offset_free_energy_density=(
            calibration.nematic_osmotic_offset_free_energy_density
        ),
    )

    assert combined.binodal.residual.max_chemical_potential_residual > 0.09
    assert abs(combined.binodal.residual.pressure_residual) > 0.19
    assert calibration.max_corrected_chemical_potential_residual < 1e-5
    assert abs(calibration.corrected_pressure_residual) < 1e-14
    assert calibration.max_corrected_binodal_residual < 1e-5
    assert calibration.chemical_potential_projection.basis_names == ("1", "l")
    assert np.isclose(
        calibration.nematic_aggregate_excess_coefficient,
        calibration.chemical_potential_projection.coefficients[0],
    )
    assert np.isclose(
        calibration.nematic_molecular_excess_coefficient,
        calibration.chemical_potential_projection.coefficients[1],
    )
    assert np.isclose(
        calibration.nematic_osmotic_offset_free_energy_density,
        -combined.binodal.residual.pressure_residual,
    )
    assert shifted.binodal.residual.max_chemical_potential_residual < 1e-5
    assert abs(shifted.binodal.residual.pressure_residual) < 1e-14
    assert shifted.binodal.residual.max_lever_rule_residual < 1e-14
    assert np.isclose(
        shifted.binodal.nematic.aggregate_excess_coefficient,
        calibration.nematic_aggregate_excess_coefficient,
    )


def test_chapter5_parent_binodal_affine_reservoir_branch_tracks_fractionation_trend():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_affine_reservoir_trend_replay_branch,
        diagnose_chapter5_parent_binodal_affine_reservoir_branch,
        diagnose_chapter5_one_latent_affine_reservoir_state_replay,
        fit_chapter5_affine_reservoir_branch_trends,
        fit_chapter5_one_latent_affine_reservoir,
        fit_chapter5_one_latent_affine_reservoir_state_map,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=branch,
        azimuth_points=128,
    )

    scan = diagnose_chapter5_parent_binodal_affine_reservoir_branch(
        comparison=comparison,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.37,
    )
    fractionation = np.array([point.fractionation_ratio for point in scan.points])
    aggregate_offsets = np.array(
        [
            point.calibration.nematic_aggregate_excess_coefficient
            for point in scan.points
        ]
    )
    molecular_offsets = np.array(
        [
            point.calibration.nematic_molecular_excess_coefficient
            for point in scan.points
        ]
    )
    osmotic_offsets = np.array(
        [
            point.calibration.nematic_osmotic_offset_free_energy_density
            for point in scan.points
        ]
    )

    assert len(scan.points) == 4
    assert scan.max_corrected_chemical_potential_residual < 1e-10
    assert scan.max_corrected_binodal_residual < 1e-10
    assert np.all(np.diff(fractionation) > 0.0)
    assert np.all(np.diff(molecular_offsets) > 0.0)
    assert np.max(np.abs(aggregate_offsets - aggregate_offsets[0])) < 5e-9
    assert np.allclose(osmotic_offsets, 0.2)

    trends = fit_chapter5_affine_reservoir_branch_trends(scan)

    assert trends.control_name == "fractionation_ratio"
    assert trends.max_fit_residual < 3e-4
    assert trends.nematic_molecular_excess_coefficient.slope > 0.0
    assert abs(trends.nematic_osmotic_offset_free_energy_density.slope) < 1e-9
    assert np.allclose(
        trends.nematic_molecular_excess_coefficient.fitted_values,
        molecular_offsets,
        atol=3e-4,
    )

    replay = diagnose_chapter5_affine_reservoir_trend_replay_branch(
        comparison=comparison,
        targets=scan,
        trends=trends,
        tolerance=4e-3,
    )

    assert replay.within_tolerance
    assert replay.max_parameter_fit_residual < 3e-4
    assert replay.max_abs_residual < 4e-3
    assert replay.max_abs_residual > trends.max_fit_residual
    assert max(point.molecular_excess_error for point in replay.points) == np.max(
        np.abs(trends.nematic_molecular_excess_coefficient.fit_residuals)
    )

    one_latent = fit_chapter5_one_latent_affine_reservoir(scan)

    assert one_latent.latent_source == "nematic_molecular_excess_coefficient"
    assert one_latent.latent_monotone_increasing
    assert one_latent.molecular_slope > 0.0
    assert one_latent.max_molecular_excess_error < 1e-14
    assert one_latent.max_aggregate_excess_error < 5e-9
    assert one_latent.max_osmotic_offset_error < 1e-12
    assert np.isclose(one_latent.points[0].latent_coordinate, 0.0)
    assert np.isclose(one_latent.points[-1].latent_coordinate, 1.0)

    state_map = fit_chapter5_one_latent_affine_reservoir_state_map(
        one_latent,
        control_name="d_rho",
    )
    state_replay = diagnose_chapter5_one_latent_affine_reservoir_state_replay(
        comparison=comparison,
        targets=scan,
        fit=one_latent,
        state_map=state_map,
        tolerance=7e-4,
    )

    assert state_map.control_name == "d_rho"
    assert state_map.max_fit_residual < 6e-3
    assert state_replay.within_tolerance
    assert state_replay.max_latent_coordinate_error < 6e-3
    assert state_replay.max_abs_residual < 7e-4
    assert state_replay.max_abs_residual < replay.max_abs_residual


def test_chapter5_parent_binodal_fractionation_ledger_tracks_length_enrichment():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_parent_binodal_affine_reservoir_branch,
        diagnose_chapter5_parent_binodal_fractionation_ledger,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=branch,
        azimuth_points=128,
    )
    scan = diagnose_chapter5_parent_binodal_affine_reservoir_branch(
        comparison=comparison,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.37,
    )

    ledger = diagnose_chapter5_parent_binodal_fractionation_ledger(scan)

    assert len(ledger.points) == 4
    assert ledger.max_corrected_binodal_residual == scan.max_corrected_binodal_residual
    assert ledger.fractionation_monotone_increasing
    assert ledger.all_long_aggregate_enrichment_monotone
    assert ledger.min_fractionation_ratio > 1.0
    for point in ledger.points:
        assert np.isclose(np.sum(point.isotropic_length_probabilities), 1.0)
        assert np.isclose(np.sum(point.nematic_length_probabilities), 1.0)
        assert np.all(np.diff(point.enrichment_ratios) > 0.0)
        assert point.short_aggregate_depleted
        assert point.long_aggregate_enriched
        assert point.log_enrichment_slope > 0.0


def test_chapter5_parent_binodal_fixed_odf_solver_converges_in_identical_phase_limit():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_parent_binodal_fixed_odf_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    state = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.8,
    )
    phase_fraction = 0.42
    logit = np.log(phase_fraction / (1.0 - phase_fraction))
    root = solve_chapter5_parent_binodal_fixed_odf_root(
        parent_aggregate_densities=state.aggregate_count_densities,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        nematic_diagnostic=comparison.entries[0].isotropic,
        initial_log_isotropic_aggregate_densities=np.log(state.aggregate_count_densities),
        initial_log_nematic_aggregate_densities=np.log(state.aggregate_count_densities),
        initial_nematic_fraction_logit=logit,
        max_iterations=4,
        tolerance=1e-12,
    )

    assert root.converged
    assert root.iterations == 0
    assert root.result.max_abs_residual < 1e-12
    assert np.isclose(root.result.residual.nematic_fraction, phase_fraction)


def test_chapter5_parent_binodal_fixed_odf_solver_reduces_density_offset():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_parent_binodal_fixed_odf_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    state = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.8,
    )
    initial_counts = 1.03 * state.aggregate_count_densities
    root = solve_chapter5_parent_binodal_fixed_odf_root(
        parent_aggregate_densities=state.aggregate_count_densities,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        nematic_diagnostic=comparison.entries[0].isotropic,
        initial_log_isotropic_aggregate_densities=np.log(initial_counts),
        initial_log_nematic_aggregate_densities=np.log(initial_counts),
        initial_nematic_fraction_logit=0.0,
        max_iterations=8,
        tolerance=1e-10,
    )

    assert root.converged
    assert root.residual_norm_history[0] > 1e-3
    assert root.result.max_abs_residual < 1e-10
    assert np.allclose(
        root.result.isotropic.aggregate_count_densities,
        state.aggregate_count_densities,
        rtol=1e-8,
        atol=1e-10,
    )
    assert np.allclose(
        root.result.nematic.aggregate_count_densities,
        state.aggregate_count_densities,
        rtol=1e-8,
        atol=1e-10,
    )


def test_chapter5_parent_binodal_fixed_odf_nontrivial_attempt_reports_boundary_failure():
    from scripts.scan_chapter5_parent_binodal_fixed_odf_attempt import run_attempt

    root = run_attempt()
    residual = root.result.residual

    assert not root.converged
    assert root.residual_norm_history[0] > 0.19
    assert root.result.max_abs_residual < 0.01
    assert residual.max_chemical_potential_residual < 1e-8
    assert residual.max_lever_rule_residual > 0.009
    assert residual.nematic_fraction > 0.99
    assert residual.max_stationarity_residual > 0.6


def test_chapter5_parent_binodal_modal_residual_appends_stationarity_block():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_field_legendre_modes,
        evaluate_chapter5_modal_residual,
        evaluate_chapter5_parent_binodal_modal_residual_from_log_state,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    point = continuation.points[0]
    modal_projection = diagnose_chapter5_field_legendre_modes(
        grid=grid,
        field=point.field,
        max_degree=6,
    )
    isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=1.9,
    )
    nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.1,
    )
    phase_fraction = 0.37
    parent = (
        (1.0 - phase_fraction) * isotropic.aggregate_count_densities
        + phase_fraction * nematic.aggregate_count_densities
    )
    logit = np.log(phase_fraction / (1.0 - phase_fraction))
    combined = evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal_projection.degrees,
        nematic_coefficients=modal_projection.coefficients,
        nematic_beta_lambda_1=point.beta_lambda_1,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=logit,
        azimuth_points=128,
    )
    modal_residual = evaluate_chapter5_modal_residual(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal_projection.degrees,
        coefficients=modal_projection.coefficients,
        beta_lambda_1=point.beta_lambda_1,
        azimuth_points=128,
    )
    perturbed = evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal_projection.degrees,
        nematic_coefficients=modal_projection.coefficients + np.array([0.0, 0.01, 0.0, 0.0]),
        nematic_beta_lambda_1=point.beta_lambda_1,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=logit,
        azimuth_points=128,
    )
    shifted = evaluate_chapter5_parent_binodal_modal_residual_from_log_state(
        parent_aggregate_densities=parent,
        isotropic_diagnostic=comparison.entries[0].isotropic,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=modal_projection.degrees,
        nematic_coefficients=modal_projection.coefficients,
        nematic_beta_lambda_1=point.beta_lambda_1,
        log_isotropic_aggregate_densities=np.log(isotropic.aggregate_count_densities),
        log_nematic_aggregate_densities=np.log(nematic.aggregate_count_densities),
        nematic_fraction_logit=logit,
        azimuth_points=128,
        nematic_molecular_excess_coefficient=0.0007,
        nematic_osmotic_offset_free_energy_density=0.003,
    )

    binodal_size = combined.binodal.residual_vector.size
    l_count = combined.binodal.residual.lengths.size
    assert combined.residual_vector.shape == (
        combined.binodal.residual_vector.size + modal_residual.vector.size,
    )
    assert np.allclose(combined.residual_vector[:binodal_size], combined.binodal.residual_vector)
    assert np.allclose(combined.residual_vector[binodal_size:], modal_residual.vector)
    assert np.isclose(combined.max_abs_residual, np.max(np.abs(combined.residual_vector)))
    assert perturbed.modal.max_abs_residual > combined.modal.max_abs_residual
    assert perturbed.binodal.nematic.p2_amplitude > combined.binodal.nematic.p2_amplitude
    assert not np.isclose(
        perturbed.binodal.nematic.free_energy_density,
        combined.binodal.nematic.free_energy_density,
    )
    assert np.allclose(shifted.modal.vector, combined.modal.vector)
    assert np.allclose(
        shifted.binodal.residual.chemical_potential_residuals
        - combined.binodal.residual.chemical_potential_residuals,
        -0.0007 * combined.binodal.residual.lengths,
    )
    assert np.isclose(
        shifted.binodal.residual.pressure_residual
        - combined.binodal.residual.pressure_residual,
        0.003,
    )
    assert np.allclose(
        shifted.residual_vector[:l_count],
        shifted.binodal.residual.chemical_potential_residuals,
    )


def test_chapter5_parent_binodal_modal_solver_converges_in_isotropic_exact_limit():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        diagnose_chapter5_single_phase_free_energy,
        solve_chapter5_parent_binodal_modal_root,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(num_points=24)
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.8,
        lmax=12,
    )
    isotropic_field = np.full_like(grid.nodes, branch.isotropic_field)
    diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.8,
        lmax=12,
        field=isotropic_field,
        beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=128,
    )
    state = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=1.6,
    )
    degrees = (0, 2, 4, 6)
    coefficients = np.array([branch.isotropic_field, 0.0, 0.0, 0.0])
    fraction = 0.45
    root = solve_chapter5_parent_binodal_modal_root(
        parent_aggregate_densities=state.aggregate_count_densities,
        isotropic_diagnostic=diagnostic,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=0.8,
        lmax=12,
        degrees=degrees,
        initial_log_isotropic_aggregate_densities=np.log(state.aggregate_count_densities),
        initial_log_nematic_aggregate_densities=np.log(state.aggregate_count_densities),
        initial_nematic_fraction_logit=np.log(fraction / (1.0 - fraction)),
        initial_nematic_coefficients=coefficients,
        initial_nematic_beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=128,
        max_iterations=4,
        tolerance=2e-4,
    )

    assert root.converged
    assert root.iterations == 0
    assert root.result.max_abs_residual < 2e-4
    assert root.result.modal.max_abs_residual < 2e-4
    assert root.result.binodal.residual.max_chemical_potential_residual < 1e-12
    assert root.result.binodal.residual.max_lever_rule_residual < 1e-14
    assert np.isclose(root.result.binodal.residual.nematic_fraction, fraction)


def test_chapter5_parent_binodal_modal_nontrivial_attempt_keeps_boundary_failure():
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    root = run_attempt()
    residual = root.result.binodal.residual

    assert not root.converged
    assert root.result.modal.max_abs_residual < 1e-10
    assert residual.max_chemical_potential_residual < 1e-8
    assert residual.nematic_fraction > 0.99
    assert residual.max_lever_rule_residual > 0.009
    assert root.result.max_abs_residual < 0.01


def test_chapter5_parent_binodal_boundary_collapse_routes_to_cloud_limit():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_parent_binodal_boundary_collapse,
    )
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    root = run_attempt()
    diagnostic = diagnose_chapter5_parent_binodal_boundary_collapse(root)

    assert diagnostic.classification == "cloud_limit_required"
    assert diagnostic.recommended_next_problem == "isotropic_shadow_from_nematic_cloud"
    assert diagnostic.majority_phase == "nematic"
    assert diagnostic.minority_phase == "isotropic"
    assert diagnostic.boundary_hit
    assert diagnostic.modal_stationarity_closed
    assert diagnostic.chemical_potential_closed
    assert not diagnostic.lever_rule_closed
    assert diagnostic.nematic_fraction > 0.99
    assert diagnostic.distance_to_nearest_boundary < 0.01
    assert diagnostic.max_lever_rule_residual > 0.009


def test_chapter5_parent_binodal_boundary_residual_uses_majority_phase_as_cloud():
    from chromonic.chapter5_residual import (
        evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
    )
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    root = run_attempt()
    residual = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(root)

    assert residual.problem == "isotropic_shadow_from_nematic_cloud"
    assert residual.cloud_phase == "nematic"
    assert residual.shadow_phase == "isotropic"
    assert residual.residual_kind == "chemical_potential_pressure_no_lever_rule"
    assert residual.cloud_fraction_at_parent_boundary > 0.99
    assert residual.shadow_fraction_at_parent_boundary < 0.01
    assert residual.cloud_mean_length > residual.shadow_mean_length
    assert residual.max_chemical_potential_residual < 1e-8
    assert abs(residual.pressure_residual) < 2e-3
    assert residual.max_abs_residual < 2e-3
    assert residual.max_parent_cloud_distribution_residual < 0.01
    assert residual.max_parent_cloud_distribution_residual > residual.max_abs_residual


def test_chapter5_cloud_shadow_boundary_residual_splits_terms():
    from chromonic.chapter5_residual import (
        evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
    )
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    residual = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(
        run_attempt(),
    )
    contributions = residual.derivative_contributions
    total_mu = np.sum(
        [entry.chemical_potential_residuals for entry in contributions],
        axis=0,
    )
    total_pressure = sum(entry.pressure_residual for entry in contributions)

    assert residual.problem == "isotropic_shadow_from_nematic_cloud"
    assert {entry.name for entry in contributions} == {
        "base_stack_mix_orient",
        "orientation_excess",
        "kernel_excess",
        "length_resolved_kernel_excess",
        "parsons_lee_excluded_volume",
        "unified_excluded_volume_and_meanfield",
        "aggregate_excess",
        "molecular_excess",
        "osmotic_offset",
    }
    assert np.allclose(total_mu, residual.chemical_potential_residuals)
    assert np.isclose(total_pressure, residual.pressure_residual)
    assert max(entry.max_abs_chemical_potential_residual for entry in contributions) > 0.0
    assert any(abs(entry.pressure_residual) > 0.0 for entry in contributions)


def test_chapter5_cloud_shadow_pressure_closure_reports_required_cloud_offset():
    from chromonic.chapter5_residual import (
        calibrate_chapter5_cloud_shadow_osmotic_pressure_closure,
        evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
    )
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    residual = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(
        run_attempt(),
    )
    closure = calibrate_chapter5_cloud_shadow_osmotic_pressure_closure(
        residual,
        offset_phase="cloud",
    )

    assert closure.offset_phase == "cloud"
    assert closure.offset_phase_name == "nematic"
    assert closure.untouched_phase_name == "isotropic"
    assert closure.pressure_sign_convention == "cloud_pressure_minus_shadow_pressure"
    assert np.isclose(
        closure.required_osmotic_offset_free_energy_density,
        residual.pressure_residual,
    )
    assert closure.required_osmotic_offset_free_energy_density > 0.0
    assert abs(closure.corrected_pressure_residual) < 1e-14
    assert np.allclose(
        closure.corrected_chemical_potential_residuals,
        residual.chemical_potential_residuals,
    )
    assert closure.max_corrected_chemical_potential_residual < 1e-8
    assert closure.max_corrected_cloud_shadow_residual < 1e-8
    assert closure.max_parent_cloud_distribution_residual > 0.009
    assert closure.interpretation == "positive_cloud_offset_lowers_cloud_pressure"


def test_chapter5_cloud_shadow_physical_response_summary_identifies_needed_offset():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_cloud_shadow_physical_response_summary,
        evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
    )
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    residual = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(
        run_attempt(),
    )
    summary = diagnose_chapter5_cloud_shadow_physical_response_summary(residual)

    assert summary.problem == residual.problem
    assert summary.dominant_pressure_term == "base_stack_mix_orient"
    assert summary.dominant_chemical_potential_term == "base_stack_mix_orient"
    assert summary.optional_control_pressure_residual == 0.0
    assert summary.max_optional_control_chemical_potential_residual == 0.0
    assert np.isclose(summary.required_cloud_osmotic_offset, residual.pressure_residual)
    assert summary.required_cloud_osmotic_offset > 0.0
    assert summary.pressure_closure_strategy == "positive_cloud_osmotic_offset"
    assert summary.pressure_residual_accounted
    assert summary.chemical_potential_residual_accounted
    assert summary.next_physical_target == (
        "derive_positive_cloud_osmotic_offset_without_length_mu_distortion"
    )


def test_chapter5_cloud_shadow_unified_reservoir_mechanism_closes_summary_target():
    from chromonic.chapter5_residual import (
        diagnose_chapter5_cloud_shadow_unified_reservoir_mechanism,
        evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
    )
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    residual = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(
        run_attempt(),
    )
    mechanism = diagnose_chapter5_cloud_shadow_unified_reservoir_mechanism(
        residual,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )

    assert mechanism.summary.required_cloud_osmotic_offset > 0.0
    assert np.isclose(
        mechanism.ledger.target_osmotic_offset_free_energy_density,
        mechanism.summary.required_cloud_osmotic_offset,
    )
    assert mechanism.ledger.accepted_pure_offset_mechanism == "reservoir_grand_potential_offset"
    assert mechanism.reservoir.can_close_cloud_shadow_pressure_target
    assert mechanism.reservoir.compatible_with_pressure_only_target
    assert mechanism.replay.pressure_target_closed
    assert mechanism.replay.chemical_potentials_preserved
    assert mechanism.closes_pressure_without_mu_distortion
    assert mechanism.next_derivation_target == (
        "derive_small_positive_order_coupled_reservoir_binding"
    )


def test_chapter5_cloud_shadow_unified_reservoir_replay_closes_boundary_pressure():
    from chromonic.chapter5_residual import (
        evaluate_chapter5_cloud_shadow_residual_from_boundary_root,
        replay_chapter5_cloud_shadow_unified_reservoir,
    )
    from chromonic.unified_free_energy import (
        diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset,
    )
    from scripts.scan_chapter5_parent_binodal_modal_attempt import run_attempt

    residual = evaluate_chapter5_cloud_shadow_residual_from_boundary_root(
        run_attempt(),
    )
    reservoir = diagnose_unified_order_coupled_langmuir_reservoir_osmotic_offset(
        target_osmotic_offset_free_energy_density=residual.pressure_residual,
        low_activity=1.0,
        high_activity=100.0,
        isotropic_binding_constant=0.01,
        reservoir_site_density=1.0,
        isotropic_order_parameter=0.0,
        nematic_order_parameter=0.8,
        activity_name="salt_mM",
    )
    replay = replay_chapter5_cloud_shadow_unified_reservoir(
        residual,
        reservoir,
    )

    assert replay.source_residual is residual
    assert replay.reservoir is reservoir
    assert replay.offset_phase == "cloud"
    assert replay.offset_phase_name == "nematic"
    assert replay.untouched_phase_name == "isotropic"
    assert replay.binding_law == "ln K_alpha = ln K0 + epsilon_res S_alpha"
    assert 0.003 < replay.required_order_coupling < 0.004
    assert np.isclose(
        replay.applied_osmotic_offset_free_energy_density,
        residual.pressure_residual,
    )
    assert abs(replay.corrected_pressure_residual) < 1e-12
    assert np.allclose(
        replay.corrected_chemical_potential_residuals,
        residual.chemical_potential_residuals,
    )
    assert replay.max_corrected_chemical_potential_residual < 1e-8
    assert replay.max_corrected_cloud_shadow_residual < 1e-8
    assert replay.pressure_target_closed
    assert replay.chemical_potentials_preserved
    assert replay.compatible_with_pressure_only_target


def test_chapter5_phase_state_pressure_is_derived_from_free_energy_legendre_transform():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    state = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=2.0,
    )
    legendre_pressure = (
        float(np.dot(state.aggregate_count_densities, state.aggregate_chemical_potentials))
        - state.free_energy_density
    )

    assert np.isclose(state.osmotic_pressure, legendre_pressure)
    assert np.isclose(state.osmotic_pressure, state.pressure_from_free_energy)
    assert np.isclose(np.sum(state.aggregate_count_densities), state.aggregate_density)
    assert np.isclose(
        np.dot(state.aggregate_count_densities, state.lengths),
        state.molecule_density,
    )


def test_chapter5_phase_state_orientation_excess_is_free_energy_derived():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    coefficient = 0.25

    ideal = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=density,
    )
    structured = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=density,
        orientation_excess_quadratic_coefficient=coefficient,
    )
    expected_free_energy_shift = coefficient * comparison.entries[0].nematic.p2_amplitude**2 * density**2
    expected_mu_shift = (
        2.0 * coefficient * comparison.entries[0].nematic.p2_amplitude**2 * density
    )

    assert expected_free_energy_shift > 0.0
    assert np.allclose(
        structured.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        expected_mu_shift,
    )
    assert np.isclose(
        structured.free_energy_density - ideal.free_energy_density,
        expected_free_energy_shift,
    )
    assert np.isclose(
        structured.osmotic_pressure - ideal.osmotic_pressure,
        expected_free_energy_shift,
    )
    assert np.isclose(structured.orientation_excess_quadratic_coefficient, coefficient)
    assert np.isclose(structured.orientation_excess_free_energy_density, expected_free_energy_shift)


def test_chapter5_phase_state_kernel_excess_uses_onsager_h_excl_scalar():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    coefficient = 0.25
    diagnostic = comparison.entries[0].nematic

    ideal = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
    )
    structured = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        kernel_excess_quadratic_coefficient=coefficient,
    )
    expected_free_energy_shift = coefficient * diagnostic.h_excl_squared * density**2
    expected_mu_shift = 2.0 * coefficient * diagnostic.h_excl_squared * density

    assert diagnostic.h_excl_squared > 0.0
    assert np.allclose(
        structured.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        expected_mu_shift,
    )
    assert np.isclose(
        structured.free_energy_density - ideal.free_energy_density,
        expected_free_energy_shift,
    )
    assert np.isclose(
        structured.osmotic_pressure - ideal.osmotic_pressure,
        expected_free_energy_shift,
    )
    assert np.isclose(structured.kernel_excess_quadratic_coefficient, coefficient)
    assert np.isclose(structured.kernel_excess_free_energy_density, expected_free_energy_shift)


def test_chapter5_phase_state_length_resolved_kernel_excess_uses_b_matrix_derivative():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    coefficient = 0.25
    diagnostic = comparison.entries[0].nematic

    ideal = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
    )
    structured = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        length_resolved_kernel_excess_coefficient=coefficient,
    )
    aggregate_counts = density * diagnostic.length_probabilities
    expected_mu_shift = 2.0 * coefficient * diagnostic.onsager_b_matrix @ aggregate_counts
    expected_free_energy_shift = float(
        coefficient * aggregate_counts @ diagnostic.onsager_b_matrix @ aggregate_counts
    )

    assert np.max(expected_mu_shift) - np.min(expected_mu_shift) > 1e-3
    assert np.allclose(
        structured.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        expected_mu_shift,
    )
    assert np.isclose(
        structured.free_energy_density - ideal.free_energy_density,
        expected_free_energy_shift,
    )
    assert np.isclose(
        structured.osmotic_pressure - ideal.osmotic_pressure,
        expected_free_energy_shift,
    )
    assert np.isclose(structured.length_resolved_kernel_excess_coefficient, coefficient)
    assert np.isclose(
        structured.length_resolved_kernel_excess_free_energy_density,
        expected_free_energy_shift,
    )


def test_chapter5_phase_state_parsons_lee_kernel_excess_includes_gprime_derivative():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.finite_density import parsons_lee_scale, parsons_lee_scale_derivative
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    coefficient = 0.25
    packing_length_scale = 0.02
    diagnostic = comparison.entries[0].nematic

    ideal = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
    )
    structured = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        parsons_lee_excluded_volume_coefficient=coefficient,
        parsons_lee_packing_length_scale=packing_length_scale,
    )
    aggregate_counts = density * diagnostic.length_probabilities
    packing_volumes = packing_length_scale * diagnostic.lengths
    packing_fraction = float(np.dot(aggregate_counts, packing_volumes))
    b_contraction = float(aggregate_counts @ diagnostic.onsager_b_matrix @ aggregate_counts)
    expected_free_energy_shift = (
        0.5 * coefficient * parsons_lee_scale(packing_fraction) * b_contraction
    )
    expected_mu_shift = (
        coefficient * parsons_lee_scale(packing_fraction) * (diagnostic.onsager_b_matrix @ aggregate_counts)
        + 0.5
        * coefficient
        * parsons_lee_scale_derivative(packing_fraction)
        * packing_volumes
        * b_contraction
    )

    assert 0.0 < packing_fraction < 1.0
    assert np.max(expected_mu_shift) - np.min(expected_mu_shift) > 1e-3
    assert np.allclose(
        structured.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        expected_mu_shift,
    )
    assert np.isclose(
        structured.free_energy_density - ideal.free_energy_density,
        expected_free_energy_shift,
    )
    assert np.isclose(
        structured.osmotic_pressure - ideal.osmotic_pressure,
        float(np.dot(aggregate_counts, expected_mu_shift) - expected_free_energy_shift),
    )
    assert np.isclose(structured.parsons_lee_packing_fraction, packing_fraction)
    assert np.isclose(
        structured.parsons_lee_excluded_volume_free_energy_density,
        expected_free_energy_shift,
    )


def test_chapter5_phase_state_molecular_excess_penalty_is_linear_free_energy_term():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    coefficient = 0.0007
    diagnostic = comparison.entries[0].nematic

    ideal = chapter5_coexistence_phase_state(diagnostic, aggregate_density=density)
    shifted = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        molecular_excess_coefficient=coefficient,
    )

    assert np.allclose(
        shifted.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        coefficient * diagnostic.lengths,
    )
    assert np.isclose(
        shifted.free_energy_density - ideal.free_energy_density,
        coefficient * ideal.molecule_density,
    )
    assert np.isclose(shifted.osmotic_pressure, ideal.osmotic_pressure)
    assert np.isclose(shifted.molecular_excess_coefficient, coefficient)
    assert np.isclose(
        shifted.molecular_excess_free_energy_density,
        coefficient * ideal.molecule_density,
    )


def test_chapter5_phase_state_aggregate_excess_penalty_is_constant_mu_shift():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    coefficient = -0.012
    diagnostic = comparison.entries[0].nematic

    ideal = chapter5_coexistence_phase_state(diagnostic, aggregate_density=density)
    shifted = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        aggregate_excess_coefficient=coefficient,
    )

    assert np.allclose(
        shifted.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        coefficient,
    )
    assert np.isclose(
        shifted.free_energy_density - ideal.free_energy_density,
        coefficient * ideal.aggregate_density,
    )
    assert np.isclose(shifted.osmotic_pressure, ideal.osmotic_pressure)
    assert np.isclose(shifted.aggregate_excess_coefficient, coefficient)
    assert np.isclose(
        shifted.aggregate_excess_free_energy_density,
        coefficient * ideal.aggregate_density,
    )


def test_chapter5_phase_state_molecular_quadratic_excess_adds_pressure_response():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    linear_coefficient = 0.0007
    quadratic_coefficient = 0.004
    diagnostic = comparison.entries[0].nematic

    ideal = chapter5_coexistence_phase_state(diagnostic, aggregate_density=density)
    shifted = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        molecular_excess_coefficient=linear_coefficient,
        molecular_excess_quadratic_coefficient=quadratic_coefficient,
    )
    molecule_density = ideal.molecule_density

    expected_free_energy_shift = (
        linear_coefficient * molecule_density
        + 0.5 * quadratic_coefficient * molecule_density**2
    )
    expected_mu_shift = (
        linear_coefficient + quadratic_coefficient * molecule_density
    ) * diagnostic.lengths
    expected_pressure_shift = 0.5 * quadratic_coefficient * molecule_density**2

    assert np.allclose(
        shifted.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        expected_mu_shift,
    )
    assert np.isclose(
        shifted.free_energy_density - ideal.free_energy_density,
        expected_free_energy_shift,
    )
    assert np.isclose(
        shifted.osmotic_pressure - ideal.osmotic_pressure,
        expected_pressure_shift,
    )
    assert np.isclose(shifted.molecular_excess_quadratic_coefficient, quadratic_coefficient)


def test_chapter5_phase_state_osmotic_offset_changes_pressure_without_mu_shift():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    offset = 0.003
    diagnostic = comparison.entries[0].nematic

    ideal = chapter5_coexistence_phase_state(diagnostic, aggregate_density=density)
    shifted = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        osmotic_offset_free_energy_density=offset,
    )

    assert np.allclose(
        shifted.aggregate_chemical_potentials,
        ideal.aggregate_chemical_potentials,
    )
    assert np.isclose(shifted.free_energy_density - ideal.free_energy_density, offset)
    assert np.isclose(shifted.osmotic_pressure - ideal.osmotic_pressure, -offset)
    assert np.isclose(shifted.osmotic_offset_free_energy_density, offset)


def test_chapter5_phase_state_exposes_derivative_consistent_term_ledger():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    diagnostic = comparison.entries[0].nematic
    density = 2.0

    ideal = chapter5_coexistence_phase_state(diagnostic, aggregate_density=density)
    structured = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        orientation_excess_quadratic_coefficient=0.11,
        kernel_excess_quadratic_coefficient=0.07,
        length_resolved_kernel_excess_coefficient=0.03,
        parsons_lee_excluded_volume_coefficient=0.05,
        parsons_lee_packing_length_scale=0.02,
        unified_excluded_volume_coefficient=0.04,
        unified_maier_saupe_strength=0.015,
        aggregate_excess_coefficient=-0.012,
        molecular_excess_coefficient=0.004,
        molecular_excess_quadratic_coefficient=0.005,
        osmotic_offset_free_energy_density=-0.006,
    )

    contributions = structured.derivative_contributions
    names = {contribution.name for contribution in contributions}
    expected_names = {
        "orientation_excess",
        "kernel_excess",
        "length_resolved_kernel_excess",
        "parsons_lee_excluded_volume",
        "unified_excluded_volume_and_meanfield",
        "aggregate_excess",
        "molecular_excess",
        "osmotic_offset",
    }
    total_free_energy = sum(
        contribution.free_energy_density for contribution in contributions
    )
    total_pressure = sum(contribution.pressure_shift for contribution in contributions)
    total_mu = np.sum(
        [contribution.chemical_potential_shifts for contribution in contributions],
        axis=0,
    )

    assert names == expected_names
    assert np.isclose(
        total_free_energy,
        structured.free_energy_density - ideal.free_energy_density,
    )
    assert np.allclose(
        total_mu,
        structured.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
    )
    assert np.isclose(
        total_pressure,
        structured.osmotic_pressure - ideal.osmotic_pressure,
    )
    for contribution in contributions:
        assert np.isclose(
            contribution.pressure_shift,
            float(
                np.dot(
                    structured.aggregate_count_densities,
                    contribution.chemical_potential_shifts,
                )
                - contribution.free_energy_density
            ),
        )


def test_chapter5_in_residual_splits_derivative_contributions_by_term():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        chapter5_in_coexistence_derivative_contribution_table,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    diagnostic = comparison.entries[0].nematic
    density = 2.0

    isotropic = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        molecular_excess_coefficient=0.001,
        molecular_excess_quadratic_coefficient=0.002,
    )
    nematic = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        orientation_excess_quadratic_coefficient=0.11,
        kernel_excess_quadratic_coefficient=0.07,
        length_resolved_kernel_excess_coefficient=0.03,
        parsons_lee_excluded_volume_coefficient=0.05,
        parsons_lee_packing_length_scale=0.02,
        unified_excluded_volume_coefficient=0.04,
        unified_maier_saupe_strength=0.015,
        aggregate_excess_coefficient=-0.012,
        molecular_excess_coefficient=0.004,
        molecular_excess_quadratic_coefficient=0.005,
        osmotic_offset_free_energy_density=-0.006,
    )

    table = chapter5_in_coexistence_derivative_contribution_table(
        isotropic=isotropic,
        nematic=nematic,
    )
    total_mu = np.sum(
        [entry.chemical_potential_residuals for entry in table],
        axis=0,
    )
    total_pressure = sum(entry.pressure_residual for entry in table)
    total_free_energy = sum(entry.free_energy_density_difference for entry in table)

    assert {entry.name for entry in table} == {
        contribution.name for contribution in nematic.derivative_contributions
    }
    assert np.allclose(
        total_mu,
        nematic.aggregate_chemical_potentials - isotropic.aggregate_chemical_potentials,
    )
    assert np.isclose(total_pressure, nematic.osmotic_pressure - isotropic.osmotic_pressure)
    assert np.isclose(
        total_free_energy,
        nematic.free_energy_density - isotropic.free_energy_density,
    )
    molecular_entry = next(entry for entry in table if entry.name == "molecular_excess")
    assert molecular_entry.max_abs_chemical_potential_residual > 0.0
    assert molecular_entry.pressure_residual > 0.0


def test_chapter5_low_order_coexistence_root_closes_projected_targets_with_linear_shift():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    result = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
    )

    assert result.converged
    assert abs(result.residual.pressure_residual) < 1e-12
    assert abs(result.residual.global_molecule_residual) < 1e-12
    assert result.residual.phase_fraction_residual == 0.0
    assert np.max(np.abs(result.residual.chemical_potential_projection.coefficients)) < 1e-10
    assert 0.0 < result.residual.nematic_fraction < 1.0
    assert result.nematic_linear_shift > 1e-4


def test_chapter5_nematic_length_penalty_root_replaces_raw_linear_shift_with_physical_correction():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        solve_chapter5_nematic_length_penalty_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    result = solve_chapter5_nematic_length_penalty_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
    )

    assert result.converged
    assert result.correction.kind == "nematic_length_penalty"
    assert result.correction.strength > 1e-4
    assert np.allclose(
        result.correction.chemical_potential_shifts,
        result.correction.strength * result.residual.lengths,
    )
    assert np.max(np.abs(result.residual.chemical_potential_projection.coefficients)) < 1e-10


def test_chapter5_parsons_lee_length_penalty_matches_named_scale_and_reports_curvature():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_parsons_lee_length_penalty_coexistence,
        solve_chapter5_nematic_length_penalty_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    named = solve_chapter5_nematic_length_penalty_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
    )

    result = diagnose_chapter5_parsons_lee_length_penalty_coexistence(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
    )

    assert result.low_order_converged
    assert result.correction.kind == "parsons_lee_length_penalty"
    assert 0.0 < result.correction.packing_fraction < 1.0
    assert np.isclose(result.target_linear_shift, named.correction.strength)
    assert np.isclose(
        result.correction.raw_affine_projection.coefficients[1],
        named.correction.strength,
    )
    assert abs(result.corrected_projection.coefficients[0]) < 1e-10
    assert abs(result.corrected_projection.coefficients[1]) < 1e-10
    assert result.max_corrected_chemical_potential_residual > 1e-4


def test_chapter5_screened_crowding_penalty_matches_positive_target_and_reports_curvature():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_screened_crowding_penalty_coexistence,
        solve_chapter5_nematic_length_penalty_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    named = solve_chapter5_nematic_length_penalty_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
    )

    result = diagnose_chapter5_screened_crowding_penalty_coexistence(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
        screening_length=4.0,
    )

    assert result.low_order_converged
    assert result.correction.kind == "screened_nematic_penalty"
    assert result.correction.amplitude > 0.0
    assert np.all(result.correction.raw_chemical_potential_shifts > 0.0)
    assert np.isclose(result.target_linear_shift, named.correction.strength)
    assert np.isclose(
        result.correction.gauge_adjusted_affine_projection.coefficients[1],
        named.correction.strength,
    )
    assert abs(result.corrected_projection.coefficients[0]) < 1e-10
    assert abs(result.corrected_projection.coefficients[1]) < 1e-10
    assert result.max_corrected_chemical_potential_residual > 1e-4


def test_chapter5_positive_penalty_coexistence_switch_compares_linear_and_screened_residuals():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_positive_penalty_coexistence,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    linear = diagnose_chapter5_positive_penalty_coexistence(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
        penalty_kind="linear",
    )
    screened = diagnose_chapter5_positive_penalty_coexistence(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13755890267,
        penalty_kind="screened",
        shape_parameter=64.0,
    )

    assert linear.low_order_converged
    assert linear.correction.kind == "linear_nematic_penalty"
    assert linear.max_corrected_chemical_potential_residual < 1e-10
    assert screened.low_order_converged
    assert screened.correction.kind == "screened_nematic_penalty"
    assert np.isclose(screened.target_linear_shift, linear.target_linear_shift)
    assert screened.max_corrected_chemical_potential_residual > linear.max_corrected_chemical_potential_residual
    assert screened.max_corrected_chemical_potential_residual > 1e-5


def test_chapter5_positive_penalty_branch_continuation_reports_fractionation_trends():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_positive_penalty_branch_continuation,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    result = diagnose_chapter5_positive_penalty_branch_continuation(
        comparison=comparison,
        total_molecule_density=2.13755890267,
        penalty_kind="screened",
        shape_parameter=64.0,
    )

    assert len(result.points) == len(d_rho_values)
    assert tuple(point.d_rho for point in result.points) == d_rho_values
    assert all(point.low_order_converged for point in result.points)
    assert all(point.correction_kind == "screened_nematic_penalty" for point in result.points)
    assert all(point.fractionation_ratio > 1.0 for point in result.points)
    assert all(point.target_linear_shift > 0.0 for point in result.points)
    assert all(point.max_corrected_chemical_potential_residual > 1e-5 for point in result.points)


def test_chapter5_molecular_osmotic_closure_branch_reports_required_parameters():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    result = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-9,
    )

    assert len(result.points) == len(d_rho_values)
    assert tuple(point.d_rho for point in result.points) == d_rho_values
    assert result.closed
    assert all(point.closed for point in result.points)
    assert all(point.nematic_osmotic_offset_free_energy_density > 0.0 for point in result.points)
    assert all(point.target_linear_shift > 0.0 for point in result.points)
    assert all(point.fractionation_ratio > 1.0 for point in result.points)
    assert all(point.max_abs_residual < 1e-9 for point in result.points)


def test_chapter5_molecular_osmotic_closure_trends_fit_fractionation_targets():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )

    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )

    assert trends.control_name == "fractionation_ratio"
    assert trends.target_linear_shift.slope > 0.0
    assert trends.nematic_molecular_excess_coefficient.slope > 0.0
    assert trends.nematic_osmotic_offset_free_energy_density.slope < 0.0
    assert trends.max_fit_residual < 5e-4


def test_chapter5_state_dependent_molecular_osmotic_model_replays_branch_targets():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        diagnose_chapter5_state_dependent_molecular_osmotic_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )

    model = diagnose_chapter5_state_dependent_molecular_osmotic_branch(
        comparison=comparison,
        closure=closure,
        trends=trends,
        tolerance=6e-4,
    )

    assert model.control_name == "fractionation_ratio"
    assert len(model.points) == len(d_rho_values)
    assert model.max_abs_residual < 6e-4
    assert model.within_tolerance
    assert model.points[-1].predicted_nematic_molecular_excess_coefficient > (
        model.points[0].predicted_nematic_molecular_excess_coefficient
    )
    assert model.points[-1].predicted_nematic_osmotic_offset_free_energy_density < (
        model.points[0].predicted_nematic_osmotic_offset_free_energy_density
    )


def test_chapter5_effective_stacking_solvent_mechanism_maps_targets_to_j_eff():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )

    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )

    assert mechanism.within_tolerance
    assert mechanism.max_abs_residual < 6e-4
    assert mechanism.points[0].effective_stacking_energy_shift < 0.0
    assert mechanism.points[-1].effective_stacking_energy_shift > 0.0
    assert mechanism.points[-1].effective_stacking_energy > (
        mechanism.points[0].effective_stacking_energy
    )
    assert mechanism.points[-1].solvent_pressure_offset > (
        mechanism.points[0].solvent_pressure_offset
    )
    assert np.isclose(
        mechanism.points[0].effective_stacking_energy,
        stacking_energy + mechanism.points[0].effective_stacking_energy_shift,
    )


def test_chapter5_one_latent_reservoir_couples_stacking_and_solvent_offsets():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )

    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)

    assert coupling.response_name == "solvent_grand_potential_offset"
    assert coupling.control_name == "effective_stacking_energy_shift"
    assert coupling.slope < 0.0
    assert coupling.max_abs_residual < 8e-5
    assert np.isclose(coupling.points[0].latent_coordinate, 0.0)
    assert np.isclose(coupling.points[-1].latent_coordinate, 1.0)
    assert all(
        later.latent_coordinate > earlier.latent_coordinate
        for earlier, later in zip(coupling.points, coupling.points[1:])
    )


def test_chapter5_one_latent_reservoir_replays_branch_with_coupled_offset():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        diagnose_chapter5_one_latent_reservoir_replay,
        fit_chapter5_molecular_osmotic_closure_trends,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )

    replay = diagnose_chapter5_one_latent_reservoir_replay(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=4e-4,
    )

    assert replay.within_tolerance
    assert replay.coupling.slope < 0.0
    assert replay.max_abs_residual < 4e-4
    assert replay.points[-1].latent_coordinate > replay.points[0].latent_coordinate
    assert all(
        abs(
            point.coupled_nematic_osmotic_offset_free_energy_density
            - point.target_nematic_osmotic_offset_free_energy_density
        )
        < 8e-5
        for point in replay.points
    )


def test_chapter5_one_latent_reservoir_density_fraction_root_reports_boundary_floor():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        solve_chapter5_molecular_quadratic_density_fraction_root,
        solve_chapter5_one_latent_reservoir_density_fraction_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    entry = comparison.entries[1]
    total_density = 2.0 * (
        0.5 * entry.isotropic.mean_length + 0.5 * entry.nematic.mean_length
    )

    root = solve_chapter5_one_latent_reservoir_density_fraction_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        total_molecule_density=total_density,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_nematic_fraction=0.5,
        initial_latent_coordinate=0.15,
        max_iterations=96,
    )
    qn_only = solve_chapter5_molecular_quadratic_density_fraction_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        total_molecule_density=total_density,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_nematic_fraction=0.5,
    )

    assert not root.converged
    assert root.boundary_hit
    assert not root.latent_boundary_hit
    assert 0.0 < root.latent_coordinate < 1.0
    assert root.residual.max_abs_residual < 1e-4
    assert root.residual.max_abs_residual < qn_only.residual.max_abs_residual
    assert root.residual_norm_history[-1] < root.residual_norm_history[0]


def test_chapter5_one_latent_reservoir_cloud_point_root_closes_shadow_conditions():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        solve_chapter5_one_latent_reservoir_cloud_point_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    entry = comparison.entries[1]

    root = solve_chapter5_one_latent_reservoir_cloud_point_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.16,
    )

    assert root.converged
    assert not root.latent_boundary_hit
    assert root.max_abs_residual < 1e-8
    assert root.cloud_total_molecule_density > 0.0
    assert root.nematic_shadow_aggregate_density > root.isotropic_cloud_aggregate_density
    assert root.nematic_shadow_mean_length > root.isotropic_cloud_mean_length


def test_chapter5_one_latent_cloud_point_branch_continues_fractionation():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        solve_chapter5_one_latent_reservoir_cloud_point_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)

    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )

    assert not branch.converged
    assert len(branch.points) == len(d_rho_values)
    assert tuple(point.d_rho for point in branch.points) == d_rho_values
    assert branch.max_abs_residual < 1e-4
    assert not branch.points[0].root.converged
    assert branch.points[0].root.latent_boundary_hit
    assert branch.points[1].root.converged
    assert branch.points[2].root.converged
    assert not branch.points[3].root.converged
    assert branch.points[3].root.latent_boundary_hit
    assert all(point.root.fractionation_ratio > 1.0 for point in branch.points)
    assert all(
        later.root.fractionation_ratio > earlier.root.fractionation_ratio
        for earlier, later in zip(branch.points, branch.points[1:])
    )


def test_chapter5_unbounded_one_latent_cloud_point_branch_extends_endpoint_roots():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)

    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )

    assert branch.converged
    assert len(branch.points) == len(d_rho_values)
    assert branch.max_abs_residual < 1e-8
    assert branch.points[0].root.latent_coordinate < 0.0
    assert 0.0 < branch.points[1].root.latent_coordinate < 1.0
    assert 0.0 < branch.points[2].root.latent_coordinate < 1.0
    assert branch.points[3].root.latent_coordinate > 1.0
    assert all(point.root.converged for point in branch.points)
    assert all(
        later.root.fractionation_ratio > earlier.root.fractionation_ratio
        for earlier, later in zip(branch.points, branch.points[1:])
    )


def test_chapter5_screening_reservoir_map_covers_unbounded_cloud_branch():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        fit_chapter5_screening_reservoir_map_from_cloud_branch,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )

    screening = fit_chapter5_screening_reservoir_map_from_cloud_branch(
        branch,
        physical_coordinate_min=0.05,
        physical_coordinate_max=0.95,
    )

    assert screening.effective_latent_min < 0.0
    assert screening.effective_latent_max > 1.0
    assert 0.003 < screening.lower_latent_extension < 0.005
    assert 0.012 < screening.upper_latent_extension < 0.014
    assert 0.15 < screening.logit_susceptibility < 0.20
    assert screening.max_reconstruction_error < 1e-12
    assert np.isclose(screening.points[0].physical_coordinate, 0.05)
    assert np.isclose(screening.points[-1].physical_coordinate, 0.95)
    assert all(
        later.physical_coordinate > earlier.physical_coordinate
        for earlier, later in zip(screening.points, screening.points[1:])
    )


def test_chapter5_salt_log_screening_map_sets_ionic_strength_scale():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        fit_chapter5_salt_log_reservoir_map_from_cloud_branch,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )

    salt = fit_chapter5_salt_log_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=1.0,
        ionic_strength_max_mM=100.0,
    )

    assert np.isclose(salt.ionic_strength_min_mM, 1.0)
    assert np.isclose(salt.ionic_strength_max_mM, 100.0)
    assert 0.21 < salt.log_ionic_strength_susceptibility < 0.23
    assert salt.max_reconstruction_error < 1e-12
    assert np.isclose(salt.points[0].ionic_strength_mM, 1.0)
    assert np.isclose(salt.points[-1].ionic_strength_mM, 100.0)
    assert 4.0 < salt.ionic_strength_span_ratio < 200.0
    assert all(
        later.ionic_strength_mM > earlier.ionic_strength_mM
        for earlier, later in zip(salt.points, salt.points[1:])
    )


def test_chapter5_debye_length_map_sets_screening_length_scale():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_debye_length_reservoir_map_from_cloud_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )

    debye = fit_chapter5_debye_length_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=1.0,
        ionic_strength_max_mM=100.0,
    )

    assert 9.5 < debye.debye_length_max_nm < 9.8
    assert 0.9 < debye.debye_length_min_nm < 1.0
    assert -0.45 < debye.log_debye_length_susceptibility < -0.43
    assert debye.max_reconstruction_error < 1e-12
    assert np.isclose(debye.points[0].ionic_strength_mM, 1.0)
    assert np.isclose(debye.points[-1].ionic_strength_mM, 100.0)
    assert all(
        later.debye_length_nm < earlier.debye_length_nm
        for earlier, later in zip(debye.points, debye.points[1:])
    )


def test_chapter5_screened_exponential_map_identifies_single_length_scale():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        fit_chapter5_screened_exponential_reservoir_map_from_cloud_branch,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )

    screened = fit_chapter5_screened_exponential_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=1.0,
        ionic_strength_max_mM=100.0,
    )

    assert 2.5 < screened.screening_decay_length_nm < 3.5
    assert screened.amplitude < 0.0
    assert 0.015 < screened.max_reconstruction_error < 0.02
    assert screened.rmse_reconstruction_error < 0.015
    assert all(point.reconstruction_error < 0.02 for point in screened.points)


def test_chapter5_two_scale_screened_map_resolves_middle_point_curvature():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        fit_chapter5_screened_exponential_reservoir_map_from_cloud_branch,
        fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )

    single = fit_chapter5_screened_exponential_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=1.0,
        ionic_strength_max_mM=100.0,
    )
    two_scale = fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=1.0,
        ionic_strength_max_mM=100.0,
        decay_length_min_nm=0.5,
    )

    assert two_scale.short_decay_length_nm < two_scale.long_decay_length_nm
    assert 0.5 < two_scale.short_decay_length_nm < 2.0
    assert 8.0 < two_scale.long_decay_length_nm < 12.0
    assert two_scale.max_reconstruction_error < 1e-4
    assert two_scale.max_reconstruction_error < 1e-2 * single.max_reconstruction_error
    assert all(point.reconstruction_error < 1e-4 for point in two_scale.points)


def test_chapter5_two_scale_screened_replay_preserves_cloud_residuals():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        diagnose_chapter5_two_scale_screened_cloud_point_replay,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )
    two_scale = fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=1.0,
        ionic_strength_max_mM=100.0,
        decay_length_min_nm=0.5,
    )

    replay = diagnose_chapter5_two_scale_screened_cloud_point_replay(
        comparison=comparison,
        branch=branch,
        two_scale_map=two_scale,
    )

    assert replay.max_latent_coordinate_error < 2e-7
    assert replay.max_abs_residual < 1e-6
    assert all(point.residual.max_abs_residual < 1e-6 for point in replay.points)
    assert all(point.predicted_root_residual_increase < 1e-6 for point in replay.points)


def test_chapter5_two_scale_screened_free_energy_response_replays_cloud_residuals():
    from chromonic.chapter5_residual import (
        calibrate_chapter5_screened_free_energy_model,
        Chapter5ScreenedFreeEnergyModel,
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_effective_stacking_solvent_mechanism,
        diagnose_chapter5_molecular_osmotic_closure_branch,
        diagnose_chapter5_screened_free_energy_mechanism_candidate,
        diagnose_chapter5_screened_free_energy_mechanism_ledger,
        diagnose_chapter5_two_scale_screened_free_energy_response,
        evaluate_chapter5_low_order_density_fraction_residual,
        fit_chapter5_molecular_osmotic_closure_trends,
        fit_chapter5_one_latent_reservoir_coupling,
        fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch,
        predict_chapter5_screened_free_energy,
        solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
        solve_chapter5_screened_free_energy_cloud_point_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    beta = 1.0
    stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
        initial_latent_coordinate=0.1,
    )
    two_scale = fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=1.0,
        ionic_strength_max_mM=100.0,
        decay_length_min_nm=0.5,
    )

    response = diagnose_chapter5_two_scale_screened_free_energy_response(
        comparison=comparison,
        branch=branch,
        two_scale_map=two_scale,
    )

    assert np.isclose(response.short_decay_length_nm, two_scale.short_decay_length_nm)
    assert np.isclose(response.long_decay_length_nm, two_scale.long_decay_length_nm)
    assert response.max_molecular_excess_error < 1e-6
    assert response.max_osmotic_offset_error < 1e-6
    assert response.max_abs_residual < 1e-6
    assert all(point.residual.max_abs_residual < 1e-6 for point in response.points)
    assert all(
        point.predicted_root_residual_increase < 1e-6
        for point in response.points
    )

    model = calibrate_chapter5_screened_free_energy_model(response)
    assert model.molecular_short_amplitude < 0.0
    assert model.molecular_long_amplitude < 0.0
    assert model.osmotic_short_amplitude > 0.0
    assert model.osmotic_long_amplitude > 0.0
    ledger = diagnose_chapter5_screened_free_energy_mechanism_ledger(model)
    assert ledger.all_channel_signs_consistent
    assert ledger.salt_increases_molecular_excess_coefficient
    assert ledger.salt_decreases_osmotic_offset
    assert ledger.molecular_excess_salt_delta > 0.0
    assert ledger.osmotic_offset_salt_delta < 0.0
    assert (
        ledger.low_salt_prediction.nematic_molecular_excess_coefficient
        < ledger.high_salt_prediction.nematic_molecular_excess_coefficient
    )
    assert (
        ledger.low_salt_prediction.nematic_osmotic_offset_free_energy_density
        > ledger.high_salt_prediction.nematic_osmotic_offset_free_energy_density
    )
    accepted_candidate = diagnose_chapter5_screened_free_energy_mechanism_candidate(
        candidate_name="calibrated_two_channel_model",
        target_ledger=ledger,
        candidate_model=model,
    )
    assert accepted_candidate.passes_sign_ledger
    assert accepted_candidate.passes_salt_trend_ledger
    assert accepted_candidate.max_relative_amplitude_error < 1e-12

    wrong_sign_candidate = diagnose_chapter5_screened_free_energy_mechanism_candidate(
        candidate_name="wrong_molecular_short_sign",
        target_ledger=ledger,
        candidate_model=Chapter5ScreenedFreeEnergyModel(
            short_decay_length_nm=model.short_decay_length_nm,
            long_decay_length_nm=model.long_decay_length_nm,
            molecular_baseline=model.molecular_baseline,
            molecular_short_amplitude=abs(model.molecular_short_amplitude),
            molecular_long_amplitude=model.molecular_long_amplitude,
            osmotic_baseline=model.osmotic_baseline,
            osmotic_short_amplitude=model.osmotic_short_amplitude,
            osmotic_long_amplitude=model.osmotic_long_amplitude,
        ),
    )
    assert not wrong_sign_candidate.passes_sign_ledger
    assert not wrong_sign_candidate.molecular_short_sign_matches
    assert wrong_sign_candidate.max_relative_amplitude_error > 1.0

    for entry, branch_point, map_point, response_point in zip(
        comparison.entries,
        branch.points,
        two_scale.points,
        response.points,
    ):
        prediction = predict_chapter5_screened_free_energy(
            model,
            debye_length_nm=map_point.debye_length_nm,
        )
        assert np.isclose(prediction.short_screened_basis, map_point.short_screened_basis)
        assert np.isclose(prediction.long_screened_basis, map_point.long_screened_basis)
        assert np.isclose(
            prediction.nematic_molecular_excess_coefficient,
            response_point.predicted_nematic_molecular_excess_coefficient,
        )
        assert np.isclose(
            prediction.nematic_osmotic_offset_free_energy_density,
            response_point.predicted_nematic_osmotic_offset_free_energy_density,
        )
        residual = evaluate_chapter5_low_order_density_fraction_residual(
            isotropic=entry.isotropic,
            nematic=entry.nematic,
            isotropic_aggregate_density=(
                branch_point.root.isotropic_cloud_aggregate_density
            ),
            nematic_aggregate_density=(
                branch_point.root.nematic_shadow_aggregate_density
            ),
            nematic_fraction=0.0,
            total_molecule_density=branch_point.root.cloud_total_molecule_density,
            nematic_linear_shift=0.0,
            nematic_molecular_excess_coefficient=(
                prediction.nematic_molecular_excess_coefficient
            ),
            nematic_molecular_excess_quadratic_coefficient=(
                branch.nematic_molecular_excess_quadratic_coefficient
            ),
            nematic_osmotic_offset_free_energy_density=(
                prediction.nematic_osmotic_offset_free_energy_density
            ),
        )
        assert residual.max_abs_residual < 1e-6

    predicted_branch = solve_chapter5_screened_free_energy_cloud_point_branch(
        comparison=comparison,
        model=model,
        two_scale_map=two_scale,
        nematic_molecular_excess_quadratic_coefficient=(
            branch.nematic_molecular_excess_quadratic_coefficient
        ),
        initial_isotropic_aggregate_density=2.0,
        initial_nematic_aggregate_density=2.0,
    )

    assert predicted_branch.converged
    assert predicted_branch.max_abs_residual < 1e-6
    for predicted_point, reference_point in zip(predicted_branch.points, branch.points):
        assert np.isclose(predicted_point.d_rho, reference_point.d_rho)
        assert predicted_point.root.residual.max_abs_residual < 1e-6
        assert abs(
            predicted_point.root.isotropic_cloud_aggregate_density
            - reference_point.root.isotropic_cloud_aggregate_density
        ) < 1e-5
        assert abs(
            predicted_point.root.nematic_shadow_aggregate_density
            - reference_point.root.nematic_shadow_aggregate_density
        ) < 1e-5


def test_chapter5_one_latent_cloud_point_modal_cutoff_refinement_stabilizes_window():
    from chromonic.chapter5_residual import (
        compare_chapter5_modal_branch_free_energy,
        diagnose_chapter5_one_latent_cloud_point_modal_cutoff_refinement,
        solve_chapter5_modal_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    branches = {}
    for max_degree in (8, 10):
        initial_coefficients = np.zeros(max_degree // 2 + 1)
        initial_coefficients[0] = first_branch.isotropic_field
        initial_coefficients[1] = 0.04
        modal_branch = solve_chapter5_modal_branch(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho_values=d_rho_values,
            lmax=lmax,
            max_degree=max_degree,
            initial_coefficients=initial_coefficients,
            initial_beta_lambda_1=first_branch.beta_lambda_1,
            azimuth_points=128,
            tolerance=1e-10,
            max_root_iterations=16,
        )
        branches[max_degree] = compare_chapter5_modal_branch_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            branch=modal_branch,
            azimuth_points=128,
        )

    refinement = diagnose_chapter5_one_latent_cloud_point_modal_cutoff_refinement(
        reference_comparison=branches[10],
        candidate_comparison=branches[8],
        beta=beta,
        base_stacking_energy=stacking_energy,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        aggregate_density=2.0,
        nematic_fraction=0.5,
    )

    assert len(refinement.points) == 2
    assert refinement.reference_max_degree == 10
    assert refinement.candidate_max_degree == 8
    assert refinement.max_cloud_density_error < 2e-6
    assert refinement.max_latent_coordinate_error < 2e-5
    assert refinement.max_fractionation_ratio_error < 2e-8
    assert all(point.reference_root.converged for point in refinement.points)
    assert all(point.candidate_root.converged for point in refinement.points)


def test_chapter5_one_latent_cloud_point_grid_refinement_stabilizes_window():
    from chromonic.chapter5_residual import (
        compare_chapter5_modal_branch_free_energy,
        diagnose_chapter5_one_latent_cloud_point_grid_refinement,
        solve_chapter5_modal_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    max_degree = 8
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    comparisons = {}
    for grid_points in (24, 32):
        grid = axisymmetric_grid(num_points=grid_points)
        initial_coefficients = np.zeros(max_degree // 2 + 1)
        initial_coefficients[0] = first_branch.isotropic_field
        initial_coefficients[1] = 0.04
        modal_branch = solve_chapter5_modal_branch(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho_values=d_rho_values,
            lmax=lmax,
            max_degree=max_degree,
            initial_coefficients=initial_coefficients,
            initial_beta_lambda_1=first_branch.beta_lambda_1,
            azimuth_points=128,
            tolerance=1e-10,
            max_root_iterations=16,
        )
        comparisons[grid_points] = compare_chapter5_modal_branch_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            branch=modal_branch,
            azimuth_points=128,
        )

    refinement = diagnose_chapter5_one_latent_cloud_point_grid_refinement(
        reference_comparison=comparisons[32],
        candidate_comparison=comparisons[24],
        beta=beta,
        base_stacking_energy=stacking_energy,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        candidate_grid_points=24,
        reference_grid_points=32,
    )

    assert len(refinement.points) == 2
    assert refinement.reference_grid_points == 32
    assert refinement.candidate_grid_points == 24
    assert refinement.max_cloud_density_error < 1e-4
    assert refinement.max_latent_coordinate_error < 2e-3
    assert refinement.max_fractionation_ratio_error < 1e-6
    assert all(point.reference_root.converged for point in refinement.points)
    assert all(point.candidate_root.converged for point in refinement.points)


def test_chapter5_one_latent_cloud_point_length_refinement_stabilizes_window():
    from chromonic.chapter5_residual import (
        compare_chapter5_modal_branch_free_energy,
        diagnose_chapter5_one_latent_cloud_point_length_refinement,
        solve_chapter5_modal_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid

    beta = 1.0
    stacking_energy = 1.4
    max_degree = 8
    grid = axisymmetric_grid(num_points=32)
    reference_lmax = 14
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=reference_lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    comparisons = {}
    for lmax in (12, reference_lmax):
        first_branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho_values[0],
            lmax=lmax,
        )
        initial_coefficients = np.zeros(max_degree // 2 + 1)
        initial_coefficients[0] = first_branch.isotropic_field
        initial_coefficients[1] = 0.04
        modal_branch = solve_chapter5_modal_branch(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho_values=d_rho_values,
            lmax=lmax,
            max_degree=max_degree,
            initial_coefficients=initial_coefficients,
            initial_beta_lambda_1=first_branch.beta_lambda_1,
            azimuth_points=128,
            tolerance=1e-10,
            max_root_iterations=16,
        )
        comparisons[lmax] = compare_chapter5_modal_branch_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            lmax=lmax,
            branch=modal_branch,
            azimuth_points=128,
        )

    refinement = diagnose_chapter5_one_latent_cloud_point_length_refinement(
        reference_comparison=comparisons[reference_lmax],
        candidate_comparison=comparisons[12],
        beta=beta,
        base_stacking_energy=stacking_energy,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        candidate_lmax=12,
        reference_lmax=reference_lmax,
    )

    assert len(refinement.points) == 2
    assert refinement.reference_lmax == 14
    assert refinement.candidate_lmax == 12
    assert refinement.max_cloud_density_error < 1e-8
    assert refinement.max_latent_coordinate_error < 1e-7
    assert refinement.max_fractionation_ratio_error < 1e-10
    assert all(point.reference_root.converged for point in refinement.points)
    assert all(point.candidate_root.converged for point in refinement.points)


def test_chapter5_unified_residual_shift_branch_reports_signs():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_unified_residual_shift_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    result = diagnose_chapter5_unified_residual_shift_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        unified_excluded_volume_coefficient=0.05,
        unified_maier_saupe_strength=0.8,
    )

    assert len(result.points) == len(d_rho_values)
    assert tuple(point.d_rho for point in result.points) == d_rho_values
    assert all(point.fractionation_ratio > 1.0 for point in result.points)
    assert all(point.maier_saupe_linear_shift < 0.0 for point in result.points)
    assert all(point.maier_saupe_pressure_shift < 0.0 for point in result.points)
    assert result.points[0].excluded_volume_linear_shift > 0.0
    assert result.points[-1].excluded_volume_linear_shift < 0.0
    assert all(point.excluded_volume_pressure_shift > 0.0 for point in result.points)
    assert result.maier_saupe_strength == 0.8
    assert result.excluded_volume_coefficient == 0.05


def test_chapter5_unified_excluded_target_match_branch_flags_negative_coefficient():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_unified_excluded_target_match_branch,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho_values[0],
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=d_rho_values,
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    match = diagnose_chapter5_unified_excluded_target_match_branch(
        comparison=comparison,
        aggregate_density=2.0,
        nematic_fraction=0.5,
        response_coefficient=0.05,
    )

    assert len(match.points) == len(d_rho_values)
    assert all(point.target_linear_shift > 0.0 for point in match.points)
    assert match.points[0].excluded_linear_response_per_coefficient > 0.0
    assert match.points[-1].excluded_linear_response_per_coefficient < 0.0
    assert match.points[0].required_excluded_volume_coefficient > 0.0
    assert match.points[-1].required_excluded_volume_coefficient < 0.0
    assert any(not point.physically_admissible for point in match.points)


def test_chapter5_density_fraction_family_exposes_fixed_pressure_degeneracy():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_density_fraction_coexistence_family,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    family = diagnose_chapter5_density_fraction_coexistence_family(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        aggregate_density=2.0,
        nematic_fractions=(0.25, 0.5, 0.75),
        penalty_kind="linear",
    )

    assert len(family.points) == 3
    assert family.is_degenerate
    assert all(point.low_order_converged for point in family.points)
    assert all(abs(point.pressure_residual) < 1e-12 for point in family.points)
    assert all(point.phase_fraction_residual == 0.0 for point in family.points)
    assert all(np.isclose(point.aggregate_density, 2.0) for point in family.points)
    assert all(point.fractionation_ratio > 1.0 for point in family.points)
    assert len({round(point.total_molecule_density, 12) for point in family.points}) == 3
    assert np.allclose(
        [point.target_linear_shift for point in family.points],
        family.points[0].target_linear_shift,
    )


def test_chapter5_molecular_excess_density_fraction_family_keeps_phase_fraction_degenerate():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        diagnose_chapter5_molecular_excess_density_fraction_family,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )

    family = diagnose_chapter5_molecular_excess_density_fraction_family(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        aggregate_density=2.0,
        nematic_fractions=(0.25, 0.5, 0.75),
    )

    assert len(family.points) == 3
    assert family.penalty_kind == "molecular_excess"
    assert family.is_degenerate
    assert all(point.low_order_converged for point in family.points)
    assert all(abs(point.pressure_residual) < 1e-12 for point in family.points)
    assert all(point.phase_fraction_residual == 0.0 for point in family.points)
    assert all(point.max_corrected_chemical_potential_residual < 1e-10 for point in family.points)
    assert len({round(point.total_molecule_density, 12) for point in family.points}) == 3
    assert np.allclose(
        [point.target_linear_shift for point in family.points],
        family.points[0].target_linear_shift,
    )


def test_chapter5_low_order_density_fraction_residual_exposes_ideal_pressure_zero_family():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=density
        * 0.5
        * (
            comparison.entries[0].isotropic.mean_length
            + comparison.entries[0].nematic.mean_length
        ),
        nematic_fraction=0.5,
    )

    residuals = []
    for fraction in (0.25, 0.5, 0.75):
        total_density = density * (
            (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
            + fraction * comparison.entries[0].nematic.mean_length
        )
        residuals.append(
            evaluate_chapter5_low_order_density_fraction_residual(
                isotropic=comparison.entries[0].isotropic,
                nematic=comparison.entries[0].nematic,
                isotropic_aggregate_density=density,
                nematic_aggregate_density=density,
                nematic_fraction=fraction,
                total_molecule_density=total_density,
                nematic_linear_shift=reference.nematic_linear_shift,
            )
        )

    assert all(residual.max_abs_residual < 1e-10 for residual in residuals)
    assert len({round(residual.total_molecule_density, 12) for residual in residuals}) == 3

    off_family = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=0.75,
        total_molecule_density=residuals[0].total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )

    assert abs(off_family.global_molecule_residual) > 1e-3


def test_chapter5_low_order_density_fraction_residual_accepts_nonideal_pressure_hook():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13842571964,
        nematic_fraction=0.5,
    )

    ideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.5,
        total_molecule_density=2.13842571964,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    nonideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.5,
        total_molecule_density=2.13842571964,
        nematic_linear_shift=reference.nematic_linear_shift,
        pressure_quadratic_coefficient=0.25,
    )
    equal_density = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=2.0,
        nematic_aggregate_density=2.0,
        nematic_fraction=0.5,
        total_molecule_density=2.13842571964,
        nematic_linear_shift=reference.nematic_linear_shift,
        pressure_quadratic_coefficient=0.25,
    )

    assert np.isclose(ideal.pressure_residual, 0.2)
    assert np.isclose(nonideal.pressure_residual, 0.2 + 0.25 * (2.1**2 - 1.9**2))
    assert abs(equal_density.pressure_residual) < 1e-12


def test_chapter5_low_order_density_fraction_residual_adds_matching_excess_chemical_potential():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=2.13842571964,
        nematic_fraction=0.5,
    )

    ideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.5,
        total_molecule_density=2.13842571964,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    excess = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.5,
        total_molecule_density=2.13842571964,
        nematic_linear_shift=reference.nematic_linear_shift,
        excess_free_energy_quadratic_coefficient=0.25,
    )

    assert np.isclose(
        excess.pressure_residual - ideal.pressure_residual,
        0.25 * (2.1**2 - 1.9**2),
    )
    assert np.isclose(
        excess.chemical_potential_constant_residual
        - ideal.chemical_potential_constant_residual,
        2.0 * 0.25 * (2.1 - 1.9),
    )
    assert np.isclose(
        excess.chemical_potential_linear_residual,
        ideal.chemical_potential_linear_residual,
    )


def test_chapter5_low_order_density_fraction_residual_adds_orientation_structured_excess():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=density
        * (
            (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
            + fraction * comparison.entries[0].nematic.mean_length
        ),
        nematic_fraction=fraction,
    )

    ideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    structured = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
        orientation_excess_quadratic_coefficient=0.25,
    )
    order_difference = (
        comparison.entries[0].nematic.p2_amplitude**2
        - comparison.entries[0].isotropic.p2_amplitude**2
    )

    assert ideal.max_abs_residual < 1e-10
    assert order_difference > 0.0
    assert np.isclose(
        structured.pressure_residual - ideal.pressure_residual,
        0.25 * density**2 * order_difference,
    )
    assert np.isclose(
        structured.chemical_potential_constant_residual
        - ideal.chemical_potential_constant_residual,
        2.0 * 0.25 * density * order_difference,
    )
    assert structured.max_abs_residual > 1e-5


def test_chapter5_low_order_residual_accepts_unified_maier_saupe_phase_correction():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    strength = 0.8
    isotropic = comparison.entries[0].isotropic
    nematic = comparison.entries[0].nematic
    total_density = density * (
        (1.0 - fraction) * isotropic.mean_length
        + fraction * nematic.mean_length
    )
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic,
        nematic=nematic,
        total_molecule_density=total_density,
        nematic_fraction=fraction,
    )

    ideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    corrected = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=reference.nematic_linear_shift,
        unified_maier_saupe_strength=strength,
    )

    expected_pressure_shift = -0.5 * strength * (
        (density * nematic.mean_length) ** 2 * nematic.p2_amplitude**2
        - (density * isotropic.mean_length) ** 2 * isotropic.p2_amplitude**2
    )
    expected_linear_shift = -strength * (
        density * nematic.mean_length * nematic.p2_amplitude**2
        - density * isotropic.mean_length * isotropic.p2_amplitude**2
    )

    assert ideal.max_abs_residual < 1e-10
    assert expected_pressure_shift < 0.0
    assert expected_linear_shift < 0.0
    assert np.isclose(
        corrected.pressure_residual - ideal.pressure_residual,
        expected_pressure_shift,
    )
    assert np.isclose(
        corrected.chemical_potential_linear_residual
        - ideal.chemical_potential_linear_residual,
        expected_linear_shift,
    )
    assert corrected.unified_maier_saupe_strength == strength


def test_chapter5_phase_state_unified_excluded_volume_term_is_thermodynamic():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        compare_chapter5_branch_free_energy,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    diagnostic = comparison.entries[0].nematic
    density = 2.0
    coefficient = 0.05

    ideal = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
    )
    structured = chapter5_coexistence_phase_state(
        diagnostic,
        aggregate_density=density,
        unified_excluded_volume_coefficient=coefficient,
    )
    expected_free_energy_shift = (
        coefficient
        * diagnostic.h_excl_squared
        * (density * diagnostic.mean_length) ** 2
    )
    expected_mu_shift = (
        2.0
        * coefficient
        * diagnostic.h_excl_squared
        * density
        * diagnostic.mean_length
        * diagnostic.lengths
    )

    assert np.isclose(
        structured.free_energy_density - ideal.free_energy_density,
        expected_free_energy_shift,
    )
    assert np.allclose(
        structured.aggregate_chemical_potentials - ideal.aggregate_chemical_potentials,
        expected_mu_shift,
    )
    assert np.isclose(
        structured.osmotic_pressure - ideal.osmotic_pressure,
        expected_free_energy_shift,
    )


def test_chapter5_low_order_density_fraction_residual_adds_kernel_excess_from_phase_state():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    coefficient = 0.25
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=density
        * (
            (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
            + fraction * comparison.entries[0].nematic.mean_length
        ),
        nematic_fraction=fraction,
    )

    ideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    structured = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
        kernel_excess_quadratic_coefficient=coefficient,
    )
    kernel_difference = (
        comparison.entries[0].nematic.h_excl_squared
        - comparison.entries[0].isotropic.h_excl_squared
    )

    assert kernel_difference != 0.0
    assert np.isclose(
        structured.pressure_residual - ideal.pressure_residual,
        coefficient * density**2 * kernel_difference,
    )
    assert np.isclose(
        structured.chemical_potential_constant_residual
        - ideal.chemical_potential_constant_residual,
        2.0 * coefficient * density * kernel_difference,
    )
    assert structured.max_abs_residual > 1e-5


def test_chapter5_low_order_density_fraction_residual_adds_length_resolved_kernel_excess():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2
    from chromonic.phase import project_length_residual

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    coefficient = 0.25
    isotropic = comparison.entries[0].isotropic
    nematic = comparison.entries[0].nematic
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic,
        nematic=nematic,
        total_molecule_density=density
        * ((1.0 - fraction) * isotropic.mean_length + fraction * nematic.mean_length),
        nematic_fraction=fraction,
    )

    ideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    structured = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
        length_resolved_kernel_excess_coefficient=coefficient,
    )
    iso_counts = density * isotropic.length_probabilities
    nem_counts = density * nematic.length_probabilities
    chemical_shift_difference = 2.0 * coefficient * (
        nematic.onsager_b_matrix @ nem_counts - isotropic.onsager_b_matrix @ iso_counts
    )
    projected = project_length_residual(isotropic.lengths, chemical_shift_difference, basis_order=2)
    pressure_shift = coefficient * (
        nem_counts @ nematic.onsager_b_matrix @ nem_counts
        - iso_counts @ isotropic.onsager_b_matrix @ iso_counts
    )

    assert np.max(chemical_shift_difference) - np.min(chemical_shift_difference) > 1e-3
    assert np.isclose(structured.pressure_residual - ideal.pressure_residual, pressure_shift)
    assert np.isclose(
        structured.chemical_potential_constant_residual
        - ideal.chemical_potential_constant_residual,
        projected.coefficients[0],
    )
    assert np.isclose(
        structured.chemical_potential_linear_residual
        - ideal.chemical_potential_linear_residual,
        projected.coefficients[1],
    )


def test_chapter5_low_order_density_fraction_residual_adds_parsons_lee_kernel_excess():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.finite_density import parsons_lee_scale, parsons_lee_scale_derivative
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2
    from chromonic.phase import project_length_residual

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    coefficient = 0.25
    packing_length_scale = 0.02
    isotropic = comparison.entries[0].isotropic
    nematic = comparison.entries[0].nematic
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=isotropic,
        nematic=nematic,
        total_molecule_density=density
        * ((1.0 - fraction) * isotropic.mean_length + fraction * nematic.mean_length),
        nematic_fraction=fraction,
    )

    ideal = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    structured = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=reference.residual.total_molecule_density,
        nematic_linear_shift=reference.nematic_linear_shift,
        parsons_lee_excluded_volume_coefficient=coefficient,
        parsons_lee_packing_length_scale=packing_length_scale,
    )

    def shifts(diagnostic):
        counts = density * diagnostic.length_probabilities
        packing_volumes = packing_length_scale * diagnostic.lengths
        phi = float(np.dot(counts, packing_volumes))
        contraction = float(counts @ diagnostic.onsager_b_matrix @ counts)
        mu = (
            coefficient * parsons_lee_scale(phi) * (diagnostic.onsager_b_matrix @ counts)
            + 0.5
            * coefficient
            * parsons_lee_scale_derivative(phi)
            * packing_volumes
            * contraction
        )
        free_energy = 0.5 * coefficient * parsons_lee_scale(phi) * contraction
        pressure = float(np.dot(counts, mu) - free_energy)
        return mu, pressure, phi

    iso_mu, iso_pressure, iso_phi = shifts(isotropic)
    nem_mu, nem_pressure, nem_phi = shifts(nematic)
    projection = project_length_residual(isotropic.lengths, nem_mu - iso_mu, basis_order=2)

    assert np.isclose(structured.parsons_lee_packing_fraction_isotropic, iso_phi)
    assert np.isclose(structured.parsons_lee_packing_fraction_nematic, nem_phi)
    assert np.isclose(structured.pressure_residual - ideal.pressure_residual, nem_pressure - iso_pressure)
    assert np.isclose(
        structured.chemical_potential_constant_residual
        - ideal.chemical_potential_constant_residual,
        projection.coefficients[0],
    )
    assert np.isclose(
        structured.chemical_potential_linear_residual
        - ideal.chemical_potential_linear_residual,
        projection.coefficients[1],
    )


def test_chapter5_parsons_lee_density_fraction_scan_reports_best_residual_without_artificial_shift():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        scan_chapter5_parsons_lee_density_fraction_residual,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    total_density = density * (
        (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
        + fraction * comparison.entries[0].nematic.mean_length
    )

    scan = scan_chapter5_parsons_lee_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        coefficients=(0.0, 0.05, 0.25),
        packing_length_scales=(0.0, 0.02),
        nematic_linear_shift=0.0,
    )

    assert len(scan.points) == 6
    assert scan.best.max_abs_residual == min(point.max_abs_residual for point in scan.points)
    assert scan.best.parsons_lee_excluded_volume_coefficient == 0.0
    assert any(
        point.parsons_lee_excluded_volume_coefficient > 0.0
        and point.max_abs_residual > scan.best.max_abs_residual
        for point in scan.points
    )


def test_chapter5_low_order_density_fraction_residual_closes_with_nematic_molecular_excess():
    from chromonic.chapter5_residual import (
        chapter5_coexistence_phase_state,
        chapter5_in_coexistence_residual,
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    total_density = density * (
        (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
        + fraction * comparison.entries[0].nematic.mean_length
    )
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_density,
        nematic_fraction=fraction,
    )

    shifted_in_residual = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    shifted_in_free_energy = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=0.0,
        nematic_molecular_excess_coefficient=reference.nematic_linear_shift,
    )

    assert abs(shifted_in_free_energy.pressure_residual) < 1e-12
    assert abs(shifted_in_free_energy.global_molecule_residual) < 1e-12
    assert abs(shifted_in_free_energy.chemical_potential_constant_residual) < 1e-10
    assert abs(shifted_in_free_energy.chemical_potential_linear_residual) < 1e-10
    assert np.allclose(
        shifted_in_free_energy.residual_vector,
        shifted_in_residual.residual_vector,
        atol=1e-12,
    )

    ideal_isotropic = chapter5_coexistence_phase_state(
        comparison.entries[0].isotropic,
        aggregate_density=density,
    )
    ideal_nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=density,
    )
    molecular_nematic = chapter5_coexistence_phase_state(
        comparison.entries[0].nematic,
        aggregate_density=density,
        molecular_excess_coefficient=reference.nematic_linear_shift,
    )
    full_shifted_in_residual = chapter5_in_coexistence_residual(
        isotropic=ideal_isotropic,
        nematic=ideal_nematic,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=reference.nematic_linear_shift,
    )
    full_shifted_in_free_energy = chapter5_in_coexistence_residual(
        isotropic=ideal_isotropic,
        nematic=molecular_nematic,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=0.0,
    )

    assert np.allclose(
        full_shifted_in_free_energy.chemical_potential_residuals,
        full_shifted_in_residual.chemical_potential_residuals,
        atol=1e-12,
    )
    assert full_shifted_in_free_energy.max_chemical_potential_residual < 1e-10


def test_chapter5_molecular_quadratic_excess_keeps_mu_closure_but_adds_pressure_signal():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    total_density = density * (
        (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
        + fraction * comparison.entries[0].nematic.mean_length
    )
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_density,
        nematic_fraction=fraction,
    )
    quadratic_coefficient = 0.004
    nematic_molecule_density = density * comparison.entries[0].nematic.mean_length
    adjusted_linear_coefficient = (
        reference.nematic_linear_shift
        - quadratic_coefficient * nematic_molecule_density
    )

    residual = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=0.0,
        nematic_molecular_excess_coefficient=adjusted_linear_coefficient,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
    )

    assert abs(residual.chemical_potential_constant_residual) < 1e-10
    assert abs(residual.chemical_potential_linear_residual) < 1e-10
    assert np.isclose(
        residual.pressure_residual,
        0.5 * quadratic_coefficient * nematic_molecule_density**2,
    )
    assert residual.pressure_residual > 0.0


def test_chapter5_osmotic_offset_closes_quadratic_molecular_pressure_signal():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        evaluate_chapter5_low_order_density_fraction_residual,
        solve_chapter5_low_order_coexistence_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    density = 2.0
    fraction = 0.5
    total_density = density * (
        (1.0 - fraction) * comparison.entries[0].isotropic.mean_length
        + fraction * comparison.entries[0].nematic.mean_length
    )
    reference = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_density,
        nematic_fraction=fraction,
    )
    quadratic_coefficient = 0.004
    nematic_molecule_density = density * comparison.entries[0].nematic.mean_length
    pressure_signal = 0.5 * quadratic_coefficient * nematic_molecule_density**2
    adjusted_linear_coefficient = (
        reference.nematic_linear_shift
        - quadratic_coefficient * nematic_molecule_density
    )

    residual = evaluate_chapter5_low_order_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        isotropic_aggregate_density=density,
        nematic_aggregate_density=density,
        nematic_fraction=fraction,
        total_molecule_density=total_density,
        nematic_linear_shift=0.0,
        nematic_molecular_excess_coefficient=adjusted_linear_coefficient,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        nematic_osmotic_offset_free_energy_density=pressure_signal,
    )

    assert abs(residual.pressure_residual) < 1e-12
    assert abs(residual.global_molecule_residual) < 1e-12
    assert abs(residual.chemical_potential_constant_residual) < 1e-10
    assert abs(residual.chemical_potential_linear_residual) < 1e-10
    assert residual.max_abs_residual < 1e-10


def test_chapter5_molecular_quadratic_density_fraction_root_reports_boundary_failure():
    from chromonic.chapter5_residual import (
        compare_chapter5_branch_free_energy,
        solve_chapter5_molecular_quadratic_density_fraction_root,
        solve_chapter5_single_phase_branch,
    )
    from chromonic.linear_stability import (
        diagnose_chapter5_p2_isotropic_branch,
        solve_chapter5_critical_p2_d_rho,
    )
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(beta=1.0, stacking_energy=1.4, lmax=12)
    d_rho = 1.2 * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho_values=(d_rho,),
        lmax=12,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        branch=continuation,
        azimuth_points=128,
    )
    aggregate_density = 2.0
    total_density = aggregate_density * 0.5 * (
        comparison.entries[0].isotropic.mean_length
        + comparison.entries[0].nematic.mean_length
    )

    result = solve_chapter5_molecular_quadratic_density_fraction_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_density,
        nematic_molecular_excess_quadratic_coefficient=0.004,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_nematic_fraction=0.5,
    )

    assert not result.converged
    assert result.boundary_hit
    assert result.nematic_fraction > 0.99
    assert result.residual.max_abs_residual > 1e-4
