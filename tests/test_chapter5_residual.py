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
    assert residual.pressure_residual == 0.0
    assert abs(residual.global_molecule_residual) < 1e-12
    assert residual.phase_fraction_residual == 0.0
    assert residual.max_chemical_potential_residual > 1e-3
    assert residual.chemical_potential_projection.basis_names == ("1", "l")
    assert residual.chemical_potential_projection.max_reconstruction_residual < 1e-10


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
