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
