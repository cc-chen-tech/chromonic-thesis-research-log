import numpy as np


def odf_module():
    from chromonic import odf

    return odf


def test_axisymmetric_grid_integrates_normalized_odfs():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=64)

    assert grid.nodes.shape == (64,)
    assert grid.weights.shape == (64,)
    assert np.all(grid.nodes > 0)
    assert np.all(grid.nodes < 1)
    assert np.isclose(np.sum(grid.weights), 1.0)


def test_uniform_odf_has_zero_nematic_order_and_entropy():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=64)
    distribution = odf.uniform_odf(grid)

    assert np.isclose(odf.integrate(grid, distribution), 1.0)
    assert abs(odf.nematic_order_parameter(grid, distribution)) < 1e-14
    assert abs(odf.orientational_entropy(grid, distribution)) < 1e-14


def test_boltzmann_odf_normalizes_and_orders_rods():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=96)
    potential = -4.0 * odf.legendre_p2(grid.nodes)
    distribution = odf.boltzmann_odf(grid, potential)

    assert np.isclose(odf.integrate(grid, distribution), 1.0)
    assert odf.nematic_order_parameter(grid, distribution) > 0.4
    assert odf.orientational_entropy(grid, distribution) > 0


def test_uniform_odf_has_constant_onsager_field():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=48)
    distribution = odf.uniform_odf(grid)

    field = odf.onsager_field(grid, distribution, azimuth_points=192)

    assert field.shape == grid.nodes.shape
    assert np.allclose(field, np.pi / 4.0, atol=5e-5)


def test_onsager_kernel_action_is_weighted_self_adjoint():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=32)
    matrix = odf.onsager_kernel_matrix(grid, azimuth_points=160)
    f = odf.boltzmann_odf(grid, -3.0 * odf.legendre_p2(grid.nodes))
    g = odf.boltzmann_odf(grid, 2.0 * odf.legendre_p2(grid.nodes))

    assert matrix.shape == (32, 32)

    lhs = odf.integrate(grid, f * odf.onsager_field(grid, g, azimuth_points=160))
    rhs = odf.integrate(grid, odf.onsager_field(grid, f, azimuth_points=160) * g)

    assert np.isclose(lhs, rhs, rtol=1e-12, atol=1e-12)


def test_onsager_natural_iteration_keeps_isotropic_fixed_point():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=48)
    isotropic = odf.uniform_odf(grid)

    updated = odf.onsager_natural_iteration_step(
        grid,
        isotropic,
        concentration=3.0,
        damping=1.0,
        azimuth_points=192,
    )

    assert np.isclose(odf.integrate(grid, updated), 1.0)
    assert np.allclose(updated, isotropic, atol=1e-12)


def test_damped_onsager_natural_iteration_does_not_increase_free_energy():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=64)
    initial = odf.boltzmann_odf(grid, -1.2 * odf.legendre_p2(grid.nodes))
    before = odf.onsager_free_energy(grid, initial, concentration=4.0, azimuth_points=192)

    updated = odf.onsager_natural_iteration_step(
        grid,
        initial,
        concentration=4.0,
        damping=0.25,
        azimuth_points=192,
    )
    after = odf.onsager_free_energy(grid, updated, concentration=4.0, azimuth_points=192)

    assert np.isclose(odf.integrate(grid, updated), 1.0)
    assert np.all(updated > 0)
    assert after <= before


def test_solve_onsager_odf_records_convergent_history():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=48)
    initial = odf.boltzmann_odf(grid, -1.0 * odf.legendre_p2(grid.nodes))

    result = odf.solve_onsager_odf(
        grid,
        initial,
        concentration=4.0,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=300,
        azimuth_points=160,
    )

    energies = np.array(result.free_energy_history)
    residuals = np.array(result.residual_history)

    assert result.iterations > 1
    assert result.converged
    assert np.isclose(odf.integrate(grid, result.distribution), 1.0)
    assert np.all(result.distribution > 0)
    assert residuals[-1] < 1e-8
    assert np.all(np.diff(energies) <= 1e-10)
    assert len(result.order_parameter_history) == len(result.free_energy_history)
