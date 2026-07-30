import numpy as np
import warnings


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


def test_orientational_entropy_handles_zero_tail_without_runtime_warning():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=96)
    distribution = odf.boltzmann_odf(grid, -960.0 * odf.legendre_p2(grid.nodes))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        entropy = odf.orientational_entropy(grid, distribution)

    assert np.isfinite(entropy)
    assert entropy > 0.0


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


def test_onsager_legendre_eigenvalues_match_half_range_constants():
    odf = odf_module()

    assert np.isclose(odf.onsager_legendre_eigenvalue(0), np.pi / 4.0)
    assert np.isclose(odf.onsager_legendre_eigenvalue(2), -np.pi / 32.0)
    assert np.isclose(odf.onsager_legendre_eigenvalue(4), -np.pi / 256.0)
    assert abs(odf.onsager_legendre_eigenvalue(1)) < 1e-14
    assert abs(odf.onsager_legendre_eigenvalue(3)) < 1e-14


def test_onsager_kernel_legendre_modes_are_numeric_eigenfunctions():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=96)
    matrix = odf.onsager_kernel_matrix(grid, azimuth_points=512)

    for degree in (2, 4):
        mode = np.polynomial.legendre.Legendre.basis(degree)(grid.nodes)
        action = np.sum(matrix * mode[None, :], axis=1)
        eigenvalue = odf.onsager_legendre_eigenvalue(degree)
        residual = action - eigenvalue * mode

        assert np.max(np.abs(residual)) < 2e-5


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


def test_onsager_free_energy_excluded_volume_scale_matches_rescaled_concentration():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=48)
    distribution = odf.boltzmann_odf(grid, -1.0 * odf.legendre_p2(grid.nodes))

    scaled = odf.onsager_free_energy(
        grid,
        distribution,
        concentration=2.0,
        excluded_volume_scale=1.5,
        azimuth_points=160,
    )
    rescaled_concentration = odf.onsager_free_energy(
        grid,
        distribution,
        concentration=3.0,
        azimuth_points=160,
    )

    assert np.isclose(scaled, rescaled_concentration)


def test_onsager_natural_iteration_excluded_volume_scale_matches_rescaled_concentration():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=48)
    initial = odf.boltzmann_odf(grid, -1.0 * odf.legendre_p2(grid.nodes))

    scaled = odf.onsager_natural_iteration_step(
        grid,
        initial,
        concentration=2.0,
        excluded_volume_scale=1.5,
        damping=0.25,
        azimuth_points=160,
    )
    rescaled_concentration = odf.onsager_natural_iteration_step(
        grid,
        initial,
        concentration=3.0,
        damping=0.25,
        azimuth_points=160,
    )

    assert np.allclose(scaled, rescaled_concentration)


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


def test_molecular_weights_normalize_chapter3_length_distribution():
    odf = odf_module()
    from chromonic.isotropic import translation_distribution

    dist = translation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        theta=0.1,
        lmax=6,
    )

    weights = odf.molecular_length_weights(dist.lengths, dist.aggregate_counts)

    assert weights.shape == dist.lengths.shape
    assert np.isclose(np.sum(weights), 1.0)
    assert np.all(weights > 0)
    assert np.allclose(weights, dist.lengths * dist.aggregate_counts / dist.total_molecules)


def test_length_dependent_onsager_update_normalizes_each_length_and_orders_longer_rods():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=64)
    lengths = np.array([1.0, 2.0, 4.0])
    molecular_weights = np.array([0.3, 0.3, 0.4])
    shared_seed = odf.boltzmann_odf(grid, -1.5 * odf.legendre_p2(grid.nodes))
    distributions = np.vstack([shared_seed, shared_seed, shared_seed])

    updated = odf.length_dependent_onsager_step(
        grid,
        lengths,
        distributions,
        molecular_weights,
        concentration=3.0,
        damping=1.0,
        azimuth_points=160,
    )
    order_parameters = odf.length_dependent_order_parameters(grid, updated)

    assert updated.shape == distributions.shape
    assert np.allclose(updated @ grid.weights, np.ones(len(lengths)))
    assert np.all(updated > 0)
    assert np.all(np.diff(order_parameters) > 0)


def test_length_dependent_onsager_update_excluded_volume_scale_matches_rescaled_concentration():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    molecular_weights = np.array([0.3, 0.3, 0.4])
    shared_seed = odf.boltzmann_odf(grid, -1.2 * odf.legendre_p2(grid.nodes))
    distributions = np.vstack([shared_seed, shared_seed, shared_seed])

    scaled = odf.length_dependent_onsager_step(
        grid,
        lengths,
        distributions,
        molecular_weights,
        concentration=2.0,
        excluded_volume_scale=1.5,
        damping=0.25,
        azimuth_points=160,
    )
    rescaled_concentration = odf.length_dependent_onsager_step(
        grid,
        lengths,
        distributions,
        molecular_weights,
        concentration=3.0,
        damping=0.25,
        azimuth_points=160,
    )

    assert np.allclose(scaled, rescaled_concentration)


def test_solve_length_dependent_onsager_odf_records_convergent_history():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=48)
    lengths = np.array([1.0, 2.0, 4.0])
    molecular_weights = np.array([0.25, 0.35, 0.40])
    seed = odf.boltzmann_odf(grid, -1.0 * odf.legendre_p2(grid.nodes))
    initial = np.vstack([seed, seed, seed])

    result = odf.solve_length_dependent_onsager_odf(
        grid,
        lengths,
        initial,
        molecular_weights,
        concentration=2.0,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=160,
    )

    residuals = np.array(result.residual_history)
    final_orders = np.array(result.order_parameter_history[-1])

    assert result.iterations > 1
    assert result.converged
    assert result.distributions.shape == initial.shape
    assert np.allclose(result.distributions @ grid.weights, np.ones(len(lengths)))
    assert np.all(result.distributions > 0)
    assert residuals[-1] < 1e-8
    assert len(result.order_parameter_history) == len(result.residual_history)
    assert np.all(np.diff(final_orders) > 0)


def test_log_orientational_partition_factors_match_constant_field():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=32)
    lengths = np.array([1.0, 2.0, 5.0])
    field = np.full_like(grid.nodes, 0.75)

    log_factors = odf.log_orientational_partition_factors(
        grid,
        lengths,
        field,
        concentration=1.2,
    )

    assert np.allclose(log_factors, -2.0 * 1.2 * lengths * 0.75)


def test_log_orientational_partition_factors_use_excluded_volume_scale():
    odf = odf_module()
    grid = odf.axisymmetric_grid(num_points=32)
    lengths = np.array([1.0, 2.0, 5.0])
    field = 0.4 + 0.2 * grid.nodes

    scaled = odf.log_orientational_partition_factors(
        grid,
        lengths,
        field,
        concentration=2.0,
        excluded_volume_scale=1.5,
    )
    rescaled_concentration = odf.log_orientational_partition_factors(
        grid,
        lengths,
        field,
        concentration=3.0,
    )

    assert np.allclose(scaled, rescaled_concentration)
