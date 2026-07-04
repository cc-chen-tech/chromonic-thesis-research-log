import numpy as np


def test_coupled_chapter5_fixed_point_conserves_mass_and_records_outer_history():
    from chromonic.coupled import solve_chapter5_coupled_fixed_point
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(5)])

    result = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=5,
        concentration=2.0,
        initial_distributions=initial_distributions,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-7,
        inner_tolerance=1e-7,
        max_outer_iterations=80,
        max_inner_iterations=300,
        azimuth_points=96,
    )

    residuals = np.array(result.outer_residual_history)
    average_lengths = np.array(result.average_length_history)

    assert result.converged
    assert result.outer_iterations > 1
    assert result.length_distribution.lengths.shape == (5,)
    assert result.distributions.shape == initial_distributions.shape
    assert np.isclose(result.length_distribution.total_molecules, 1000.0)
    assert np.allclose(result.distributions @ grid.weights, np.ones(5))
    assert residuals[-1] < 1e-7
    assert len(result.lambda_history) == len(result.outer_residual_history)
    assert len(result.order_parameter_history) == len(result.outer_residual_history)
    assert average_lengths[-1] > 0.0


def test_coupled_chapter5_external_log_factors_enter_length_update():
    from chromonic.coupled import solve_chapter5_coupled_fixed_point
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=32)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(5)])
    baseline = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=5,
        concentration=2.0,
        initial_distributions=initial_distributions,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-7,
        inner_tolerance=1e-7,
        max_outer_iterations=80,
        max_inner_iterations=300,
        azimuth_points=96,
    )
    lengths = np.arange(1, 6, dtype=float)
    external_log_factors = 0.05 * lengths * lengths
    biased = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=5,
        concentration=2.0,
        initial_distributions=initial_distributions,
        external_log_factors=external_log_factors,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-7,
        inner_tolerance=1e-7,
        max_outer_iterations=80,
        max_inner_iterations=300,
        azimuth_points=96,
    )

    assert biased.converged
    assert biased.length_distribution.average_length > baseline.length_distribution.average_length
    assert np.allclose(
        biased.total_log_factors,
        biased.orientational_log_factors + external_log_factors,
    )


def test_coupled_chapter5_excluded_volume_scale_matches_rescaled_concentration():
    from chromonic.coupled import solve_chapter5_coupled_fixed_point
    from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2

    grid = axisymmetric_grid(num_points=24)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(4)])
    scaled = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=4,
        concentration=2.0,
        excluded_volume_scale=1.25,
        initial_distributions=initial_distributions,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-7,
        inner_tolerance=1e-7,
        max_outer_iterations=80,
        max_inner_iterations=300,
        azimuth_points=80,
    )
    rescaled_concentration = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=4,
        concentration=2.5,
        initial_distributions=initial_distributions,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-7,
        inner_tolerance=1e-7,
        max_outer_iterations=80,
        max_inner_iterations=300,
        azimuth_points=80,
    )

    assert scaled.converged
    assert rescaled_concentration.converged
    assert np.allclose(
        scaled.length_distribution.aggregate_counts,
        rescaled_concentration.length_distribution.aggregate_counts,
    )
    assert np.allclose(scaled.total_log_factors, rescaled_concentration.total_log_factors)
