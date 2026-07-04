"""Print Chapter 5 ODF quadrature baseline checks."""

import numpy as np

from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.isotropic import log_factor_stack_distribution, translation_distribution
from chromonic.odf import (
    axisymmetric_grid,
    boltzmann_odf,
    integrate,
    length_dependent_onsager_step,
    length_dependent_order_parameters,
    length_dependent_onsager_field,
    legendre_p2,
    log_orientational_partition_factors,
    molecular_length_weights,
    nematic_order_parameter,
    onsager_free_energy,
    onsager_field,
    onsager_natural_iteration_step,
    orientational_entropy,
    solve_length_dependent_onsager_odf,
    solve_onsager_odf,
    uniform_odf,
)


def main() -> None:
    grid = axisymmetric_grid(num_points=96)
    isotropic = uniform_odf(grid)
    aligned = boltzmann_odf(grid, -4.0 * legendre_p2(grid.nodes))

    print("Chapter 5 ODF baseline checks")
    print("grid=Gauss-Legendre, mu=cos(theta) in [0, 1], points=96")
    print()
    print("case\tnormalization\tnematic_order_S\torientational_entropy")
    for name, distribution in (("isotropic", isotropic), ("aligned_test", aligned)):
        print(
            f"{name}\t"
            f"{integrate(grid, distribution):.12f}\t"
            f"{nematic_order_parameter(grid, distribution):.12f}\t"
            f"{orientational_entropy(grid, distribution):.12f}"
        )

    print()
    print("case\tonsager_field_mean\tonsager_field_min\tonsager_field_max")
    for name, distribution in (("isotropic", isotropic), ("aligned_test", aligned)):
        field = onsager_field(grid, distribution, azimuth_points=192)
        print(
            f"{name}\t"
            f"{integrate(grid, field):.12f}\t"
            f"{field.min():.12f}\t"
            f"{field.max():.12f}"
        )

    concentration = 4.0
    damping = 0.25
    updated = onsager_natural_iteration_step(
        grid,
        aligned,
        concentration=concentration,
        damping=damping,
        azimuth_points=192,
    )
    print()
    print(f"one_step_natural_iteration\tconcentration={concentration:.3f}\tdamping={damping:.3f}")
    print("case\tnematic_order_S\tonsager_free_energy")
    for name, distribution in (("before", aligned), ("after", updated)):
        print(
            f"{name}\t"
            f"{nematic_order_parameter(grid, distribution):.12f}\t"
            f"{onsager_free_energy(grid, distribution, concentration=concentration, azimuth_points=192):.12f}"
        )

    converged = solve_onsager_odf(
        grid,
        aligned,
        concentration=concentration,
        damping=damping,
        tolerance=1e-8,
        max_iterations=400,
        azimuth_points=192,
    )
    print()
    print("converged_natural_iteration")
    print("converged\titerations\tfinal_residual\tinitial_free_energy\tfinal_free_energy\tfinal_S")
    print(
        f"{converged.converged}\t"
        f"{converged.iterations}\t"
        f"{converged.residual_history[-1]:.12e}\t"
        f"{converged.free_energy_history[0]:.12f}\t"
        f"{converged.free_energy_history[-1]:.12f}\t"
        f"{converged.order_parameter_history[-1]:.12f}"
    )

    dist = translation_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        theta=0.1,
        lmax=5,
    )
    molecular_weights = molecular_length_weights(dist.lengths, dist.aggregate_counts)
    length_seed = np.vstack([aligned for _ in dist.lengths])
    length_updated = length_dependent_onsager_step(
        grid,
        dist.lengths,
        length_seed,
        molecular_weights,
        concentration=2.0,
        damping=1.0,
        azimuth_points=192,
    )
    length_orders = length_dependent_order_parameters(grid, length_updated)
    print()
    print("length_dependent_update_from_chapter3_translation")
    print("length\tmolecular_weight\tupdated_S_l")
    for length, weight, order in zip(dist.lengths, molecular_weights, length_orders):
        print(f"{length:.0f}\t{weight:.12f}\t{order:.12f}")

    length_converged = solve_length_dependent_onsager_odf(
        grid,
        dist.lengths,
        length_seed,
        molecular_weights,
        concentration=2.0,
        damping=0.25,
        tolerance=1e-8,
        max_iterations=500,
        azimuth_points=192,
    )
    final_orders = length_converged.order_parameter_history[-1]
    print()
    print("converged_length_dependent_iteration")
    print("converged\titerations\tfinal_residual")
    print(
        f"{length_converged.converged}\t"
        f"{length_converged.iterations}\t"
        f"{length_converged.residual_history[-1]:.12e}"
    )
    print("length\tfinal_S_l")
    for length, order in zip(dist.lengths, final_orders):
        print(f"{length:.0f}\t{order:.12f}")

    final_field = length_dependent_onsager_field(
        grid,
        length_converged.distributions,
        molecular_weights,
        azimuth_points=192,
    )
    log_factors = log_orientational_partition_factors(
        grid,
        dist.lengths,
        final_field,
        concentration=2.0,
    )
    feedback_distribution = log_factor_stack_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        log_factors=log_factors,
    )
    print()
    print("orientational_feedback_to_length_distribution")
    print("lambda_1\taverage_length\ttotal_aggregates")
    print(
        f"{feedback_distribution.lambda_1:.12f}\t"
        f"{feedback_distribution.average_length:.12f}\t"
        f"{feedback_distribution.total_aggregates:.12f}"
    )
    print("length\tlog_Z_l\taggregate_count")
    for length, log_factor, count in zip(
        feedback_distribution.lengths,
        log_factors,
        feedback_distribution.aggregate_counts,
    ):
        print(f"{length:.0f}\t{log_factor:.12f}\t{count:.12f}")

    coupled = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=5,
        concentration=2.0,
        initial_distributions=length_seed,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-8,
        inner_tolerance=1e-8,
        max_outer_iterations=100,
        max_inner_iterations=500,
        azimuth_points=192,
    )
    print()
    print("coupled_length_odf_fixed_point")
    print("converged\touter_iterations\tfinal_outer_residual\tfinal_inner_residual")
    print(
        f"{coupled.converged}\t"
        f"{coupled.outer_iterations}\t"
        f"{coupled.outer_residual_history[-1]:.12e}\t"
        f"{coupled.inner_residual_history[-1]:.12e}"
    )
    print("lambda_1\taverage_length\ttotal_aggregates")
    print(
        f"{coupled.length_distribution.lambda_1:.12f}\t"
        f"{coupled.length_distribution.average_length:.12f}\t"
        f"{coupled.length_distribution.total_aggregates:.12f}"
    )
    print("length\tlog_Z_l\taggregate_count\tfinal_S_l")
    final_orders = coupled.order_parameter_history[-1]
    for length, log_factor, count, order in zip(
        coupled.length_distribution.lengths,
        coupled.log_factors,
        coupled.length_distribution.aggregate_counts,
        final_orders,
    ):
        print(f"{length:.0f}\t{log_factor:.12f}\t{count:.12f}\t{order:.12f}")


if __name__ == "__main__":
    main()
