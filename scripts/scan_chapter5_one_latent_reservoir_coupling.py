"""Fit one latent reservoir coupling for Chapter 5 effective mechanisms."""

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


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factors = (1.2, 1.3, 1.4, 1.5)
    aggregate_density = 2.0
    nematic_fraction = 0.5
    nematic_molecular_excess_quadratic_coefficient = 0.004
    initial_p2 = 0.04
    closure_tolerance = 1e-8
    replay_tolerance = 6e-4

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in factors)
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + initial_p2 * legendre_p2(grid.nodes),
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
        branch=continuation,
        azimuth_points=128,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=(
            nematic_molecular_excess_quadratic_coefficient
        ),
        tolerance=closure_tolerance,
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
        tolerance=replay_tolerance,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)

    print("chapter5_one_latent_reservoir_coupling")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"branch_converged={continuation.converged}")
    print(f"mechanism_within_tolerance={mechanism.within_tolerance}")
    print(f"control_name={coupling.control_name}")
    print(f"response_name={coupling.response_name}")
    print(f"intercept={coupling.intercept:.12g}")
    print(f"slope={coupling.slope:.12g}")
    print(f"max_abs_residual={coupling.max_abs_residual:.12g}")
    print()
    print(
        "d_rho\tlatent_coordinate\teffective_stacking_shift\t"
        "solvent_grand_potential_offset\tfitted_offset\tfit_residual"
    )
    for point in coupling.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.latent_coordinate:.12g}\t"
            f"{point.effective_stacking_energy_shift:.12g}\t"
            f"{point.solvent_grand_potential_offset:.12g}\t"
            f"{point.fitted_solvent_grand_potential_offset:.12g}\t"
            f"{point.fit_residual:.12g}"
        )


if __name__ == "__main__":
    main()
