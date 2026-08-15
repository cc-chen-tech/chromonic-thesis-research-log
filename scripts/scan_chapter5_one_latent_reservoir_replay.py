"""Replay Chapter 5 closure with one latent reservoir coupling."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_modal_branch_free_energy,
    diagnose_chapter5_molecular_osmotic_closure_branch,
    diagnose_chapter5_one_latent_reservoir_replay,
    fit_chapter5_molecular_osmotic_closure_trends,
    solve_chapter5_modal_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factors = (1.2, 1.3, 1.4, 1.5)
    grid_points = 24
    max_degree = 8
    aggregate_density = 2.0
    nematic_fraction = 0.5
    quadratic_coefficient = 0.004
    initial_p2 = 0.04
    azimuth_points = 128
    closure_tolerance = 1e-8
    replay_tolerance = 4e-4

    grid = axisymmetric_grid(num_points=grid_points)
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
    initial_coefficients = np.zeros(max_degree // 2 + 1)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = initial_p2
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        max_degree=max_degree,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
        azimuth_points=azimuth_points,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        tolerance=closure_tolerance,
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
        tolerance=replay_tolerance,
    )

    print("chapter5_one_latent_reservoir_replay")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"q_N={quadratic_coefficient:.12g}")
    print(f"modal_branch_converged={modal_branch.converged}")
    print(f"control_name={replay.control_name}")
    print(f"coupling_control={replay.coupling.control_name}")
    print(f"coupling_response={replay.coupling.response_name}")
    print(f"coupling_intercept={replay.coupling.intercept:.12g}")
    print(f"coupling_slope={replay.coupling.slope:.12g}")
    print(f"coupling_fit_max_abs_residual={replay.coupling.max_abs_residual:.12g}")
    print(f"replay_within_tolerance={replay.within_tolerance}")
    print(f"replay_max_abs_residual={replay.max_abs_residual:.12g}")
    print()
    print(
        "d_rho\tfractionation_ratio\tlatent_coordinate\tpredicted_k_N\t"
        "target_omega_N\tcoupled_omega_N\tpressure_residual\t"
        "linear_residual\tmax_abs_residual\twithin_tolerance"
    )
    for point in replay.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.control_value:.12g}\t"
            f"{point.latent_coordinate:.12g}\t"
            f"{point.predicted_nematic_molecular_excess_coefficient:.12g}\t"
            f"{point.target_nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{point.coupled_nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{point.pressure_residual:.12g}\t"
            f"{point.chemical_potential_linear_residual:.12g}\t"
            f"{point.max_abs_residual:.12g}\t"
            f"{point.within_tolerance}"
        )


if __name__ == "__main__":
    main()
