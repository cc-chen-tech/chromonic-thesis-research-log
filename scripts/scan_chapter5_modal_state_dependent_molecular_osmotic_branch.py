"""Replay the Chapter 5 state-dependent molecular/osmotic closure from modal roots."""

import numpy as np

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
    replay_tolerance = 6e-4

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
    grid_branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + initial_p2 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=azimuth_points,
    )
    grid_comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=grid_branch,
        azimuth_points=azimuth_points,
    )
    grid_closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=grid_comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        tolerance=closure_tolerance,
    )
    grid_trends = fit_chapter5_molecular_osmotic_closure_trends(
        grid_closure,
        control_name="fractionation_ratio",
    )
    grid_replay = diagnose_chapter5_state_dependent_molecular_osmotic_branch(
        comparison=grid_comparison,
        closure=grid_closure,
        trends=grid_trends,
        tolerance=replay_tolerance,
    )
    modal_replay = diagnose_chapter5_modal_state_dependent_molecular_osmotic_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        control_name="fractionation_ratio",
        closure_tolerance=closure_tolerance,
        replay_tolerance=replay_tolerance,
        azimuth_points=azimuth_points,
    )

    print("chapter5_modal_state_dependent_molecular_osmotic_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"q_N={quadratic_coefficient:.12g}")
    print(f"control_name={modal_replay.control_name}")
    print(f"modal_branch_converged={modal_branch.converged}")
    print(f"grid_branch_converged={grid_branch.converged}")
    print(f"modal_within_tolerance={modal_replay.within_tolerance}")
    print(f"grid_within_tolerance={grid_replay.within_tolerance}")
    print(f"modal_max_abs_residual={modal_replay.max_abs_residual:.12g}")
    print(f"grid_max_abs_residual={grid_replay.max_abs_residual:.12g}")
    print(
        "max_abs_residual_difference="
        f"{modal_replay.max_abs_residual - grid_replay.max_abs_residual:.12g}"
    )
    print()
    print(
        "d_rho\tcontrol_modal\tcontrol_grid\tpredicted_k_N_modal\t"
        "predicted_k_N_grid\tpredicted_omega_N_modal\tpredicted_omega_N_grid\t"
        "modal_residual\tgrid_residual\tresidual_difference"
    )
    for modal_point, grid_point in zip(modal_replay.points, grid_replay.points):
        print(
            f"{modal_point.d_rho:.12g}\t"
            f"{modal_point.control_value:.12g}\t"
            f"{grid_point.control_value:.12g}\t"
            f"{modal_point.predicted_nematic_molecular_excess_coefficient:.12g}\t"
            f"{grid_point.predicted_nematic_molecular_excess_coefficient:.12g}\t"
            f"{modal_point.predicted_nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{grid_point.predicted_nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{modal_point.max_abs_residual:.12g}\t"
            f"{grid_point.max_abs_residual:.12g}\t"
            f"{modal_point.max_abs_residual - grid_point.max_abs_residual:.12g}"
        )


if __name__ == "__main__":
    main()
