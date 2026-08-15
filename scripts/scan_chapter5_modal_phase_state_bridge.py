"""Bridge direct Chapter 5 modal roots into coexistence phase states."""

import numpy as np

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


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factors = (1.2, 1.3, 1.4, 1.5)
    grid_points = 40
    max_degree = 8
    aggregate_density = 2.0
    initial_p2 = 0.04
    azimuth_points = 128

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

    print("chapter5_modal_phase_state_bridge")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"aggregate_density={aggregate_density}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"modal_converged={modal_branch.converged}")
    print(f"grid_branch_converged={grid_branch.converged}")
    print()
    print(
        "d_rho\tmodal_residual\tfield_residual\tmean_length_diff\t"
        "molecule_density_diff\tmax_mu_diff\tpressure_diff\tstationarity_residual"
    )
    for modal_point, grid_entry in zip(modal_branch.points, grid_comparison.entries):
        modal_diagnostic = diagnose_chapter5_modal_single_phase_free_energy(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=modal_point.d_rho,
            lmax=lmax,
            root=modal_point.root,
            azimuth_points=azimuth_points,
        )
        modal_state = chapter5_coexistence_phase_state(
            modal_diagnostic,
            aggregate_density=aggregate_density,
        )
        grid_state = chapter5_coexistence_phase_state(
            grid_entry.nematic,
            aggregate_density=aggregate_density,
        )
        max_mu_diff = float(
            np.max(
                np.abs(
                    modal_state.aggregate_chemical_potentials
                    - grid_state.aggregate_chemical_potentials
                )
            )
        )
        print(
            f"{modal_point.d_rho:.12g}\t"
            f"{modal_point.root.residual.max_abs_residual:.12g}\t"
            f"{modal_diagnostic.field_residual_norm:.12g}\t"
            f"{modal_diagnostic.mean_length - grid_entry.nematic.mean_length:.12g}\t"
            f"{modal_state.molecule_density - grid_state.molecule_density:.12g}\t"
            f"{max_mu_diff:.12g}\t"
            f"{modal_state.osmotic_pressure - grid_state.osmotic_pressure:.12g}\t"
            f"{modal_state.stationarity_residual:.12g}"
        )


if __name__ == "__main__":
    main()
