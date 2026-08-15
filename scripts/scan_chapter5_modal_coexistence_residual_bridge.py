"""Drive Chapter 5 coexistence residuals from direct modal branch states."""

import numpy as np

from chromonic.chapter5_residual import (
    chapter5_coexistence_phase_state,
    chapter5_in_coexistence_residual,
    compare_chapter5_branch_free_energy,
    compare_chapter5_modal_branch_free_energy,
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
    nematic_fraction = 0.5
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
    modal_comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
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

    print("chapter5_modal_coexistence_residual_bridge")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"aggregate_density={aggregate_density}")
    print(f"nematic_fraction={nematic_fraction}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"modal_converged={modal_branch.converged}")
    print(f"grid_branch_converged={grid_branch.converged}")
    print()
    print(
        "d_rho\tlength_prob_error\tfree_energy_diff_error\t"
        "chemical_residual_error\tpressure_residual_error\tglobal_residual_error"
    )
    for modal_entry, grid_entry in zip(modal_comparison.entries, grid_comparison.entries):
        modal_iso = chapter5_coexistence_phase_state(
            modal_entry.isotropic,
            aggregate_density=aggregate_density,
        )
        modal_nem = chapter5_coexistence_phase_state(
            modal_entry.nematic,
            aggregate_density=aggregate_density,
        )
        grid_iso = chapter5_coexistence_phase_state(
            grid_entry.isotropic,
            aggregate_density=aggregate_density,
        )
        grid_nem = chapter5_coexistence_phase_state(
            grid_entry.nematic,
            aggregate_density=aggregate_density,
        )
        total_molecule_density = (
            (1.0 - nematic_fraction) * modal_iso.molecule_density
            + nematic_fraction * modal_nem.molecule_density
        )
        modal_residual = chapter5_in_coexistence_residual(
            isotropic=modal_iso,
            nematic=modal_nem,
            nematic_fraction=nematic_fraction,
            total_molecule_density=total_molecule_density,
        )
        grid_residual = chapter5_in_coexistence_residual(
            isotropic=grid_iso,
            nematic=grid_nem,
            nematic_fraction=nematic_fraction,
            total_molecule_density=total_molecule_density,
        )
        length_prob_error = float(
            np.max(
                np.abs(
                    modal_entry.nematic.length_probabilities
                    - grid_entry.nematic.length_probabilities
                )
            )
        )
        chemical_error = float(
            np.max(
                np.abs(
                    modal_residual.chemical_potential_residuals
                    - grid_residual.chemical_potential_residuals
                )
            )
        )
        print(
            f"{modal_entry.d_rho:.12g}\t"
            f"{length_prob_error:.12g}\t"
            f"{modal_entry.free_energy_difference - grid_entry.free_energy_difference:.12g}\t"
            f"{chemical_error:.12g}\t"
            f"{modal_residual.pressure_residual - grid_residual.pressure_residual:.12g}\t"
            f"{modal_residual.global_molecule_residual - grid_residual.global_molecule_residual:.12g}"
        )


if __name__ == "__main__":
    main()
