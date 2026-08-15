"""Solve the Chapter 5 low-order coexistence root from a modal branch."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    compare_chapter5_modal_branch_free_energy,
    solve_chapter5_low_order_coexistence_root,
    solve_chapter5_modal_branch,
    solve_chapter5_modal_low_order_coexistence_root,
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
    modal_entry = modal_comparison.entries[-1]
    total_molecule_density = aggregate_density * (
        (1.0 - nematic_fraction) * modal_entry.isotropic.mean_length
        + nematic_fraction * modal_entry.nematic.mean_length
    )
    modal_root = solve_chapter5_modal_low_order_coexistence_root(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
        branch_index=-1,
        azimuth_points=azimuth_points,
    )
    grid_root = solve_chapter5_low_order_coexistence_root(
        isotropic=grid_comparison.entries[-1].isotropic,
        nematic=grid_comparison.entries[-1].nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    chemical_residual_error = float(
        np.max(
            np.abs(
                modal_root.residual.chemical_potential_residuals
                - grid_root.residual.chemical_potential_residuals
            )
        )
    )

    print("chapter5_modal_low_order_root")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"aggregate_density_target={aggregate_density}")
    print(f"nematic_fraction={nematic_fraction}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"d_rho={modal_entry.d_rho:.12g}")
    print(f"modal_converged={modal_root.converged}")
    print(f"grid_converged={grid_root.converged}")
    print()
    print("quantity\tmodal\tgrid\tdifference")
    print(
        f"aggregate_density\t{modal_root.aggregate_density:.12g}\t"
        f"{grid_root.aggregate_density:.12g}\t"
        f"{modal_root.aggregate_density - grid_root.aggregate_density:.12g}"
    )
    print(
        f"nematic_linear_shift\t{modal_root.nematic_linear_shift:.12g}\t"
        f"{grid_root.nematic_linear_shift:.12g}\t"
        f"{modal_root.nematic_linear_shift - grid_root.nematic_linear_shift:.12g}"
    )
    print(
        f"pressure_residual\t{modal_root.residual.pressure_residual:.12g}\t"
        f"{grid_root.residual.pressure_residual:.12g}\t"
        f"{modal_root.residual.pressure_residual - grid_root.residual.pressure_residual:.12g}"
    )
    print(
        f"global_molecule_residual\t{modal_root.residual.global_molecule_residual:.12g}\t"
        f"{grid_root.residual.global_molecule_residual:.12g}\t"
        f"{modal_root.residual.global_molecule_residual - grid_root.residual.global_molecule_residual:.12g}"
    )
    print(f"chemical_residual_error\t{chemical_residual_error:.12g}\t0\t{chemical_residual_error:.12g}")


if __name__ == "__main__":
    main()
