"""Run the Chapter 5 molecular-quadratic root from a modal branch."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    compare_chapter5_modal_branch_free_energy,
    solve_chapter5_modal_branch,
    solve_chapter5_modal_molecular_quadratic_density_fraction_root,
    solve_chapter5_molecular_quadratic_density_fraction_root,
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
    factor = 1.2
    grid_points = 24
    max_degree = 8
    aggregate_density = 2.0
    nematic_fraction = 0.5
    quadratic_coefficient = 0.004
    initial_p2 = 0.04
    azimuth_points = 128

    grid = axisymmetric_grid(num_points=grid_points)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho = factor * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    initial_coefficients = np.zeros(max_degree // 2 + 1)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = initial_p2
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=(d_rho,),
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
        d_rho_values=(d_rho,),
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
    total_molecule_density = aggregate_density * (
        (1.0 - nematic_fraction) * modal_comparison.entries[0].isotropic.mean_length
        + nematic_fraction * modal_comparison.entries[0].nematic.mean_length
    )
    modal_result = solve_chapter5_modal_molecular_quadratic_density_fraction_root(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
        total_molecule_density=total_molecule_density,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_nematic_fraction=nematic_fraction,
        branch_index=0,
        azimuth_points=azimuth_points,
    )
    grid_result = solve_chapter5_molecular_quadratic_density_fraction_root(
        isotropic=grid_comparison.entries[0].isotropic,
        nematic=grid_comparison.entries[0].nematic,
        total_molecule_density=total_molecule_density,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_nematic_fraction=nematic_fraction,
    )

    print("chapter5_modal_molecular_quadratic_root")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"d_rho={d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"quadratic_coefficient={quadratic_coefficient}")
    print()
    print("quantity\tmodal\tgrid\tdifference")
    for name in (
        "converged",
        "boundary_hit",
        "isotropic_aggregate_density",
        "nematic_aggregate_density",
        "nematic_fraction",
        "nematic_molecular_excess_coefficient",
    ):
        modal_value = getattr(modal_result, name)
        grid_value = getattr(grid_result, name)
        if isinstance(modal_value, bool):
            difference = "same" if modal_value == grid_value else "different"
        else:
            difference = f"{modal_value - grid_value:.12g}"
        print(f"{name}\t{modal_value}\t{grid_value}\t{difference}")
    print(
        "max_abs_residual\t"
        f"{modal_result.residual.max_abs_residual:.12g}\t"
        f"{grid_result.residual.max_abs_residual:.12g}\t"
        f"{modal_result.residual.max_abs_residual - grid_result.residual.max_abs_residual:.12g}"
    )
    print(
        "pressure_residual\t"
        f"{modal_result.residual.pressure_residual:.12g}\t"
        f"{grid_result.residual.pressure_residual:.12g}\t"
        f"{modal_result.residual.pressure_residual - grid_result.residual.pressure_residual:.12g}"
    )


if __name__ == "__main__":
    main()
