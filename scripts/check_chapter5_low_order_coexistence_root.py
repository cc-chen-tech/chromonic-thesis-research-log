"""Close the low-order Chapter 5 I-N coexistence residual with a linear shift."""

from chromonic.chapter5_residual import (
    chapter5_coexistence_phase_state,
    chapter5_in_coexistence_residual,
    compare_chapter5_branch_free_energy,
    solve_chapter5_low_order_coexistence_root,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
from chromonic.odf import axisymmetric_grid, legendre_p2


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factor = 1.2
    total_molecule_density = 2.13755890267
    nematic_fraction = 0.5
    initial_p2 = 0.04
    grid = axisymmetric_grid(num_points=24)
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
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=(d_rho,),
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
    entry = comparison.entries[0]
    root = solve_chapter5_low_order_coexistence_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    unshifted_iso = chapter5_coexistence_phase_state(
        entry.isotropic,
        aggregate_density=root.aggregate_density,
    )
    unshifted_nem = chapter5_coexistence_phase_state(
        entry.nematic,
        aggregate_density=root.aggregate_density,
    )
    unshifted = chapter5_in_coexistence_residual(
        isotropic=unshifted_iso,
        nematic=unshifted_nem,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        projection_order=2,
    )

    print("chapter5_low_order_coexistence_root")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"aggregate_density={root.aggregate_density:.12g}")
    print(f"nematic_linear_shift={root.nematic_linear_shift:.12g}")
    print(f"converged={root.converged}")
    print(
        "unshifted_projection_coefficients="
        + ",".join(f"{value:.12g}" for value in unshifted.chemical_potential_projection.coefficients)
    )
    print(
        "shifted_projection_coefficients="
        + ",".join(f"{value:.12g}" for value in root.residual.chemical_potential_projection.coefficients)
    )
    print(f"pressure_residual={root.residual.pressure_residual:.12g}")
    print(f"global_molecule_residual={root.residual.global_molecule_residual:.12g}")
    print(f"phase_fraction_residual={root.residual.phase_fraction_residual:.12g}")
    print(f"max_chemical_potential_residual={root.residual.max_chemical_potential_residual:.12g}")


if __name__ == "__main__":
    main()
