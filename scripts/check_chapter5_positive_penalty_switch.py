"""Check switchable positive nematic penalties inside the Chapter 5 residual."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_positive_penalty_coexistence,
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
    total_molecule_density = 2.13755890267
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

    diagnostics = (
        diagnose_chapter5_positive_penalty_coexistence(
            isotropic=comparison.entries[0].isotropic,
            nematic=comparison.entries[0].nematic,
            total_molecule_density=total_molecule_density,
            penalty_kind="linear",
        ),
        diagnose_chapter5_positive_penalty_coexistence(
            isotropic=comparison.entries[0].isotropic,
            nematic=comparison.entries[0].nematic,
            total_molecule_density=total_molecule_density,
            penalty_kind="screened",
            shape_parameter=64.0,
        ),
        diagnose_chapter5_positive_penalty_coexistence(
            isotropic=comparison.entries[0].isotropic,
            nematic=comparison.entries[0].nematic,
            total_molecule_density=total_molecule_density,
            penalty_kind="surface",
            shape_parameter=0.75,
        ),
    )

    print("chapter5_positive_penalty_switch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"target_linear_shift={diagnostics[0].target_linear_shift:.12g}")
    print()
    print(
        "kind\tshape_parameter_name\tshape_parameter\tlow_order_converged\t"
        "corrected_constant\tcorrected_linear\tmax_corrected_residual"
    )
    for diagnostic in diagnostics:
        correction = diagnostic.correction
        projection = diagnostic.corrected_projection
        print(
            f"{correction.kind}\t"
            f"{correction.shape_parameter_name}\t"
            f"{correction.shape_parameter:.12g}\t"
            f"{diagnostic.low_order_converged}\t"
            f"{projection.coefficients[0]:.12g}\t"
            f"{projection.coefficients[1]:.12g}\t"
            f"{diagnostic.max_corrected_chemical_potential_residual:.12g}"
        )


if __name__ == "__main__":
    main()
