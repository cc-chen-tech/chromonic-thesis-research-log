"""Scan switched positive nematic penalties along a Chapter 5 branch."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_positive_penalty_branch_continuation,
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
    total_molecule_density = 2.13755890267
    nematic_fraction = 0.5
    initial_p2 = 0.04
    projection_tolerance = 1e-8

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
    scans = (
        diagnose_chapter5_positive_penalty_branch_continuation(
            comparison=comparison,
            total_molecule_density=total_molecule_density,
            nematic_fraction=nematic_fraction,
            penalty_kind="linear",
            projection_tolerance=projection_tolerance,
        ),
        diagnose_chapter5_positive_penalty_branch_continuation(
            comparison=comparison,
            total_molecule_density=total_molecule_density,
            nematic_fraction=nematic_fraction,
            penalty_kind="screened",
            shape_parameter=64.0,
            projection_tolerance=projection_tolerance,
        ),
        diagnose_chapter5_positive_penalty_branch_continuation(
            comparison=comparison,
            total_molecule_density=total_molecule_density,
            nematic_fraction=nematic_fraction,
            penalty_kind="surface",
            shape_parameter=0.75,
            projection_tolerance=projection_tolerance,
        ),
    )

    print("chapter5_positive_penalty_branch_scan")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"total_molecule_density={total_molecule_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"projection_tolerance={projection_tolerance:.12g}")
    print(f"branch_converged={continuation.converged}")
    print()
    print(
        "kind\tshape_parameter_name\tshape_parameter\td_rho\t"
        "target_linear_shift\tisotropic_mean_length\tnematic_mean_length\t"
        "fractionation_ratio\tlow_order_converged\tmax_corrected_residual"
    )
    for scan in scans:
        for point in scan.points:
            print(
                f"{point.correction_kind}\t"
                f"{point.shape_parameter_name}\t"
                f"{point.shape_parameter:.12g}\t"
                f"{point.d_rho:.12g}\t"
                f"{point.target_linear_shift:.12g}\t"
                f"{point.isotropic_mean_length:.12g}\t"
                f"{point.nematic_mean_length:.12g}\t"
                f"{point.fractionation_ratio:.12g}\t"
                f"{point.low_order_converged}\t"
                f"{point.max_corrected_chemical_potential_residual:.12g}"
            )


if __name__ == "__main__":
    main()
