"""Check Chapter 5 finite-modal roots against higher Legendre cutoffs."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_modal_cutoff_refinement,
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
    max_degrees = (6, 8, 10)
    initial_p2 = 0.04
    azimuth_points = 128

    grid = axisymmetric_grid(num_points=32)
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
        azimuth_points=azimuth_points,
    )
    point = continuation.points[-1]
    refinement = diagnose_chapter5_modal_cutoff_refinement(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=point.d_rho,
        lmax=lmax,
        field=point.field,
        beta_lambda_1=point.beta_lambda_1,
        max_degrees=max_degrees,
        azimuth_points=azimuth_points,
        tolerance=1e-10,
    )

    print("chapter5_modal_cutoff_refinement")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={point.d_rho:.12g}")
    print(f"branch_converged={continuation.converged}")
    print(f"reference_max_degree={refinement.reference_max_degree}")
    print(f"reference_beta_lambda_1={refinement.reference_beta_lambda_1:.12g}")
    print(
        "reference_coefficients="
        + ",".join(f"{coefficient:.12g}" for coefficient in refinement.reference_coefficients)
    )
    print()
    print(
        "max_degree\tconverged\titerations\tmax_abs_residual\t"
        "max_low_mode_coefficient_error\tbeta_lambda_error\tcoefficients"
    )
    for item in refinement.points:
        coefficients = ",".join(
            f"{coefficient:.12g}" for coefficient in item.root.coefficients
        )
        print(
            f"{item.max_degree}\t"
            f"{item.converged}\t"
            f"{item.root.iterations}\t"
            f"{item.max_abs_residual:.12g}\t"
            f"{item.max_low_mode_coefficient_error:.12g}\t"
            f"{item.beta_lambda_error:.12g}\t"
            f"{coefficients}"
        )


if __name__ == "__main__":
    main()
