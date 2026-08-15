"""Scan even Legendre-mode representations of Chapter 5 H(mu) fields."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_field_legendre_modes,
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
    max_degree = 6
    initial_p2 = 0.04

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
        azimuth_points=128,
    )

    print("chapter5_field_legendre_modes")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"max_degree={max_degree}")
    print(f"branch_converged={continuation.converged}")
    print()
    print(
        "d_rho\tbeta_lambda_1\tp2_amplitude\tc0\tc2\tc4\tc6\t"
        "max_reconstruction_residual\troot_residual_norm"
    )
    for point in continuation.points:
        modal = diagnose_chapter5_field_legendre_modes(
            grid=grid,
            field=point.field,
            max_degree=max_degree,
        )
        coefficients = dict(zip(modal.degrees, modal.coefficients))
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.beta_lambda_1:.12g}\t"
            f"{point.p2_amplitude:.12g}\t"
            f"{coefficients[0]:.12g}\t"
            f"{coefficients[2]:.12g}\t"
            f"{coefficients[4]:.12g}\t"
            f"{coefficients[6]:.12g}\t"
            f"{modal.max_abs_residual:.12g}\t"
            f"{point.residual_norm:.12g}"
        )


if __name__ == "__main__":
    main()
