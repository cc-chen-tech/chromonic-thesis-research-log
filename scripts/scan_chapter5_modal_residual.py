"""Scan projected Chapter 5 modal residuals along a solved branch."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_field_legendre_modes,
    evaluate_chapter5_modal_residual,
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

    print("chapter5_modal_residual")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"max_degree={max_degree}")
    print(f"branch_converged={continuation.converged}")
    print()
    print(
        "d_rho\tc0\tc2\tc4\tc6\tr0\tr2\tr4\tr6\tscalar_residual\t"
        "max_abs_modal_residual\tmax_abs_residual"
    )
    for point in continuation.points:
        modal = diagnose_chapter5_field_legendre_modes(
            grid=grid,
            field=point.field,
            max_degree=max_degree,
        )
        residual = evaluate_chapter5_modal_residual(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=point.d_rho,
            lmax=lmax,
            degrees=modal.degrees,
            coefficients=modal.coefficients,
            beta_lambda_1=point.beta_lambda_1,
            azimuth_points=azimuth_points,
        )
        coeff = dict(zip(modal.degrees, modal.coefficients))
        res = dict(zip(residual.degrees, residual.modal_residuals))
        print(
            f"{point.d_rho:.12g}\t"
            f"{coeff[0]:.12g}\t"
            f"{coeff[2]:.12g}\t"
            f"{coeff[4]:.12g}\t"
            f"{coeff[6]:.12g}\t"
            f"{res[0]:.12g}\t"
            f"{res[2]:.12g}\t"
            f"{res[4]:.12g}\t"
            f"{res[6]:.12g}\t"
            f"{residual.scalar_residual:.12g}\t"
            f"{residual.max_abs_modal_residual:.12g}\t"
            f"{residual.max_abs_residual:.12g}"
        )


if __name__ == "__main__":
    main()
