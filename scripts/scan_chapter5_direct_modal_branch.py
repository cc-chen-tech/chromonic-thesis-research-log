"""Continue Chapter 5 single-phase roots directly in the modal basis."""

import numpy as np

from chromonic.chapter5_residual import (
    diagnose_chapter5_field_legendre_modes,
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

    print("chapter5_direct_modal_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"modal_converged={modal_branch.converged}")
    print(f"grid_branch_converged={grid_branch.converged}")
    print()
    print(
        "d_rho\tmodal_converged\titerations\tmax_abs_residual\t"
        "coefficient_error_vs_grid_projection\tbeta_lambda_error\tcoefficients"
    )
    for modal_point, grid_point in zip(modal_branch.points, grid_branch.points):
        projected = diagnose_chapter5_field_legendre_modes(
            grid=grid,
            field=grid_point.field,
            max_degree=max_degree,
        )
        coefficient_error = float(
            np.max(np.abs(modal_point.root.coefficients - projected.coefficients))
        )
        beta_lambda_error = abs(modal_point.root.beta_lambda_1 - grid_point.beta_lambda_1)
        coefficients = ",".join(
            f"{coefficient:.12g}" for coefficient in modal_point.root.coefficients
        )
        print(
            f"{modal_point.d_rho:.12g}\t"
            f"{modal_point.root.converged}\t"
            f"{modal_point.root.iterations}\t"
            f"{modal_point.root.residual.max_abs_residual:.12g}\t"
            f"{coefficient_error:.12g}\t"
            f"{beta_lambda_error:.12g}\t"
            f"{coefficients}"
        )


if __name__ == "__main__":
    main()
