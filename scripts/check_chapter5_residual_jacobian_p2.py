"""Check the Chapter 5 residual Jacobian in the P2 direction."""

import numpy as np

from chromonic.chapter5_residual import evaluate_chapter5_single_phase_residual
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, integrate, legendre_p2


def p2_coefficient(grid, values):
    p2 = legendre_p2(grid.nodes)
    return integrate(grid, values * p2) / integrate(grid, p2 * p2)


def residual_jacobian_update_gain(grid, beta, stacking_energy, d_rho, lmax, epsilon, azimuth_points):
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    p2 = legendre_p2(grid.nodes)
    base_field = np.full_like(grid.nodes, branch.isotropic_field)
    perturbed_field = base_field + epsilon * p2
    base = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=base_field,
        beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    perturbed = evaluate_chapter5_single_phase_residual(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        field=perturbed_field,
        beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=azimuth_points,
    )
    residual_direction = (perturbed.field_residual - base.field_residual) / epsilon
    residual_p2_coefficient = p2_coefficient(grid, residual_direction)
    return branch, 1.0 - residual_p2_coefficient


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    epsilon = 1e-6
    grid = axisymmetric_grid(num_points=64)
    azimuth_points = 384
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )

    print("chapter5_residual_jacobian_p2")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"epsilon={epsilon:.12g}")
    print()
    print("case\td_rho\tanalytic_gain\tresidual_jacobian_gain\tdifference")
    for label, d_rho in (
        ("below", 0.95 * critical.d_rho),
        ("above", 1.05 * critical.d_rho),
    ):
        branch, jacobian_gain = residual_jacobian_update_gain(
            grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            epsilon=epsilon,
            azimuth_points=azimuth_points,
        )
        print(
            f"{label}\t"
            f"{d_rho:.12g}\t"
            f"{branch.p2_gain:.12g}\t"
            f"{jacobian_gain:.12g}\t"
            f"{jacobian_gain - branch.p2_gain:.12g}"
        )


if __name__ == "__main__":
    main()
