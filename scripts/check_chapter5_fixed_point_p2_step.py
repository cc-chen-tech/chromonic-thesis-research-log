"""Check one damped nonlinear Chapter 5 fixed-point step in the P2 direction."""

from chromonic.chapter5_residual import solve_chapter5_single_phase_fixed_point
from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
from chromonic.odf import axisymmetric_grid, legendre_p2


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    initial_amplitude = 1e-3
    grid = axisymmetric_grid(num_points=64)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )

    print("chapter5_fixed_point_p2_step")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"initial_amplitude={initial_amplitude:.12g}")
    print()
    print("case\td_rho\tinitial_p2\tupdated_p2\tp2_ratio\tresidual_norm\tbeta_lambda_1")
    for label, d_rho in (
        ("below", 0.95 * critical.d_rho),
        ("above", 1.05 * critical.d_rho),
    ):
        branch = diagnose_chapter5_p2_isotropic_branch(
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
        )
        initial_field = branch.isotropic_field + initial_amplitude * legendre_p2(grid.nodes)
        result = solve_chapter5_single_phase_fixed_point(
            grid=grid,
            beta=beta,
            stacking_energy=stacking_energy,
            d_rho=d_rho,
            lmax=lmax,
            initial_field=initial_field,
            damping=1.0,
            max_iterations=1,
            tolerance=1e-12,
            azimuth_points=384,
        )
        initial_p2, updated_p2 = result.p2_amplitude_history
        print(
            f"{label}\t"
            f"{d_rho:.12g}\t"
            f"{initial_p2:.12g}\t"
            f"{updated_p2:.12g}\t"
            f"{updated_p2 / initial_p2:.12g}\t"
            f"{result.residual_norm_history[-1]:.12g}\t"
            f"{result.beta_lambda_1:.12g}"
        )


if __name__ == "__main__":
    main()
