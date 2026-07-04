"""Trace an above-critical Chapter 5 nonconstant branch by natural continuation."""

from chromonic.chapter5_residual import solve_chapter5_single_phase_branch
from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
from chromonic.odf import axisymmetric_grid, legendre_p2


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factors = (1.2, 1.3, 1.4, 1.5)
    initial_p2 = 0.04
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
    initial_field = first_branch.isotropic_field + initial_p2 * legendre_p2(grid.nodes)
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=initial_field,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )

    print("chapter5_branch_continuation")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"converged={continuation.converged}")
    print()
    print(
        "factor\td_rho\tconverged\titerations\tbeta_lambda_1\t"
        "field_residual_norm\tscalar_residual\tp2_amplitude\tanisotropy_norm"
    )
    for factor, point in zip(factors, continuation.points):
        print(
            f"{factor:.12g}\t"
            f"{point.d_rho:.12g}\t"
            f"{point.converged}\t"
            f"{point.iterations}\t"
            f"{point.beta_lambda_1:.12g}\t"
            f"{point.residual_norm:.12g}\t"
            f"{point.scalar_residual:.12g}\t"
            f"{point.p2_amplitude:.12g}\t"
            f"{point.anisotropy_norm:.12g}"
        )


if __name__ == "__main__":
    main()
