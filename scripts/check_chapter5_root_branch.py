"""Check an above-critical nonconstant root of the Chapter 5 residual."""

from chromonic.chapter5_residual import solve_chapter5_single_phase_root
from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch, solve_chapter5_critical_p2_d_rho
from chromonic.odf import axisymmetric_grid, legendre_p2


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    critical_factor = 1.2
    initial_p2 = 0.04
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho = critical_factor * critical.d_rho
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    initial_field = branch.isotropic_field + initial_p2 * legendre_p2(grid.nodes)
    result = solve_chapter5_single_phase_root(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
        initial_field=initial_field,
        initial_beta_lambda_1=branch.beta_lambda_1,
        max_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
    )

    print("chapter5_root_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"initial_p2={initial_p2:.12g}")
    print(f"converged={result.converged}")
    print(f"iterations={result.iterations}")
    print(f"beta_lambda_1={result.beta_lambda_1:.12g}")
    print(f"field_residual_norm={result.residual_norm_history[-1]:.12g}")
    print(f"scalar_residual={result.scalar_residual_history[-1]:.12g}")
    print(f"p2_amplitude={result.p2_amplitude:.12g}")
    print(f"anisotropy_norm={result.anisotropy_norm:.12g}")


if __name__ == "__main__":
    main()
