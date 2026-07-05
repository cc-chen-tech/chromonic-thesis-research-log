"""Compare reduced free-energy diagnostics on Chapter 5 branches."""

from chromonic.chapter5_residual import compare_chapter5_branch_free_energy, solve_chapter5_single_phase_branch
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

    print("chapter5_branch_free_energy")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"branch_converged={continuation.converged}")
    print()
    print(
        "factor\td_rho\tiso_F\tnem_F\tdelta_F\tiso_mean_l\tnem_mean_l\t"
        "nem_p2\tnem_orient_entropy\tnem_excluded_term"
    )
    for factor, entry in zip(factors, comparison.entries):
        print(
            f"{factor:.12g}\t"
            f"{entry.d_rho:.12g}\t"
            f"{entry.isotropic.reduced_free_energy:.12g}\t"
            f"{entry.nematic.reduced_free_energy:.12g}\t"
            f"{entry.free_energy_difference:.12g}\t"
            f"{entry.isotropic.mean_length:.12g}\t"
            f"{entry.nematic.mean_length:.12g}\t"
            f"{entry.nematic.p2_amplitude:.12g}\t"
            f"{entry.nematic.orientational_entropy:.12g}\t"
            f"{entry.nematic.excluded_volume_term:.12g}"
        )


if __name__ == "__main__":
    main()
