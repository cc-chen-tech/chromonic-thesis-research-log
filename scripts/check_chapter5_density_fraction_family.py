"""Check the density/fraction family left by the Chapter 5 pressure scaffold."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_density_fraction_coexistence_family,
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
    factor = 1.2
    aggregate_density = 2.0
    nematic_fractions = (0.25, 0.5, 0.75)
    initial_p2 = 0.04

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho = factor * critical.d_rho
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho,
        lmax=lmax,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=(d_rho,),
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
    family = diagnose_chapter5_density_fraction_coexistence_family(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        aggregate_density=aggregate_density,
        nematic_fractions=nematic_fractions,
        penalty_kind="linear",
    )

    print("chapter5_density_fraction_coexistence_family")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"aggregate_density={family.aggregate_density:.12g}")
    print(f"penalty_kind={family.penalty_kind}")
    print(f"is_degenerate={family.is_degenerate}")
    print()
    print(
        "nematic_fraction\ttotal_molecule_density\tpressure_residual\t"
        "phase_fraction_residual\ttarget_linear_shift\tfractionation_ratio\t"
        "low_order_converged\tmax_corrected_residual"
    )
    for point in family.points:
        print(
            f"{point.nematic_fraction:.12g}\t"
            f"{point.total_molecule_density:.12g}\t"
            f"{point.pressure_residual:.12g}\t"
            f"{point.phase_fraction_residual:.12g}\t"
            f"{point.target_linear_shift:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{point.low_order_converged}\t"
            f"{point.max_corrected_chemical_potential_residual:.12g}"
        )


if __name__ == "__main__":
    main()
