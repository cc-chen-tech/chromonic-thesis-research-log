"""Scan unified fixed-ODF residual shifts along a Chapter 5 branch."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_unified_residual_shift_branch,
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
    aggregate_density = 2.0
    nematic_fraction = 0.5
    unified_excluded_volume_coefficient = 0.05
    unified_maier_saupe_strength = 0.8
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
    scan = diagnose_chapter5_unified_residual_shift_branch(
        comparison=comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        unified_excluded_volume_coefficient=unified_excluded_volume_coefficient,
        unified_maier_saupe_strength=unified_maier_saupe_strength,
    )

    print("chapter5_unified_residual_shift_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(
        "unified_excluded_volume_coefficient="
        f"{unified_excluded_volume_coefficient:.12g}"
    )
    print(f"unified_maier_saupe_strength={unified_maier_saupe_strength:.12g}")
    print(f"branch_converged={continuation.converged}")
    print()
    print(
        "d_rho\tfractionation_ratio\tbaseline_pressure_residual\t"
        "baseline_linear_residual\texcluded_pressure_shift\t"
        "excluded_linear_shift\tmaier_saupe_pressure_shift\t"
        "maier_saupe_linear_shift"
    )
    for point in scan.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{point.baseline_pressure_residual:.12g}\t"
            f"{point.baseline_linear_residual:.12g}\t"
            f"{point.excluded_volume_pressure_shift:.12g}\t"
            f"{point.excluded_volume_linear_shift:.12g}\t"
            f"{point.maier_saupe_pressure_shift:.12g}\t"
            f"{point.maier_saupe_linear_shift:.12g}"
        )


if __name__ == "__main__":
    main()
