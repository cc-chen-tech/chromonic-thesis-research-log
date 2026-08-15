"""Scan whether unified excluded volume can match Chapter 5 target shifts."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_unified_excluded_target_match_branch,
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
    response_coefficient = 0.05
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
    scan = diagnose_chapter5_unified_excluded_target_match_branch(
        comparison=comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        response_coefficient=response_coefficient,
    )

    print("chapter5_unified_excluded_target_match_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"response_coefficient={response_coefficient:.12g}")
    print(f"branch_converged={continuation.converged}")
    print(f"all_physically_admissible={scan.physically_admissible}")
    print()
    print(
        "d_rho\tfractionation_ratio\ttarget_linear_shift\t"
        "excluded_linear_response_per_coefficient\t"
        "required_excluded_volume_coefficient\t"
        "excluded_pressure_response_per_coefficient\tphysically_admissible"
    )
    for point in scan.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{point.target_linear_shift:.12g}\t"
            f"{point.excluded_linear_response_per_coefficient:.12g}\t"
            f"{point.required_excluded_volume_coefficient:.12g}\t"
            f"{point.excluded_pressure_response_per_coefficient:.12g}\t"
            f"{point.physically_admissible}"
        )


if __name__ == "__main__":
    main()
