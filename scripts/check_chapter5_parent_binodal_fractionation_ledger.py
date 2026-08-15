"""Check length-fractionation enrichment along the affine-reservoir branch."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_parent_binodal_affine_reservoir_branch,
    diagnose_chapter5_parent_binodal_fractionation_ledger,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2


def build_ledger():
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in (1.2, 1.3, 1.4, 1.5))
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    branch = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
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
        branch=branch,
        azimuth_points=128,
    )
    scan = diagnose_chapter5_parent_binodal_affine_reservoir_branch(
        comparison=comparison,
        isotropic_aggregate_density=1.9,
        nematic_aggregate_density=2.1,
        nematic_fraction=0.37,
    )
    return diagnose_chapter5_parent_binodal_fractionation_ledger(scan)


def main() -> None:
    ledger = build_ledger()

    print("chapter5_parent_binodal_fractionation_ledger")
    print(f"min_fractionation_ratio={ledger.min_fractionation_ratio:.12g}")
    print(f"max_fractionation_ratio={ledger.max_fractionation_ratio:.12g}")
    print(
        "fractionation_monotone_increasing="
        f"{ledger.fractionation_monotone_increasing}"
    )
    print(
        "all_long_aggregate_enrichment_monotone="
        f"{ledger.all_long_aggregate_enrichment_monotone}"
    )
    print(f"max_corrected_binodal_residual={ledger.max_corrected_binodal_residual:.12g}")
    print()
    print(
        "d_rho\tmean_I\tmean_N\tfractionation_ratio\t"
        "enrichment_l1\tenrichment_lmax\tlog_enrichment_slope"
    )
    for point in ledger.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.isotropic_mean_length:.12g}\t"
            f"{point.nematic_mean_length:.12g}\t"
            f"{point.fractionation_ratio:.12g}\t"
            f"{point.enrichment_ratios[0]:.12g}\t"
            f"{point.enrichment_ratios[-1]:.12g}\t"
            f"{point.log_enrichment_slope:.12g}"
        )
    print()
    print("length\tenrichment_first_point\tenrichment_last_point")
    first = ledger.points[0]
    last = ledger.points[-1]
    for length, first_ratio, last_ratio in zip(
        first.lengths,
        first.enrichment_ratios,
        last.enrichment_ratios,
    ):
        print(f"{length:.12g}\t{first_ratio:.12g}\t{last_ratio:.12g}")


if __name__ == "__main__":
    main()
