"""Run the Chapter 5 branch with a Parsons-Lee excluded-volume scale."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    diagnose_chapter5_parsons_lee_length_penalty_coexistence,
    solve_chapter5_single_phase_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2


def _branch_entry(grid, beta, stacking_energy, lmax, d_rho, excluded_volume_scale):
    effective_d_rho = d_rho * excluded_volume_scale
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=effective_d_rho,
        lmax=lmax,
    )
    continuation = solve_chapter5_single_phase_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=(d_rho,),
        lmax=lmax,
        initial_field=first_branch.isotropic_field + 0.04 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        max_root_iterations=16,
        tolerance=5e-9,
        azimuth_points=128,
        excluded_volume_scale=excluded_volume_scale,
    )
    comparison = compare_chapter5_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=continuation,
        azimuth_points=128,
        excluded_volume_scale=excluded_volume_scale,
    )
    return continuation, comparison.entries[0]


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factor = 1.2
    total_molecule_density = 2.13755890267
    nematic_fraction = 0.5

    grid = axisymmetric_grid(num_points=24)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho = factor * critical.d_rho
    baseline_branch, baseline_entry = _branch_entry(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        d_rho=d_rho,
        excluded_volume_scale=1.0,
    )
    matched = diagnose_chapter5_parsons_lee_length_penalty_coexistence(
        isotropic=baseline_entry.isotropic,
        nematic=baseline_entry.nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    scaled_branch, scaled_entry = _branch_entry(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        d_rho=d_rho,
        excluded_volume_scale=matched.correction.parsons_lee_scale,
    )

    print("chapter5_parsons_lee_scaled_branch")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"packing_fraction={matched.correction.packing_fraction:.12g}")
    print(f"excluded_volume_scale={matched.correction.parsons_lee_scale:.12g}")
    print(f"effective_d_rho={d_rho * matched.correction.parsons_lee_scale:.12g}")
    print(f"target_linear_shift={matched.target_linear_shift:.12g}")
    print(f"baseline_converged={baseline_branch.converged}")
    print(f"scaled_converged={scaled_branch.converged}")
    print()
    print("case\tiso_mean_l\tnem_mean_l\tnem_p2\tdelta_F\tnem_excluded_term")
    print(
        "baseline\t"
        f"{baseline_entry.isotropic.mean_length:.12g}\t"
        f"{baseline_entry.nematic.mean_length:.12g}\t"
        f"{baseline_entry.nematic.p2_amplitude:.12g}\t"
        f"{baseline_entry.free_energy_difference:.12g}\t"
        f"{baseline_entry.nematic.excluded_volume_term:.12g}"
    )
    print(
        "scaled\t"
        f"{scaled_entry.isotropic.mean_length:.12g}\t"
        f"{scaled_entry.nematic.mean_length:.12g}\t"
        f"{scaled_entry.nematic.p2_amplitude:.12g}\t"
        f"{scaled_entry.free_energy_difference:.12g}\t"
        f"{scaled_entry.nematic.excluded_volume_term:.12g}"
    )
    print()
    print("difference")
    print(f"iso_mean_l={scaled_entry.isotropic.mean_length - baseline_entry.isotropic.mean_length:.12g}")
    print(f"nem_mean_l={scaled_entry.nematic.mean_length - baseline_entry.nematic.mean_length:.12g}")
    print(f"nem_p2={scaled_entry.nematic.p2_amplitude - baseline_entry.nematic.p2_amplitude:.12g}")
    print(f"delta_F={scaled_entry.free_energy_difference - baseline_entry.free_energy_difference:.12g}")
    print(
        "nem_excluded_term="
        f"{scaled_entry.nematic.excluded_volume_term - baseline_entry.nematic.excluded_volume_term:.12g}"
    )


if __name__ == "__main__":
    main()
