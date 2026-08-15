"""Scan Parsons-Lee B-matrix parameters in the Chapter 5 density/fraction residual."""

from chromonic.chapter5_residual import (
    compare_chapter5_branch_free_energy,
    scan_chapter5_parsons_lee_density_fraction_residual,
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
    nematic_fraction = 0.5
    coefficients = (0.0, 0.01, 0.05, 0.1, 0.25)
    packing_length_scales = (0.0, 0.005, 0.01, 0.02, 0.04)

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
        branch=continuation,
        azimuth_points=128,
    )
    total_density = aggregate_density * (
        (1.0 - nematic_fraction) * comparison.entries[0].isotropic.mean_length
        + nematic_fraction * comparison.entries[0].nematic.mean_length
    )
    scan = scan_chapter5_parsons_lee_density_fraction_residual(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_density,
        coefficients=coefficients,
        packing_length_scales=packing_length_scales,
        nematic_linear_shift=0.0,
    )

    print("chapter5_parsons_lee_density_fraction_residual_scan")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"aggregate_density={aggregate_density:.12g}")
    print(f"nematic_fraction={nematic_fraction:.12g}")
    print(f"total_molecule_density={total_density:.12g}")
    print()
    print(
        "coefficient\tpacking_length_scale\tphi_iso\tphi_nem\tpressure_residual\t"
        "constant_residual\tlinear_residual\tmax_abs_residual"
    )
    for point in scan.points:
        print(
            f"{point.parsons_lee_excluded_volume_coefficient:.12g}\t"
            f"{point.parsons_lee_packing_length_scale:.12g}\t"
            f"{point.parsons_lee_packing_fraction_isotropic:.12g}\t"
            f"{point.parsons_lee_packing_fraction_nematic:.12g}\t"
            f"{point.pressure_residual:.12g}\t"
            f"{point.chemical_potential_constant_residual:.12g}\t"
            f"{point.chemical_potential_linear_residual:.12g}\t"
            f"{point.max_abs_residual:.12g}"
        )
    print()
    print("best")
    print(f"coefficient={scan.best.parsons_lee_excluded_volume_coefficient:.12g}")
    print(f"packing_length_scale={scan.best.parsons_lee_packing_length_scale:.12g}")
    print(f"max_abs_residual={scan.best.max_abs_residual:.12g}")


if __name__ == "__main__":
    main()
