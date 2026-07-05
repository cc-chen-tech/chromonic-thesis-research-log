"""Scan screened crowding penalties for the Chapter 5 low-order target."""

import numpy as np

from chromonic.chapter5_residual import (
    chapter5_in_coexistence_residual,
    compare_chapter5_branch_free_energy,
    solve_chapter5_low_order_coexistence_root,
    solve_chapter5_single_phase_branch,
)
from chromonic.crowding import scan_screened_nematic_penalty_curvature
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid, legendre_p2
from chromonic.phase import project_length_residual


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factor = 1.2
    total_molecule_density = 2.13755890267
    nematic_fraction = 0.5
    initial_p2 = 0.04
    screening_lengths = np.array([2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=float)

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
    root = solve_chapter5_low_order_coexistence_root(
        isotropic=comparison.entries[0].isotropic,
        nematic=comparison.entries[0].nematic,
        total_molecule_density=total_molecule_density,
        nematic_fraction=nematic_fraction,
    )
    uncorrected = chapter5_in_coexistence_residual(
        isotropic=root.isotropic,
        nematic=root.nematic,
        nematic_fraction=nematic_fraction,
        total_molecule_density=total_molecule_density,
        projection_order=2,
    )
    scan = scan_screened_nematic_penalty_curvature(
        lengths=root.residual.lengths,
        target_linear_shift=root.nematic_linear_shift,
        screening_lengths=screening_lengths,
    )

    print("chapter5_screened_crowding_penalty_scan")
    print(f"beta={beta}")
    print(f"stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"d_rho={d_rho:.12g}")
    print(f"target_linear_shift={root.nematic_linear_shift:.12g}")
    print()
    print(
        "screening_length\tamplitude\traw_constant\traw_linear\t"
        "curvature_residual\tcorrected_constant\tcorrected_linear\tmax_corrected_residual"
    )
    for candidate in scan.candidates:
        fit = candidate.fit
        corrected_residuals = (
            uncorrected.chemical_potential_residuals
            + fit.gauge_adjusted_chemical_potential_shifts
        )
        corrected_projection = project_length_residual(
            root.residual.lengths,
            corrected_residuals,
            basis_order=2,
        )
        print(
            f"{fit.screening_length:.12g}\t"
            f"{fit.amplitude:.12g}\t"
            f"{fit.raw_affine_projection.coefficients[0]:.12g}\t"
            f"{fit.raw_affine_projection.coefficients[1]:.12g}\t"
            f"{candidate.curvature_residual:.12g}\t"
            f"{corrected_projection.coefficients[0]:.12g}\t"
            f"{corrected_projection.coefficients[1]:.12g}\t"
            f"{max(abs(corrected_residuals)):.12g}"
        )
    print()
    print("best")
    print(f"screening_length={scan.best.fit.screening_length:.12g}")
    print(f"amplitude={scan.best.fit.amplitude:.12g}")
    print(f"curvature_residual={scan.best.curvature_residual:.12g}")


if __name__ == "__main__":
    main()
