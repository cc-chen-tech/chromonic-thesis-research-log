"""Evaluate the zero estimate from the quadratic external log-factor scan."""

import numpy as np

from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.isotropic import stack_only_distribution
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import (
    fit_projection_coefficient_vs_control,
    phase_diagnostic,
    pressure_matched_residual,
    project_length_residual,
)


def projection_for_strength(
    grid,
    initial_distributions,
    iso_diag,
    lengths,
    strength: float,
):
    nematic = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=len(lengths),
        concentration=2.0,
        initial_distributions=initial_distributions,
        external_log_factors=strength * lengths * lengths,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-8,
        inner_tolerance=1e-8,
        max_outer_iterations=100,
        max_inner_iterations=350,
        azimuth_points=96,
    )
    nem_diag = phase_diagnostic(
        nematic.length_distribution,
        log_factors=nematic.total_log_factors,
    )
    matched = pressure_matched_residual(iso_diag, nem_diag)
    projection = project_length_residual(
        matched.lengths,
        matched.aggregate_chemical_potential_differences,
        basis_order=2,
    )
    return nematic, nem_diag, projection


def main() -> None:
    lmax = 5
    scan_strengths = np.array([0.0, 0.025, 0.05], dtype=float)
    lengths = np.arange(1, lmax + 1, dtype=float)
    isotropic = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=lmax,
    )
    iso_diag = phase_diagnostic(isotropic)
    grid = axisymmetric_grid(num_points=32)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(lmax)])

    coefficient_rows = []
    scan_rows = []
    for strength in scan_strengths:
        nematic, nem_diag, projection = projection_for_strength(
            grid,
            initial_distributions,
            iso_diag,
            lengths,
            strength,
        )
        coefficient_rows.append(projection.coefficients)
        scan_rows.append(
            (
                strength,
                nematic.converged,
                nem_diag.average_length,
                projection.coefficients[1],
            )
        )

    fit = fit_projection_coefficient_vs_control(
        control_values=scan_strengths,
        coefficient_rows=np.vstack(coefficient_rows),
        coefficient_index=1,
        control_name="quadratic_log_factor",
    )
    estimated_strength = fit.estimated_zero_control
    check_nematic, check_diag, check_projection = projection_for_strength(
        grid,
        initial_distributions,
        iso_diag,
        lengths,
        estimated_strength,
    )

    print("quadratic_log_factor_zero_estimate_check")
    print("scan_strength\tconverged\tnem_average_length\tlinear_coeff")
    for row in scan_rows:
        print(f"{row[0]:.12f}\t{row[1]}\t{row[2]:.12f}\t{row[3]:.12f}")
    print()
    print("fit")
    print("intercept\tslope\testimated_zero_strength\tmax_fit_residual")
    print(
        f"{fit.intercept:.12f}\t"
        f"{fit.slope:.12f}\t"
        f"{fit.estimated_zero_control:.12f}\t"
        f"{fit.max_fit_residual:.12e}"
    )
    print()
    print("zero_estimate_evaluation")
    print("strength\tconverged\tnem_average_length\tconstant_coeff\tlinear_coeff\tprojection_residual")
    print(
        f"{estimated_strength:.12f}\t"
        f"{check_nematic.converged}\t"
        f"{check_diag.average_length:.12f}\t"
        f"{check_projection.coefficients[0]:.12f}\t"
        f"{check_projection.coefficients[1]:.12e}\t"
        f"{check_projection.max_reconstruction_residual:.12e}"
    )


if __name__ == "__main__":
    main()
