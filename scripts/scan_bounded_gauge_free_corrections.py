"""Scan bounded gauge-free nonlinear aggregate corrections."""

import numpy as np

from chromonic.aggregate_corrections import bounded_gauge_free_power_law_log_factors
from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.isotropic import stack_only_distribution
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import (
    fit_projection_coefficient_vs_control,
    phase_diagnostic,
    pressure_matched_residual,
    project_length_residual,
)


def solve_projection(
    grid,
    initial_distributions,
    iso_diag,
    lengths,
    exponent: float,
    max_abs_log_factor: float,
):
    external_log_factors = bounded_gauge_free_power_law_log_factors(
        lengths,
        exponent=exponent,
        max_abs_log_factor=max_abs_log_factor,
    )
    nematic = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=len(lengths),
        concentration=2.0,
        initial_distributions=initial_distributions,
        external_log_factors=external_log_factors,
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
    return nematic, nem_diag, projection, external_log_factors


def main() -> None:
    lmax = 5
    exponents = np.array([2.0, 3.0], dtype=float)
    caps = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=float)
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

    print("bounded_gauge_free_correction_scan")
    print("baseline_concentration=2.000000 lmax=5")
    print()
    print(
        "exponent\tmax_abs_log_factor\tconverged\touter_iterations\tnem_average_length\t"
        "log_factor_min\tlog_factor_max\tconstant_coeff\tlinear_coeff\tprojection_residual"
    )

    fit_rows = []
    for exponent in exponents:
        coefficient_rows = []
        for cap in caps:
            nematic, nem_diag, projection, log_factors = solve_projection(
                grid,
                initial_distributions,
                iso_diag,
                lengths,
                exponent,
                cap,
            )
            coefficient_rows.append(projection.coefficients)
            print(
                f"{exponent:.6f}\t"
                f"{cap:.6f}\t"
                f"{nematic.converged}\t"
                f"{nematic.outer_iterations}\t"
                f"{nem_diag.average_length:.12f}\t"
                f"{log_factors.min():.12f}\t"
                f"{log_factors.max():.12f}\t"
                f"{projection.coefficients[0]:.12f}\t"
                f"{projection.coefficients[1]:.12f}\t"
                f"{projection.max_reconstruction_residual:.12e}"
            )

        fit = fit_projection_coefficient_vs_control(
            control_values=caps[:3],
            coefficient_rows=np.vstack(coefficient_rows[:3]),
            coefficient_index=1,
            control_name=f"bounded_gauge_free_exponent_{exponent:g}",
        )
        fit_rows.append(
            (
                exponent,
                fit.intercept,
                fit.slope,
                fit.estimated_zero_control,
                fit.max_fit_residual,
            )
        )

    print()
    print("small_cap_linear_fits")
    print("exponent\tintercept\tslope\testimated_zero_cap\tmax_fit_residual")
    for row in fit_rows:
        print(
            f"{row[0]:.6f}\t"
            f"{row[1]:.12f}\t"
            f"{row[2]:.12f}\t"
            f"{row[3]:.12f}\t"
            f"{row[4]:.12e}"
        )


if __name__ == "__main__":
    main()
