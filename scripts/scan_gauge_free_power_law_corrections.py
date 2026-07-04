"""Scan gauge-free nonlinear aggregate length corrections."""

import numpy as np

from chromonic.aggregate_corrections import power_law_length_log_factors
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
    amplitude: float,
    exponent: float,
):
    external_log_factors = power_law_length_log_factors(
        lengths,
        amplitude=amplitude,
        exponent=exponent,
        remove_affine_gauge=True,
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
    exponents = np.array([1.5, 2.0, 3.0], dtype=float)
    amplitudes = np.array([0.0, 0.05, 0.10], dtype=float)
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

    print("gauge_free_power_law_correction_scan")
    print("baseline_concentration=2.000000 lmax=5")
    print()
    print(
        "exponent\tamplitude\tconverged\touter_iterations\tnem_average_length\t"
        "log_factor_min\tlog_factor_max\tconstant_coeff\tlinear_coeff\tprojection_residual"
    )

    fit_rows = []
    for exponent in exponents:
        coefficient_rows = []
        for amplitude in amplitudes:
            nematic, nem_diag, projection, log_factors = solve_projection(
                grid,
                initial_distributions,
                iso_diag,
                lengths,
                amplitude,
                exponent,
            )
            coefficient_rows.append(projection.coefficients)
            print(
                f"{exponent:.6f}\t"
                f"{amplitude:.6f}\t"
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
            control_values=amplitudes,
            coefficient_rows=np.vstack(coefficient_rows),
            coefficient_index=1,
            control_name=f"gauge_free_power_law_exponent_{exponent:g}",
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
    print("linear_coefficient_fits")
    print("exponent\tintercept\tslope\testimated_zero_amplitude\tmax_fit_residual")
    for row in fit_rows:
        print(
            f"{row[0]:.6f}\t"
            f"{row[1]:.12f}\t"
            f"{row[2]:.12f}\t"
            f"{row[3]:.12f}\t"
            f"{row[4]:.12e}"
        )

    positive_zero_rows = [row for row in fit_rows if np.isfinite(row[3]) and row[3] > 0.0]
    if positive_zero_rows:
        best = min(positive_zero_rows, key=lambda row: row[3])
        check_nematic, check_diag, check_projection, check_log_factors = solve_projection(
            grid,
            initial_distributions,
            iso_diag,
            lengths,
            best[3],
            best[0],
        )
        print()
        print("best_zero_estimate_evaluation")
        print(
            "exponent\tamplitude\tconverged\tnem_average_length\tlog_factor_min\t"
            "log_factor_max\tconstant_coeff\tlinear_coeff\tprojection_residual"
        )
        print(
            f"{best[0]:.6f}\t"
            f"{best[3]:.12f}\t"
            f"{check_nematic.converged}\t"
            f"{check_diag.average_length:.12f}\t"
            f"{check_log_factors.min():.12f}\t"
            f"{check_log_factors.max():.12f}\t"
            f"{check_projection.coefficients[0]:.12f}\t"
            f"{check_projection.coefficients[1]:.12e}\t"
            f"{check_projection.max_reconstruction_residual:.12e}"
        )


if __name__ == "__main__":
    main()
