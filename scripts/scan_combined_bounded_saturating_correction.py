"""Scan combined bounded curvature and saturating aggregate corrections."""

import numpy as np

from chromonic.aggregate_corrections import (
    bounded_gauge_free_power_law_log_factors,
    bounded_gauge_free_saturating_log_factors,
)
from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.isotropic import stack_only_distribution
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import (
    phase_diagnostic,
    pressure_matched_residual,
    project_length_residual,
)


def solve_projection(
    grid,
    initial_distributions,
    iso_diag,
    lengths,
    power_cap: float,
    screening_length: float,
    saturating_signed_cap: float,
):
    power_log_factors = bounded_gauge_free_power_law_log_factors(
        lengths,
        exponent=3.0,
        max_abs_log_factor=power_cap,
    )
    saturating_log_factors = np.sign(saturating_signed_cap) * bounded_gauge_free_saturating_log_factors(
        lengths,
        screening_length=screening_length,
        max_abs_log_factor=abs(saturating_signed_cap),
    )
    external_log_factors = power_log_factors + saturating_log_factors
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
    power_caps = np.array([0.0, 1.0, 2.0], dtype=float)
    screening_lengths = np.array([2.0, 4.0, 8.0], dtype=float)
    saturating_signed_caps = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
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

    print("combined_bounded_saturating_correction_scan")
    print("baseline_concentration=2.000000 lmax=5 power_exponent=3.000000")
    print()
    print(
        "power_cap\tscreening_length\tsaturating_signed_cap\tconverged\touter_iterations\t"
        "nem_average_length\tlog_factor_min\tlog_factor_max\tmax_abs_log_factor\t"
        "constant_coeff\tlinear_coeff\tprojection_residual"
    )

    best_row = None
    best_length_preserving_row = None
    for power_cap in power_caps:
        for screening_length in screening_lengths:
            for saturating_signed_cap in saturating_signed_caps:
                nematic, nem_diag, projection, log_factors = solve_projection(
                    grid,
                    initial_distributions,
                    iso_diag,
                    lengths,
                    power_cap,
                    screening_length,
                    saturating_signed_cap,
                )
                row = (
                    power_cap,
                    screening_length,
                    saturating_signed_cap,
                    nematic.converged,
                    nematic.outer_iterations,
                    nem_diag.average_length,
                    log_factors.min(),
                    log_factors.max(),
                    np.max(np.abs(log_factors)),
                    projection.coefficients[0],
                    projection.coefficients[1],
                    projection.max_reconstruction_residual,
                )
                if best_row is None or row[10] < best_row[10]:
                    best_row = row
                if row[5] >= 3.0 and (best_length_preserving_row is None or row[10] < best_length_preserving_row[10]):
                    best_length_preserving_row = row
                print(
                    f"{row[0]:.12f}\t"
                    f"{row[1]:.12f}\t"
                    f"{row[2]:.12f}\t"
                    f"{row[3]}\t"
                    f"{row[4]}\t"
                    f"{row[5]:.12f}\t"
                    f"{row[6]:.12f}\t"
                    f"{row[7]:.12f}\t"
                    f"{row[8]:.12f}\t"
                    f"{row[9]:.12f}\t"
                    f"{row[10]:.12f}\t"
                    f"{row[11]:.12e}"
                )

    print()
    print("best_linear_coefficient_row")
    print(
        "power_cap\tscreening_length\tsaturating_signed_cap\tconverged\t"
        "nem_average_length\tmax_abs_log_factor\tconstant_coeff\tlinear_coeff\tprojection_residual"
    )
    print(
        f"{best_row[0]:.12f}\t"
        f"{best_row[1]:.12f}\t"
        f"{best_row[2]:.12f}\t"
        f"{best_row[3]}\t"
        f"{best_row[5]:.12f}\t"
        f"{best_row[8]:.12f}\t"
        f"{best_row[9]:.12f}\t"
        f"{best_row[10]:.12f}\t"
        f"{best_row[11]:.12e}"
    )

    print()
    print("best_length_preserving_row")
    print("minimum_nem_average_length=3.000000000000")
    print(
        "power_cap\tscreening_length\tsaturating_signed_cap\tconverged\t"
        "nem_average_length\tmax_abs_log_factor\tconstant_coeff\tlinear_coeff\tprojection_residual"
    )
    print(
        f"{best_length_preserving_row[0]:.12f}\t"
        f"{best_length_preserving_row[1]:.12f}\t"
        f"{best_length_preserving_row[2]:.12f}\t"
        f"{best_length_preserving_row[3]}\t"
        f"{best_length_preserving_row[5]:.12f}\t"
        f"{best_length_preserving_row[8]:.12f}\t"
        f"{best_length_preserving_row[9]:.12f}\t"
        f"{best_length_preserving_row[10]:.12f}\t"
        f"{best_length_preserving_row[11]:.12e}"
    )


if __name__ == "__main__":
    main()
