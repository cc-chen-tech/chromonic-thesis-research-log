"""Scan combined Parsons-Lee scaling and bounded aggregate curvature."""

import numpy as np

from chromonic.aggregate_corrections import bounded_gauge_free_power_law_log_factors
from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.finite_density import parsons_lee_scale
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
    packing_fraction: float,
    max_abs_log_factor: float,
    exponent: float = 3.0,
):
    excluded_volume_scale = parsons_lee_scale(packing_fraction)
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
        excluded_volume_scale=excluded_volume_scale,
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
    return nematic, nem_diag, projection, excluded_volume_scale, external_log_factors


def main() -> None:
    lmax = 5
    exponent = 3.0
    packing_fractions = np.array([0.0, 0.1, 0.2], dtype=float)
    caps = np.array([0.0, 1.0, 2.0], dtype=float)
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

    print("combined_parsons_lee_bounded_correction_scan")
    print("baseline_concentration=2.000000 lmax=5 exponent=3.000000")
    print()
    print(
        "packing_fraction\tpl_scale\tmax_abs_log_factor\tconverged\touter_iterations\t"
        "nem_average_length\tlog_factor_min\tlog_factor_max\tconstant_coeff\t"
        "linear_coeff\tprojection_residual"
    )

    best_row = None
    for packing_fraction in packing_fractions:
        for cap in caps:
            nematic, nem_diag, projection, scale, log_factors = solve_projection(
                grid,
                initial_distributions,
                iso_diag,
                lengths,
                packing_fraction,
                cap,
                exponent=exponent,
            )
            row = (
                packing_fraction,
                scale,
                cap,
                nematic.converged,
                nematic.outer_iterations,
                nem_diag.average_length,
                log_factors.min(),
                log_factors.max(),
                projection.coefficients[0],
                projection.coefficients[1],
                projection.max_reconstruction_residual,
            )
            if best_row is None or row[9] < best_row[9]:
                best_row = row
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
                f"{row[10]:.12e}"
            )

    print()
    print("best_linear_coefficient_row")
    print(
        "packing_fraction\tpl_scale\tmax_abs_log_factor\tconverged\t"
        "nem_average_length\tconstant_coeff\tlinear_coeff\tprojection_residual"
    )
    print(
        f"{best_row[0]:.12f}\t"
        f"{best_row[1]:.12f}\t"
        f"{best_row[2]:.12f}\t"
        f"{best_row[3]}\t"
        f"{best_row[5]:.12f}\t"
        f"{best_row[8]:.12f}\t"
        f"{best_row[9]:.12f}\t"
        f"{best_row[10]:.12e}"
    )


if __name__ == "__main__":
    main()
