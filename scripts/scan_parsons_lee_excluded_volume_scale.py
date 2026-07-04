"""Scan true Parsons-Lee excluded-volume scaling in the coupled fixed point."""

import numpy as np

from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.finite_density import parsons_lee_scale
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
    packing_fraction: float,
):
    scale = parsons_lee_scale(packing_fraction)
    nematic = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=5,
        concentration=2.0,
        excluded_volume_scale=scale,
        initial_distributions=initial_distributions,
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
    packing_fractions = np.array([0.0, 0.1, 0.2], dtype=float)
    isotropic = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=5,
    )
    iso_diag = phase_diagnostic(isotropic)
    grid = axisymmetric_grid(num_points=32)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(5)])

    rows = []
    coefficient_rows = []
    excess_scales = []
    for packing_fraction in packing_fractions:
        scale = parsons_lee_scale(packing_fraction)
        excess_scale = scale - 1.0
        nematic, nem_diag, projection = solve_projection(
            grid,
            initial_distributions,
            iso_diag,
            packing_fraction,
        )
        excess_scales.append(excess_scale)
        coefficient_rows.append(projection.coefficients)
        rows.append(
            (
                packing_fraction,
                excess_scale,
                scale,
                nematic.converged,
                nematic.outer_iterations,
                nem_diag.average_length,
                projection.coefficients[0],
                projection.coefficients[1],
                projection.max_reconstruction_residual,
            )
        )

    fit = fit_projection_coefficient_vs_control(
        control_values=np.asarray(excess_scales, dtype=float),
        coefficient_rows=np.vstack(coefficient_rows),
        coefficient_index=1,
        control_name="parsons_lee_excluded_volume_excess_scale",
    )

    print("parsons_lee_excluded_volume_scale_scan")
    print("baseline_concentration=2.000000 lmax=5")
    print()
    print(
        "packing_fraction\texcess_scale\tparsons_lee_scale\tconverged\t"
        "outer_iterations\tnem_average_length\tconstant_coeff\tlinear_coeff\tprojection_residual"
    )
    for row in rows:
        print(
            f"{row[0]:.12f}\t{row[1]:.12f}\t{row[2]:.12f}\t{row[3]}\t"
            f"{row[4]}\t{row[5]:.12f}\t{row[6]:.12f}\t{row[7]:.12f}\t{row[8]:.12e}"
        )
    print()
    print("linear_coefficient_fit")
    print("intercept\tslope\testimated_zero_excess_scale\tmax_fit_residual")
    print(
        f"{fit.intercept:.12f}\t"
        f"{fit.slope:.12f}\t"
        f"{fit.estimated_zero_control:.12f}\t"
        f"{fit.max_fit_residual:.12e}"
    )


if __name__ == "__main__":
    main()
