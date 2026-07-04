"""Scan a Parsons-Lee finite-density proxy inside the coupled fixed point."""

import numpy as np

from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.finite_density import (
    packing_fraction_for_parsons_lee_excess_scale,
    parsons_lee_quadratic_log_factors,
    parsons_lee_scale,
)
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
    packing_fraction: float,
    strength: float,
):
    external_log_factors = parsons_lee_quadratic_log_factors(
        lengths,
        packing_fraction=packing_fraction,
        strength=strength,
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
    return nematic, nem_diag, projection


def main() -> None:
    lmax = 5
    strength = 1.0
    target_excess_scales = np.array([0.0, 0.025, 0.05], dtype=float)
    packing_fractions = np.array(
        [
            packing_fraction_for_parsons_lee_excess_scale(excess_scale)
            for excess_scale in target_excess_scales
        ],
        dtype=float,
    )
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
    rows = []
    for packing_fraction, excess_scale in zip(packing_fractions, target_excess_scales):
        nematic, nem_diag, projection = solve_projection(
            grid,
            initial_distributions,
            iso_diag,
            lengths,
            packing_fraction,
            strength,
        )
        coefficient_rows.append(projection.coefficients)
        rows.append(
            (
                packing_fraction,
                excess_scale,
                parsons_lee_scale(packing_fraction),
                nematic.converged,
                nematic.outer_iterations,
                nem_diag.average_length,
                projection.coefficients[0],
                projection.coefficients[1],
                projection.max_reconstruction_residual,
            )
        )

    fit = fit_projection_coefficient_vs_control(
        control_values=target_excess_scales,
        coefficient_rows=np.vstack(coefficient_rows),
        coefficient_index=1,
        control_name="parsons_lee_excess_scale",
    )
    estimated_packing_fraction = packing_fraction_for_parsons_lee_excess_scale(
        fit.estimated_zero_control,
    )
    check_nematic, check_diag, check_projection = solve_projection(
        grid,
        initial_distributions,
        iso_diag,
        lengths,
        estimated_packing_fraction,
        strength,
    )

    print("parsons_lee_finite_density_log_factor_scan")
    print(f"strength={strength:.6f} lmax={lmax}")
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
    print("intercept\tslope\testimated_zero_excess_scale\testimated_zero_packing_fraction\tmax_fit_residual")
    print(
        f"{fit.intercept:.12f}\t"
        f"{fit.slope:.12f}\t"
        f"{fit.estimated_zero_control:.12f}\t"
        f"{estimated_packing_fraction:.12f}\t"
        f"{fit.max_fit_residual:.12e}"
    )
    print()
    print("zero_estimate_evaluation")
    print("packing_fraction\texcess_scale\tconverged\tnem_average_length\tconstant_coeff\tlinear_coeff\tprojection_residual")
    print(
        f"{estimated_packing_fraction:.12f}\t"
        f"{parsons_lee_scale(estimated_packing_fraction) - 1.0:.12f}\t"
        f"{check_nematic.converged}\t"
        f"{check_diag.average_length:.12f}\t"
        f"{check_projection.coefficients[0]:.12f}\t"
        f"{check_projection.coefficients[1]:.12e}\t"
        f"{check_projection.max_reconstruction_residual:.12e}"
    )


if __name__ == "__main__":
    main()
