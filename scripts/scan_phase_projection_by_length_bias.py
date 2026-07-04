"""Scan phase-residual projections over an explicit linear length bias."""

import numpy as np

from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.isotropic import stack_only_distribution
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import (
    fit_projection_coefficient_vs_control,
    length_biased_phase_diagnostic,
    phase_diagnostic,
    pressure_matched_residual,
    project_length_residual,
)


def main() -> None:
    total_molecules = 1000.0
    beta = 1.0
    stacking_energy = 1.4
    concentration = 2.0
    lmax = 5
    length_biases = np.array([0.0, 1.0, 2.0], dtype=float)

    isotropic = stack_only_distribution(
        total_molecules=total_molecules,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    iso_diag = phase_diagnostic(isotropic)

    grid = axisymmetric_grid(num_points=32)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(lmax)])
    nematic = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=total_molecules,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        concentration=concentration,
        initial_distributions=initial_distributions,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-8,
        inner_tolerance=1e-8,
        max_outer_iterations=100,
        max_inner_iterations=350,
        azimuth_points=96,
    )

    rows = []
    coefficient_rows = []
    for length_bias in length_biases:
        biased_nematic_diag = length_biased_phase_diagnostic(
            nematic.length_distribution,
            log_factors=nematic.log_factors,
            length_bias=float(length_bias),
        )
        matched = pressure_matched_residual(iso_diag, biased_nematic_diag)
        projection = project_length_residual(
            matched.lengths,
            matched.aggregate_chemical_potential_differences,
            basis_order=2,
        )
        rows.append(
            (
                length_bias,
                matched.pressure_scale_factor,
                projection.coefficients[0],
                projection.coefficients[1],
                projection.max_reconstruction_residual,
            )
        )
        coefficient_rows.append(projection.coefficients)

    coefficient_rows = np.vstack(coefficient_rows)
    fit = fit_projection_coefficient_vs_control(
        control_values=length_biases,
        coefficient_rows=coefficient_rows,
        coefficient_index=1,
        control_name="length_bias",
    )

    print("length_bias_projection_scan")
    print(f"beta={beta:.6f} stacking_energy={stacking_energy:.6f} concentration={concentration:.6f} lmax={lmax}")
    print(f"nematic_converged={nematic.converged} outer_iterations={nematic.outer_iterations}")
    print()
    print("length_bias\tpressure_scale\tconstant_coeff\tlinear_coeff\tprojection_residual")
    for row in rows:
        print(
            f"{row[0]:.6f}\t{row[1]:.12f}\t{row[2]:.12f}\t"
            f"{row[3]:.12f}\t{row[4]:.12e}"
        )
    print()
    print("linear_coefficient_fit")
    print("intercept\tslope\testimated_zero_length_bias\tmax_fit_residual")
    print(
        f"{fit.intercept:.12f}\t"
        f"{fit.slope:.12f}\t"
        f"{fit.estimated_zero_control:.12f}\t"
        f"{fit.max_fit_residual:.12e}"
    )


if __name__ == "__main__":
    main()
