"""Print reduced phase diagnostics for the first I-N coexistence scaffold."""

import numpy as np

from chromonic.coupled import solve_chapter5_coupled_fixed_point
from chromonic.isotropic import stack_only_distribution
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import (
    phase_diagnostic,
    pressure_matched_residual,
    project_length_residual,
    two_phase_residual,
)


def main() -> None:
    total_molecules = 1000.0
    beta = 1.0
    stacking_energy = 1.4
    lmax = 5

    isotropic = stack_only_distribution(
        total_molecules=total_molecules,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    iso_diag = phase_diagnostic(isotropic)

    grid = axisymmetric_grid(num_points=48)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(lmax)])
    nematic = solve_chapter5_coupled_fixed_point(
        grid=grid,
        total_molecules=total_molecules,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        concentration=2.0,
        initial_distributions=initial_distributions,
        odf_damping=0.25,
        length_damping=0.5,
        outer_tolerance=1e-8,
        inner_tolerance=1e-8,
        max_outer_iterations=100,
        max_inner_iterations=400,
        azimuth_points=128,
    )
    nem_diag = phase_diagnostic(
        nematic.length_distribution,
        log_factors=nematic.log_factors,
    )
    residual = two_phase_residual(iso_diag, nem_diag)
    matched = pressure_matched_residual(iso_diag, nem_diag)
    projection = project_length_residual(
        matched.lengths,
        matched.aggregate_chemical_potential_differences,
        basis_order=2,
    )

    print("reduced_phase_diagnostics")
    print(f"beta={beta:.6f} stacking_energy={stacking_energy:.6f} lmax={lmax}")
    print()
    print("phase\tlambda_1\taverage_length\tosmotic_pressure\tstationarity_residual")
    print(
        f"isotropic\t{iso_diag.lambda_1:.12f}\t"
        f"{iso_diag.average_length:.12f}\t"
        f"{iso_diag.osmotic_pressure:.12f}\t"
        f"{iso_diag.stationarity_residual:.12e}"
    )
    print(
        f"nematic_fixed_point\t{nem_diag.lambda_1:.12f}\t"
        f"{nem_diag.average_length:.12f}\t"
        f"{nem_diag.osmotic_pressure:.12f}\t"
        f"{nem_diag.stationarity_residual:.12e}"
    )
    print()
    print("two_phase_raw_residual")
    print("max_delta_mu_l\tdelta_osmotic_pressure")
    print(
        f"{residual.max_chemical_potential_difference:.12f}\t"
        f"{residual.osmotic_pressure_difference:.12f}"
    )
    print("length\tdelta_mu_l")
    for length, delta_mu in zip(iso_diag.lengths, residual.aggregate_chemical_potential_differences):
        print(f"{length:.0f}\t{delta_mu:.12f}")
    print()
    print("pressure_matched_residual")
    print("pressure_scale_factor\tmax_delta_mu_l\tdelta_osmotic_pressure")
    print(
        f"{matched.pressure_scale_factor:.12f}\t"
        f"{matched.max_chemical_potential_difference:.12f}\t"
        f"{matched.osmotic_pressure_difference:.12f}"
    )
    print("length\tpressure_matched_delta_mu_l")
    for length, delta_mu in zip(iso_diag.lengths, matched.aggregate_chemical_potential_differences):
        print(f"{length:.0f}\t{delta_mu:.12f}")
    print()
    print("low_order_projection")
    print("basis\tcoefficient")
    for name, coefficient in zip(projection.basis_names, projection.coefficients):
        print(f"{name}\t{coefficient:.12f}")
    print(f"max_reconstruction_residual\t{projection.max_reconstruction_residual:.12e}")


if __name__ == "__main__":
    main()
