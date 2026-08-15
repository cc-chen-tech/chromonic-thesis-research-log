"""Fit a finite screening-coordinate map to the unbounded cloud branch."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_modal_branch_free_energy,
    diagnose_chapter5_effective_stacking_solvent_mechanism,
    diagnose_chapter5_molecular_osmotic_closure_branch,
    fit_chapter5_molecular_osmotic_closure_trends,
    fit_chapter5_one_latent_reservoir_coupling,
    fit_chapter5_screening_reservoir_map_from_cloud_branch,
    solve_chapter5_modal_branch,
    solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    lmax = 12
    factors = (1.2, 1.3, 1.4, 1.5)
    grid_points = 24
    max_degree = 8
    aggregate_density = 2.0
    nematic_fraction = 0.5
    quadratic_coefficient = 0.004
    physical_coordinate_min = 0.05
    physical_coordinate_max = 0.95
    initial_p2 = 0.04
    azimuth_points = 128

    grid = axisymmetric_grid(num_points=grid_points)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in factors)
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    initial_coefficients = np.zeros(max_degree // 2 + 1)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = initial_p2
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        max_degree=max_degree,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
        azimuth_points=azimuth_points,
    )
    closure = diagnose_chapter5_molecular_osmotic_closure_branch(
        comparison=comparison,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        tolerance=1e-8,
    )
    trends = fit_chapter5_molecular_osmotic_closure_trends(
        closure,
        control_name="fractionation_ratio",
    )
    mechanism = diagnose_chapter5_effective_stacking_solvent_mechanism(
        comparison=comparison,
        closure=closure,
        trends=trends,
        beta=beta,
        base_stacking_energy=stacking_energy,
        tolerance=6e-4,
    )
    coupling = fit_chapter5_one_latent_reservoir_coupling(mechanism)
    branch = solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded(
        comparison=comparison,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.1,
    )
    screening = fit_chapter5_screening_reservoir_map_from_cloud_branch(
        branch,
        physical_coordinate_min=physical_coordinate_min,
        physical_coordinate_max=physical_coordinate_max,
    )

    print("chapter5_screening_reservoir_map")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"q_N={quadratic_coefficient:.12g}")
    print(f"unbounded_branch_converged={branch.converged}")
    print(f"unbounded_branch_max_abs_residual={branch.max_abs_residual:.12g}")
    print(f"physical_coordinate_min={screening.physical_coordinate_min:.12g}")
    print(f"physical_coordinate_max={screening.physical_coordinate_max:.12g}")
    print(f"effective_latent_min={screening.effective_latent_min:.12g}")
    print(f"effective_latent_max={screening.effective_latent_max:.12g}")
    print(f"lower_latent_extension={screening.lower_latent_extension:.12g}")
    print(f"upper_latent_extension={screening.upper_latent_extension:.12g}")
    print(f"logit_intercept={screening.logit_intercept:.12g}")
    print(f"logit_susceptibility={screening.logit_susceptibility:.12g}")
    print(f"max_reconstruction_error={screening.max_reconstruction_error:.12g}")
    print()
    print(
        "d_rho\tphysical_coordinate\trequired_z\treconstructed_z\t"
        "reconstruction_error"
    )
    for point in screening.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.physical_coordinate:.12g}\t"
            f"{point.required_latent_coordinate:.12g}\t"
            f"{point.reconstructed_latent_coordinate:.12g}\t"
            f"{point.reconstruction_error:.12g}"
        )


if __name__ == "__main__":
    main()
