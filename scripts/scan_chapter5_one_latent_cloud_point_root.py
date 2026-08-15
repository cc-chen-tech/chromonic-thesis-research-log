"""Solve a Chapter 5 one-latent isotropic-cloud / nematic-shadow root."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_modal_branch_free_energy,
    diagnose_chapter5_effective_stacking_solvent_mechanism,
    diagnose_chapter5_molecular_osmotic_closure_branch,
    fit_chapter5_molecular_osmotic_closure_trends,
    fit_chapter5_one_latent_reservoir_coupling,
    solve_chapter5_modal_branch,
    solve_chapter5_one_latent_reservoir_cloud_point_root,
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
    branch_index = 1
    grid_points = 24
    max_degree = 8
    aggregate_density = 2.0
    nematic_fraction = 0.5
    quadratic_coefficient = 0.004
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
    entry = comparison.entries[branch_index]
    root = solve_chapter5_one_latent_reservoir_cloud_point_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_latent_coordinate=0.16,
    )

    print("chapter5_one_latent_cloud_point_root")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"d_rho={entry.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"q_N={quadratic_coefficient:.12g}")
    print(f"modal_branch_converged={modal_branch.converged}")
    print(f"converged={root.converged}")
    print(f"iterations={root.iterations}")
    print(f"latent_boundary_hit={root.latent_boundary_hit}")
    print(f"max_abs_residual={root.max_abs_residual:.12g}")
    print(f"isotropic_cloud_aggregate_density={root.isotropic_cloud_aggregate_density:.12g}")
    print(f"nematic_shadow_aggregate_density={root.nematic_shadow_aggregate_density:.12g}")
    print(f"cloud_total_molecule_density={root.cloud_total_molecule_density:.12g}")
    print(f"latent_coordinate={root.latent_coordinate:.12g}")
    print(f"effective_stacking_shift={root.effective_stacking_energy_shift:.12g}")
    print(f"k_N={root.nematic_molecular_excess_coefficient:.12g}")
    print(f"omega_N={root.nematic_osmotic_offset_free_energy_density:.12g}")
    print(f"isotropic_cloud_mean_length={root.isotropic_cloud_mean_length:.12g}")
    print(f"nematic_shadow_mean_length={root.nematic_shadow_mean_length:.12g}")
    print(f"fractionation_ratio={root.fractionation_ratio:.12g}")
    print(f"pressure_residual={root.pressure_residual:.12g}")
    print(
        "chemical_potential_constant_residual="
        f"{root.chemical_potential_constant_residual:.12g}"
    )
    print(
        "chemical_potential_linear_residual="
        f"{root.chemical_potential_linear_residual:.12g}"
    )


if __name__ == "__main__":
    main()
