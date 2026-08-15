"""Run a Chapter 5 density/fraction root with one latent reservoir coordinate."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_modal_branch_free_energy,
    diagnose_chapter5_effective_stacking_solvent_mechanism,
    diagnose_chapter5_molecular_osmotic_closure_branch,
    fit_chapter5_molecular_osmotic_closure_trends,
    fit_chapter5_one_latent_reservoir_coupling,
    solve_chapter5_modal_branch,
    solve_chapter5_molecular_quadratic_density_fraction_root,
    solve_chapter5_one_latent_reservoir_density_fraction_root,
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
    total_density = aggregate_density * (
        (1.0 - nematic_fraction) * entry.isotropic.mean_length
        + nematic_fraction * entry.nematic.mean_length
    )
    latent_root = solve_chapter5_one_latent_reservoir_density_fraction_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        total_molecule_density=total_density,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        beta=beta,
        coupling=coupling,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_nematic_fraction=nematic_fraction,
        initial_latent_coordinate=0.15,
        max_iterations=96,
    )
    qn_root = solve_chapter5_molecular_quadratic_density_fraction_root(
        isotropic=entry.isotropic,
        nematic=entry.nematic,
        total_molecule_density=total_density,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
        initial_nematic_fraction=nematic_fraction,
    )

    print("chapter5_one_latent_reservoir_root")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"d_rho={entry.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"total_molecule_density={total_density:.12g}")
    print(f"q_N={quadratic_coefficient:.12g}")
    print(f"modal_branch_converged={modal_branch.converged}")
    print()
    print("quantity\tone_latent\tqN_only")
    for name in (
        "converged",
        "boundary_hit",
        "isotropic_aggregate_density",
        "nematic_aggregate_density",
        "nematic_fraction",
        "nematic_molecular_excess_coefficient",
    ):
        latent_value = getattr(latent_root, name)
        qn_value = getattr(qn_root, name)
        print(f"{name}\t{latent_value}\t{qn_value}")
    print(f"latent_coordinate\t{latent_root.latent_coordinate:.12g}\tNA")
    print(f"latent_boundary_hit\t{latent_root.latent_boundary_hit}\tNA")
    print(
        "nematic_osmotic_offset_free_energy_density\t"
        f"{latent_root.nematic_osmotic_offset_free_energy_density:.12g}\tNA"
    )
    print(
        "max_abs_residual\t"
        f"{latent_root.residual.max_abs_residual:.12g}\t"
        f"{qn_root.residual.max_abs_residual:.12g}"
    )
    print(
        "pressure_residual\t"
        f"{latent_root.residual.pressure_residual:.12g}\t"
        f"{qn_root.residual.pressure_residual:.12g}"
    )
    print(
        "linear_residual\t"
        f"{latent_root.residual.chemical_potential_linear_residual:.12g}\t"
        f"{qn_root.residual.chemical_potential_linear_residual:.12g}"
    )


if __name__ == "__main__":
    main()
