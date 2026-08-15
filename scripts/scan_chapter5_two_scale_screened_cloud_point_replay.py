"""Replay cloud-point residuals with the two-scale screened reservoir map."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_modal_branch_free_energy,
    diagnose_chapter5_effective_stacking_solvent_mechanism,
    diagnose_chapter5_molecular_osmotic_closure_branch,
    diagnose_chapter5_two_scale_screened_cloud_point_replay,
    fit_chapter5_molecular_osmotic_closure_trends,
    fit_chapter5_one_latent_reservoir_coupling,
    fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch,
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
    ionic_strength_min_mM = 1.0
    ionic_strength_max_mM = 100.0
    debye_prefactor_nm_sqrt_M = 0.304
    decay_length_min_nm = 0.5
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
    two_scale = fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch(
        branch,
        ionic_strength_min_mM=ionic_strength_min_mM,
        ionic_strength_max_mM=ionic_strength_max_mM,
        debye_prefactor_nm_sqrt_M=debye_prefactor_nm_sqrt_M,
        decay_length_min_nm=decay_length_min_nm,
    )
    replay = diagnose_chapter5_two_scale_screened_cloud_point_replay(
        comparison=comparison,
        branch=branch,
        two_scale_map=two_scale,
    )

    print("chapter5_two_scale_screened_cloud_point_replay")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"q_N={quadratic_coefficient:.12g}")
    print(f"unbounded_branch_converged={branch.converged}")
    print(f"unbounded_branch_max_abs_residual={branch.max_abs_residual:.12g}")
    print(f"short_decay_length_nm={two_scale.short_decay_length_nm:.12g}")
    print(f"long_decay_length_nm={two_scale.long_decay_length_nm:.12g}")
    print(f"two_scale_max_z_error={two_scale.max_reconstruction_error:.12g}")
    print(f"replay_max_latent_coordinate_error={replay.max_latent_coordinate_error:.12g}")
    print(f"replay_max_abs_residual={replay.max_abs_residual:.12g}")
    print(
        "replay_max_predicted_root_residual_increase="
        f"{replay.max_predicted_root_residual_increase:.12g}"
    )
    print()
    print(
        "d_rho\ttarget_z\tpredicted_z\tz_error\tresidual\t"
        "residual_increase\tpredicted_k_N\tpredicted_omega_N"
    )
    for point in replay.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.target_latent_coordinate:.12g}\t"
            f"{point.predicted_latent_coordinate:.12g}\t"
            f"{point.latent_coordinate_error:.12g}\t"
            f"{point.residual.max_abs_residual:.12g}\t"
            f"{point.predicted_root_residual_increase:.12g}\t"
            f"{point.predicted_nematic_molecular_excess_coefficient:.12g}\t"
            f"{point.predicted_nematic_osmotic_offset_free_energy_density:.12g}"
        )


if __name__ == "__main__":
    main()
