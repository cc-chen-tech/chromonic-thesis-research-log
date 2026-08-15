"""Fit direct two-scale screened free-energy responses on the Chapter 5 branch."""

import numpy as np

from chromonic.chapter5_residual import (
    calibrate_chapter5_screened_free_energy_model,
    compare_chapter5_modal_branch_free_energy,
    diagnose_chapter5_effective_stacking_solvent_mechanism,
    diagnose_chapter5_molecular_osmotic_closure_branch,
    diagnose_chapter5_screened_free_energy_mechanism_candidate,
    diagnose_chapter5_screened_free_energy_mechanism_ledger,
    diagnose_chapter5_two_scale_screened_free_energy_response,
    fit_chapter5_molecular_osmotic_closure_trends,
    fit_chapter5_one_latent_reservoir_coupling,
    fit_chapter5_two_scale_screened_reservoir_map_from_cloud_branch,
    solve_chapter5_modal_branch,
    solve_chapter5_one_latent_reservoir_cloud_point_branch_unbounded,
    solve_chapter5_screened_free_energy_cloud_point_branch,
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
    response = diagnose_chapter5_two_scale_screened_free_energy_response(
        comparison=comparison,
        branch=branch,
        two_scale_map=two_scale,
    )
    model = calibrate_chapter5_screened_free_energy_model(response)
    ledger = diagnose_chapter5_screened_free_energy_mechanism_ledger(
        model,
        ionic_strength_min_mM=ionic_strength_min_mM,
        ionic_strength_max_mM=ionic_strength_max_mM,
        debye_prefactor_nm_sqrt_M=debye_prefactor_nm_sqrt_M,
    )
    candidate = diagnose_chapter5_screened_free_energy_mechanism_candidate(
        candidate_name="calibrated_two_channel_model",
        target_ledger=ledger,
        candidate_model=model,
        debye_prefactor_nm_sqrt_M=debye_prefactor_nm_sqrt_M,
    )
    predicted_branch = solve_chapter5_screened_free_energy_cloud_point_branch(
        comparison=comparison,
        model=model,
        two_scale_map=two_scale,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        initial_isotropic_aggregate_density=aggregate_density,
        initial_nematic_aggregate_density=aggregate_density,
    )

    print("chapter5_two_scale_screened_free_energy_response")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"lmax={lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"q_N={quadratic_coefficient:.12g}")
    print(f"unbounded_branch_converged={branch.converged}")
    print(f"unbounded_branch_max_abs_residual={branch.max_abs_residual:.12g}")
    print(f"short_decay_length_nm={response.short_decay_length_nm:.12g}")
    print(f"long_decay_length_nm={response.long_decay_length_nm:.12g}")
    print(
        "molecular_coefficients="
        + ",".join(f"{value:.12g}" for value in response.molecular_coefficients)
    )
    print(
        "osmotic_coefficients="
        + ",".join(f"{value:.12g}" for value in response.osmotic_coefficients)
    )
    print(
        "screened_free_energy_model="
        f"k_N(lambda_D)={model.molecular_baseline:.12g}"
        f"+({model.molecular_short_amplitude:.12g})*b_short"
        f"+({model.molecular_long_amplitude:.12g})*b_long; "
        f"omega_N(lambda_D)={model.osmotic_baseline:.12g}"
        f"+({model.osmotic_short_amplitude:.12g})*b_short"
        f"+({model.osmotic_long_amplitude:.12g})*b_long"
    )
    print(f"mechanism_all_channel_signs_consistent={ledger.all_channel_signs_consistent}")
    print(
        "mechanism_short_channel_assignment="
        f"{ledger.short_channel_assignment}"
    )
    print(
        "mechanism_long_channel_assignment="
        f"{ledger.long_channel_assignment}"
    )
    print(
        "low_salt_k_N="
        f"{ledger.low_salt_prediction.nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "high_salt_k_N="
        f"{ledger.high_salt_prediction.nematic_molecular_excess_coefficient:.12g}"
    )
    print(
        "low_salt_omega_N="
        f"{ledger.low_salt_prediction.nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(
        "high_salt_omega_N="
        f"{ledger.high_salt_prediction.nematic_osmotic_offset_free_energy_density:.12g}"
    )
    print(f"molecular_excess_salt_delta={ledger.molecular_excess_salt_delta:.12g}")
    print(f"osmotic_offset_salt_delta={ledger.osmotic_offset_salt_delta:.12g}")
    print(f"candidate_name={candidate.candidate_name}")
    print(f"candidate_passes_sign_ledger={candidate.passes_sign_ledger}")
    print(f"candidate_passes_salt_trend_ledger={candidate.passes_salt_trend_ledger}")
    print(
        "candidate_max_relative_amplitude_error="
        f"{candidate.max_relative_amplitude_error:.12g}"
    )
    print(f"max_molecular_excess_error={response.max_molecular_excess_error:.12g}")
    print(f"max_osmotic_offset_error={response.max_osmotic_offset_error:.12g}")
    print(f"max_abs_residual={response.max_abs_residual:.12g}")
    print(
        "max_predicted_root_residual_increase="
        f"{response.max_predicted_root_residual_increase:.12g}"
    )
    print(f"predicted_branch_converged={predicted_branch.converged}")
    print(f"predicted_branch_max_abs_residual={predicted_branch.max_abs_residual:.12g}")
    print()
    print(
        "d_rho\tI_mM\tlambda_D_nm\tshort_basis\tlong_basis\t"
        "target_k_N\tpredicted_k_N\tk_error\t"
        "target_omega_N\tpredicted_omega_N\tomega_error\tresidual\t"
        "root_residual\trho_I_error\trho_N_error"
    )
    for point, predicted_point, reference_point in zip(
        response.points,
        predicted_branch.points,
        branch.points,
    ):
        rho_i_error = (
            predicted_point.root.isotropic_cloud_aggregate_density
            - reference_point.root.isotropic_cloud_aggregate_density
        )
        rho_n_error = (
            predicted_point.root.nematic_shadow_aggregate_density
            - reference_point.root.nematic_shadow_aggregate_density
        )
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.ionic_strength_mM:.12g}\t"
            f"{point.debye_length_nm:.12g}\t"
            f"{point.short_screened_basis:.12g}\t"
            f"{point.long_screened_basis:.12g}\t"
            f"{point.target_nematic_molecular_excess_coefficient:.12g}\t"
            f"{point.predicted_nematic_molecular_excess_coefficient:.12g}\t"
            f"{point.molecular_excess_error:.12g}\t"
            f"{point.target_nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{point.predicted_nematic_osmotic_offset_free_energy_density:.12g}\t"
            f"{point.osmotic_offset_error:.12g}\t"
            f"{point.residual.max_abs_residual:.12g}\t"
            f"{predicted_point.root.residual.max_abs_residual:.12g}\t"
            f"{rho_i_error:.12g}\t"
            f"{rho_n_error:.12g}"
        )


if __name__ == "__main__":
    main()
