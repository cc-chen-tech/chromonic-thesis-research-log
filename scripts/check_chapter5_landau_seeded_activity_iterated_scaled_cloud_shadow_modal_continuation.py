"""Run iterated scaled cloud-shadow/modal correctors along activity midpoints."""

import numpy as np

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector,
    diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit,
    diagnose_chapter5_landau_seeded_activity_binodal_residual_vector,
    diagnose_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
    diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
    diagnose_chapter5_landau_seeded_activity_stacking_response,
    diagnose_chapter5_landau_seeded_baseline_stacking_shift,
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
    diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    diagnose_chapter5_single_phase_free_energy,
)
from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        total_molecule_density=2.0,
        nematic_fraction=0.37,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    activity = diagnose_chapter5_landau_seeded_kN_activity_map(
        branch,
        activity_min=1.0,
        activity_max=100.0,
        activity_name="salt_mM",
    )
    equivalent = diagnose_chapter5_landau_seeded_kN_counterion_equivalent(
        activity,
        charged_sites_per_monomer=1.0,
        isotropic_bound_fraction=0.5,
    )
    replay = diagnose_chapter5_landau_seeded_two_channel_kN_replay(equivalent)
    ledger = diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger(replay)
    baseline = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=1.0,
        base_stacking_energy=1.4,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)
    phase = diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(response)
    seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(phase)
    log_seed = diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(seed)
    tangent = diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent(
        log_seed
    )
    continuation = (
        diagnose_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation(
            tangent,
            grid=grid,
            beta=1.0,
            stacking_energy=1.4,
            lmax=12,
            degrees=(0, 2, 4, 6),
            interval_indices=(1, 2),
            azimuth_points=192,
            finite_difference_step=1e-6,
            max_iterations=4,
        )
    )
    first_point = continuation.points[0]
    midpoint_parent = 0.5 * (
        first_point.cloud_aggregate_densities
        / np.sum(first_point.cloud_aggregate_densities)
        + first_point.shadow_aggregate_densities
        / np.sum(first_point.shadow_aggregate_densities)
    )
    binodal_residual = diagnose_chapter5_landau_seeded_activity_binodal_residual_vector(
        first_point,
        parent_number_fractions=midpoint_parent,
    )
    first_update = first_point.iteration.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=first_update.base_d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=first_update.base_d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    augmented_residual = (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_residual_vector(
            first_update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=1.0,
            lmax=12,
            degrees=(0, 2, 4, 6),
            state_vector=first_point.iteration.final_state_vector,
            phase_fraction_logit=0.0,
            parent_number_fractions=midpoint_parent,
            azimuth_points=192,
        )
    )
    augmented_step = (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step(
            first_update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=1.0,
            lmax=12,
            degrees=(0, 2, 4, 6),
            initial_state_vector=first_point.iteration.final_state_vector,
            initial_phase_fraction_logit=0.0,
            parent_number_fractions=midpoint_parent,
            azimuth_points=192,
            finite_difference_step=1e-6,
        )
    )
    augmented_corrector = (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector(
            first_update,
            isotropic_diagnostic=isotropic_diagnostic,
            grid=grid,
            beta=1.0,
            lmax=12,
            degrees=(0, 2, 4, 6),
            initial_state_vector=first_point.iteration.final_state_vector,
            initial_phase_fraction_logit=0.0,
            parent_number_fractions=midpoint_parent,
            azimuth_points=192,
            finite_difference_step=1e-6,
            max_iterations=4,
            tolerance=1e-7,
        )
    )
    augmented_branch = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
        continuation,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        parent_phase_fraction=0.5,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=4,
        tolerance=1e-6,
    )
    parent_phase_scan = (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan(
            first_point,
            grid=grid,
            beta=1.0,
            stacking_energy=1.4,
            lmax=12,
            degrees=(0, 2, 4, 6),
            parent_phase_fractions=(0.25, 0.5, 0.75),
            azimuth_points=192,
            finite_difference_step=1e-6,
            max_iterations=4,
            tolerance=1e-6,
        )
    )
    augmented_phase_table = (
        diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
            augmented_branch
        )
    )
    first_phase_row = augmented_phase_table.rows[0]
    on_tie_parent = 0.5 * (
        first_phase_row.isotropic_number_fractions
        + first_phase_row.nematic_number_fractions
    )
    perturbed_parent = on_tie_parent.copy()
    perturbed_parent[2] += 1e-3
    perturbed_parent = perturbed_parent / np.sum(perturbed_parent)
    on_tie_fit = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit(
        first_phase_row,
        parent_number_fractions=on_tie_parent,
    )
    perturbed_fit = (
        diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_fit(
            first_phase_row,
            parent_number_fractions=perturbed_parent,
        )
    )

    print("chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation")
    print(f"continuation_kind={continuation.continuation_kind}")
    print(f"point_count={len(continuation.points)}")
    print(
        "activity_values="
        + ",".join(f"{value:.12g}" for value in continuation.activity_values)
    )
    print(
        "fractionation_ratios="
        + ",".join(f"{value:.12g}" for value in continuation.fractionation_ratios)
    )
    print(
        "cloud_mean_lengths="
        + ",".join(f"{value:.12g}" for value in continuation.cloud_mean_lengths)
    )
    print(
        "shadow_mean_lengths="
        + ",".join(f"{value:.12g}" for value in continuation.shadow_mean_lengths)
    )
    print(f"max_final_scaled_residual={continuation.max_final_scaled_residual:.12g}")
    print(
        "max_final_cloud_shadow_residual="
        f"{continuation.max_final_cloud_shadow_residual:.12g}"
    )
    print(f"max_final_modal_residual={continuation.max_final_modal_residual:.12g}")
    print(
        "max_final_stationarity_residual="
        f"{continuation.max_final_stationarity_residual:.12g}"
    )
    for point in continuation.points:
        print(
            "point\t"
            f"interval={point.interval_index}\t"
            f"activity={point.target_activity:.12g}\t"
            f"converged={int(point.iteration.converged)}\t"
            f"final_scaled={point.final_scaled_residual:.12g}\t"
            f"fractionation={point.fractionation_ratio:.12g}\t"
            f"cloud_mean={point.cloud_mean_length:.12g}\t"
            f"shadow_mean={point.shadow_mean_length:.12g}\t"
            f"cloud_shadow_residual={point.final_max_abs_cloud_shadow_residual:.12g}\t"
            f"stationarity_residual={point.final_max_abs_stationarity_residual:.12g}"
        )
    print(f"next_problem={continuation.next_problem}")
    print("chapter5_landau_seeded_activity_binodal_residual_vector")
    print(f"residual_kind={binodal_residual.residual_kind}")
    print("block_labels=" + ",".join(binodal_residual.block_labels))
    print(f"residual_vector_size={binodal_residual.residual_vector.size:d}")
    print(
        "coupled_residual_size="
        f"{binodal_residual.coupled_residual_vector.size:d}"
    )
    print(
        "lever_rule_residuals="
        + ",".join(f"{value:.12g}" for value in binodal_residual.lever_rule_residuals)
    )
    print(
        "reconstructed_parent_fractions="
        + ",".join(
            f"{value:.12g}" for value in binodal_residual.reconstructed_parent_fractions
        )
    )
    print(f"phase_fraction_candidate={binodal_residual.phase_fraction_candidate:.12g}")
    print(
        "phase_fraction_identifiability="
        f"{binodal_residual.phase_fraction_identifiability:.12g}"
    )
    print(f"max_abs_coupled_residual={binodal_residual.max_abs_coupled_residual:.12g}")
    print(
        "max_abs_lever_rule_residual="
        f"{binodal_residual.max_abs_lever_rule_residual:.12g}"
    )
    print(f"max_abs_residual={binodal_residual.max_abs_residual:.12g}")
    print(f"next_problem={binodal_residual.next_problem}")
    print("chapter5_landau_seeded_activity_augmented_binodal_residual_vector")
    print(f"residual_kind={augmented_residual.residual_kind}")
    print("block_labels=" + ",".join(augmented_residual.block_labels))
    print(f"state_vector_size={augmented_residual.state_vector.size:d}")
    print(f"phase_fraction_logit={augmented_residual.phase_fraction_logit:.12g}")
    print(f"phase_fraction={augmented_residual.phase_fraction:.12g}")
    print(f"residual_vector_size={augmented_residual.residual_vector.size:d}")
    print(
        "coupled_residual_size="
        f"{augmented_residual.coupled_residual_vector.size:d}"
    )
    print(
        "lever_rule_residuals="
        + ",".join(f"{value:.12g}" for value in augmented_residual.lever_rule_residuals)
    )
    print(
        "reconstructed_parent_fractions="
        + ",".join(
            f"{value:.12g}"
            for value in augmented_residual.reconstructed_parent_fractions
        )
    )
    print(
        "phase_fraction_identifiability="
        f"{augmented_residual.phase_fraction_identifiability:.12g}"
    )
    print(
        "max_abs_coupled_residual="
        f"{augmented_residual.max_abs_coupled_residual:.12g}"
    )
    print(
        "max_abs_lever_rule_residual="
        f"{augmented_residual.max_abs_lever_rule_residual:.12g}"
    )
    print(f"max_abs_residual={augmented_residual.max_abs_residual:.12g}")
    print(f"next_problem={augmented_residual.next_problem}")
    print("chapter5_landau_seeded_activity_augmented_binodal_gauss_newton_step")
    print(f"step_kind={augmented_step.step_kind}")
    print(f"unknown_vector_size={augmented_step.unknown_vector_size:d}")
    print(f"residual_size={augmented_step.residual_size:d}")
    print(
        "jacobian_shape="
        f"{augmented_step.jacobian_shape[0]:d}x{augmented_step.jacobian_shape[1]:d}"
    )
    print(f"accepted_damping={augmented_step.accepted_damping:.12g}")
    print(f"step_accepted={int(augmented_step.step_accepted)}")
    print(
        "initial_max_abs_residual="
        f"{augmented_step.initial_max_abs_residual:.12g}"
    )
    print(
        "accepted_max_abs_residual="
        f"{augmented_step.accepted_max_abs_residual:.12g}"
    )
    print(
        "residual_reduction_factor="
        f"{augmented_step.residual_reduction_factor:.12g}"
    )
    print(f"initial_phase_fraction={augmented_step.initial.phase_fraction:.12g}")
    print(f"accepted_phase_fraction={augmented_step.accepted.phase_fraction:.12g}")
    print(f"next_problem={augmented_step.next_problem}")
    print("chapter5_landau_seeded_activity_augmented_binodal_newton_corrector")
    print(f"corrector_kind={augmented_corrector.corrector_kind}")
    print(f"unknown_vector_size={augmented_corrector.unknown_vector_size:d}")
    print(f"residual_size={augmented_corrector.residual_size:d}")
    print(
        "jacobian_shape="
        f"{augmented_corrector.jacobian_shape[0]:d}x"
        f"{augmented_corrector.jacobian_shape[1]:d}"
    )
    print(f"iterations={augmented_corrector.iterations:d}")
    print(f"accepted_steps={augmented_corrector.accepted_steps:d}")
    print(f"converged={int(augmented_corrector.converged)}")
    print(
        "damping_history="
        + ",".join(f"{value:.12g}" for value in augmented_corrector.damping_history)
    )
    print(
        "residual_history="
        + ",".join(
            f"{value:.12g}" for value in augmented_corrector.residual_history
        )
    )
    print(
        "initial_max_abs_residual="
        f"{augmented_corrector.initial_max_abs_residual:.12g}"
    )
    print(
        "final_max_abs_residual="
        f"{augmented_corrector.final_max_abs_residual:.12g}"
    )
    print(f"initial_phase_fraction={augmented_corrector.initial.phase_fraction:.12g}")
    print(f"final_phase_fraction={augmented_corrector.final.phase_fraction:.12g}")
    print(f"next_problem={augmented_corrector.next_problem}")
    print("chapter5_landau_seeded_activity_augmented_binodal_branch_corrector")
    print(f"ledger_kind={augmented_branch.ledger_kind}")
    print(f"point_count={len(augmented_branch.points):d}")
    print(
        "activity_values="
        + ",".join(f"{value:.12g}" for value in augmented_branch.activity_values)
    )
    print(
        "phase_fractions="
        + ",".join(f"{value:.12g}" for value in augmented_branch.phase_fractions)
    )
    print(
        "fractionation_ratios="
        + ",".join(
            f"{value:.12g}" for value in augmented_branch.fractionation_ratios
        )
    )
    print(
        "initial_max_abs_residuals="
        + ",".join(
            f"{value:.12g}" for value in augmented_branch.initial_max_abs_residuals
        )
    )
    print(
        "final_max_abs_residuals="
        + ",".join(
            f"{value:.12g}" for value in augmented_branch.final_max_abs_residuals
        )
    )
    print(
        "converged_flags="
        + ",".join(str(int(value)) for value in augmented_branch.converged_flags)
    )
    print(f"max_final_abs_residual={augmented_branch.max_final_abs_residual:.12g}")
    print(f"next_problem={augmented_branch.next_problem}")
    print("chapter5_landau_seeded_activity_augmented_binodal_parent_phase_scan")
    print(f"scan_kind={parent_phase_scan.scan_kind}")
    print(
        "parent_phase_fractions="
        + ",".join(
            f"{value:.12g}" for value in parent_phase_scan.parent_phase_fractions
        )
    )
    print(
        "final_phase_fractions="
        + ",".join(
            f"{value:.12g}" for value in parent_phase_scan.final_phase_fractions
        )
    )
    print(
        "phase_fraction_errors="
        + ",".join(
            f"{value:.12g}" for value in parent_phase_scan.phase_fraction_errors
        )
    )
    print(
        "initial_max_abs_residuals="
        + ",".join(
            f"{value:.12g}"
            for value in parent_phase_scan.initial_max_abs_residuals
        )
    )
    print(
        "final_max_abs_residuals="
        + ",".join(
            f"{value:.12g}" for value in parent_phase_scan.final_max_abs_residuals
        )
    )
    print(
        "converged_flags="
        + ",".join(str(int(value)) for value in parent_phase_scan.converged_flags)
    )
    print(f"max_final_abs_residual={parent_phase_scan.max_final_abs_residual:.12g}")
    print(
        "max_abs_phase_fraction_error="
        f"{parent_phase_scan.max_abs_phase_fraction_error:.12g}"
    )
    print(f"next_problem={parent_phase_scan.next_problem}")
    print("chapter5_landau_seeded_activity_augmented_binodal_phase_table")
    print(f"table_kind={augmented_phase_table.table_kind}")
    print(f"row_count={len(augmented_phase_table.rows):d}")
    print(
        "activity_values="
        + ",".join(f"{value:.12g}" for value in augmented_phase_table.activity_values)
    )
    print(
        "phase_fractions="
        + ",".join(f"{value:.12g}" for value in augmented_phase_table.phase_fractions)
    )
    print(
        "isotropic_mean_lengths="
        + ",".join(
            f"{value:.12g}" for value in augmented_phase_table.isotropic_mean_lengths
        )
    )
    print(
        "nematic_mean_lengths="
        + ",".join(
            f"{value:.12g}" for value in augmented_phase_table.nematic_mean_lengths
        )
    )
    print(
        "fractionation_ratios="
        + ",".join(
            f"{value:.12g}" for value in augmented_phase_table.fractionation_ratios
        )
    )
    print(
        "final_max_abs_residuals="
        + ",".join(
            f"{value:.12g}" for value in augmented_phase_table.final_max_abs_residuals
        )
    )
    print(
        "converged_flags="
        + ",".join(str(int(value)) for value in augmented_phase_table.converged_flags)
    )
    print(f"max_final_abs_residual={augmented_phase_table.max_final_abs_residual:.12g}")
    print(f"next_problem={augmented_phase_table.next_problem}")
    print("chapter5_landau_seeded_activity_augmented_parent_tie_line_fit")
    print(f"on_tie_fit_kind={on_tie_fit.fit_kind}")
    print(f"on_tie_best_phase_fraction={on_tie_fit.best_phase_fraction:.12g}")
    print(
        "on_tie_max_abs_lever_rule_residual="
        f"{on_tie_fit.max_abs_lever_rule_residual:.12g}"
    )
    print(f"on_tie_l2_lever_rule_residual={on_tie_fit.l2_lever_rule_residual:.12g}")
    print(f"on_tie_on_tie_line={int(on_tie_fit.on_tie_line)}")
    print(f"perturbed_best_phase_fraction={perturbed_fit.best_phase_fraction:.12g}")
    print(
        "perturbed_max_abs_lever_rule_residual="
        f"{perturbed_fit.max_abs_lever_rule_residual:.12g}"
    )
    print(
        "perturbed_l2_lever_rule_residual="
        f"{perturbed_fit.l2_lever_rule_residual:.12g}"
    )
    print(f"perturbed_on_tie_line={int(perturbed_fit.on_tie_line)}")
    print(f"next_problem={perturbed_fit.next_problem}")


if __name__ == "__main__":
    main()
