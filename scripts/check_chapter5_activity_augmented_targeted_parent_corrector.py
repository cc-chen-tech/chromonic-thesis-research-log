"""Check targeted activity continuation plus external-parent corrector."""

import numpy as np

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
    diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
    diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
    diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
    diagnose_chapter5_landau_seeded_activity_stacking_response,
    diagnose_chapter5_landau_seeded_baseline_stacking_shift,
    diagnose_chapter5_landau_seeded_bounded_outer_activity_phase_gauss_newton_step,
    diagnose_chapter5_landau_seeded_combined_activity_phase_state_gauss_newton_step,
    diagnose_chapter5_landau_seeded_fixed_scale_phase_anchored_combined_activity_phase_state_root,
    diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root,
    diagnose_chapter5_landau_seeded_iterated_scaled_phase_anchored_combined_activity_phase_state_root,
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    diagnose_chapter5_landau_seeded_outer_activity_phase_gauss_newton_step,
    diagnose_chapter5_landau_seeded_phase_anchored_outer_activity_phase_gauss_newton_step,
    diagnose_chapter5_landau_seeded_phase_anchored_combined_activity_phase_state_gauss_newton_step,
    diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step,
    diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root,
    diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan,
    diagnose_chapter5_landau_seeded_targeted_parent_activity_phase_corrector_grid,
    diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation,
    diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
    diagnose_chapter5_landau_seeded_two_channel_kN_replay,
    diagnose_chapter5_single_phase_free_energy,
)
from chromonic.linear_stability import diagnose_chapter5_p2_isotropic_branch
from chromonic.odf import axisymmetric_grid


def _logit(value: float) -> float:
    return float(np.log(value / (1.0 - value)))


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
    continuation = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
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
    corrected = diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector(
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
    table = diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table(
        corrected
    )

    lower, upper = table.rows[0], table.rows[1]
    target_t = 0.4
    target_phi = 0.65
    isotropic = (
        (1.0 - target_t) * lower.isotropic_number_fractions
        + target_t * upper.isotropic_number_fractions
    )
    nematic = (
        (1.0 - target_t) * lower.nematic_number_fractions
        + target_t * upper.nematic_number_fractions
    )
    parent = (1.0 - target_phi) * isotropic + target_phi * nematic
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )
    targeted = diagnose_chapter5_landau_seeded_targeted_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        target_activities=(interpolation.best_activity,),
        interval_indices=(2,),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=5,
    )

    point = targeted.points[0]
    update = point.iteration.source
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
    )
    isotropic_diagnostic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=update.base_d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    corrector = diagnose_chapter5_landau_seeded_activity_augmented_binodal_newton_corrector(
        update,
        isotropic_diagnostic=isotropic_diagnostic,
        grid=grid,
        beta=1.0,
        lmax=12,
        degrees=(0, 2, 4, 6),
        initial_state_vector=point.iteration.final_state_vector,
        initial_phase_fraction_logit=_logit(interpolation.best_phase_fraction),
        parent_number_fractions=parent,
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=5,
        tolerance=1e-7,
    )
    scan = diagnose_chapter5_landau_seeded_targeted_parent_activity_corrector_scan(
        tangent,
        parent_number_fractions=parent,
        phase_fraction_seed=interpolation.best_phase_fraction,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        target_activities=(
            0.9 * interpolation.best_activity,
            interpolation.best_activity,
            1.1 * interpolation.best_activity,
        ),
        interval_indices=(2, 2, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )
    phase_grid = diagnose_chapter5_landau_seeded_targeted_parent_activity_phase_corrector_grid(
        tangent,
        parent_number_fractions=parent,
        phase_fraction_seeds=(0.45, interpolation.best_phase_fraction),
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        target_activities=(
            0.9 * interpolation.best_activity,
            interpolation.best_activity,
            1.1 * interpolation.best_activity,
        ),
        interval_indices=(2, 2, 2),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )
    outer_step = diagnose_chapter5_landau_seeded_outer_activity_phase_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )
    bounded_step = diagnose_chapter5_landau_seeded_bounded_outer_activity_phase_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_bounds=(0.05, 0.95),
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )
    phase_anchored_step = diagnose_chapter5_landau_seeded_phase_anchored_outer_activity_phase_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
    )
    iterated_phase_anchored = diagnose_chapter5_landau_seeded_iterated_phase_anchored_outer_activity_phase_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=interpolation.best_activity,
        initial_phase_fraction_seed=interpolation.best_phase_fraction,
        interval_index=2,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        outer_finite_difference_step=1e-3,
        max_iterations=3,
        augmented_max_iterations=3,
        tolerance=1e-7,
        max_outer_iterations=2,
        root_tolerance=1e-6,
    )
    combined_seed = iterated_phase_anchored.steps[-1].accepted_scan.best_point.augmented.final
    combined_step = diagnose_chapter5_landau_seeded_combined_activity_phase_state_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
    )
    phase_anchored_combined_step = diagnose_chapter5_landau_seeded_phase_anchored_combined_activity_phase_state_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
    )
    scaled_phase_anchored_combined_step = diagnose_chapter5_landau_seeded_scaled_phase_anchored_combined_activity_phase_state_gauss_newton_step(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
    )
    iterated_scaled_phase_anchored_combined = diagnose_chapter5_landau_seeded_iterated_scaled_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        max_iterations=2,
        root_tolerance=1e-6,
    )
    fixed_scale_phase_anchored_combined = diagnose_chapter5_landau_seeded_fixed_scale_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        max_iterations=2,
        root_tolerance=1e-6,
    )
    staged_phase_anchored_combined = diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        root_tolerance=1e-6,
        restart_max_iterations=2,
    )
    relaxed_staged_phase_anchored_combined = diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        root_tolerance=1e-6,
        restart_max_iterations=2,
        activity_interval_relaxation=0.005,
    )
    auto_relaxed_staged_phase_anchored_combined = diagnose_chapter5_landau_seeded_staged_phase_anchored_combined_activity_phase_state_root(
        tangent,
        parent_number_fractions=parent,
        initial_target_activity=iterated_phase_anchored.final_target_activity,
        interval_index=2,
        initial_state_vector=combined_seed.state_vector,
        initial_phase_fraction_logit=combined_seed.phase_fraction_logit,
        phase_fraction_anchor=interpolation.best_phase_fraction,
        phase_anchor_weight=0.01,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        activity_finite_difference_step=1e-3,
        root_tolerance=1e-6,
        restart_max_iterations=2,
        activity_interval_relaxation_policy="nearest_boundary_gap",
        max_activity_interval_relaxation=0.005,
    )

    print("chapter5_activity_augmented_targeted_parent_corrector")
    print(f"target_activity={interpolation.best_activity:.12g}")
    print(f"target_phase_fraction={interpolation.best_phase_fraction:.12g}")
    print(f"targeted_final_scaled_residual={targeted.max_final_scaled_residual:.12g}")
    print(f"targeted_cloud_shadow_residual={targeted.max_final_cloud_shadow_residual:.12g}")
    print(f"targeted_modal_residual={targeted.max_final_modal_residual:.12g}")
    print(f"augmented_initial_max_abs_residual={corrector.initial_max_abs_residual:.12g}")
    print(f"augmented_final_max_abs_residual={corrector.final_max_abs_residual:.12g}")
    print(f"augmented_initial_lever_residual={corrector.initial.max_abs_lever_rule_residual:.12g}")
    print(f"augmented_final_lever_residual={corrector.final.max_abs_lever_rule_residual:.12g}")
    print(f"augmented_final_coupled_residual={corrector.final.max_abs_coupled_residual:.12g}")
    print(f"augmented_final_phase_fraction={corrector.final.phase_fraction:.12g}")
    print(f"augmented_converged={corrector.converged}")
    print("activity_scan")
    print(f"scan_kind={scan.scan_kind}")
    print(f"best_index={scan.best_index:d}")
    print(f"best_target_activity={scan.best_target_activity:.12g}")
    print(f"best_lever_rule_residual={scan.best_lever_rule_residual:.12g}")
    print(f"best_augmented_residual={scan.best_augmented_residual:.12g}")
    print("target_activity,lever_rule_residual,augmented_residual,coupled_residual,phase_fraction,converged")
    for point in scan.points:
        print(
            f"{point.target_activity:.12g},"
            f"{point.augmented_final_lever_rule_residual:.12g},"
            f"{point.augmented_final_max_abs_residual:.12g},"
            f"{point.augmented_final_coupled_residual:.12g},"
            f"{point.augmented_final_phase_fraction:.12g},"
            f"{point.augmented_converged}"
        )
    print("activity_phase_grid")
    print(f"grid_kind={phase_grid.grid_kind}")
    print(f"point_count={phase_grid.point_count:d}")
    print(f"best_phase_fraction_seed={phase_grid.best_phase_fraction_seed:.12g}")
    print(f"best_target_activity={phase_grid.best_target_activity:.12g}")
    print(f"best_balanced_residual={phase_grid.best_balanced_residual:.12g}")
    print(f"best_lever_rule_residual={phase_grid.best_lever_rule_residual:.12g}")
    print(f"best_coupled_residual={phase_grid.best_coupled_residual:.12g}")
    print("phase_seed,target_activity,lever_rule_residual,coupled_residual,balanced_residual")
    for phase_index, phase_seed in enumerate(phase_grid.phase_fraction_seeds):
        for activity_index, target_activity in enumerate(phase_grid.target_activities):
            print(
                f"{phase_seed:.12g},"
                f"{target_activity:.12g},"
                f"{phase_grid.lever_rule_residuals[phase_index, activity_index]:.12g},"
                f"{phase_grid.coupled_residuals[phase_index, activity_index]:.12g},"
                f"{phase_grid.balanced_residuals[phase_index, activity_index]:.12g}"
            )
    print("outer_activity_phase_step")
    print(f"step_kind={outer_step.step_kind}")
    print(f"initial_target_activity={outer_step.initial_target_activity:.12g}")
    print(f"accepted_target_activity={outer_step.accepted_target_activity:.12g}")
    print(f"initial_phase_fraction_seed={outer_step.initial_phase_fraction_seed:.12g}")
    print(f"accepted_phase_fraction_seed={outer_step.accepted_phase_fraction_seed:.12g}")
    print(f"initial_balanced_residual={outer_step.initial_balanced_residual:.12g}")
    print(f"accepted_balanced_residual={outer_step.accepted_balanced_residual:.12g}")
    print(f"initial_lever_rule_residual={outer_step.initial_lever_rule_residual:.12g}")
    print(f"accepted_lever_rule_residual={outer_step.accepted_lever_rule_residual:.12g}")
    print(f"initial_coupled_residual={outer_step.initial_coupled_residual:.12g}")
    print(f"accepted_coupled_residual={outer_step.accepted_coupled_residual:.12g}")
    print(f"accepted_damping={outer_step.accepted_damping:.12g}")
    print(f"step_accepted={outer_step.step_accepted}")
    print(f"jacobian_shape={outer_step.jacobian_shape}")
    print("bounded_outer_activity_phase_step")
    print(f"step_kind={bounded_step.step_kind}")
    print(f"initial_target_activity={bounded_step.initial_target_activity:.12g}")
    print(f"accepted_target_activity={bounded_step.accepted_target_activity:.12g}")
    print(f"initial_phase_fraction_seed={bounded_step.initial_phase_fraction_seed:.12g}")
    print(f"accepted_phase_fraction_seed={bounded_step.accepted_phase_fraction_seed:.12g}")
    print(f"initial_balanced_residual={bounded_step.initial_balanced_residual:.12g}")
    print(f"accepted_balanced_residual={bounded_step.accepted_balanced_residual:.12g}")
    print(f"initial_lever_rule_residual={bounded_step.initial_lever_rule_residual:.12g}")
    print(f"accepted_lever_rule_residual={bounded_step.accepted_lever_rule_residual:.12g}")
    print(f"initial_coupled_residual={bounded_step.initial_coupled_residual:.12g}")
    print(f"accepted_coupled_residual={bounded_step.accepted_coupled_residual:.12g}")
    print(f"accepted_damping={bounded_step.accepted_damping:.12g}")
    print(f"step_accepted={bounded_step.step_accepted}")
    print(f"jacobian_shape={bounded_step.jacobian_shape}")
    print("phase_anchored_outer_activity_phase_step")
    print(f"step_kind={phase_anchored_step.step_kind}")
    print(f"initial_target_activity={phase_anchored_step.initial_target_activity:.12g}")
    print(f"accepted_target_activity={phase_anchored_step.accepted_target_activity:.12g}")
    print(f"initial_phase_fraction_seed={phase_anchored_step.initial_phase_fraction_seed:.12g}")
    print(f"accepted_phase_fraction_seed={phase_anchored_step.accepted_phase_fraction_seed:.12g}")
    print(f"initial_balanced_residual={phase_anchored_step.initial_balanced_residual:.12g}")
    print(f"accepted_balanced_residual={phase_anchored_step.accepted_balanced_residual:.12g}")
    print(f"initial_lever_rule_residual={phase_anchored_step.initial_lever_rule_residual:.12g}")
    print(f"accepted_lever_rule_residual={phase_anchored_step.accepted_lever_rule_residual:.12g}")
    print(f"initial_coupled_residual={phase_anchored_step.initial_coupled_residual:.12g}")
    print(f"accepted_coupled_residual={phase_anchored_step.accepted_coupled_residual:.12g}")
    print(f"accepted_damping={phase_anchored_step.accepted_damping:.12g}")
    print(f"step_accepted={phase_anchored_step.step_accepted}")
    print(f"jacobian_shape={phase_anchored_step.jacobian_shape}")
    print("iterated_phase_anchored_outer_activity_phase_root")
    print(f"root_kind={iterated_phase_anchored.root_kind}")
    print(f"iteration_count={iterated_phase_anchored.iteration_count:d}")
    print(f"converged={iterated_phase_anchored.converged}")
    print(f"initial_target_activity={iterated_phase_anchored.initial_target_activity:.12g}")
    print(f"final_target_activity={iterated_phase_anchored.final_target_activity:.12g}")
    print(f"initial_phase_fraction_seed={iterated_phase_anchored.initial_phase_fraction_seed:.12g}")
    print(f"final_phase_fraction_seed={iterated_phase_anchored.final_phase_fraction_seed:.12g}")
    print(f"initial_balanced_residual={iterated_phase_anchored.initial_balanced_residual:.12g}")
    print(f"final_balanced_residual={iterated_phase_anchored.final_balanced_residual:.12g}")
    print(f"initial_lever_rule_residual={iterated_phase_anchored.initial_lever_rule_residual:.12g}")
    print(f"final_lever_rule_residual={iterated_phase_anchored.final_lever_rule_residual:.12g}")
    print(f"initial_coupled_residual={iterated_phase_anchored.initial_coupled_residual:.12g}")
    print(f"final_coupled_residual={iterated_phase_anchored.final_coupled_residual:.12g}")
    print(
        "residual_history="
        + ",".join(f"{value:.12g}" for value in iterated_phase_anchored.residual_history)
    )
    print(
        "activity_history="
        + ",".join(f"{value:.12g}" for value in iterated_phase_anchored.activity_history)
    )
    print(
        "phase_fraction_seed_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_phase_anchored.phase_fraction_seed_history
        )
    )
    print(
        "accepted_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_phase_anchored.accepted_damping_history
        )
    )
    print(
        "step_accepted_history="
        + ",".join(str(bool(value)) for value in iterated_phase_anchored.step_accepted_history)
    )
    print("combined_activity_phase_state_step")
    print(f"step_kind={combined_step.step_kind}")
    print(f"initial_target_activity={combined_step.initial_target_activity:.12g}")
    print(f"accepted_target_activity={combined_step.accepted_target_activity:.12g}")
    print(f"initial_phase_fraction={combined_step.initial_phase_fraction:.12g}")
    print(f"accepted_phase_fraction={combined_step.accepted_phase_fraction:.12g}")
    print(f"initial_max_abs_residual={combined_step.initial_max_abs_residual:.12g}")
    print(f"accepted_max_abs_residual={combined_step.accepted_max_abs_residual:.12g}")
    print(f"initial_lever_rule_residual={combined_step.initial_lever_rule_residual:.12g}")
    print(f"accepted_lever_rule_residual={combined_step.accepted_lever_rule_residual:.12g}")
    print(f"initial_coupled_residual={combined_step.initial_coupled_residual:.12g}")
    print(f"accepted_coupled_residual={combined_step.accepted_coupled_residual:.12g}")
    print(f"accepted_damping={combined_step.accepted_damping:.12g}")
    print(f"step_accepted={combined_step.step_accepted}")
    print(f"unknown_vector_size={combined_step.unknown_vector_size:d}")
    print(f"residual_size={combined_step.residual_size:d}")
    print(f"jacobian_shape={combined_step.jacobian_shape}")
    print(f"activity_jacobian_column_norm={combined_step.activity_jacobian_column_norm:.12g}")
    print("phase_anchored_combined_activity_phase_state_step")
    print(f"step_kind={phase_anchored_combined_step.step_kind}")
    print(f"initial_target_activity={phase_anchored_combined_step.initial_target_activity:.12g}")
    print(f"accepted_target_activity={phase_anchored_combined_step.accepted_target_activity:.12g}")
    print(f"initial_phase_fraction={phase_anchored_combined_step.initial_phase_fraction:.12g}")
    print(f"accepted_phase_fraction={phase_anchored_combined_step.accepted_phase_fraction:.12g}")
    print(f"initial_max_abs_residual={phase_anchored_combined_step.initial_max_abs_residual:.12g}")
    print(f"accepted_max_abs_residual={phase_anchored_combined_step.accepted_max_abs_residual:.12g}")
    print(f"initial_lever_rule_residual={phase_anchored_combined_step.initial_lever_rule_residual:.12g}")
    print(f"accepted_lever_rule_residual={phase_anchored_combined_step.accepted_lever_rule_residual:.12g}")
    print(f"initial_coupled_residual={phase_anchored_combined_step.initial_coupled_residual:.12g}")
    print(f"accepted_coupled_residual={phase_anchored_combined_step.accepted_coupled_residual:.12g}")
    print(f"accepted_damping={phase_anchored_combined_step.accepted_damping:.12g}")
    print(f"step_accepted={phase_anchored_combined_step.step_accepted}")
    print(f"unknown_vector_size={phase_anchored_combined_step.unknown_vector_size:d}")
    print(f"residual_size={phase_anchored_combined_step.residual_size:d}")
    print(f"jacobian_shape={phase_anchored_combined_step.jacobian_shape}")
    print(
        "activity_jacobian_column_norm="
        f"{phase_anchored_combined_step.activity_jacobian_column_norm:.12g}"
    )
    print("scaled_phase_anchored_combined_activity_phase_state_step")
    print(f"step_kind={scaled_phase_anchored_combined_step.step_kind}")
    print(f"initial_target_activity={scaled_phase_anchored_combined_step.initial_target_activity:.12g}")
    print(f"accepted_target_activity={scaled_phase_anchored_combined_step.accepted_target_activity:.12g}")
    print(f"initial_phase_fraction={scaled_phase_anchored_combined_step.initial_phase_fraction:.12g}")
    print(f"accepted_phase_fraction={scaled_phase_anchored_combined_step.accepted_phase_fraction:.12g}")
    print(f"initial_max_abs_residual={scaled_phase_anchored_combined_step.initial_max_abs_residual:.12g}")
    print(f"accepted_max_abs_residual={scaled_phase_anchored_combined_step.accepted_max_abs_residual:.12g}")
    print(f"initial_scaled_max_abs_residual={scaled_phase_anchored_combined_step.initial_scaled_max_abs_residual:.12g}")
    print(f"accepted_scaled_max_abs_residual={scaled_phase_anchored_combined_step.accepted_scaled_max_abs_residual:.12g}")
    print(f"initial_lever_rule_residual={scaled_phase_anchored_combined_step.initial_lever_rule_residual:.12g}")
    print(f"accepted_lever_rule_residual={scaled_phase_anchored_combined_step.accepted_lever_rule_residual:.12g}")
    print(f"initial_coupled_residual={scaled_phase_anchored_combined_step.initial_coupled_residual:.12g}")
    print(f"accepted_coupled_residual={scaled_phase_anchored_combined_step.accepted_coupled_residual:.12g}")
    print(f"coupled_scale={scaled_phase_anchored_combined_step.coupled_scale:.12g}")
    print(f"lever_rule_scale={scaled_phase_anchored_combined_step.lever_rule_scale:.12g}")
    print(f"phase_anchor_scale={scaled_phase_anchored_combined_step.phase_anchor_scale:.12g}")
    print(f"accepted_damping={scaled_phase_anchored_combined_step.accepted_damping:.12g}")
    print(f"step_accepted={scaled_phase_anchored_combined_step.step_accepted}")
    print(f"unknown_vector_size={scaled_phase_anchored_combined_step.unknown_vector_size:d}")
    print(f"residual_size={scaled_phase_anchored_combined_step.residual_size:d}")
    print(f"jacobian_shape={scaled_phase_anchored_combined_step.jacobian_shape}")
    print(
        "activity_jacobian_column_norm="
        f"{scaled_phase_anchored_combined_step.activity_jacobian_column_norm:.12g}"
    )
    print("iterated_scaled_phase_anchored_combined_activity_phase_state_root")
    print(f"root_kind={iterated_scaled_phase_anchored_combined.root_kind}")
    print(f"iteration_count={iterated_scaled_phase_anchored_combined.iteration_count:d}")
    print(f"converged={iterated_scaled_phase_anchored_combined.converged}")
    print(
        "initial_target_activity="
        f"{iterated_scaled_phase_anchored_combined.initial_target_activity:.12g}"
    )
    print(
        "final_target_activity="
        f"{iterated_scaled_phase_anchored_combined.final_target_activity:.12g}"
    )
    print(
        "initial_phase_fraction="
        f"{iterated_scaled_phase_anchored_combined.initial_phase_fraction:.12g}"
    )
    print(
        "final_phase_fraction="
        f"{iterated_scaled_phase_anchored_combined.final_phase_fraction:.12g}"
    )
    print(
        "initial_scaled_max_abs_residual="
        f"{iterated_scaled_phase_anchored_combined.initial_scaled_max_abs_residual:.12g}"
    )
    print(
        "final_scaled_max_abs_residual="
        f"{iterated_scaled_phase_anchored_combined.final_scaled_max_abs_residual:.12g}"
    )
    print(
        "initial_max_abs_residual="
        f"{iterated_scaled_phase_anchored_combined.initial_max_abs_residual:.12g}"
    )
    print(
        "final_max_abs_residual="
        f"{iterated_scaled_phase_anchored_combined.final_max_abs_residual:.12g}"
    )
    print(
        "initial_lever_rule_residual="
        f"{iterated_scaled_phase_anchored_combined.initial_lever_rule_residual:.12g}"
    )
    print(
        "final_lever_rule_residual="
        f"{iterated_scaled_phase_anchored_combined.final_lever_rule_residual:.12g}"
    )
    print(
        "initial_coupled_residual="
        f"{iterated_scaled_phase_anchored_combined.initial_coupled_residual:.12g}"
    )
    print(
        "final_coupled_residual="
        f"{iterated_scaled_phase_anchored_combined.final_coupled_residual:.12g}"
    )
    print(
        "scaled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_scaled_phase_anchored_combined.scaled_residual_history
        )
    )
    print(
        "raw_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_scaled_phase_anchored_combined.raw_residual_history
        )
    )
    print(
        "lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_scaled_phase_anchored_combined.lever_rule_residual_history
        )
    )
    print(
        "coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_scaled_phase_anchored_combined.coupled_residual_history
        )
    )
    print(
        "phase_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_scaled_phase_anchored_combined.phase_fraction_history
        )
    )
    print(
        "activity_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_scaled_phase_anchored_combined.activity_history
        )
    )
    print(
        "accepted_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in iterated_scaled_phase_anchored_combined.accepted_damping_history
        )
    )
    print(
        "step_accepted_history="
        + ",".join(
            str(bool(value))
            for value in iterated_scaled_phase_anchored_combined.step_accepted_history
        )
    )
    print("fixed_scale_phase_anchored_combined_activity_phase_state_root")
    print(f"root_kind={fixed_scale_phase_anchored_combined.root_kind}")
    print(f"iteration_count={fixed_scale_phase_anchored_combined.iteration_count:d}")
    print(f"converged={fixed_scale_phase_anchored_combined.converged}")
    print(
        "reference_coupled_scale="
        f"{fixed_scale_phase_anchored_combined.reference_coupled_scale:.12g}"
    )
    print(
        "reference_lever_rule_scale="
        f"{fixed_scale_phase_anchored_combined.reference_lever_rule_scale:.12g}"
    )
    print(
        "reference_phase_anchor_scale="
        f"{fixed_scale_phase_anchored_combined.reference_phase_anchor_scale:.12g}"
    )
    print(
        "initial_scaled_max_abs_residual="
        f"{fixed_scale_phase_anchored_combined.initial_scaled_max_abs_residual:.12g}"
    )
    print(
        "final_scaled_max_abs_residual="
        f"{fixed_scale_phase_anchored_combined.final_scaled_max_abs_residual:.12g}"
    )
    print(
        "final_max_abs_residual="
        f"{fixed_scale_phase_anchored_combined.final_max_abs_residual:.12g}"
    )
    print(
        "final_lever_rule_residual="
        f"{fixed_scale_phase_anchored_combined.final_lever_rule_residual:.12g}"
    )
    print(
        "final_coupled_residual="
        f"{fixed_scale_phase_anchored_combined.final_coupled_residual:.12g}"
    )
    print(
        "fixed_scale_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in fixed_scale_phase_anchored_combined.fixed_scale_residual_history
        )
    )
    print(
        "raw_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in fixed_scale_phase_anchored_combined.raw_residual_history
        )
    )
    print(
        "lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in fixed_scale_phase_anchored_combined.lever_rule_residual_history
        )
    )
    print(
        "coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in fixed_scale_phase_anchored_combined.coupled_residual_history
        )
    )
    print(
        "phase_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in fixed_scale_phase_anchored_combined.phase_fraction_history
        )
    )
    print(
        "activity_history="
        + ",".join(
            f"{value:.12g}"
            for value in fixed_scale_phase_anchored_combined.activity_history
        )
    )
    print(
        "accepted_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in fixed_scale_phase_anchored_combined.accepted_damping_history
        )
    )
    print(
        "step_accepted_history="
        + ",".join(
            str(bool(value))
            for value in fixed_scale_phase_anchored_combined.step_accepted_history
        )
    )
    print(f"line_search_outcome={fixed_scale_phase_anchored_combined.line_search_outcome}")
    print(f"damped_candidate_count={fixed_scale_phase_anchored_combined.damped_candidate_count:d}")
    print(
        "best_damped_candidate_damping="
        f"{fixed_scale_phase_anchored_combined.best_damped_candidate_damping:.12g}"
    )
    print(
        "best_damped_candidate_fixed_scale_residual="
        f"{fixed_scale_phase_anchored_combined.best_damped_candidate_fixed_scale_residual:.12g}"
    )
    print(
        "best_damped_candidate_lever_rule_residual="
        f"{fixed_scale_phase_anchored_combined.best_damped_candidate_lever_rule_residual:.12g}"
    )
    print(
        "best_damped_candidate_coupled_residual="
        f"{fixed_scale_phase_anchored_combined.best_damped_candidate_coupled_residual:.12g}"
    )
    print("staged_phase_anchored_combined_activity_phase_state_root")
    print(f"root_kind={staged_phase_anchored_combined.root_kind}")
    print(f"stage_count={staged_phase_anchored_combined.stage_count:d}")
    print(f"iteration_count={staged_phase_anchored_combined.iteration_count:d}")
    print(f"converged={staged_phase_anchored_combined.converged}")
    print(
        "anchor_stage_final_scaled_residual="
        f"{staged_phase_anchored_combined.anchor_stage_final_scaled_residual:.12g}"
    )
    print(
        "interior_restart_initial_phase_fraction="
        f"{staged_phase_anchored_combined.interior_restart_initial_phase_fraction:.12g}"
    )
    print(
        "interior_restart_initial_coupled_residual="
        f"{staged_phase_anchored_combined.interior_restart_initial_coupled_residual:.12g}"
    )
    print(
        "interior_restart_accepted_damping="
        f"{staged_phase_anchored_combined.interior_restart_accepted_damping:.12g}"
    )
    print(
        "final_scaled_max_abs_residual="
        f"{staged_phase_anchored_combined.final_scaled_max_abs_residual:.12g}"
    )
    print(
        "final_lever_rule_residual="
        f"{staged_phase_anchored_combined.final_lever_rule_residual:.12g}"
    )
    print(
        "final_coupled_residual="
        f"{staged_phase_anchored_combined.final_coupled_residual:.12g}"
    )
    print(
        "staged_scaled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.staged_scaled_residual_history
        )
    )
    print(
        "lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.lever_rule_residual_history
        )
    )
    print(
        "coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.coupled_residual_history
        )
    )
    print(
        "accepted_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.accepted_damping_history
        )
    )
    print(
        "step_accepted_history="
        + ",".join(
            str(bool(value))
            for value in staged_phase_anchored_combined.step_accepted_history
        )
    )
    print(
        "restart_zero_damping_rejected="
        f"{staged_phase_anchored_combined.restart_zero_damping_rejected}"
    )
    print(
        "interior_restart_iteration_count="
        f"{staged_phase_anchored_combined.interior_restart_iteration_count:d}"
    )
    print(
        "restart_line_search_outcome="
        f"{staged_phase_anchored_combined.restart_line_search_outcome}"
    )
    print(
        "restart_line_search_outcome_history="
        + ",".join(staged_phase_anchored_combined.restart_line_search_outcome_history)
    )
    print(
        "restart_zero_damping_rejected_history="
        + ",".join(
            str(bool(value))
            for value in staged_phase_anchored_combined.restart_zero_damping_rejected_history
        )
    )
    print(
        "restart_positive_candidate_count="
        f"{staged_phase_anchored_combined.restart_positive_candidate_count:d}"
    )
    print(
        "restart_positive_candidate_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in staged_phase_anchored_combined.restart_positive_candidate_count_history
        )
    )
    print(
        "restart_interval_stall_side="
        f"{staged_phase_anchored_combined.restart_interval_stall_side}"
    )
    print(
        "restart_interval_stall_side_history="
        + ",".join(staged_phase_anchored_combined.restart_interval_stall_side_history)
    )
    print(
        "restart_out_of_interval_candidate_count="
        f"{staged_phase_anchored_combined.restart_out_of_interval_candidate_count:d}"
    )
    print(
        "restart_out_of_interval_candidate_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in staged_phase_anchored_combined.restart_out_of_interval_candidate_count_history
        )
    )
    print(
        "restart_below_interval_candidate_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in staged_phase_anchored_combined.restart_below_interval_candidate_count_history
        )
    )
    print(
        "restart_above_interval_candidate_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in staged_phase_anchored_combined.restart_above_interval_candidate_count_history
        )
    )
    print(
        "restart_nearest_out_of_interval_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.restart_nearest_out_of_interval_damping_history
        )
    )
    print(
        "restart_nearest_out_of_interval_log_activity_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.restart_nearest_out_of_interval_log_activity_history
        )
    )
    print(
        "restart_nearest_out_of_interval_boundary_gap_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.restart_nearest_out_of_interval_boundary_gap_history
        )
    )
    print(
        "restart_best_positive_damping="
        f"{staged_phase_anchored_combined.restart_best_positive_damping:.12g}"
    )
    print(
        "restart_best_positive_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.restart_best_positive_damping_history
        )
    )
    print(
        "restart_best_positive_scaled_residual="
        f"{staged_phase_anchored_combined.restart_best_positive_scaled_residual:.12g}"
    )
    print(
        "restart_best_positive_scaled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.restart_best_positive_scaled_residual_history
        )
    )
    print(
        "restart_best_positive_lever_rule_residual="
        f"{staged_phase_anchored_combined.restart_best_positive_lever_rule_residual:.12g}"
    )
    print(
        "restart_best_positive_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.restart_best_positive_lever_rule_residual_history
        )
    )
    print(
        "restart_best_positive_coupled_residual="
        f"{staged_phase_anchored_combined.restart_best_positive_coupled_residual:.12g}"
    )
    print(
        "restart_best_positive_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in staged_phase_anchored_combined.restart_best_positive_coupled_residual_history
        )
    )
    print("relaxed_staged_phase_anchored_combined_activity_phase_state_root")
    print(
        "relaxed_activity_interval_relaxation="
        f"{relaxed_staged_phase_anchored_combined.activity_interval_relaxation:.12g}"
    )
    print(
        "relaxed_stage_count="
        f"{relaxed_staged_phase_anchored_combined.stage_count:d}"
    )
    print(
        "relaxed_interior_restart_iteration_count="
        f"{relaxed_staged_phase_anchored_combined.interior_restart_iteration_count:d}"
    )
    print(
        "relaxed_final_scaled_max_abs_residual="
        f"{relaxed_staged_phase_anchored_combined.final_scaled_max_abs_residual:.12g}"
    )
    print(
        "relaxed_final_lever_rule_residual="
        f"{relaxed_staged_phase_anchored_combined.final_lever_rule_residual:.12g}"
    )
    print(
        "relaxed_final_coupled_residual="
        f"{relaxed_staged_phase_anchored_combined.final_coupled_residual:.12g}"
    )
    print(
        "relaxed_staged_scaled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in relaxed_staged_phase_anchored_combined.staged_scaled_residual_history
        )
    )
    print(
        "relaxed_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in relaxed_staged_phase_anchored_combined.lever_rule_residual_history
        )
    )
    print(
        "relaxed_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in relaxed_staged_phase_anchored_combined.coupled_residual_history
        )
    )
    print(
        "relaxed_accepted_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in relaxed_staged_phase_anchored_combined.accepted_damping_history
        )
    )
    print(
        "relaxed_restart_line_search_outcome_history="
        + ",".join(
            relaxed_staged_phase_anchored_combined.restart_line_search_outcome_history
        )
    )
    print(
        "relaxed_restart_positive_candidate_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in relaxed_staged_phase_anchored_combined.restart_positive_candidate_count_history
        )
    )
    print(
        "relaxed_restart_best_positive_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in relaxed_staged_phase_anchored_combined.restart_best_positive_damping_history
        )
    )
    print(
        "relaxed_restart_best_positive_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in relaxed_staged_phase_anchored_combined.restart_best_positive_lever_rule_residual_history
        )
    )
    print(
        "relaxed_restart_best_positive_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in relaxed_staged_phase_anchored_combined.restart_best_positive_coupled_residual_history
        )
    )
    print("auto_relaxed_staged_phase_anchored_combined_activity_phase_state_root")
    print(
        "auto_activity_interval_relaxation_policy="
        f"{auto_relaxed_staged_phase_anchored_combined.activity_interval_relaxation_policy}"
    )
    print(
        "auto_max_activity_interval_relaxation="
        f"{auto_relaxed_staged_phase_anchored_combined.max_activity_interval_relaxation:.12g}"
    )
    print(
        "auto_activity_interval_relaxation_used_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.activity_interval_relaxation_used_history
        )
    )
    print(
        "auto_restart_adjacent_interval_index_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_index_history
        )
    )
    print(
        "auto_restart_candidate_in_adjacent_interval_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_candidate_in_adjacent_interval_history
        )
    )
    print(
        "auto_restart_adjacent_interval_reevaluated_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_reevaluated_history
        )
    )
    print(
        "auto_restart_adjacent_interval_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_residual_delta_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_residual_delta_history
        )
    )
    print(
        "auto_restart_adjacent_interval_corrected_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_corrected_history
        )
    )
    print(
        "auto_restart_adjacent_interval_corrected_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_corrected_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_corrected_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_corrected_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_corrected_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_corrected_damping_history
        )
    )
    print(
        "auto_restart_adjacent_interval_seeded_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_seeded_history
        )
    )
    print(
        "auto_restart_adjacent_interval_seeded_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_seeded_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_seeded_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_seeded_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_seeded_damping_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_seeded_damping_history
        )
    )
    print(
        "auto_restart_adjacent_interval_seeded_promoted_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_seeded_promoted_history
        )
    )
    print(
        "auto_restart_adjacent_interval_phase_optimized_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_phase_optimized_history
        )
    )
    print(
        "auto_restart_adjacent_interval_phase_optimized_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_phase_optimized_fraction_history
        )
    )
    print(
        "auto_restart_adjacent_interval_phase_optimized_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_phase_optimized_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_phase_optimized_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_phase_optimized_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_probe_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_probe_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_probe_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_probe_count_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_probe_best_activity_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_probe_best_activity_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_probe_best_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_probe_best_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_probe_best_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_probe_best_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_probe_best_phase_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_probe_best_phase_fraction_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_scan_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_scan_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_scan_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_scan_count_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_scan_best_activity_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_scan_best_activity_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_scan_best_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_scan_best_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_scan_best_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_scan_best_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_activity_scan_best_phase_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_activity_scan_best_phase_fraction_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_retarget_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_retarget_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_retarget_best_activity_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_retarget_best_activity_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_retarget_phase_fraction_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_retarget_phase_fraction_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_retarget_required_shift_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_retarget_required_shift_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_retargeted_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_retargeted_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_retarget_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_retarget_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_count_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_max_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_max_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_continuation_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_continuation_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_continuation_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_continuation_count_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_reuse_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_reuse_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_reuse_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_reuse_count_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_sensitivity_history="
        + ",".join(
            str(bool(value))
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_sensitivity_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history
        )
    )
    print(
        "auto_restart_adjacent_interval_parent_homotopy_projected_residual_history="
        + ",".join(
            f"{value:.12g}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_adjacent_interval_parent_homotopy_projected_residual_history
        )
    )
    print(
        "auto_stage_count="
        f"{auto_relaxed_staged_phase_anchored_combined.stage_count:d}"
    )
    print(
        "auto_final_scaled_max_abs_residual="
        f"{auto_relaxed_staged_phase_anchored_combined.final_scaled_max_abs_residual:.12g}"
    )
    print(
        "auto_final_lever_rule_residual="
        f"{auto_relaxed_staged_phase_anchored_combined.final_lever_rule_residual:.12g}"
    )
    print(
        "auto_final_coupled_residual="
        f"{auto_relaxed_staged_phase_anchored_combined.final_coupled_residual:.12g}"
    )
    print(
        "auto_restart_line_search_outcome_history="
        + ",".join(
            auto_relaxed_staged_phase_anchored_combined.restart_line_search_outcome_history
        )
    )
    print(
        "auto_restart_positive_candidate_count_history="
        + ",".join(
            f"{int(value):d}"
            for value in auto_relaxed_staged_phase_anchored_combined.restart_positive_candidate_count_history
        )
    )


if __name__ == "__main__":
    main()
