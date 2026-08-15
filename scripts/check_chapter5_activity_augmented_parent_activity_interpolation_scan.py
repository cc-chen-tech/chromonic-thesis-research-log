"""Check log-activity interpolation for an external Chapter 5 parent."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
    diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan,
    diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_scan,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
    diagnose_chapter5_landau_seeded_activity_phase_diagram_replay,
    diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation,
    diagnose_chapter5_landau_seeded_activity_stacking_response,
    diagnose_chapter5_landau_seeded_baseline_stacking_shift,
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
    diagnose_chapter5_landau_seeded_two_channel_kN_derivative_ledger,
    diagnose_chapter5_landau_seeded_two_channel_kN_replay,
)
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
    row_scan = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_scan(
        table,
        parent_number_fractions=parent,
    )
    interpolation = diagnose_chapter5_landau_seeded_activity_augmented_parent_activity_interpolation_scan(
        table,
        parent_number_fractions=parent,
        interpolation_grid_size=1001,
    )

    print("chapter5_activity_augmented_parent_activity_interpolation_scan")
    print(f"scan_kind={interpolation.scan_kind}")
    print(f"target_interpolation_fraction={target_t:.12g}")
    print(f"best_interpolation_fraction={interpolation.best_interpolation_fraction:.12g}")
    print(f"target_phase_fraction={target_phi:.12g}")
    print(f"best_phase_fraction={interpolation.best_phase_fraction:.12g}")
    print(f"lower_activity={interpolation.lower_activity:.12g}")
    print(f"upper_activity={interpolation.upper_activity:.12g}")
    print(f"best_activity={interpolation.best_activity:.12g}")
    print(f"best_interval_index={interpolation.best_interval_index:d}")
    print(f"best_l2_lever_rule_residual={interpolation.best_l2_lever_rule_residual:.12g}")
    print(f"best_max_abs_lever_rule_residual={interpolation.best_max_abs_lever_rule_residual:.12g}")
    print(f"on_interpolated_tie_line={interpolation.on_interpolated_tie_line}")
    print(f"endpoint_best_row_index={row_scan.best_row_index:d}")
    print(f"endpoint_best_l2_distance={row_scan.best_l2_lever_rule_residual:.12g}")
    print(f"endpoint_best_max_abs_distance={row_scan.best_max_abs_lever_rule_residual:.12g}")


if __name__ == "__main__":
    main()
