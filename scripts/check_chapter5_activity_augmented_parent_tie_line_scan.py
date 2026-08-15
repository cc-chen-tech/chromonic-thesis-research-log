"""Check parent tie-line scan across the Chapter 5 activity phase table."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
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
    target_row = table.rows[1]
    parent = 0.25 * target_row.isotropic_number_fractions + 0.75 * (
        target_row.nematic_number_fractions
    )
    scan = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_scan(
        table,
        parent_number_fractions=parent,
    )

    print("chapter5_activity_augmented_parent_tie_line_scan")
    print(f"scan_kind={scan.scan_kind}")
    print(f"row_count={len(scan.fits):d}")
    print(f"best_row_index={scan.best_row_index:d}")
    print(f"best_activity={scan.best_activity:.12g}")
    print(f"best_phase_fraction={scan.best_phase_fraction:.12g}")
    print(f"best_l2_lever_rule_residual={scan.best_l2_lever_rule_residual:.12g}")
    print(f"best_max_abs_lever_rule_residual={scan.best_max_abs_lever_rule_residual:.12g}")
    print(f"on_any_tie_line={scan.on_any_tie_line}")
    print("activity,l2_distance,max_abs_distance,best_phase_fraction,on_tie_line")
    for activity_value, fit in zip(scan.activity_values, scan.fits):
        print(
            f"{activity_value:.12g},"
            f"{fit.l2_lever_rule_residual:.12g},"
            f"{fit.max_abs_lever_rule_residual:.12g},"
            f"{fit.best_phase_fraction:.12g},"
            f"{fit.on_tie_line}"
        )


if __name__ == "__main__":
    main()
