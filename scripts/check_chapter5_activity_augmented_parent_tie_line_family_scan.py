"""Check a parent-family tie-line scan across the Chapter 5 activity table."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_branch_corrector,
    diagnose_chapter5_landau_seeded_activity_augmented_binodal_phase_table,
    diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_family_scan,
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
    family = diagnose_chapter5_landau_seeded_activity_augmented_parent_tie_line_family_scan(
        table,
        target_row_index=1,
        parent_phase_fractions=(0.25, 0.5, 0.75),
    )

    print("chapter5_activity_augmented_parent_tie_line_family_scan")
    print(f"family_kind={family.family_kind}")
    print(f"target_row_index={family.target_row_index:d}")
    print(f"target_activity={family.target_activity:.12g}")
    print(f"parent_count={len(family.scans):d}")
    print(f"max_best_l2_lever_rule_residual={family.max_best_l2_lever_rule_residual:.12g}")
    print(f"max_best_abs_lever_rule_residual={family.max_best_abs_lever_rule_residual:.12g}")
    print(f"monotone_phase_fraction_recovered={family.monotone_phase_fraction_recovered}")
    print("parent_phi,best_row,best_activity,best_phi,l2_distance,max_abs_distance,on_tie")
    for parent_phi, scan in zip(family.parent_phase_fractions, family.scans):
        print(
            f"{parent_phi:.12g},"
            f"{scan.best_row_index:d},"
            f"{scan.best_activity:.12g},"
            f"{scan.best_phase_fraction:.12g},"
            f"{scan.best_l2_lever_rule_residual:.12g},"
            f"{scan.best_max_abs_lever_rule_residual:.12g},"
            f"{scan.on_any_tie_line}"
        )


if __name__ == "__main__":
    main()
