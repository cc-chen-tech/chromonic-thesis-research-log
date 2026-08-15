"""Compare local and predictor-corrected activity continuation diagnostics."""

import numpy as np

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_bidirectional_predictor_corrected_scaled_cloud_shadow_modal_continuation,
    diagnose_chapter5_landau_seeded_activity_dense_binodal_fractionation_table,
    diagnose_chapter5_landau_seeded_activity_dense_predictor_corrected_scaled_cloud_shadow_modal_continuation,
    diagnose_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation,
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


def _activity_tangent():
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
    return grid, tangent


def _print_continuation(label, continuation) -> None:
    print(label)
    print(f"continuation_kind={continuation.continuation_kind}")
    if continuation.attempted_interval_indices:
        print(
            "attempted_interval_indices="
            + ",".join(str(value) for value in continuation.attempted_interval_indices)
        )
    if continuation.rejected_interval_indices:
        print(
            "rejected_interval_indices="
            + ",".join(str(value) for value in continuation.rejected_interval_indices)
        )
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
            f"initial_source={point.iteration.initial_state_source}\t"
            f"converged={int(point.iteration.converged)}\t"
            f"final_scaled={point.final_scaled_residual:.12g}\t"
            f"fractionation={point.fractionation_ratio:.12g}\t"
            f"cloud_mean={point.cloud_mean_length:.12g}\t"
            f"shadow_mean={point.shadow_mean_length:.12g}\t"
            f"cloud_shadow_residual={point.final_max_abs_cloud_shadow_residual:.12g}\t"
            f"stationarity_residual={point.final_max_abs_stationarity_residual:.12g}"
        )
    print(f"next_problem={continuation.next_problem}")


def _print_binodal_table(table) -> None:
    print("dense_binodal_fractionation_table")
    print(f"table_kind={table.table_kind}")
    print(
        "attempted_interval_indices="
        + ",".join(str(value) for value in table.attempted_interval_indices)
    )
    if table.rejected_interval_indices:
        print(
            "rejected_interval_indices="
            + ",".join(str(value) for value in table.rejected_interval_indices)
        )
    print(f"row_count={len(table.rows)}")
    print(
        "activity_values="
        + ",".join(f"{value:.12g}" for value in table.activity_values)
    )
    print(
        "fractionation_ratios="
        + ",".join(f"{value:.12g}" for value in table.fractionation_ratios)
    )
    print(
        "isotropic_mean_lengths="
        + ",".join(f"{value:.12g}" for value in table.isotropic_mean_lengths)
    )
    print(
        "nematic_mean_lengths="
        + ",".join(f"{value:.12g}" for value in table.nematic_mean_lengths)
    )
    print(f"max_final_scaled_residual={table.max_final_scaled_residual:.12g}")
    for row in table.rows:
        print(
            "binodal_row\t"
            f"interval={row.interval_index}\t"
            f"activity={row.activity:.12g}\t"
            f"I_total_aggregate={np.sum(row.isotropic_aggregate_densities):.12g}\t"
            f"N_total_aggregate={np.sum(row.nematic_aggregate_densities):.12g}\t"
            f"I_mean={row.isotropic_mean_length:.12g}\t"
            f"N_mean={row.nematic_mean_length:.12g}\t"
            f"fractionation={row.fractionation_ratio:.12g}\t"
            f"final_scaled={row.final_scaled_residual:.12g}\t"
            f"cloud_shadow_residual={row.final_max_abs_cloud_shadow_residual:.12g}\t"
            f"stationarity_residual={row.final_max_abs_stationarity_residual:.12g}"
        )
    print(f"next_problem={table.next_problem}")


def main() -> None:
    grid, tangent = _activity_tangent()
    kwargs = dict(
        tangent=tangent,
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
    local = (
        diagnose_chapter5_landau_seeded_activity_iterated_scaled_cloud_shadow_modal_continuation(
            **kwargs
        )
    )
    predictor = diagnose_chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        **kwargs
    )
    dense = diagnose_chapter5_landau_seeded_activity_dense_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent=tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=5,
    )
    table = diagnose_chapter5_landau_seeded_activity_dense_binodal_fractionation_table(
        dense
    )
    recovered = diagnose_chapter5_landau_seeded_activity_bidirectional_predictor_corrected_scaled_cloud_shadow_modal_continuation(
        tangent=tangent,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        finite_difference_step=1e-6,
        max_iterations=6,
    )
    recovered_table = diagnose_chapter5_landau_seeded_activity_dense_binodal_fractionation_table(
        recovered
    )

    print(
        "chapter5_landau_seeded_activity_predictor_corrected_scaled_cloud_shadow_modal_continuation"
    )
    _print_continuation("local_continuation", local)
    _print_continuation("predictor_corrected_continuation", predictor)
    _print_continuation("dense_predictor_corrected_continuation", dense)
    _print_binodal_table(table)
    _print_continuation("bidirectional_predictor_corrected_continuation", recovered)
    _print_binodal_table(recovered_table)
    ratios = np.divide(
        predictor.fractionation_ratios,
        local.fractionation_ratios,
        out=np.ones_like(predictor.fractionation_ratios),
        where=local.fractionation_ratios != 0.0,
    )
    print(
        "predictor_over_local_fractionation_ratios="
        + ",".join(f"{value:.12g}" for value in ratios)
    )
    print(
        "scaled_residual_improvement="
        f"{local.max_final_scaled_residual - predictor.max_final_scaled_residual:.12g}"
    )
    print(
        "dense_max_final_scaled_residual="
        f"{dense.max_final_scaled_residual:.12g}"
    )
    print(
        "bidirectional_max_final_scaled_residual="
        f"{recovered.max_final_scaled_residual:.12g}"
    )


if __name__ == "__main__":
    main()
