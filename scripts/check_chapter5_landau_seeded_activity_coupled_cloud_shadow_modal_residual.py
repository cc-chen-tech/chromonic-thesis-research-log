"""Assemble the coupled cloud-shadow/modal residual for the activity boundary."""

import numpy as np

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update,
    diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap,
    diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed,
    diagnose_chapter5_landau_seeded_activity_parent_binodal_seed,
    diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_continuation_tangent,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_correction,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction,
    diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay,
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


def _source_low_order_diagnostic(seed_point):
    source = seed_point
    while not hasattr(source, "modal_root"):
        source = source.source
    return source


def _single_phase_diagnostics(low_order, grid):
    isotropic_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
    )
    isotropic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=np.full_like(grid.nodes, isotropic_branch.isotropic_field),
        beta_lambda_1=isotropic_branch.beta_lambda_1,
        azimuth_points=192,
    )
    nematic = diagnose_chapter5_single_phase_free_energy(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=low_order.d_rho,
        lmax=12,
        field=low_order.modal_root.residual.field,
        beta_lambda_1=low_order.modal_root.beta_lambda_1,
        azimuth_points=192,
    )
    return isotropic, nematic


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

    interval = tangent.intervals[1]
    midpoint = diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(
        tangent,
        target_activity=float(np.sqrt(interval.start.activity * interval.end.activity)),
        interval_index=1,
    )
    low_order = _source_low_order_diagnostic(interval.end.source)
    isotropic, nematic = _single_phase_diagnostics(low_order, grid)
    replayed = diagnose_chapter5_landau_seeded_activity_parent_log_state_residual_replay(
        midpoint,
        isotropic_diagnostic=isotropic,
        nematic_diagnostic=nematic,
    )
    correction = diagnose_chapter5_landau_seeded_activity_parent_log_state_correction(
        replayed,
        isotropic_diagnostic=isotropic,
        nematic_diagnostic=nematic,
        tolerance=1e-7,
        max_iterations=15,
    )
    boundary = diagnose_chapter5_landau_seeded_activity_parent_cloud_shadow_boundary(
        correction
    )
    gap = diagnose_chapter5_landau_seeded_activity_cloud_shadow_stationarity_gap(
        boundary
    )
    update = diagnose_chapter5_landau_seeded_activity_cloud_shadow_modal_update(
        gap,
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        degrees=(0, 2, 4, 6),
        azimuth_points=192,
        tolerance=1e-9,
        max_iterations=20,
    )
    residual = diagnose_chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual(
        update
    )

    print("chapter5_landau_seeded_activity_coupled_cloud_shadow_modal_residual")
    print(f"residual_kind={residual.residual_kind}")
    print(f"cloud_phase={residual.cloud_phase}")
    print(f"shadow_phase={residual.shadow_phase}")
    print(f"cloud_shadow_residual_size={residual.cloud_shadow_residual_size}")
    print(f"modal_residual_size={residual.modal_residual_size}")
    print(f"cloud_stationarity_size={residual.cloud_stationarity_size}")
    print(f"shadow_stationarity_size={residual.shadow_stationarity_size}")
    print(f"residual_vector_size={residual.residual_vector.size}")
    print(f"max_abs_cloud_shadow_residual={residual.max_abs_cloud_shadow_residual:.12g}")
    print(f"max_abs_modal_residual={residual.max_abs_modal_residual:.12g}")
    print(f"max_abs_stationarity_residual={residual.max_abs_stationarity_residual:.12g}")
    print(f"max_abs_residual={residual.max_abs_residual:.12g}")
    print(f"cloud_shadow_pressure_residual={residual.cloud_shadow_pressure_residual:.12g}")
    print(f"next_problem={residual.next_problem}")


if __name__ == "__main__":
    main()
