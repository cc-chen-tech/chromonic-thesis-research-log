"""Print activity secant tangents for parent-binodal log-state seeds."""

from chromonic.chapter5_residual import (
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

    print("chapter5_landau_seeded_activity_parent_continuation_tangent")
    print(f"tangent_kind={tangent.tangent_kind}")
    print(
        "max_endpoint_state_reconstruction_error="
        f"{tangent.max_endpoint_state_reconstruction_error:.12g}"
    )
    print(
        "max_endpoint_residual_reconstruction_error="
        f"{tangent.max_endpoint_residual_reconstruction_error:.12g}"
    )
    print(f"max_abs_state_tangent={tangent.max_abs_state_tangent:.12g}")
    print(f"max_abs_residual_tangent={tangent.max_abs_residual_tangent:.12g}")
    print()
    print(
        "activity_start\tactivity_end\tdelta_log_activity\tstate_size\t"
        "fractionation_tangent\taggregate_density_tangent\tstate_error"
    )
    for interval in tangent.intervals:
        print(
            f"{interval.start.activity:.12g}\t"
            f"{interval.end.activity:.12g}\t"
            f"{interval.delta_log_activity:.12g}\t"
            f"{interval.state_tangent.size}\t"
            f"{interval.fractionation_tangent:.12g}\t"
            f"{interval.aggregate_density_tangent:.12g}\t"
            f"{interval.endpoint_state_reconstruction_error:.12g}"
        )


if __name__ == "__main__":
    main()
