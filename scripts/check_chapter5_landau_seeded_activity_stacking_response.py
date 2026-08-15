"""Replay the full Landau-seeded k_N(a) as an activity-dependent stacking law."""

from chromonic.chapter5_residual import (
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
    beta = 1.0
    base_stacking_energy = 1.4
    grid = axisymmetric_grid(num_points=56)
    branch = diagnose_chapter5_landau_seeded_low_order_coexistence_branch(
        grid=grid,
        beta=beta,
        stacking_energy=base_stacking_energy,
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
        beta=beta,
        base_stacking_energy=base_stacking_energy,
    )
    response = diagnose_chapter5_landau_seeded_activity_stacking_response(baseline)

    print("chapter5_landau_seeded_activity_stacking_response")
    print(f"response_kind={response.response_kind}")
    print(f"activity_name={response.activity_name}")
    print(f"activity_reference={response.activity_reference:.12g}")
    print(f"baseline_stacking_shift={response.baseline_stacking_shift:.12g}")
    print(f"log_activity_stacking_slope={response.log_activity_stacking_slope:.12g}")
    print(f"max_total_shift_error={response.max_total_shift_error:.12g}")
    print(f"max_abs_pressure_shift={response.max_abs_pressure_shift:.12g}")
    print(f"max_replayed_residual={response.max_replayed_residual:.12g}")
    print()
    print(
        "reduced_distance\tactivity\tlog_activity_ratio\t"
        "delta_J_eff_N\tJ_eff_N\tbeta_delta_J_eff_N\t"
        "pressure_shift\tmax_shift_error"
    )
    for point in response.points:
        source = point.source.source.source.source
        print(
            f"{source.target_reduced_distance:.12g}\t"
            f"{point.activity:.12g}\t"
            f"{point.log_activity_ratio:.12g}\t"
            f"{point.effective_stacking_energy_shift:.12g}\t"
            f"{point.effective_stacking_energy:.12g}\t"
            f"{point.beta_effective_stacking_shift:.12g}\t"
            f"{point.pressure_shift:.12g}\t"
            f"{point.max_total_shift_error:.12g}"
        )


if __name__ == "__main__":
    main()
