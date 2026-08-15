"""Print the split derivative ledger for the Chapter 5 two-channel k_N replay."""

from chromonic.chapter5_residual import (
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

    print("chapter5_landau_seeded_two_channel_kN_derivative_ledger")
    print(f"ledger_kind={ledger.ledger_kind}")
    print(f"max_combined_shift_error={ledger.max_combined_shift_error:.12g}")
    print(f"max_abs_pressure_shift={ledger.max_abs_pressure_shift:.12g}")
    print()
    print(
        "reduced_distance\tactivity\tbaseline_f\trelease_f\tcombined_f\t"
        "baseline_pressure\trelease_pressure\tcombined_pressure"
    )
    for point in ledger.points:
        source = point.source.source.source
        print(
            f"{source.target_reduced_distance:.12g}\t"
            f"{point.source.source.activity:.12g}\t"
            f"{point.baseline_contribution.free_energy_density:.12g}\t"
            f"{point.release_contribution.free_energy_density:.12g}\t"
            f"{point.combined_free_energy_density:.12g}\t"
            f"{point.baseline_contribution.pressure_shift:.12g}\t"
            f"{point.release_contribution.pressure_shift:.12g}\t"
            f"{point.combined_pressure_shift:.12g}"
        )


if __name__ == "__main__":
    main()
