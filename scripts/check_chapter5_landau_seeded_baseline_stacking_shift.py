"""Map the Landau-seeded baseline k_N channel to an effective stacking shift."""

from chromonic.chapter5_residual import (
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
    stacking = diagnose_chapter5_landau_seeded_baseline_stacking_shift(
        ledger,
        beta=beta,
        base_stacking_energy=base_stacking_energy,
    )

    print("chapter5_landau_seeded_baseline_stacking_shift")
    print(f"mechanism_kind={stacking.mechanism_kind}")
    print(f"beta={stacking.beta:.12g}")
    print(f"base_stacking_energy={stacking.base_stacking_energy:.12g}")
    print(f"beta_effective_stacking_shift={stacking.beta_effective_stacking_shift:.12g}")
    print(f"effective_stacking_energy_shift={stacking.effective_stacking_energy_shift:.12g}")
    print(f"effective_stacking_energy={stacking.effective_stacking_energy:.12g}")
    print(f"max_baseline_shift_error={stacking.max_baseline_shift_error:.12g}")
    print(f"max_abs_pressure_shift={stacking.max_abs_pressure_shift:.12g}")
    print()
    print(
        "reduced_distance\tactivity\tstacking_free_energy_density\t"
        "stacking_pressure\tmax_shift_error"
    )
    for point in stacking.points:
        source = point.source.source.source.source
        print(
            f"{source.target_reduced_distance:.12g}\t"
            f"{point.source.source.source.activity:.12g}\t"
            f"{point.stacking_contribution.free_energy_density:.12g}\t"
            f"{point.pressure_shift:.12g}\t"
            f"{point.max_baseline_shift_error:.12g}"
        )


if __name__ == "__main__":
    main()
