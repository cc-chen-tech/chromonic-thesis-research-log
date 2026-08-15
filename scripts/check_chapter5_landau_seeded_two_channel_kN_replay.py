"""Replay Chapter 5 k_N as baseline plus counterion-release channels."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_counterion_equivalent,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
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

    print("chapter5_landau_seeded_two_channel_kN_replay")
    print(f"replay_kind={replay.replay_kind}")
    print(f"baseline_nematic_linear_shift={replay.baseline_nematic_linear_shift:.12g}")
    print(
        "effective_released_counterions_per_monomer="
        f"{replay.effective_released_counterions_per_monomer:.12g}"
    )
    print(f"max_replayed_residual={replay.max_replayed_residual:.12g}")
    print(f"max_pressure_residual={replay.max_pressure_residual:.12g}")
    print(
        "max_baseline_channel_pressure="
        f"{replay.max_baseline_channel_pressure:.12g}"
    )
    print(f"max_release_channel_pressure={replay.max_release_channel_pressure:.12g}")
    print()
    print(
        "reduced_distance\tactivity\tbaseline_k_N\trelease_k_N\t"
        "total_k_N\tmax_residual"
    )
    for point in replay.points:
        source = point.source.source
        print(
            f"{source.target_reduced_distance:.12g}\t"
            f"{point.source.activity:.12g}\t"
            f"{point.baseline_nematic_linear_shift:.12g}\t"
            f"{point.release_nematic_linear_shift:.12g}\t"
            f"{point.total_nematic_linear_shift:.12g}\t"
            f"{point.max_replayed_residual:.12g}"
        )


if __name__ == "__main__":
    main()
