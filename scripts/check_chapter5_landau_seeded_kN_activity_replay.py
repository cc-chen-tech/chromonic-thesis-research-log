"""Replay the Landau-seeded k_N activity map as a molecular free-energy term."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_kN_activity_map,
    diagnose_chapter5_landau_seeded_kN_activity_replay,
    diagnose_chapter5_landau_seeded_low_order_coexistence_branch,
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
    replay = diagnose_chapter5_landau_seeded_kN_activity_replay(activity)

    print("chapter5_landau_seeded_kN_activity_replay")
    print(f"replay_kind={replay.replay_kind}")
    print(f"activity_name={activity.activity_name}")
    print(f"baseline_nematic_linear_shift={activity.baseline_nematic_linear_shift:.12g}")
    print(f"activity_slope={activity.activity_slope:.12g}")
    print(f"max_replayed_residual={replay.max_replayed_residual:.12g}")
    print(f"max_pressure_residual={replay.max_pressure_residual:.12g}")
    print(f"max_global_molecule_residual={replay.max_global_molecule_residual:.12g}")
    print(f"max_phase_fraction_residual={replay.max_phase_fraction_residual:.12g}")
    print()
    print(
        "reduced_distance\tactivity\treplayed_k_N\t"
        "max_residual\tpressure_residual\tmu_gap"
    )
    for point in replay.points:
        source = point.source.source
        residual = point.residual
        print(
            f"{source.target_reduced_distance:.12g}\t"
            f"{point.source.activity:.12g}\t"
            f"{point.replayed_nematic_linear_shift:.12g}\t"
            f"{point.max_replayed_residual:.12g}\t"
            f"{residual.pressure_residual:.12g}\t"
            f"{residual.max_chemical_potential_residual:.12g}"
        )


if __name__ == "__main__":
    main()
