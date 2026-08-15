"""Map the Landau-seeded Chapter 5 k_N target branch to log activity."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_seeded_kN_activity_map,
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

    print("chapter5_landau_seeded_kN_activity_map")
    print(f"map_name={activity.map_name}")
    print(f"activity_name={activity.activity_name}")
    print(f"activity_min={activity.activity_min:.12g}")
    print(f"activity_max={activity.activity_max:.12g}")
    print(
        "baseline_nematic_linear_shift="
        f"{activity.baseline_nematic_linear_shift:.12g}"
    )
    print(f"activity_slope={activity.activity_slope:.12g}")
    print(f"max_reconstructed_kN_error={activity.max_reconstructed_kN_error:.12g}")
    print()
    print("reduced_distance\trequired_k_N\tactivity\treconstructed_k_N")
    for point in activity.points:
        print(
            f"{point.source.target_reduced_distance:.12g}\t"
            f"{point.source.root.nematic_linear_shift:.12g}\t"
            f"{point.activity:.12g}\t"
            f"{point.reconstructed_nematic_linear_shift:.12g}"
        )


if __name__ == "__main__":
    main()
