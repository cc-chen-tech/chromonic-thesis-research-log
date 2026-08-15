"""Check angular-grid stability of the Chapter 5 interior binodal."""

import numpy as np

from chromonic.chapter5_binodal import (
    diagnose_chapter5_interior_grid_refinement,
)


def main() -> None:
    refinement = diagnose_chapter5_interior_grid_refinement(
        lengths=np.array([1.0, 2.0, 3.0]),
        parent_aggregate_densities=1.58 * np.array([0.6, 0.3, 0.1]),
        initial_nematic_aggregate_densities=(
            1.75725146803
            * np.array([0.232577244755, 0.351436910873, 0.415985844372])
        ),
        initial_nematic_fraction=0.0881510468328,
        angular_refinements=((16, 32), (24, 64), (32, 96)),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=2e-7,
        odf_max_iterations=1600,
        root_tolerance=5e-5,
        root_max_iterations=30,
        finite_difference_step=3e-4,
    )

    print("chapter5_interior_grid_refinement")
    for point in refinement.points:
        print(f"grid={point.grid_points},{point.azimuth_points}")
        print(f"nematic_fraction={point.nematic_fraction:.12g}")
        print(
            "isotropic_length_probabilities="
            + ",".join(
                f"{value:.12g}"
                for value in point.isotropic_length_probabilities
            )
        )
        print(
            "nematic_length_probabilities="
            + ",".join(
                f"{value:.12g}"
                for value in point.nematic_length_probabilities
            )
        )
        print(
            "mean_length_fractionation_ratio="
            f"{point.mean_length_fractionation_ratio:.12g}"
        )
        print(
            "max_abs_residual="
            f"{point.root.result.max_abs_residual:.12g}"
        )
    print(
        "max_nematic_fraction_spread="
        f"{refinement.max_nematic_fraction_spread:.12g}"
    )
    print(
        "max_mean_length_fractionation_spread="
        f"{refinement.max_mean_length_fractionation_spread:.12g}"
    )
    print(
        "max_isotropic_composition_spread="
        f"{refinement.max_isotropic_composition_spread:.12g}"
    )
    print(
        "max_nematic_composition_spread="
        f"{refinement.max_nematic_composition_spread:.12g}"
    )
    print(
        "max_abs_lever_rule_residual="
        f"{refinement.max_abs_lever_rule_residual:.12g}"
    )
    print(f"status={refinement.status}")
    assert refinement.converged
    assert refinement.status == "angular_grid_refinement_stable"
    print("check=passed")


if __name__ == "__main__":
    main()
