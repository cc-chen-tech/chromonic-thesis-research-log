"""Check length-cutoff stability of the Chapter 5 cloud-shadow root."""

import numpy as np

from chromonic.chapter5_binodal import (
    diagnose_chapter5_cloud_shadow_length_cutoff_refinement,
)


def main() -> None:
    refinement = diagnose_chapter5_cloud_shadow_length_cutoff_refinement(
        geometric_ratio=1.0 / 3.0,
        length_cutoffs=(3, 4, 5, 6),
        initial_cloud_aggregate_density=1.600850754566132,
        initial_shadow_aggregate_densities=np.array(
            [0.42227678, 0.4752799, 0.86242522]
        ),
        grid_points=16,
        azimuth_points=32,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=1400,
        root_tolerance=2e-4,
        root_max_iterations=60,
        finite_difference_step=5e-4,
    )

    print("chapter5_length_cutoff_refinement")
    for index, point in enumerate(refinement.points):
        print(f"length_cutoff={point.length_cutoff}")
        print(f"cloud_density={point.cloud_density:.12g}")
        print(f"shadow_density={point.shadow_density:.12g}")
        print(f"parent_mean_length={point.parent_mean_length:.12g}")
        print(f"shadow_mean_length={point.shadow_mean_length:.12g}")
        print(
            "mean_length_fractionation_ratio="
            f"{point.mean_length_fractionation_ratio:.12g}"
        )
        print(
            "longest_shadow_fraction="
            f"{point.longest_shadow_fraction:.12g}"
        )
        print(
            "max_abs_residual="
            f"{point.root.result.max_abs_residual:.12g}"
        )
        print(
            "tail_enrichment_slope="
            f"{refinement.tail_enrichment_slopes[index]:.12g}"
        )
        print(
            "tail_log_ratio_margin="
            f"{refinement.tail_log_ratio_margins[index]:.12g}"
        )
        print(
            "tail_effective_length_ratio="
            f"{refinement.tail_effective_length_ratios[index]:.12g}"
        )
    print(
        "max_mean_length_fractionation_spread="
        f"{refinement.max_mean_length_fractionation_spread:.12g}"
    )
    print(f"status={refinement.status}")
    print(
        "tail_normalizability_status="
        f"{refinement.tail_normalizability_status}"
    )
    assert refinement.converged
    assert refinement.status == (
        "length_cutoff_not_converged_long_tail_dominant"
    )
    print("check=passed")


if __name__ == "__main__":
    main()
