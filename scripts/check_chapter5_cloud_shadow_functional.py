"""Reproduce the derivative-consistent Chapter 5 cloud-shadow closure."""

import numpy as np

from chromonic.chapter5_binodal import (
    continue_chapter5_cloud_shadow_parent_path,
    solve_chapter5_cloud_shadow_root,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    monodisperse = solve_chapter5_cloud_shadow_root(
        grid=axisymmetric_grid(num_points=32),
        lengths=np.array([1.0]),
        parent_length_probabilities=np.array([1.0]),
        initial_log_cloud_aggregate_density=np.log(4.1),
        initial_log_shadow_aggregate_densities=np.log(np.array([4.6])),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=2000,
        root_tolerance=5e-6,
        max_iterations=16,
        finite_difference_step=5e-4,
        azimuth_points=96,
    )
    mono = monodisperse.result
    print("chapter5_cloud_shadow_functional")
    print(f"monodisperse_cloud_density={mono.cloud_aggregate_density:.12g}")
    print(
        "monodisperse_shadow_density="
        f"{mono.shadow.state.aggregate_density:.12g}"
    )
    print(
        "monodisperse_shadow_order_parameter="
        f"{mono.maximum_shadow_order_parameter:.12g}"
    )
    print(
        "monodisperse_chemical_potential_residual="
        f"{mono.chemical_potential_residuals[0]:.12g}"
    )
    print(f"monodisperse_pressure_residual={mono.pressure_residual:.12g}")
    print(
        "monodisperse_odf_residual="
        f"{mono.shadow.state.max_odf_residual:.12g}"
    )

    start = np.array([0.98, 0.015, 0.005])
    target = np.array([0.6, 0.3, 0.1])
    parent_path = tuple(
        (1.0 - value) * start + value * target
        for value in np.linspace(0.0, 1.0, 11)
    )
    continuation = continue_chapter5_cloud_shadow_parent_path(
        grid=axisymmetric_grid(num_points=16),
        lengths=np.array([1.0, 2.0, 3.0]),
        parent_path=parent_path,
        initial_log_cloud_aggregate_density=np.log(3.1),
        initial_log_shadow_aggregate_densities=np.log(
            np.array([1.44180215, 0.27379977, 1.60637655])
        ),
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=800,
        root_tolerance=2e-4,
        root_max_iterations=30,
        finite_difference_step=5e-4,
        azimuth_points=32,
    )
    final = continuation.points[-1]
    result = final.root.result
    print(f"parent_path_points={len(continuation.points)}")
    print(
        "target_parent_length_probabilities="
        + ",".join(
            f"{value:.12g}" for value in final.parent_length_probabilities
        )
    )
    print(f"target_cloud_density={result.cloud_aggregate_density:.12g}")
    print(
        "target_shadow_density="
        f"{result.shadow.state.aggregate_density:.12g}"
    )
    print(
        "target_shadow_length_probabilities="
        + ",".join(
            f"{value:.12g}" for value in final.shadow_length_probabilities
        )
    )
    print(
        "target_enrichment_ratios="
        + ",".join(f"{value:.12g}" for value in final.enrichment_ratios)
    )
    print(f"target_cloud_mean_length={final.cloud_mean_length:.12g}")
    print(f"target_shadow_mean_length={final.shadow_mean_length:.12g}")
    print(
        "target_mean_length_fractionation_ratio="
        f"{final.mean_length_fractionation_ratio:.12g}"
    )
    print(
        "target_chemical_potential_residuals="
        + ",".join(
            f"{value:.12g}" for value in result.chemical_potential_residuals
        )
    )
    print(f"target_pressure_residual={result.pressure_residual:.12g}")
    print(
        "target_shadow_order_parameters="
        + ",".join(
            f"{value:.12g}" for value in result.shadow.state.order_parameters
        )
    )
    print(
        "target_shadow_odf_residual="
        f"{result.shadow.state.max_odf_residual:.12g}"
    )
    print(f"continuation_status={continuation.status}")

    assert monodisperse.converged
    assert continuation.converged
    assert final.mean_length_fractionation_ratio > 1.4
    assert final.shadow_length_probabilities[-1] > 0.45
    print("check=passed")


if __name__ == "__main__":
    main()
