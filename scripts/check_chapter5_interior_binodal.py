"""Reproduce the finite-fraction Chapter 5 interior binodal."""

import numpy as np

from chromonic.chapter5_binodal import (
    continue_chapter5_interior_binodal,
    solve_chapter5_interior_binodal_root,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=16)
    lengths = np.array([1.0, 2.0, 3.0])
    parent_probabilities = np.array([0.6, 0.3, 0.1])
    common = dict(
        grid=grid,
        lengths=lengths,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=800,
        root_tolerance=2e-4,
        max_iterations=30,
        finite_difference_step=5e-4,
        azimuth_points=32,
    )
    initial_fraction = 0.07175
    initial = solve_chapter5_interior_binodal_root(
        parent_aggregate_densities=1.42 * parent_probabilities,
        initial_log_nematic_aggregate_densities=np.log(
            1.57498090395
            * np.array([0.223373840646, 0.309354145169, 0.467272014185])
        ),
        initial_nematic_fraction_logit=np.log(
            initial_fraction / (1.0 - initial_fraction)
        ),
        **common,
    )
    parent_path = tuple(
        total * parent_probabilities
        for total in (1.44, 1.48, 1.54, 1.58)
    )
    continuation = continue_chapter5_interior_binodal(
        parent_path=parent_path,
        initial_root=initial,
        **common,
    )

    print("chapter5_interior_binodal")
    all_roots = (initial,) + tuple(point.root for point in continuation.points)
    all_parents = (1.42 * parent_probabilities,) + parent_path
    for parent, root in zip(all_parents, all_roots):
        result = root.result
        isotropic_probabilities = (
            result.isotropic_aggregate_densities
            / result.isotropic.aggregate_density
        )
        nematic_probabilities = (
            result.nematic_aggregate_densities
            / result.nematic.state.aggregate_density
        )
        print(f"parent_total_density={np.sum(parent):.12g}")
        print(f"nematic_fraction={result.nematic_fraction:.12g}")
        print(f"isotropic_density={result.isotropic.aggregate_density:.12g}")
        print(f"nematic_density={result.nematic.state.aggregate_density:.12g}")
        print(
            "isotropic_length_probabilities="
            + ",".join(f"{value:.12g}" for value in isotropic_probabilities)
        )
        print(
            "nematic_length_probabilities="
            + ",".join(f"{value:.12g}" for value in nematic_probabilities)
        )
        print(
            "mean_length_fractionation_ratio="
            f"{result.mean_length_fractionation_ratio:.12g}"
        )
        print(
            "chemical_potential_residuals="
            + ",".join(
                f"{value:.12g}" for value in result.chemical_potential_residuals
            )
        )
        print(f"pressure_residual={result.pressure_residual:.12g}")
        print(
            "max_abs_lever_rule_residual="
            f"{result.max_abs_lever_rule_residual:.12g}"
        )
        print(
            "nematic_order_parameters="
            + ",".join(
                f"{value:.12g}" for value in result.nematic.state.order_parameters
            )
        )
    print(f"continuation_status={continuation.status}")

    assert initial.converged
    assert continuation.converged
    assert continuation.points[-1].root.result.nematic_fraction > 0.08
    assert continuation.points[-1].mean_length_fractionation_ratio > 1.5
    print("check=passed")


if __name__ == "__main__":
    main()
