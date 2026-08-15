"""Check one-latent cloud points against aggregate-length cutoff refinement."""

import numpy as np

from chromonic.chapter5_residual import (
    compare_chapter5_modal_branch_free_energy,
    diagnose_chapter5_one_latent_cloud_point_length_refinement,
    solve_chapter5_modal_branch,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid


def _comparison_for_lmax(
    lmax: int,
    d_rho_values: tuple[float, ...],
    grid_points: int,
    beta: float,
    stacking_energy: float,
    max_degree: int,
    initial_p2: float,
    azimuth_points: int,
):
    grid = axisymmetric_grid(num_points=grid_points)
    first_branch = diagnose_chapter5_p2_isotropic_branch(
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho=d_rho_values[0],
        lmax=lmax,
    )
    initial_coefficients = np.zeros(max_degree // 2 + 1)
    initial_coefficients[0] = first_branch.isotropic_field
    initial_coefficients[1] = initial_p2
    modal_branch = solve_chapter5_modal_branch(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        d_rho_values=d_rho_values,
        lmax=lmax,
        max_degree=max_degree,
        initial_coefficients=initial_coefficients,
        initial_beta_lambda_1=first_branch.beta_lambda_1,
        azimuth_points=azimuth_points,
        tolerance=1e-10,
        max_root_iterations=16,
    )
    comparison = compare_chapter5_modal_branch_free_energy(
        grid=grid,
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=lmax,
        branch=modal_branch,
        azimuth_points=azimuth_points,
    )
    return modal_branch, comparison


def main() -> None:
    beta = 1.0
    stacking_energy = 1.4
    factors = (1.2, 1.3, 1.4, 1.5)
    candidate_lmax = 12
    reference_lmax = 14
    grid_points = 32
    max_degree = 8
    aggregate_density = 2.0
    nematic_fraction = 0.5
    quadratic_coefficient = 0.004
    initial_p2 = 0.04
    azimuth_points = 128

    critical = solve_chapter5_critical_p2_d_rho(
        beta=beta,
        stacking_energy=stacking_energy,
        lmax=reference_lmax,
    )
    d_rho_values = tuple(factor * critical.d_rho for factor in factors)
    candidate_branch, candidate_comparison = _comparison_for_lmax(
        lmax=candidate_lmax,
        d_rho_values=d_rho_values,
        grid_points=grid_points,
        beta=beta,
        stacking_energy=stacking_energy,
        max_degree=max_degree,
        initial_p2=initial_p2,
        azimuth_points=azimuth_points,
    )
    reference_branch, reference_comparison = _comparison_for_lmax(
        lmax=reference_lmax,
        d_rho_values=d_rho_values,
        grid_points=grid_points,
        beta=beta,
        stacking_energy=stacking_energy,
        max_degree=max_degree,
        initial_p2=initial_p2,
        azimuth_points=azimuth_points,
    )
    refinement = diagnose_chapter5_one_latent_cloud_point_length_refinement(
        reference_comparison=reference_comparison,
        candidate_comparison=candidate_comparison,
        beta=beta,
        base_stacking_energy=stacking_energy,
        nematic_molecular_excess_quadratic_coefficient=quadratic_coefficient,
        aggregate_density=aggregate_density,
        nematic_fraction=nematic_fraction,
        candidate_lmax=candidate_lmax,
        reference_lmax=reference_lmax,
    )

    print("chapter5_one_latent_cloud_point_length_refinement")
    print(f"beta={beta}")
    print(f"base_stacking_energy={stacking_energy}")
    print(f"critical_reference_lmax={reference_lmax}")
    print(f"critical_d_rho={critical.d_rho:.12g}")
    print(f"grid_points={grid_points}")
    print(f"max_degree={max_degree}")
    print(f"candidate_lmax={candidate_lmax}")
    print(f"reference_lmax={reference_lmax}")
    print(f"candidate_branch_converged={candidate_branch.converged}")
    print(f"reference_branch_converged={reference_branch.converged}")
    print(f"interior_point_count={len(refinement.points)}")
    print(f"max_cloud_density_error={refinement.max_cloud_density_error:.12g}")
    print(f"max_shadow_density_error={refinement.max_shadow_density_error:.12g}")
    print(f"max_latent_coordinate_error={refinement.max_latent_coordinate_error:.12g}")
    print(
        "max_fractionation_ratio_error="
        f"{refinement.max_fractionation_ratio_error:.12g}"
    )
    print()
    print(
        "d_rho\tcloud_density_error\tshadow_density_error\t"
        "latent_coordinate_error\tfractionation_ratio_error\t"
        "candidate_residual\treference_residual"
    )
    for point in refinement.points:
        print(
            f"{point.d_rho:.12g}\t"
            f"{point.cloud_density_error:.12g}\t"
            f"{point.shadow_density_error:.12g}\t"
            f"{point.latent_coordinate_error:.12g}\t"
            f"{point.fractionation_ratio_error:.12g}\t"
            f"{point.candidate_root.max_abs_residual:.12g}\t"
            f"{point.reference_root.max_abs_residual:.12g}"
        )


if __name__ == "__main__":
    main()
