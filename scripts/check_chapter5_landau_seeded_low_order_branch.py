"""Trace the Landau-seeded low-order Chapter 5 k_N target branch."""

from chromonic.chapter5_residual import (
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

    print("chapter5_landau_seeded_low_order_branch")
    print(f"branch_kind={branch.branch_kind}")
    print(f"max_modal_residual={branch.max_modal_residual:.12g}")
    print(f"max_projected_mu_gap={branch.max_projected_mu_gap:.12g}")
    print(f"max_full_length_mu_gap={branch.max_full_length_mu_gap:.12g}")
    print(f"linear_shift_slope={branch.linear_shift_slope:.12g}")
    print(
        "max_relative_linear_shift_fit_error="
        f"{branch.max_relative_linear_shift_fit_error:.12g}"
    )
    print(
        "linear_shift_affine_coefficients="
        f"{branch.linear_shift_affine_coefficients[0]:.12g},"
        f"{branch.linear_shift_affine_coefficients[1]:.12g}"
    )
    print(
        "max_relative_affine_shift_fit_error="
        f"{branch.max_relative_affine_shift_fit_error:.12g}"
    )
    print()
    print(
        "reduced_distance\td_rho\taggregate_density\t"
        "required_k_N\tlinear_fit\taffine_fit\tfractionation_ratio"
    )
    for index, (point, required_shift, fit, fractionation) in enumerate(
        zip(
            branch.points,
            branch.required_nematic_linear_shifts,
            branch.linear_shift_fit,
            branch.fractionation_ratios,
        )
    ):
        print(
            f"{point.target_reduced_distance:.12g}\t"
            f"{point.d_rho:.12g}\t"
            f"{point.root.aggregate_density:.12g}\t"
            f"{required_shift:.12g}\t"
            f"{fit:.12g}\t"
            f"{branch.linear_shift_affine_fit[index]:.12g}\t"
            f"{fractionation:.12g}"
        )


if __name__ == "__main__":
    main()
