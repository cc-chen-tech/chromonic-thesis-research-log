"""Trace the nonlinear Chapter 5 modal branch just above the P2 threshold."""

from chromonic.chapter5_residual import diagnose_chapter5_near_critical_modal_branch
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_near_critical_modal_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    print("chapter5_near_critical_modal_branch")
    print(f"critical_d_rho={diagnostic.critical_d_rho:.12g}")
    print(f"converged={diagnostic.converged}")
    print(f"max_abs_residual={diagnostic.max_abs_residual:.12g}")
    print(f"p2_linear_slope={diagnostic.p2_linear_slope:.12g}")
    print(
        "max_relative_linear_fit_error="
        f"{diagnostic.max_relative_linear_fit_error:.12g}"
    )
    print()
    print("reduced_distance\td_rho\tp2_coefficient\tlinear_fit\tmax_residual")
    for distance, d_rho, p2, fit, residual in zip(
        diagnostic.reduced_distances,
        diagnostic.d_rho_values,
        diagnostic.p2_coefficients,
        diagnostic.p2_linear_fit,
        diagnostic.max_abs_residuals,
    ):
        print(
            f"{distance:.12g}\t"
            f"{d_rho:.12g}\t"
            f"{p2:.12g}\t"
            f"{fit:.12g}\t"
            f"{residual:.12g}"
        )


if __name__ == "__main__":
    main()
