"""Check the symmetry-restored Chapter 5 asymptotic Landau branch."""

from chromonic.chapter5_residual import (
    diagnose_chapter5_landau_asymptotic_branch,
    diagnose_chapter5_landau_reduced_amplitude_branch,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    common = dict(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    windows = (
        (5e-5, 1e-4, 2e-4, 4e-4),
        (1e-4, 2e-4, 4e-4, 8e-4),
        (2e-4, 4e-4, 8e-4, 1.6e-3),
        (4e-4, 8e-4, 1.6e-3, 3.2e-3),
    )
    diagnostics = tuple(
        diagnose_chapter5_landau_asymptotic_branch(
            fixed_amplitudes=window,
            **common,
        )
        for window in windows
    )
    historical = diagnose_chapter5_landau_reduced_amplitude_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    reference = diagnostics[0]
    print("chapter5_landau_asymptotic_branch")
    print(f"critical_d_rho={reference.derivative.critical_d_rho:.12g}")
    print(f"kernel_projection_kind={reference.kernel_projection_kind}")
    print(
        "isotropic_quadrature_baseline="
        f"{reference.max_abs_isotropic_baseline_residual:.12g}"
    )
    print(
        "derivative_linear_coefficient="
        f"{reference.derivative_linear_coefficient:.12g}"
    )
    print(
        "derivative_quadratic_coefficient="
        f"{reference.derivative_quadratic_coefficient:.12g}"
    )
    print(
        "historical_unregularized_b2="
        f"{historical.quadratic_coefficient_target:.12g}"
    )
    for diagnostic in diagnostics:
        print(
            "window="
            + ",".join(
                f"{amplitude:.12g}"
                for amplitude in diagnostic.fixed_amplitudes
            )
        )
        print(
            "reduced_slopes="
            + ",".join(
                f"{slope:.12g}" for slope in diagnostic.reduced_slopes
            )
        )
        print(
            "fit_b1_b2="
            f"{diagnostic.fitted_linear_coefficient:.12g},"
            f"{diagnostic.fitted_quadratic_coefficient:.12g}"
        )
        print(
            "derivative_anchored_b2="
            f"{diagnostic.derivative_anchored_quadratic_coefficient:.12g}"
        )
        print(
            "fitted_to_derivative_b2_relative_error="
            f"{diagnostic.fitted_to_derivative_quadratic_relative_error:.12g}"
        )
        print(
            "max_abs_physical_residual="
            f"{diagnostic.max_abs_physical_residual:.12g}"
        )
        print(f"branch_selection_status={diagnostic.branch_selection_status}")
        print(
            "quadratic_coefficient_status="
            f"{diagnostic.quadratic_coefficient_status}"
        )

    assert all(diagnostic.converged for diagnostic in diagnostics)
    assert all(
        diagnostic.branch_selection_status == "critical_branch_selected"
        for diagnostic in diagnostics
    )
    assert abs(
        diagnostics[0].fitted_quadratic_coefficient
        - diagnostics[1].fitted_quadratic_coefficient
    ) < 0.02
    assert reference.fitted_to_derivative_quadratic_relative_error < 0.001
    print("check=passed")


if __name__ == "__main__":
    main()
