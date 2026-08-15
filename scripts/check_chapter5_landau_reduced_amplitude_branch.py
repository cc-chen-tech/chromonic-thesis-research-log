"""Check the Chapter 5 fixed-amplitude reduced Landau branch."""

from chromonic.chapter5_residual import diagnose_chapter5_landau_reduced_amplitude_branch
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_reduced_amplitude_branch(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(0.0005, 0.0014, 0.0027, 0.0054),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    print("chapter5_landau_reduced_amplitude_branch")
    print(f"critical_d_rho={diagnostic.derivative.critical_d_rho:.12g}")
    print(f"converged={diagnostic.converged}")
    print(f"max_abs_residual={diagnostic.max_abs_residual:.12g}")
    print(
        "landau_residual_coefficients="
        f"{diagnostic.landau_residual_coefficients[0]:.12g},"
        f"{diagnostic.landau_residual_coefficients[1]:.12g}"
    )
    print(
        "intercept_augmented_landau_coefficients="
        f"{diagnostic.intercept_augmented_landau_coefficients[0]:.12g},"
        f"{diagnostic.intercept_augmented_landau_coefficients[1]:.12g},"
        f"{diagnostic.intercept_augmented_landau_coefficients[2]:.12g}"
    )
    print(
        "intercept_augmented_quadratic_coefficient="
        f"{diagnostic.intercept_augmented_quadratic_coefficient:.12g}"
    )
    print(
        "intercept_augmented_quadratic_status="
        f"{diagnostic.intercept_augmented_quadratic_status}"
    )
    print(
        "derivative_linear_coefficient="
        f"{diagnostic.derivative_linear_coefficient:.12g}"
    )
    print(
        "derivative_to_fit_linear_relative_error="
        f"{diagnostic.derivative_to_fit_linear_relative_error:.12g}"
    )
    print(
        "max_abs_derivative_linear_residual="
        f"{diagnostic.max_abs_derivative_linear_residual:.12g}"
    )
    print(
        "quadratic_coefficient_target="
        f"{diagnostic.quadratic_coefficient_target:.12g}"
    )
    print(f"quadratic_coefficient_status={diagnostic.quadratic_coefficient_status}")
    print(
        "available_quadratic_derivative_terms="
        + ",".join(diagnostic.available_quadratic_derivative_terms)
    )
    print(
        "required_quadratic_derivative_terms="
        + ",".join(diagnostic.required_quadratic_derivative_terms)
    )
    print(f"cubic_path_status={diagnostic.cubic_path_status}")
    print(
        "refined_derivative_quadratic_relative_error="
        f"{diagnostic.refined_derivative_quadratic_relative_error:.12g}"
    )
    print(
        "refined_quadratic_coefficient_status="
        f"{diagnostic.refined_quadratic_coefficient_status}"
    )
    print(
        "corrected_derivative_quadratic_coefficient="
        f"{diagnostic.corrected_derivative_quadratic_coefficient:.12g}"
    )
    print(
        "corrected_derivative_quadratic_relative_error="
        f"{diagnostic.corrected_derivative_quadratic_relative_error:.12g}"
    )
    print(
        "corrected_cubic_projection_mean="
        f"{diagnostic.corrected_cubic_projection_mean:.12g}"
    )
    print(
        "required_cubic_projection_for_quadratic_target="
        f"{diagnostic.required_cubic_projection_for_quadratic_target:.12g}"
    )
    print(
        "missing_cubic_projection_for_quadratic_target="
        f"{diagnostic.missing_cubic_projection_for_quadratic_target:.12g}"
    )
    print(
        "third_order_stable_projection_b2_shift="
        f"{diagnostic.third_order_stable_projection_b2_shift:.12g}"
    )
    print(
        "second_order_epsilon_slaving_cubic_projection="
        f"{diagnostic.second_order_epsilon_slaving_cubic_projection:.12g}"
    )
    print(
        "same_order_stable_linear_cubic_projection="
        f"{diagnostic.same_order_stable_linear_cubic_projection:.12g}"
    )
    print(
        "remaining_cubic_projection_after_stable_linear_audit="
        f"{diagnostic.remaining_cubic_projection_after_stable_linear_audit:.12g}"
    )
    print(
        "same_order_stable_linear_audit_status="
        f"{diagnostic.same_order_stable_linear_audit_status}"
    )
    print(f"b2_formula_audit_status={diagnostic.b2_formula_audit_status}")
    print(
        "cubic_path_tensor_estimates="
        + ",".join(f"{value:.12g}" for value in diagnostic.cubic_path_tensor_estimates)
    )
    print(
        "cubic_path_fit_estimates="
        + ",".join(f"{value:.12g}" for value in diagnostic.cubic_path_fit_estimates)
    )
    print(
        "max_relative_landau_fit_error="
        f"{diagnostic.max_relative_landau_fit_error:.12g}"
    )
    print()
    print(
        "fixed_p2_amplitude\treduced_distance\tderivative_linear\t"
        "derivative_residual\tlandau_fit\tfit_residual\tmax_abs_residual"
    )
    for point, derivative_fit, derivative_residual, fit, residual in zip(
        diagnostic.points,
        diagnostic.derivative_linear_prediction_values,
        diagnostic.derivative_linear_residuals,
        diagnostic.landau_fit_values,
        diagnostic.landau_fit_residuals,
    ):
        print(
            f"{point.fixed_amplitude:.12g}\t"
            f"{point.reduced_distance:.12g}\t"
            f"{derivative_fit:.12g}\t"
            f"{derivative_residual:.12g}\t"
            f"{fit:.12g}\t"
            f"{residual:.12g}\t"
            f"{point.max_abs_residual:.12g}"
        )


if __name__ == "__main__":
    main()
