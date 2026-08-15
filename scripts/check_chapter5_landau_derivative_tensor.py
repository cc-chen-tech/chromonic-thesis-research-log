"""Check the derivative-tensor Landau reduction at the Chapter 5 P2 threshold."""

from chromonic.chapter5_residual import diagnose_chapter5_landau_derivative_tensor
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_derivative_tensor(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        max_degree=6,
        azimuth_points=192,
        finite_difference_step=2e-5,
        epsilon_difference_step=5e-4,
    )

    print("chapter5_landau_derivative_tensor")
    print(f"critical_d_rho={diagnostic.critical_d_rho:.12g}")
    print(f"degrees={','.join(str(degree) for degree in diagnostic.degrees)}")
    print(f"critical_mode_degree={diagnostic.critical_mode_degree}")
    print(f"critical_jacobian_coefficient={diagnostic.critical_jacobian_coefficient:.12g}")
    print(
        "adjoint_critical_covector="
        + ",".join(f"{value:.12g}" for value in diagnostic.adjoint_critical_covector)
    )
    print(
        "adjoint_left_null_residual_norm="
        f"{diagnostic.adjoint_left_null_residual_norm:.12g}"
    )
    print(
        "adjoint_projection_correction="
        f"{diagnostic.adjoint_projection_correction:.12g}"
    )
    print(f"stable_block_condition_number={diagnostic.stable_block_condition_number:.12g}")
    print(
        "second_derivative_critical_coefficient="
        f"{diagnostic.second_derivative_critical_coefficient:.12g}"
    )
    print(f"reduced_quadratic_coefficient={diagnostic.reduced_quadratic_coefficient:.12g}")
    print(
        "linear_gain_epsilon_derivative="
        f"{diagnostic.linear_gain_epsilon_derivative:.12g}"
    )
    print(f"landau_linear_coefficient={diagnostic.landau_linear_coefficient:.12g}")
    print(f"baseline_residual_norm={diagnostic.baseline_residual_norm:.12g}")
    print(
        "slaved_second_order_vector="
        + ",".join(f"{value:.12g}" for value in diagnostic.slaved_second_order_vector)
    )
    print(
        "slaved_mixed_epsilon_vector="
        + ",".join(f"{value:.12g}" for value in diagnostic.slaved_mixed_epsilon_vector)
    )
    print(
        "mixed_epsilon_slaving_residual_norm="
        f"{diagnostic.mixed_epsilon_slaving_residual_norm:.12g}"
    )
    print(
        "third_derivative_critical_coefficient="
        f"{diagnostic.third_derivative_critical_coefficient:.12g}"
    )
    print(
        "adjoint_third_derivative_coefficient="
        f"{diagnostic.adjoint_third_derivative_coefficient:.12g}"
    )
    print(
        "cubic_projection_amplitudes="
        + ",".join(f"{value:.12g}" for value in diagnostic.cubic_projection_amplitudes)
    )
    print(
        "cubic_adjoint_projection_estimates="
        + ",".join(
            f"{value:.12g}"
            for value in diagnostic.cubic_adjoint_projection_estimates
        )
    )
    print(
        "cubic_adjoint_projection_spread="
        f"{diagnostic.cubic_adjoint_projection_spread:.12g}"
    )
    print(f"cubic_projection_status={diagnostic.cubic_projection_status}")
    print(
        "projected_linear_leak_at_critical="
        f"{diagnostic.projected_linear_leak_at_critical:.12g}"
    )
    print(
        "linear_leak_cubic_contamination="
        + ",".join(
            f"{value:.12g}" for value in diagnostic.linear_leak_cubic_contamination
        )
    )
    print(
        "corrected_cubic_adjoint_projection_estimates="
        + ",".join(
            f"{value:.12g}"
            for value in diagnostic.corrected_cubic_adjoint_projection_estimates
        )
    )
    print(
        "corrected_cubic_adjoint_projection_spread="
        f"{diagnostic.corrected_cubic_adjoint_projection_spread:.12g}"
    )
    print(
        "corrected_cubic_projection_status="
        f"{diagnostic.corrected_cubic_projection_status}"
    )
    print(
        "cubic_tensor_mixed_e_y20_projection="
        f"{diagnostic.cubic_tensor_mixed_e_y20_projection:.12g}"
    )
    print(
        "cubic_tensor_e3_projection="
        f"{diagnostic.cubic_tensor_e3_projection:.12g}"
    )
    print(
        "cubic_tensor_split_projection="
        f"{diagnostic.cubic_tensor_split_projection:.12g}"
    )
    print(
        "cubic_tensor_split_to_corrected_mean_gap="
        f"{diagnostic.cubic_tensor_split_to_corrected_mean_gap:.12g}"
    )
    print(f"cubic_tensor_split_status={diagnostic.cubic_tensor_split_status}")
    print(
        "corrected_assembled_quadratic_coefficient="
        f"{diagnostic.corrected_assembled_quadratic_coefficient:.12g}"
    )
    print(
        "corrected_assembled_quadratic_coefficient_status="
        f"{diagnostic.corrected_assembled_quadratic_coefficient_status}"
    )
    print(
        "corrected_stable_cubic_residual_vector="
        + ",".join(
            f"{value:.12g}"
            for value in diagnostic.corrected_stable_cubic_residual_vector
        )
    )
    print(
        "third_order_stable_slaving_vector="
        + ",".join(
            f"{value:.12g}"
            for value in diagnostic.third_order_stable_slaving_vector
        )
    )
    print(
        "third_order_stable_slaving_residual_norm="
        f"{diagnostic.third_order_stable_slaving_residual_norm:.12g}"
    )
    print(
        "third_order_stable_projection_leak="
        f"{diagnostic.third_order_stable_projection_leak:.12g}"
    )
    print(
        "third_order_stable_slaving_status="
        f"{diagnostic.third_order_stable_slaving_status}"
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
        "slaved_second_order_epsilon_derivative_vector="
        + ",".join(
            f"{value:.12g}"
            for value in diagnostic.slaved_second_order_epsilon_derivative_vector
        )
    )
    print(
        "second_order_epsilon_derivative_residual_norm="
        f"{diagnostic.second_order_epsilon_derivative_residual_norm:.12g}"
    )
    print(
        "linear_gain_epsilon_second_derivative="
        f"{diagnostic.linear_gain_epsilon_second_derivative:.12g}"
    )
    print(
        "reduced_quadratic_epsilon_derivative="
        f"{diagnostic.reduced_quadratic_epsilon_derivative:.12g}"
    )
    print(
        "assembled_quadratic_coefficient_estimates="
        + ",".join(
            f"{value:.12g}"
            for value in diagnostic.assembled_quadratic_coefficient_estimates
        )
    )
    print(
        "assembled_quadratic_coefficient_spread="
        f"{diagnostic.assembled_quadratic_coefficient_spread:.12g}"
    )
    print(
        "assembled_quadratic_coefficient_status="
        f"{diagnostic.assembled_quadratic_coefficient_status}"
    )
    print(
        "refined_cubic_fit_amplitudes="
        + ",".join(f"{value:.12g}" for value in diagnostic.refined_cubic_fit_amplitudes)
    )
    print(
        "refined_cubic_projection_estimates="
        + ",".join(
            f"{value:.12g}"
            for value in diagnostic.refined_cubic_projection_estimates
        )
    )
    print(
        "refined_cubic_projection_coefficient="
        f"{diagnostic.refined_cubic_projection_coefficient:.12g}"
    )
    print(
        "refined_cubic_projection_fit_residual="
        f"{diagnostic.refined_cubic_projection_fit_residual:.12g}"
    )
    print(
        "refined_assembled_quadratic_coefficient="
        f"{diagnostic.refined_assembled_quadratic_coefficient:.12g}"
    )
    print(
        "refined_assembled_quadratic_coefficient_status="
        f"{diagnostic.refined_assembled_quadratic_coefficient_status}"
    )


if __name__ == "__main__":
    main()
