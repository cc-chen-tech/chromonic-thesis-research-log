"""Check grid/window sensitivity of the refined Chapter 5 Landau b2 estimate."""

from chromonic.chapter5_residual import diagnose_chapter5_landau_b2_refinement_scan


def main() -> None:
    diagnostic = diagnose_chapter5_landau_b2_refinement_scan(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        grid_points=(40, 56, 72),
        finite_difference_steps=(2e-5,),
        fit_amplitude_windows=(
            (0.0014, 0.0016, 0.0018, 0.0020, 0.0022, 0.0025, 0.0027, 0.0030, 0.0032),
            (0.0012, 0.0014, 0.0016, 0.0018, 0.0020, 0.0022, 0.0025, 0.0027, 0.0030),
        ),
        max_degree=6,
        azimuth_points=192,
        target_grid_points=56,
    )

    print("chapter5_landau_b2_refinement_scan")
    print(f"target_grid_points={diagnostic.target_grid_points}")
    print(f"reduced_branch_b2_target={diagnostic.reduced_branch_b2_target:.12g}")
    print(
        "refined_b2_values="
        + ",".join(f"{value:.12g}" for value in diagnostic.refined_b2_values)
    )
    print(
        "relative_errors="
        + ",".join(f"{value:.12g}" for value in diagnostic.relative_errors)
    )
    print(f"min_refined_b2={diagnostic.min_refined_b2:.12g}")
    print(f"max_refined_b2={diagnostic.max_refined_b2:.12g}")
    print(f"max_abs_relative_error={diagnostic.max_abs_relative_error:.12g}")
    print(f"refinement_status={diagnostic.refinement_status}")
    print(
        "best_point="
        f"grid={diagnostic.best_point.grid_points},"
        f"step={diagnostic.best_point.finite_difference_step:.12g},"
        f"window={diagnostic.best_point.fit_amplitudes[0]:.12g}"
        f"..{diagnostic.best_point.fit_amplitudes[-1]:.12g},"
        f"b2={diagnostic.best_point.refined_b2:.12g},"
        f"relative_error={diagnostic.best_point.refined_b2_relative_error:.12g}"
    )
    print()
    print(
        "grid_points\tfinite_difference_step\tfit_window\trefined_C0\trefined_b2"
        "\trelative_error\tcubic_fit_residual"
    )
    for point in diagnostic.points:
        print(
            f"{point.grid_points}\t"
            f"{point.finite_difference_step:.12g}\t"
            f"{point.fit_amplitudes[0]:.12g}..{point.fit_amplitudes[-1]:.12g}\t"
            f"{point.refined_cubic_projection_coefficient:.12g}\t"
            f"{point.refined_b2:.12g}\t"
            f"{point.refined_b2_relative_error:.12g}\t"
            f"{point.cubic_fit_residual:.12g}"
        )


if __name__ == "__main__":
    main()
