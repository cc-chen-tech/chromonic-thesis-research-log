"""Trace the Landau amplitude reduction of the Chapter 5 P2 branch."""

from chromonic.chapter5_residual import diagnose_chapter5_landau_amplitude_expansion
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=56)
    diagnostic = diagnose_chapter5_landau_amplitude_expansion(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        reduced_distances=(0.002, 0.005, 0.01, 0.02),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )

    print("chapter5_landau_amplitude_expansion")
    print(f"critical_d_rho={diagnostic.critical_d_rho:.12g}")
    print(f"branch_converged={diagnostic.branch.converged}")
    print(f"transition_indicator={diagnostic.transition_indicator}")
    print(
        "amplitude_fit_coefficients="
        f"{diagnostic.amplitude_fit_coefficients[0]:.12g},"
        f"{diagnostic.amplitude_fit_coefficients[1]:.12g}"
    )
    print(
        "landau_residual_coefficients="
        f"{diagnostic.landau_residual_coefficients[0]:.12g},"
        f"{diagnostic.landau_residual_coefficients[1]:.12g}"
    )
    print(
        "max_relative_amplitude_fit_error="
        f"{diagnostic.max_relative_amplitude_fit_error:.12g}"
    )
    print(
        "max_relative_landau_prediction_error="
        f"{diagnostic.max_relative_landau_prediction_error:.12g}"
    )
    print()
    print("reduced_distance\tp2_amplitude\tamplitude_fit\tlandau_predicted\tlandau_residual")
    for distance, amplitude, fit, predicted, residual in zip(
        diagnostic.reduced_distances,
        diagnostic.p2_amplitudes,
        diagnostic.amplitude_fit_values,
        diagnostic.landau_predicted_amplitudes,
        diagnostic.landau_equation_residuals,
    ):
        print(
            f"{distance:.12g}\t"
            f"{amplitude:.12g}\t"
            f"{fit:.12g}\t"
            f"{predicted:.12g}\t"
            f"{residual:.12g}"
        )


if __name__ == "__main__":
    main()
