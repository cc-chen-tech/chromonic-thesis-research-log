"""Score correction candidates against residual and average-length targets."""

import numpy as np

from chromonic.phase import constrained_calibration_score
from scan_combined_bounded_saturating_correction import solve_projection

from chromonic.isotropic import stack_only_distribution
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import phase_diagnostic


def main() -> None:
    lmax = 5
    power_caps = np.array([0.0, 1.0, 2.0], dtype=float)
    screening_lengths = np.array([2.0, 4.0, 8.0], dtype=float)
    saturating_signed_caps = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    length_targets = np.array([3.0, 3.5, 3.9], dtype=float)
    length_tolerance = 0.5
    lengths = np.arange(1, lmax + 1, dtype=float)
    isotropic = stack_only_distribution(
        total_molecules=1000.0,
        beta=1.0,
        stacking_energy=1.4,
        lmax=lmax,
    )
    iso_diag = phase_diagnostic(isotropic)
    grid = axisymmetric_grid(num_points=32)
    seed = boltzmann_odf(grid, -1.0 * legendre_p2(grid.nodes))
    initial_distributions = np.vstack([seed for _ in range(lmax)])

    rows = []
    baseline_linear = None
    print("constrained_calibration_objective_scan")
    print("baseline_concentration=2.000000 lmax=5 power_exponent=3.000000")
    print(f"length_tolerance={length_tolerance:.12f}")
    print()
    print(
        "power_cap\tscreening_length\tsaturating_signed_cap\tconverged\touter_iterations\t"
        "nem_average_length\tlinear_coeff\tprojection_residual"
    )

    for power_cap in power_caps:
        for screening_length in screening_lengths:
            for saturating_signed_cap in saturating_signed_caps:
                nematic, nem_diag, projection, _ = solve_projection(
                    grid,
                    initial_distributions,
                    iso_diag,
                    lengths,
                    power_cap,
                    screening_length,
                    saturating_signed_cap,
                )
                linear_coeff = float(projection.coefficients[1])
                projection_residual = float(projection.max_reconstruction_residual)
                if power_cap == 0.0 and saturating_signed_cap == 0.0 and baseline_linear is None:
                    baseline_linear = linear_coeff
                row = (
                    power_cap,
                    screening_length,
                    saturating_signed_cap,
                    nematic.converged,
                    nematic.outer_iterations,
                    nem_diag.average_length,
                    linear_coeff,
                    projection_residual,
                )
                rows.append(row)
                print(
                    f"{row[0]:.12f}\t"
                    f"{row[1]:.12f}\t"
                    f"{row[2]:.12f}\t"
                    f"{row[3]}\t"
                    f"{row[4]}\t"
                    f"{row[5]:.12f}\t"
                    f"{row[6]:.12f}\t"
                    f"{row[7]:.12e}"
                )

    print()
    print("best_scores_by_length_target")
    print(f"linear_scale={baseline_linear:.12f}")
    print(
        "target_average_length\tpower_cap\tscreening_length\tsaturating_signed_cap\t"
        "nem_average_length\tlinear_coeff\tlinear_error\tlength_error\ttotal_score\tprojection_residual"
    )

    for target in length_targets:
        best = None
        for row in rows:
            score = constrained_calibration_score(
                linear_coefficient=row[6],
                average_length=row[5],
                target_average_length=target,
                linear_scale=baseline_linear,
                length_tolerance=length_tolerance,
            )
            candidate = (*row, score)
            if best is None or score.total_score < best[-1].total_score:
                best = candidate
        print(
            f"{target:.12f}\t"
            f"{best[0]:.12f}\t"
            f"{best[1]:.12f}\t"
            f"{best[2]:.12f}\t"
            f"{best[5]:.12f}\t"
            f"{best[6]:.12f}\t"
            f"{best[-1].linear_error:.12f}\t"
            f"{best[-1].length_error:.12f}\t"
            f"{best[-1].total_score:.12f}\t"
            f"{best[7]:.12e}"
        )


if __name__ == "__main__":
    main()
