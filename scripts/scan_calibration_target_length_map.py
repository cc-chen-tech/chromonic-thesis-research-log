"""Map aggregate-length targets to best correction candidates."""

import numpy as np

from chromonic.isotropic import stack_only_distribution
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import (
    phase_diagnostic,
    select_best_constrained_calibration_candidate,
)
from scan_combined_bounded_saturating_correction import solve_projection


def candidate_label(power_cap: float, saturating_signed_cap: float) -> str:
    if power_cap == 0.0 and saturating_signed_cap == 0.0:
        return "baseline"
    if power_cap > 0.0 and saturating_signed_cap == 0.0:
        return "bounded_cubic"
    if power_cap == 0.0 and saturating_signed_cap != 0.0:
        return "saturating_only"
    return "combined"


def main() -> None:
    lmax = 5
    power_caps = np.array([0.0, 1.0, 2.0], dtype=float)
    screening_lengths = np.array([2.0, 4.0, 8.0], dtype=float)
    saturating_signed_caps = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    length_targets = np.arange(2.8, 4.01, 0.1, dtype=float)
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

    candidates = []
    baseline_linear = None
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
                if power_cap == 0.0 and saturating_signed_cap == 0.0 and baseline_linear is None:
                    baseline_linear = linear_coeff
                candidates.append(
                    {
                        "label": candidate_label(power_cap, saturating_signed_cap),
                        "power_cap": power_cap,
                        "screening_length": screening_length,
                        "saturating_signed_cap": saturating_signed_cap,
                        "converged": nematic.converged,
                        "outer_iterations": nematic.outer_iterations,
                        "average_length": nem_diag.average_length,
                        "linear_coefficient": linear_coeff,
                        "projection_residual": float(projection.max_reconstruction_residual),
                    }
                )

    print("calibration_target_length_map")
    print("baseline_concentration=2.000000 lmax=5 power_exponent=3.000000")
    print(f"length_tolerance={length_tolerance:.12f}")
    print(f"linear_scale={baseline_linear:.12f}")
    print()
    print(
        "target_average_length\tbest_label\tpower_cap\tscreening_length\t"
        "saturating_signed_cap\tnem_average_length\tlinear_coeff\tlinear_error\t"
        "length_error\ttotal_score\tprojection_residual"
    )

    for target in length_targets:
        best = select_best_constrained_calibration_candidate(
            candidates,
            target_average_length=target,
            linear_scale=baseline_linear,
            length_tolerance=length_tolerance,
        )
        candidate = best.candidate
        print(
            f"{target:.12f}\t"
            f"{candidate['label']}\t"
            f"{candidate['power_cap']:.12f}\t"
            f"{candidate['screening_length']:.12f}\t"
            f"{candidate['saturating_signed_cap']:.12f}\t"
            f"{candidate['average_length']:.12f}\t"
            f"{candidate['linear_coefficient']:.12f}\t"
            f"{best.score.linear_error:.12f}\t"
            f"{best.score.length_error:.12f}\t"
            f"{best.score.total_score:.12f}\t"
            f"{candidate['projection_residual']:.12e}"
        )


if __name__ == "__main__":
    main()
