"""Select correction candidates from aggregate-length observable targets."""

from pathlib import Path

import numpy as np

from chromonic.isotropic import stack_only_distribution
from chromonic.observables import load_aggregate_length_observables_csv
from chromonic.odf import axisymmetric_grid, boltzmann_odf, legendre_p2
from chromonic.phase import (
    phase_diagnostic,
    select_best_constrained_calibration_candidate,
)
from scan_calibration_target_length_map import candidate_label
from scan_combined_bounded_saturating_correction import solve_projection


DEFAULT_OBSERVABLES = Path("data/observables/example_aggregate_length_targets.csv")


def main() -> None:
    lmax = 5
    power_caps = np.array([0.0, 1.0, 2.0], dtype=float)
    screening_lengths = np.array([2.0, 4.0, 8.0], dtype=float)
    saturating_signed_caps = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    default_length_tolerance = 0.5
    lengths = np.arange(1, lmax + 1, dtype=float)
    observables = load_aggregate_length_observables_csv(DEFAULT_OBSERVABLES)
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
                        "average_length": nem_diag.average_length,
                        "linear_coefficient": linear_coeff,
                        "projection_residual": float(projection.max_reconstruction_residual),
                    }
                )

    print("observable_length_calibration_scan")
    print(f"observable_file={DEFAULT_OBSERVABLES}")
    print(f"default_length_tolerance={default_length_tolerance:.12f}")
    print(f"linear_scale={baseline_linear:.12f}")
    print("note=example rows are synthetic scenarios, not literature measurements")
    print()
    print(
        "observable_label\tsystem\tmethod\tphase\ttarget_average_length\tlength_tolerance\t"
        "best_label\tpower_cap\tscreening_length\tsaturating_signed_cap\tnem_average_length\t"
        "linear_coeff\ttotal_score\tprojection_residual\tsource"
    )

    for observable in observables:
        tolerance = observable.target_tolerance(default=default_length_tolerance)
        best = select_best_constrained_calibration_candidate(
            candidates,
            target_average_length=observable.average_length,
            linear_scale=baseline_linear,
            length_tolerance=tolerance,
        )
        candidate = best.candidate
        print(
            f"{observable.label}\t"
            f"{observable.system}\t"
            f"{observable.method}\t"
            f"{observable.phase}\t"
            f"{observable.average_length:.12f}\t"
            f"{tolerance:.12f}\t"
            f"{candidate['label']}\t"
            f"{candidate['power_cap']:.12f}\t"
            f"{candidate['screening_length']:.12f}\t"
            f"{candidate['saturating_signed_cap']:.12f}\t"
            f"{candidate['average_length']:.12f}\t"
            f"{candidate['linear_coefficient']:.12f}\t"
            f"{best.score.total_score:.12f}\t"
            f"{candidate['projection_residual']:.12e}\t"
            f"{observable.source}"
        )


if __name__ == "__main__":
    main()
